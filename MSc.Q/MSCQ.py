"""MSc.Q: MR.Q's model-free learner with a chemistry-shaped representation.

The RL core is MR.Q's and is deliberately left alone: TD3-style twin critics on `zsa`, a
deterministic policy on `zs`, multi-step targets, LAP prioritization, burst-mode encoder training
against a frozen target encoder, and an encoder trained only by latent dynamics + reward +
termination prediction. Keeping that fixed is what makes the comparisons in this repo readable --
every difference we report comes from the representation and the environment interface, not from a
different RL algorithm.

The extensions, each switchable so it can be ablated:

  D1  `arch='feature'`      actions encoded from chemical features instead of a lookup table
      `use_action_mask`     state-dependent validity masks in the policy and the targets
  D2  `pretrained`          load an encoder pretrained by oracle-free latent dynamics
      `freeze_encoder`      keep the pretrained representation fixed for N steps
  D3  `n_reward_heads`      ensemble of two-hot reward heads, bootstrapped
      `uncertainty`         'bonus' (optimistic exploration) | 'pessimism' (offline) | 'none'
  D4  `policy_entropy_weight`, plus the buffer's novelty-aware priority and the environment's
      similarity penalty -- three independent levers on the mode-collapse problem
  D5  one hyperparameter set across Mol-*/Retro-*/Cond-* (nothing to switch; that is the point)
  D6  `offline_steps`       train from a fixed dataset with pessimistic targets

One non-switchable change: the reward bins. MR.Q uses 65 symexp bins over [-10, 10], whose
finest spacing near zero is ~0.37 -- fine for Atari scores in the hundreds, useless for objectives
bounded in [0, 1], where it leaves about three usable bins. `bin_mode='linear'` puts the bins where
the rewards actually are. This is measured in `diagnostics.py`.
"""

import copy
import dataclasses
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

import buffer
import models
import utils


@dataclasses.dataclass
class Hyperparameters:
    # Generic
    batch_size: int = 256
    buffer_size: int = 1e6
    discount: float = 0.99
    target_update_freq: int = 250

    # Exploration
    buffer_size_before_training: int = 2e3   # MR.Q uses 10e3; an oracle budget cannot afford that.
    exploration_noise: float = 0.2

    # TD3
    target_policy_noise: float = 0.2
    noise_clip: float = 0.3

    # Encoder loss
    dyn_weight: float = 1
    reward_weight: float = 0.1
    done_weight: float = 0.1
    aux_weight: float = 0.0                  # descriptor-prediction auxiliary loss (D2)

    # Replay buffer (LAP)
    prioritized: bool = True
    alpha: float = 0.4
    min_priority: float = 1
    enc_horizon: int = 5
    Q_horizon: int = 3
    reward_scale_mode: str = 'mrq'           # mrq | nonzero | terminal | fixed
    novelty_beta: float = 0.0                # >0 enables the novelty-aware priority (D4)

    # Encoder model
    zs_dim: int = 512
    zsa_dim: int = 512
    za_dim: int = 256
    enc_hdim: int = 512
    enc_activ: str = 'elu'
    enc_lr: float = 1e-4
    enc_wd: float = 1e-4
    obs_dropout: float = 0.0                 # chemistry stand-in for MR.Q's random-shift aug

    # Value model
    value_hdim: int = 512
    value_activ: str = 'elu'
    value_lr: float = 3e-4
    value_wd: float = 1e-4
    value_grad_clip: float = 20
    n_critics: int = 2

    # Policy model
    policy_hdim: int = 512
    policy_activ: str = 'relu'
    policy_lr: float = 3e-4
    policy_wd: float = 1e-4
    gumbel_tau: float = 10
    pre_activ_weight: float = 1e-5
    policy_entropy_weight: float = 0.0       # D4: entropy bonus on the masked action distribution

    # Reward model
    num_bins: int = 65
    lower: float = -1.0
    upper: float = 2.0
    bin_mode: str = 'linear'                 # linear | symexp
    n_reward_heads: int = 1                  # D3
    bootstrap_p: float = 0.8
    uncertainty: str = 'none'                # none | bonus | pessimism
    uncertainty_weight: float = 0.0

    # Architecture
    arch: str = 'onehot'                     # onehot (MR.Q) | feature (D1)
    use_action_mask: bool = False

    def __post_init__(self): utils.enforce_dataclass_type(self)


class Agent:
    def __init__(self, obs_shape: tuple, action_dim: int, max_action: float, pixel_obs: bool,
                 discrete: bool, device: torch.device, history: int = 1, hp: Dict = {},
                 action_features: np.ndarray | None = None,
                 aux_indices: np.ndarray | None = None):
        self.name = 'MSc.Q'
        self.hp = Hyperparameters(**hp)
        utils.set_instance_vars(self.hp, self)
        self.device = device

        # Order matters here. The continuous-action downgrade must come first: a continuous task
        # legitimately has no action-feature table, and the whole point of phase 5 is that ONE
        # config runs on every task, so `arch='feature'` must degrade quietly on Cond-* rather
        # than refuse to build. Only a *discrete* task asking for 'feature' without features is a
        # real configuration error.
        if self.arch == 'feature' and not discrete:
            # Continuous actions are already features; the lookup table MR.Q replaces does not
            # exist, so there is nothing for the action encoder to generalize over.
            # Update `hp` as well as the instance attribute: `hp` is what gets logged and saved
            # into agent_var.npy, and a record claiming 'feature' for a run that actually used
            # 'onehot' is worse than the crash this replaced.
            self.arch = 'onehot'
            self.hp.arch = 'onehot'
        if self.arch == 'feature' and action_features is None:
            raise ValueError("arch='feature' requires action_features from the environment")

        if discrete:  # MR.Q: discrete actions live in [0,1] rather than [-1,1].
            self.exploration_noise *= 0.5
            self.noise_clip *= 0.5
            self.target_policy_noise *= 0.5

        self.store_masks = bool(self.use_action_mask and discrete)
        self.replay_buffer = buffer.ReplayBuffer(
            obs_shape, action_dim, max_action, pixel_obs, self.device, history,
            max(self.enc_horizon, self.Q_horizon), self.buffer_size, self.batch_size,
            self.prioritized, initial_priority=self.min_priority,
            discrete=discrete, n_actions=action_dim if discrete else 0,
            store_masks=self.store_masks, reward_scale_mode=self.reward_scale_mode)

        # Which observation dimensions the auxiliary head predicts (D2). These are the cheap RDKit
        # descriptors the environment already puts in the observation, so the target costs nothing.
        self.aux_idx = (torch.tensor(np.asarray(aux_indices), dtype=torch.long, device=device)
                        if aux_indices is not None and len(aux_indices) else None)
        n_aux = 0 if self.aux_idx is None else int(self.aux_idx.numel())

        feats = (torch.tensor(action_features, dtype=torch.float, device=device)
                 if action_features is not None else None)
        self.encoder = models.Encoder(
            obs_shape[0] * history, action_dim, arch=self.arch, action_features=feats,
            num_bins=self.num_bins, n_reward_heads=self.n_reward_heads, n_aux=n_aux,
            zs_dim=self.zs_dim, za_dim=self.za_dim, zsa_dim=self.zsa_dim,
            hdim=self.enc_hdim, activ=self.enc_activ).to(device)
        self.encoder_optimizer = torch.optim.AdamW(self.encoder.parameters(), lr=self.enc_lr,
                                                   weight_decay=self.enc_wd)
        self.encoder_target = copy.deepcopy(self.encoder)

        if self.arch == 'feature':
            self.policy = models.FeaturePolicy(action_dim, discrete, self.gumbel_tau, self.zs_dim,
                                               self.policy_hdim, self.policy_activ,
                                               za_dim=self.za_dim).to(device)
        else:
            self.policy = models.Policy(action_dim, discrete, self.gumbel_tau, self.zs_dim,
                                        self.policy_hdim, self.policy_activ).to(device)
        self.policy_optimizer = torch.optim.AdamW(self.policy.parameters(), lr=self.policy_lr,
                                                  weight_decay=self.policy_wd)
        self.policy_target = copy.deepcopy(self.policy)

        self.value = models.Value(self.zsa_dim, self.value_hdim, self.value_activ,
                                  self.n_critics).to(device)
        self.value_optimizer = torch.optim.AdamW(self.value.parameters(), lr=self.value_lr,
                                                 weight_decay=self.value_wd)
        self.value_target = copy.deepcopy(self.value)

        self.two_hot = TwoHot(device, self.lower, self.upper, self.num_bins, self.bin_mode)

        self.pixel_obs = pixel_obs
        self.state_shape = self.replay_buffer.state_shape
        self.discrete = discrete
        self.action_dim = action_dim
        self.max_action = max_action

        self.reward_scale, self.target_reward_scale = 1, 0
        self.training_steps = 0
        self.frozen_encoder_steps = 0
        self.last_losses: dict = {}

    # -- pretraining hand-off (D2) --------------------------------------------------------------

    def load_encoder(self, path: str, freeze_steps: int = 0, verbose: bool = True) -> dict:
        """Load a pretrained encoder, tolerating a partial match.

        Returns which parameters were adopted. Reported rather than silently ignored, because a
        shape mismatch in the action table (a different fragment vocabulary) must not look like a
        successful transfer -- that is the failure mode most likely to produce a fake result.
        """
        sd = torch.load(path, map_location=self.device, weights_only=True)
        own = self.encoder.state_dict()
        adopted, skipped = [], []
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v
                adopted.append(k)
            else:
                skipped.append(k)
        self.encoder.load_state_dict(own)
        self.encoder_target = copy.deepcopy(self.encoder)
        self.frozen_encoder_steps = int(freeze_steps)
        report = {'adopted': len(adopted), 'skipped': skipped, 'path': path}
        if verbose:
            print(f'[MSc.Q] loaded encoder from {path}: {len(adopted)} tensors adopted, '
                  f'{len(skipped)} skipped{"" if not skipped else " -> " + str(skipped[:6])}')
        return report

    # -- acting --------------------------------------------------------------------------------

    def _mask_tensor(self, mask) -> torch.Tensor | None:
        if mask is None or not self.store_masks:
            return None
        return torch.as_tensor(np.asarray(mask), dtype=torch.bool,
                               device=self.device).reshape(1, -1)

    def select_action(self, state: np.ndarray, action_mask=None, use_exploration: bool = True):
        if self.replay_buffer.size < self.buffer_size_before_training and use_exploration:
            return None  # Caller samples a random (mask-respecting) action instead.

        with torch.no_grad():
            state = torch.tensor(state, dtype=torch.float,
                                 device=self.device).reshape(-1, *self.state_shape)
            zs = self.encoder.zs(state)
            table = self.encoder.action_table()
            mask = self._mask_tensor(action_mask)
            action = self.policy.act(zs, mask, table)
            if use_exploration:
                action = action + torch.randn_like(action) * self.exploration_noise
            if self.discrete:
                if mask is not None:
                    action = action.masked_fill(~mask, models.MASK_FILL)
                return int(action.argmax())
            return action.clamp(-1, 1).cpu().numpy().flatten() * self.max_action

    # -- training ------------------------------------------------------------------------------

    def train(self):
        if self.replay_buffer.size <= self.buffer_size_before_training:
            return
        self.training_steps += 1

        if (self.training_steps - 1) % self.target_update_freq == 0:
            self.policy_target.load_state_dict(self.policy.state_dict())
            self.value_target.load_state_dict(self.value.state_dict())
            self.encoder_target.load_state_dict(self.encoder.state_dict())
            self.target_reward_scale = self.reward_scale
            self.reward_scale = self.replay_buffer.reward_scale()

            if self.training_steps > self.frozen_encoder_steps:
                for _ in range(self.target_update_freq):
                    s, a, ns, r, nd, _, _ = self.replay_buffer.sample(self.enc_horizon,
                                                                      include_intermediate=True)
                    s, ns = self._augment(s), self._augment(ns)
                    self.train_encoder(s, a, ns, r, nd, self.replay_buffer.env_terminates)

        s, a, ns, r, nd, s_mask, n_mask = self.replay_buffer.sample(self.Q_horizon,
                                                                    include_intermediate=False)
        s, ns = self._augment(s), self._augment(ns)
        r, term_discount = multi_step_reward(r, nd, self.discount)

        Q, Q_target = self.train_rl(s, a, ns, r, term_discount, self.reward_scale,
                                    self.target_reward_scale, s_mask, n_mask)

        if self.prioritized:
            priority = (Q - Q_target.expand(-1, Q.shape[1])).abs().max(1).values
            priority = priority.clamp(min=self.min_priority).pow(self.alpha)
            self.replay_buffer.update_priority(priority)

    def _augment(self, state: torch.Tensor) -> torch.Tensor:
        """Chemistry stand-in for MR.Q's random-shift augmentation.

        MR.Q regularizes its pixel encoder with random crops; there is no analogous spatial
        structure in a fingerprint, but randomly dropping set bits plays the same role -- it stops
        the encoder from keying on a single substructure bit. Off by default so that phase 0 is
        genuinely unmodified MR.Q.
        """
        if self.obs_dropout <= 0 or not self.training_steps:
            return state
        keep = torch.rand_like(state) > self.obs_dropout
        return state * keep

    def train_encoder(self, state, action, next_state, reward, not_done, env_terminates: bool):
        with torch.no_grad():
            target_zs = self.encoder_target.zs(
                next_state.reshape(-1, *self.state_shape)
            ).reshape(state.shape[0], -1, self.zs_dim)

        table = self.encoder.action_table()
        pred_zs = self.encoder.zs(state[:, 0])
        prev_not_done = 1
        encoder_loss = 0
        parts = {'dyn': 0.0, 'reward': 0.0, 'done': 0.0, 'aux': 0.0}

        # Bootstrap masks for the reward ensemble (D3): fixed across the horizon so each head sees a
        # coherent subset of trajectories rather than a different subset at every step.
        if self.n_reward_heads > 1:
            boot = (torch.rand(state.shape[0], self.n_reward_heads, device=self.device)
                    < self.bootstrap_p).float()
        else:
            boot = None

        for i in range(self.enc_horizon):
            a_i = action[:, i]
            if self.discrete:
                pred_d, pred_zs, pred_r = self.encoder.model_all(pred_zs, action_idx=a_i.long(),
                                                                 table=table)
            else:
                pred_d, pred_zs, pred_r = self.encoder.model_all(pred_zs, action=a_i)

            dyn_loss = masked_mse(pred_zs, target_zs[:, i], prev_not_done)
            reward_loss = self._reward_loss(pred_r, reward[:, i], prev_not_done, boot)
            done_loss = (masked_mse(pred_d, 1. - not_done[:, i].reshape(-1, 1), prev_not_done)
                         if env_terminates else 0)

            encoder_loss = (encoder_loss + self.dyn_weight * dyn_loss
                            + self.reward_weight * reward_loss + self.done_weight * done_loss)
            parts['dyn'] += float(dyn_loss)
            parts['reward'] += float(reward_loss)
            parts['done'] += float(done_loss) if env_terminates else 0.0
            prev_not_done = not_done[:, i].reshape(-1, 1) * prev_not_done

        # Auxiliary descriptor head (D2): the observation already contains the descriptor block, so
        # the target is free. It only constrains zs to keep chemistry that dynamics alone may drop.
        if self.aux is not None and self.aux_weight > 0 and self.aux_idx is not None:
            zs0 = self.encoder.zs(state[:, 0])
            aux_pred = self.encoder.aux_predict(zs0)
            aux_target = state[:, 0].index_select(1, self.aux_idx)
            aux_loss = F.mse_loss(aux_pred, aux_target)
            encoder_loss = encoder_loss + self.aux_weight * aux_loss
            parts['aux'] = float(aux_loss)

        self.encoder_optimizer.zero_grad(set_to_none=True)
        encoder_loss.backward()
        self.encoder_optimizer.step()
        self.last_losses.update({f'enc_{k}': v for k, v in parts.items()})

    @property
    def aux(self):
        return self.encoder.aux

    def _reward_loss(self, pred_r: torch.Tensor, target: torch.Tensor, mask, boot) -> torch.Tensor:
        """Two-hot cross entropy, summed over ensemble heads with per-sample bootstrap masks."""
        ce = self.two_hot.cross_entropy_loss(pred_r, target)  # [B, n_heads, 1]
        ce = ce.squeeze(-1)
        if boot is not None:
            ce = ce * boot
            denom = boot.mean().clamp(min=1e-6)
        else:
            denom = 1.0
        return ((ce.mean(1, keepdim=True) * mask).mean()) / denom

    def _reward_std(self, zs: torch.Tensor, action=None, action_idx=None, table=None):
        """Ensemble disagreement about the reward of (zs, a): the D3 uncertainty signal."""
        if self.n_reward_heads <= 1:
            return torch.zeros(zs.shape[0], 1, device=self.device)
        _, _, logits = self.encoder.model_all(zs, action=action, action_idx=action_idx, table=table)
        means = self.two_hot.inverse(logits).squeeze(-1)  # [B, n_heads]
        return means.std(1, keepdim=True)

    def train_rl(self, state, action, next_state, reward, term_discount,
                 reward_scale: float, target_reward_scale: float, s_mask=None, n_mask=None):
        with torch.no_grad():
            target_table = self.encoder_target.action_table()
            next_zs = self.encoder_target.zs(next_state)

            next_action = self.policy_target.act(next_zs, n_mask, target_table)
            noise = (torch.randn_like(next_action)
                     * self.target_policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = realign(next_action + noise, self.discrete, n_mask)

            next_zsa = self.encoder_target(next_zs, action=next_action, table=target_table)
            Q_target = self.value_target(next_zsa).min(1, keepdim=True).values

            if self.uncertainty == 'pessimism' and self.uncertainty_weight > 0:
                # Offline conservatism: penalize value where the reward model disagrees, which in
                # chemistry means "the agent has not actually measured molecules like this".
                sigma = self._reward_std(next_zs, action=next_action, table=target_table)
                Q_target = Q_target - self.uncertainty_weight * sigma

            Q_target = (reward + term_discount * Q_target * target_reward_scale) / reward_scale

            table = self.encoder.action_table()
            zs = self.encoder.zs(state)
            if self.discrete:
                zsa = self.encoder(zs, action_idx=action.long(), table=table)
            else:
                zsa = self.encoder(zs, action=action, table=table)

        Q = self.value(zsa)
        value_loss = F.smooth_l1_loss(Q, Q_target.expand(-1, Q.shape[1]))

        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value.parameters(), self.value_grad_clip)
        self.value_optimizer.step()

        policy_action, pre_activ = self.policy(zs, s_mask, table)
        zsa_pi = self.encoder(zs, action=policy_action, table=table)
        Q_policy = self.value(zsa_pi)
        policy_loss = -Q_policy.mean() + self.pre_activ_weight * pre_activ.pow(2).mean()

        if self.uncertainty == 'bonus' and self.uncertainty_weight > 0:
            # Optimism: prefer actions whose reward the ensemble cannot agree on. In an
            # expensive-oracle setting that is the closest thing to "informative experiment".
            sigma = self._reward_std(zs, action=policy_action, table=table)
            policy_loss = policy_loss - self.uncertainty_weight * sigma.mean()

        if self.policy_entropy_weight > 0 and self.discrete:
            # D4: a deterministic policy over molecules collapses onto one scaffold. Entropy on the
            # masked action distribution is the cheapest counter-pressure available.
            logits = pre_activ if s_mask is None else pre_activ.masked_fill(~s_mask,
                                                                           models.MASK_FILL)
            logp = F.log_softmax(logits, dim=-1)
            entropy = -(logp.exp() * logp).sum(-1).mean()
            policy_loss = policy_loss - self.policy_entropy_weight * entropy

        self.policy_optimizer.zero_grad(set_to_none=True)
        policy_loss.backward()
        self.policy_optimizer.step()

        self.last_losses.update(value=float(value_loss), policy=float(policy_loss),
                                q_mean=float(Q.mean()), reward_scale=float(reward_scale))
        return Q, Q_target

    # -- offline training (D6) -----------------------------------------------------------------

    def train_offline(self, steps: int, log_every: int = 1000, logger=None):
        """Train purely from whatever is already in the buffer.

        Identical to the online update, minus environment interaction -- which is the honest way to
        run it: the only difference between our offline and online agents should be where the data
        came from and whether the pessimism term is on.
        """
        for i in range(int(steps)):
            self.train()
            if logger is not None and log_every and (i + 1) % log_every == 0:
                logger.log_print(f'offline step {i + 1}/{int(steps)}  ' +
                                 '  '.join(f'{k}={v:.4f}' for k, v in self.last_losses.items()
                                           if isinstance(v, float)))

    # -- checkpointing -------------------------------------------------------------------------

    _MODULES = ['encoder', 'encoder_target', 'encoder_optimizer',
                'policy', 'policy_target', 'policy_optimizer',
                'value', 'value_target', 'value_optimizer']
    _VARS = ['hp', 'reward_scale', 'target_reward_scale', 'training_steps', 'frozen_encoder_steps']

    def save(self, save_folder: str, save_buffer: bool = True):
        for k in self._MODULES:
            torch.save(self.__dict__[k].state_dict(), f'{save_folder}/{k}.pt')
        np.save(f'{save_folder}/agent_var.npy', {k: self.__dict__[k] for k in self._VARS})
        if save_buffer:
            self.replay_buffer.save(save_folder)

    def load(self, save_folder: str, load_buffer: bool = True):
        for k in self._MODULES:
            self.__dict__[k].load_state_dict(
                torch.load(f'{save_folder}/{k}.pt', weights_only=True, map_location=self.device))
        var_dict = np.load(f'{save_folder}/agent_var.npy', allow_pickle=True).item()
        for k, v in var_dict.items():
            self.__dict__[k] = v
        if load_buffer:
            self.replay_buffer.load(save_folder)


class TwoHot:
    """Two-hot reward encoding.

    MR.Q uses symexp-spaced bins over [-10, 10], which is right for rewards spanning several orders
    of magnitude (Atari and DMC under one hyperparameter set). Every objective in this repo is
    bounded in [0, 1], where symexp spacing wastes almost all of its resolution: the two bins
    nearest zero are ~0.37 apart, so the head has roughly three usable bins across the entire
    reward range. `bin_mode='linear'` spaces bins uniformly over [lower, upper] instead.
    """

    def __init__(self, device: torch.device, lower: float = -1.0, upper: float = 2.0,
                 num_bins: int = 65, bin_mode: str = 'linear'):
        bins = torch.linspace(lower, upper, num_bins, device=device)
        if bin_mode == 'symexp':
            bins = bins.sign() * (bins.abs().exp() - 1)
        self.bins = bins
        self.num_bins = num_bins
        self.bin_mode = bin_mode

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Scalar targets [N, 1] -> two-hot rows [N, num_bins]."""
        x = x.reshape(-1, 1).clamp(float(self.bins[0]), float(self.bins[-1]))
        diff = x - self.bins.reshape(1, -1)
        diff = diff - 1e8 * (torch.sign(diff) - 1)
        ind = torch.argmin(diff, 1, keepdim=True)
        upper_ind = (ind + 1).clamp(max=self.num_bins - 1)
        lower = self.bins[ind]
        upper = self.bins[upper_ind]
        weight = torch.where(upper > lower, (x - lower) / (upper - lower).clamp(min=1e-8),
                             torch.zeros_like(x))
        two_hot = torch.zeros(x.shape[0], self.num_bins, device=x.device)
        two_hot.scatter_(1, ind, 1 - weight)
        two_hot.scatter_add_(1, upper_ind, weight)
        return two_hot

    def inverse(self, logits: torch.Tensor) -> torch.Tensor:
        """Logits [..., num_bins] -> expected reward [..., 1]."""
        return (F.softmax(logits, dim=-1) * self.bins).sum(-1, keepdim=True)

    def cross_entropy_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """`pred` is [B, n_heads, num_bins]; `target` is [B, 1]. -> [B, n_heads, 1]"""
        if pred.dim() == 2:
            pred = pred.unsqueeze(1)
        logp = F.log_softmax(pred, dim=-1)
        tgt = self.transform(target).unsqueeze(1)  # [B, 1, num_bins], broadcast over heads
        return -(tgt * logp).sum(-1, keepdim=True)


def realign(x: torch.Tensor, discrete: bool, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Project a noised action back onto the action set (MR.Q's `realign`, mask-aware).

    Without the mask the target policy can pick an invalid action after noise, and the critic then
    learns a value for chemistry that cannot happen -- a bias that grows with the fraction of the
    action space that is invalid, which here is most of it.
    """
    if not discrete:
        return x.clamp(-1, 1)
    if mask is not None:
        x = x.masked_fill(~mask, models.MASK_FILL)
    return F.one_hot(x.argmax(1), x.shape[1]).float()


def masked_mse(x: torch.Tensor, y: torch.Tensor, mask) -> torch.Tensor:
    return (F.mse_loss(x, y, reduction='none') * mask).mean()


def multi_step_reward(reward: torch.Tensor, not_done: torch.Tensor, discount: float):
    ms_reward, scale = 0, 1
    for i in range(reward.shape[1]):
        ms_reward += scale * reward[:, i]
        scale *= discount * not_done[:, i]
    return ms_reward, scale
