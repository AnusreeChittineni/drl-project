"""Replay buffer. MR.Q's LAP buffer with four chemistry-driven changes.

1. **Actions are stored as indices, not one-hots.** MR.Q packs `action_dim + 2` floats per
   transition. A composite fragment action space has ~800 entries, so that would be 3.2 KB per
   transition -- 320 MB for a 100k buffer, to store what is really one integer. Indices make the
   buffer ~800x smaller on the action axis and let the encoder gather rows from the action table.

2. **Per-state action masks.** Validity is state-dependent, and the target policy needs the mask of
   the *next* state, so masks are stored aligned with observations and read through the same
   `state_ind`/`next_ind` machinery MR.Q already uses for frame history.

3. **Selectable reward normalization.** MR.Q scales rewards by `mean|r|` over the buffer. With
   terminal-only reward that statistic is `E|R| / episode_length` -- it still normalizes, but the
   scale now depends on episode length rather than on reward magnitude, and it shrinks as episodes
   lengthen. `reward_scale_mode` exposes the alternatives so phase 1 can measure the difference
   instead of guessing.

4. **Novelty-aware priority (D4).** LAP prioritizes by TD error, which in molecular design
   preferentially replays whatever the agent keeps rediscovering -- exactly the mode it is already
   stuck in. An optional per-transition novelty multiplier down-weights transitions whose Murcko
   scaffold is already well represented.
"""

from collections import deque, defaultdict

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, obs_shape: tuple[int, ...], action_dim: int, max_action: float,
                 pixel_obs: bool, device: torch.device, history: int = 1, horizon: int = 1,
                 max_size: int = 1e6, batch_size: int = 256, prioritized: bool = True,
                 initial_priority: float = 1, normalize_actions: bool = True,
                 discrete: bool = False, n_actions: int = 0, store_masks: bool = False,
                 reward_scale_mode: str = 'mrq'):
        self.max_size = int(max_size)
        self.batch_size = batch_size

        self.obs_shape = obs_shape
        self.obs_dtype = torch.uint8 if pixel_obs else torch.float
        self.state_shape = [obs_shape[0] * history]
        if pixel_obs:
            self.state_shape += [obs_shape[1], obs_shape[2]]
        self.num_channels = obs_shape[0]

        self.device = device
        self.storage_device = torch.device('cpu')
        if self.device == torch.device('cuda'):
            memory, _ = torch.cuda.mem_get_info()
            obs_space = np.prod((self.max_size, *self.obs_shape)) * (1 if pixel_obs else 4)
            mask_space = self.max_size * n_actions if store_masks else 0
            if obs_space + mask_space + self.max_size * (action_dim + 2) * 4 < 0.5 * memory:
                self.storage_device = self.device

        self.discrete = discrete
        self.n_actions = n_actions
        self.action_dim = action_dim
        self.action_scale = max_action if normalize_actions else 1.
        self.store_masks = store_masks and discrete and n_actions > 0
        self.reward_scale_mode = reward_scale_mode

        self.ind, self.size = 0, 0
        self.ep_timesteps = 0
        self.env_terminates = False

        self.history = history
        self.state_ind = np.zeros((self.max_size, self.history), dtype=np.int32)
        self.next_ind = np.zeros((self.max_size, self.history), dtype=np.int32)
        self.history_queue = deque(maxlen=self.history)
        for _ in range(self.history):
            self.history_queue.append(0)

        self.horizon = horizon

        self.prioritized = prioritized
        self.priority = torch.empty(self.max_size, device=self.device) if self.prioritized else []
        self.novelty = torch.ones(self.max_size, device=self.device) if self.prioritized else []
        self.max_priority = initial_priority
        self.mask = torch.zeros(self.max_size,
                                device=self.device if prioritized else torch.device('cpu'))

        self.obs = torch.zeros((self.max_size, *self.obs_shape),
                               device=self.storage_device, dtype=self.obs_dtype)
        self.reward = torch.zeros(self.max_size, device=self.device, dtype=torch.float)
        self.not_done = torch.zeros(self.max_size, device=self.device, dtype=torch.float)
        # MR.Q's buffer writes one observation-only row per episode (the terminal state), which
        # carries no action and no reward. Those rows fall inside `size`, so any statistic over
        # `[:size]` silently averages them in. For 1000-step episodes that dilutes `mean|r|` by
        # 0.1%; for 8-step episodes it is 12%, and it makes the terminal-reward statistic wrong by
        # a factor of two. `is_transition` marks the real transitions.
        self.is_transition = torch.zeros(self.max_size, device=self.device, dtype=torch.bool)
        if discrete:
            self.action_idx = torch.zeros(self.max_size, device=self.device, dtype=torch.long)
            self.action_vec = None
        else:
            self.action_idx = None
            self.action_vec = torch.zeros((self.max_size, action_dim),
                                          device=self.device, dtype=torch.float)
        self.obs_mask = (torch.ones((self.max_size, n_actions), device=self.storage_device,
                                    dtype=torch.bool) if self.store_masks else None)

        # Scaffold counts for the novelty multiplier; kept on CPU, touched once per inserted step.
        self.scaffold_counts = defaultdict(int)

    # -- insertion -----------------------------------------------------------------------------

    def extract_obs(self, state: np.ndarray):
        return torch.tensor(state[-self.num_channels:].reshape(self.obs_shape),
                            dtype=self.obs_dtype, device=self.storage_device)

    def _store_action(self, ind: int, action):
        if self.discrete:
            self.action_idx[ind] = int(action)
        else:
            self.action_vec[ind] = torch.as_tensor(np.asarray(action) / self.action_scale,
                                                   dtype=torch.float, device=self.device)

    def add(self, state: np.ndarray, action, next_state: np.ndarray, reward: float,
            terminated: bool, truncated: bool, action_mask: np.ndarray | None = None,
            next_action_mask: np.ndarray | None = None, novelty: float = 1.0):
        self.obs[self.ind] = self.extract_obs(state)
        self.reward[self.ind] = reward
        self.not_done[self.ind] = 1. - terminated
        self.is_transition[self.ind] = True
        self._store_action(self.ind, action)
        if self.store_masks and action_mask is not None:
            self.obs_mask[self.ind] = torch.as_tensor(action_mask, dtype=torch.bool,
                                                      device=self.storage_device)
        if self.prioritized:
            self.priority[self.ind] = self.max_priority
            self.novelty[self.ind] = novelty

        self.size = max(self.size, self.ind + 1)
        self.ep_timesteps += 1
        if terminated:
            self.env_terminates = True

        self.mask[(self.ind + self.history - 1) % self.max_size] = 0
        if self.ep_timesteps > self.horizon:
            self.mask[(self.ind - self.horizon) % self.max_size] = 1

        next_ind = (self.ind + 1) % self.max_size
        self.state_ind[self.ind] = np.array(self.history_queue, dtype=np.int32)
        self.history_queue.append(next_ind)
        self.next_ind[self.ind] = np.array(self.history_queue, dtype=np.int32)
        self.ind = next_ind

        if terminated or truncated:
            self.terminal(next_state, truncated, next_action_mask)

    def terminal(self, state: np.ndarray, truncated: bool, action_mask: np.ndarray | None = None):
        self.obs[self.ind] = self.extract_obs(state)
        self.is_transition[self.ind] = False  # observation-only row; see __init__
        if self.store_masks and action_mask is not None:
            self.obs_mask[self.ind] = torch.as_tensor(action_mask, dtype=torch.bool,
                                                      device=self.storage_device)
        self.mask[(self.ind + self.history - 1) % self.max_size] = 0
        past_ind = (self.ind - np.arange(min(self.ep_timesteps, self.horizon)) - 1) % self.max_size
        self.mask[past_ind] = 0 if truncated else 1
        self.ind = (self.ind + 1) % self.max_size
        self.ep_timesteps = 0
        for _ in range(self.history):
            self.history_queue.append(self.ind)

    def novelty_of(self, smiles_or_scaffold: str, beta: float = 1.0) -> float:
        """1/(1+count)^beta for the molecule's scaffold, updating the count.

        Called by the training loop, not the buffer: keeping the chemistry out here means the buffer
        stays usable for the non-molecular tasks.
        """
        if not smiles_or_scaffold:
            return 1.0
        c = self.scaffold_counts[smiles_or_scaffold]
        self.scaffold_counts[smiles_or_scaffold] = c + 1
        return float(1.0 / (1.0 + c) ** beta)

    # -- sampling ------------------------------------------------------------------------------

    def sample_ind(self):
        if self.prioritized:
            weights = self.priority * self.mask
            weights = weights * self.novelty
            csum = torch.cumsum(weights, 0)
            total = csum[-1]
            if float(total) <= 0:  # Degenerate weights: fall back to uniform over legal indices.
                nz = torch.nonzero(self.mask).reshape(-1)
                pick = np.random.randint(nz.shape[0], size=self.batch_size)
                self.sampled_ind = nz[pick].cpu().numpy()
                return self.sampled_ind
            self.sampled_ind = torch.searchsorted(
                csum, torch.rand(size=(self.batch_size,), device=self.device) * total
            ).clamp(max=self.max_size - 1).cpu().numpy()
        else:
            nz = torch.nonzero(self.mask).reshape(-1)
            pick = np.random.randint(nz.shape[0], size=self.batch_size)
            self.sampled_ind = nz[pick].cpu().numpy()
        return self.sampled_ind

    def _gather_masks(self, flat_ind: np.ndarray, shape) -> torch.Tensor | None:
        if not self.store_masks:
            return None
        m = self.obs_mask[flat_ind].to(self.device)
        return m.reshape(*shape, self.n_actions)

    def sample(self, horizon: int, include_intermediate: bool = False):
        """Returns (state, action, next_state, reward, not_done, state_mask, next_mask).

        `action` is [B, H] longs for discrete envs and [B, H, action_dim] floats otherwise, so the
        agent can feed indices straight into the action encoder.
        """
        ind = self.sample_ind()
        ind = (ind.reshape(-1, 1) + np.arange(horizon).reshape(1, -1)) % self.max_size

        reward = self.reward[ind].unsqueeze(-1)
        not_done = self.not_done[ind].unsqueeze(-1)

        if include_intermediate:
            state_ind = np.concatenate([self.state_ind[ind],
                                        self.next_ind[ind[:, -1].reshape(-1, 1)]], 1)
            both = self.obs[state_ind].reshape(self.batch_size, -1,
                                               *self.state_shape).to(self.device).float()
            state, next_state = both[:, :-1], both[:, 1:]
            action = self.action_idx[ind] if self.discrete else self.action_vec[ind]
            s_mask = self._gather_masks(self.state_ind[ind][:, :, -1].reshape(-1),
                                        (self.batch_size, horizon))
            n_mask = self._gather_masks(self.next_ind[ind][:, :, -1].reshape(-1),
                                        (self.batch_size, horizon))
        else:
            state_ind = np.concatenate([self.state_ind[ind[:, 0].reshape(-1, 1)],
                                        self.next_ind[ind[:, -1].reshape(-1, 1)]], 1)
            both = self.obs[state_ind].reshape(self.batch_size, 2,
                                               *self.state_shape).to(self.device).float()
            state, next_state = both[:, 0], both[:, 1]
            action = (self.action_idx[ind[:, 0]] if self.discrete else self.action_vec[ind[:, 0]])
            s_mask = self._gather_masks(self.state_ind[ind[:, 0], -1].reshape(-1),
                                        (self.batch_size,))
            n_mask = self._gather_masks(self.next_ind[ind[:, -1], -1].reshape(-1),
                                        (self.batch_size,))

        return state, action, next_state, reward, not_done, s_mask, n_mask

    def update_priority(self, priority: torch.Tensor):
        self.priority[self.sampled_ind] = priority.reshape(-1).detach()
        self.max_priority = max(float(priority.max()), self.max_priority)

    def reward_scale(self, eps: float = 1e-8) -> float:
        """Reward normalizer. See the module docstring for why this is selectable.

        mrq      mean|r| over the buffer (MR.Q's choice; dense-reward assumption)
        nonzero  mean|r| over nonzero rewards (scale of the signal, not of the schedule)
        terminal mean|r| over terminal transitions (where a terminal-reward task puts its signal)
        fixed    1.0 (no normalization; valid here because every objective is already in [0, 1])
        """
        if self.reward_scale_mode == 'fixed':
            return 1.0
        real = self.is_transition[:self.size]
        if not bool(real.any()):
            return 1.0
        r = self.reward[:self.size][real]
        if self.reward_scale_mode == 'nonzero':
            nz = r[r.abs() > 0]
            return float(nz.abs().mean().clamp(min=eps)) if nz.numel() else 1.0
        if self.reward_scale_mode == 'terminal':
            term = r[self.not_done[:self.size][real] == 0]
            return float(term.abs().mean().clamp(min=eps)) if term.numel() else 1.0
        return float(r.abs().mean().clamp(min=eps))

    # -- offline (D6) --------------------------------------------------------------------------

    def load_offline(self, path: str):
        """Fill the buffer from a pre-collected dataset and mark every transition sampleable.

        The dataset is stored as flat episodes; we replay them through `add` so the index, mask and
        history bookkeeping stays identical to the online path. Doing it any other way is how
        offline buffers end up silently sampling across episode boundaries.
        """
        data = np.load(path, allow_pickle=True)
        obs, actions, rewards = data['obs'], data['actions'], data['rewards']
        terminals, next_obs = data['terminals'], data['next_obs']
        masks = data['masks'] if 'masks' in data.files else None
        next_masks = data['next_masks'] if 'next_masks' in data.files else None
        n = len(rewards)
        for i in range(n):
            self.add(obs[i], actions[i], next_obs[i], float(rewards[i]),
                     bool(terminals[i]), False,
                     masks[i] if masks is not None else None,
                     next_masks[i] if next_masks is not None else None)
        return n

    # -- checkpointing -------------------------------------------------------------------------

    def save(self, save_folder: str):
        arrays = dict(
            obs=self.obs.cpu().numpy(),
            reward=self.reward.cpu().numpy(),
            not_done=self.not_done.cpu().numpy(),
            is_transition=self.is_transition.cpu().numpy(),
            state_ind=self.state_ind,
            next_ind=self.next_ind,
            mask=self.mask.cpu().numpy(),
        )
        if self.discrete:
            arrays['action_idx'] = self.action_idx.cpu().numpy()
        else:
            arrays['action_vec'] = self.action_vec.cpu().numpy()
        if self.prioritized:
            arrays['priority'] = self.priority.cpu().numpy()
            arrays['novelty'] = self.novelty.cpu().numpy()
        if self.store_masks:
            arrays['obs_mask'] = np.packbits(self.obs_mask.cpu().numpy(), axis=-1)
        np.savez(f'{save_folder}/buffer_data', **arrays)

        v = ['ind', 'size', 'env_terminates', 'history_queue', 'max_priority', 'ep_timesteps']
        var_dict = {k: self.__dict__[k] for k in v}
        var_dict['scaffold_counts'] = dict(self.scaffold_counts)
        np.save(f'{save_folder}/buffer_var.npy', var_dict)

    def load(self, save_folder: str):
        d = np.load(f'{save_folder}/buffer_data.npz')
        self.obs = torch.tensor(d['obs'], device=self.storage_device, dtype=self.obs_dtype)
        self.reward = torch.tensor(d['reward'], device=self.device, dtype=torch.float)
        self.not_done = torch.tensor(d['not_done'], device=self.device, dtype=torch.float)
        if 'is_transition' in d.files:
            self.is_transition = torch.tensor(d['is_transition'], device=self.device,
                                              dtype=torch.bool)
        self.state_ind, self.next_ind = d['state_ind'], d['next_ind']
        self.mask = torch.tensor(d['mask'],
                                 device=self.device if self.prioritized else torch.device('cpu'))
        if self.discrete:
            self.action_idx = torch.tensor(d['action_idx'], device=self.device, dtype=torch.long)
        else:
            self.action_vec = torch.tensor(d['action_vec'], device=self.device, dtype=torch.float)
        if self.prioritized:
            self.priority = torch.tensor(d['priority'], device=self.device)
            self.novelty = torch.tensor(d['novelty'], device=self.device)
        if self.store_masks and 'obs_mask' in d.files:
            bits = np.unpackbits(d['obs_mask'], axis=-1)[:, :self.n_actions].astype(bool)
            self.obs_mask = torch.tensor(bits, device=self.storage_device, dtype=torch.bool)

        var_dict = np.load(f'{save_folder}/buffer_var.npy', allow_pickle=True).item()
        counts = var_dict.pop('scaffold_counts', {})
        for k, v in var_dict.items():
            self.__dict__[k] = v
        self.scaffold_counts = defaultdict(int, counts)
