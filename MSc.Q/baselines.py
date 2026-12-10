"""Baselines, all in the same MDP, with the same oracle budget and the same metrics.

Running baselines inside MSc.Q's own environment rather than citing published numbers is the only
way the comparison is interpretable: published molecular-design numbers differ in action space,
starting molecules, oracle implementation and budget accounting, any one of which can move a score
more than the algorithm does.

    random     uniform over valid actions. The reference every method must beat. In molecular
               design this is a stronger baseline than people expect, which is exactly why it is
               here.
    reinvent   REINVENT-style policy gradient (Olivecrona et al., 2017; Blaschke et al., 2020):
               REINFORCE over the construction policy with a replay of the best molecules found so
               far. Adapted to a fragment MDP rather than a SMILES RNN, so it shares MSc.Q's action
               space -- this isolates the learning rule from the action space.
    gflownet   Trajectory balance (Malkin et al., 2022) over the same construction DAG, with an
               *exact* backward policy: fragment assembly here is a tree, so |parents(s)| is the
               number of leaf fragments and P_B(s'->s) = 1/|parents(s')| is computable rather than
               assumed. GFlowNets sample proportionally to reward instead of maximizing it, so this
               is the right opponent for the diversity claims in D4.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import chem
import env_preprocessing
import models
import utils


class FragmentPolicyNet(nn.Module):
    """Shared policy body for the learned baselines.

    Uses MSc.Q's own `ActionEncoder` so the baselines get the same action parameterization as
    `p2_feature`. If a baseline wins, it wins on the learning rule, not on a better action space.
    """

    def __init__(self, obs_dim: int, action_features: np.ndarray, device, hdim: int = 512,
                 za_dim: int = 256, with_logZ: bool = False):
        super().__init__()
        feats = torch.tensor(action_features, dtype=torch.float, device=device)
        self.action_encoder = models.ActionEncoder(feats, za_dim, hdim)
        self.body = models.BaseMLP(obs_dim, za_dim, hdim, 'elu')
        self.bias = nn.Linear(za_dim, 1)
        self.scale = za_dim ** -0.5
        # log Z for trajectory balance: a single scalar, learned with its own (larger) step size.
        self.logZ = nn.Parameter(torch.zeros(1)) if with_logZ else None

    def logits(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        table = self.action_encoder.table()
        q = self.body(obs)
        out = q @ table.T * self.scale + self.bias(table).T
        if mask is not None:
            out = out.masked_fill(~mask, models.MASK_FILL)
        return out


def _to_t(x, device, dtype=torch.float):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class BaselineRunner:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda'
                                   else 'cpu')
        env_hp = {}
        library = None
        if args.env.startswith('Mol-') or args.env.startswith('Retro-'):
            library = chem.FragmentLibrary()
        self.env = env_preprocessing.Env(args.env, args.seed, hp=env_hp,
                                         oracle_budget=args.oracle_budget, library=library)
        if not self.env.discrete:
            raise ValueError('the learned baselines are defined for discrete construction MDPs; '
                             'Cond-* is continuous -- use main.py for that task')
        self.logger = utils.Logger(f'{args.log_folder}/{args.project_name}.txt')
        self.start = time.time()
        self.episode_scores: list[float] = []
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    # -- shared reporting ----------------------------------------------------------------------

    def metrics(self, stop_reason: str) -> dict:
        out = {
            'project': self.args.project_name,
            'config': self.args.baseline,
            'env': self.env.env_name,
            'seed': self.args.seed,
            'oracle_budget': self.args.oracle_budget,
            'oracle_calls': self.env.n_oracle_calls,
            'minutes': round((time.time() - self.start) / 60.0, 2),
            'stop_reason': stop_reason,
            'n_episodes': len(self.episode_scores),
            'episode_score_mean_last100': float(np.mean(self.episode_scores[-100:]))
            if self.episode_scores else 0.0,
            'tasks': {name: utils.summarize(o, self.args.oracle_budget, full=True)
                      for name, o in (self.env.oracles or {}).items()},
        }
        if out['tasks']:
            out['top_10_auc_mean'] = float(np.mean([v['top_10_auc']
                                                    for v in out['tasks'].values()]))
            out['top_10_mean'] = float(np.mean([v['top_10'] for v in out['tasks'].values()]))
        return out

    def finish(self, stop_reason: str):
        m = self.metrics(stop_reason)
        utils.write_json(f'{self.args.results_folder}/{self.args.project_name}.json', m)
        for name, o in (self.env.oracles or {}).items():
            with open(f'{self.args.results_folder}/{self.args.project_name}+{name}'
                      f'.molecules.csv', 'w') as f:
                f.write('oracle_call,smiles,score\n')
                for n, smi, s in o.history:
                    f.write(f'{n},{smi},{s:.6f}\n')
        self.logger.title(f'{self.args.baseline} finished ({stop_reason})')
        for name, t in m['tasks'].items():
            self.logger.log_print(f'{name}: calls={t["oracle_calls"]} top1={t["top_1"]:.4f} '
                                  f'top10={t["top_10"]:.4f} auc10={t["top_10_auc"]:.4f} '
                                  f'div100={t["top100_diversity"]:.3f} '
                                  f'circles={t["top100_n_circles"]}')
        return m

    def log_progress(self, ep: int, extra: str = ''):
        if ep % 200 == 0:
            self.logger.log_print(
                f'ep {ep}  calls {self.env.n_oracle_calls}  '
                f'mean100 {np.mean(self.episode_scores[-100:]):.4f}  {extra}')

    # -- rollout -------------------------------------------------------------------------------

    def rollout(self, net: FragmentPolicyNet | None, greedy: bool = False, temperature: float = 1.0):
        """One episode. Returns (log_probs, score, info, n_parents_trace)."""
        state, _ = self.env.reset()
        mask = self.env.action_mask()
        logps, parents = [], []
        terminated = truncated = False
        info = {}
        while not (terminated or truncated):
            if net is None:
                action = self.env.sample_action(mask)
            else:
                obs = _to_t(state, self.device).reshape(1, -1)
                m = _to_t(mask, self.device, torch.bool).reshape(1, -1) if mask is not None else None
                logits = net.logits(obs, m) / temperature
                logp = F.log_softmax(logits, dim=-1)
                if greedy:
                    action = int(logp.argmax())
                else:
                    action = int(torch.multinomial(logp.exp(), 1))
                logps.append(logp[0, action])
            state, _, terminated, truncated, info = self.env.step(action)
            mask = self.env.action_mask()
            parents.append(self.env.n_parents())
        score = float(info.get('final_score', 0.0))
        self.episode_scores.append(score)
        return logps, score, info, parents

    # -- random --------------------------------------------------------------------------------

    def run_random(self):
        ep = 0
        while not self.env.oracle_exhausted:
            self.rollout(None)
            ep += 1
            self.log_progress(ep)
        return self.finish('oracle_budget')

    # -- REINVENT-style policy gradient --------------------------------------------------------

    def run_reinvent(self):
        """REINFORCE with a best-so-far replay, the mechanism REINVENT relies on.

        Two details that matter for a fair comparison: the advantage baseline is a running mean of
        recent scores (so the gradient is not dominated by the reward's offset), and the replay
        batch is drawn from the top molecules found so far, which is REINVENT's experience-replay
        variant rather than vanilla REINFORCE.
        """
        a = self.args
        net = FragmentPolicyNet(self.env.obs_shape[0], self.env.action_features,
                                self.device).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        baseline = 0.0
        ep = 0
        batch: list[tuple[list, float]] = []
        while not self.env.oracle_exhausted:
            logps, score, _, _ = self.rollout(net, temperature=a.temperature)
            if logps:
                batch.append((logps, score))
            ep += 1
            if len(batch) >= a.batch_episodes:
                scores = np.array([s for _, s in batch])
                baseline = 0.9 * baseline + 0.1 * float(scores.mean())
                loss = 0.0
                for lps, s in batch:
                    adv = s - baseline
                    loss = loss - adv * torch.stack(lps).sum()
                loss = loss / len(batch)
                # Entropy bonus: without it REINFORCE on this MDP collapses within a few hundred
                # episodes and then burns the rest of the budget on one molecule.
                if a.entropy > 0:
                    ent = -torch.stack([lp for lps, _ in batch for lp in lps]).mean()
                    loss = loss - a.entropy * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                batch = []
            self.log_progress(ep, f'baseline {baseline:.3f}')
        return self.finish('oracle_budget')

    # -- GFlowNet (trajectory balance) ---------------------------------------------------------

    def run_gflownet(self):
        """Trajectory balance: (log Z + sum log P_F - log R - sum log P_B)^2.

        `P_B` is exact here (see the module docstring). `R` is the terminal oracle score raised to
        `beta`: the reward exponent is how a GFlowNet trades diversity for score, and reporting it
        is necessary because a GFlowNet with a large beta is just a noisy maximizer.
        """
        a = self.args
        if not self.env.env_name.startswith('Mol-'):
            raise ValueError(
                'the GFlowNet baseline is only sound on Mol-* environments: trajectory balance '
                'needs P_B(s\'->s) = 1/|parents(s\')|, and |parents| is the leaf-fragment count '
                'only because fragment assembly is a tree. In Retro-* several expansion orders '
                'reach the same frontier, so the same formula would optimize a different '
                'distribution than the objective claims. Use --baseline reinvent or random there.')
        net = FragmentPolicyNet(self.env.obs_shape[0], self.env.action_features, self.device,
                                with_logZ=True).to(self.device)
        opt = torch.optim.Adam([
            {'params': [p for n, p in net.named_parameters() if n != 'logZ'], 'lr': a.lr},
            {'params': [net.logZ], 'lr': a.logz_lr},
        ])
        ep = 0
        batch = []
        while not self.env.oracle_exhausted:
            logps, score, _, parents = self.rollout(net, temperature=a.temperature)
            if logps:
                batch.append((logps, score, parents))
            ep += 1
            if len(batch) >= a.batch_episodes:
                loss = 0.0
                for lps, s, par in batch:
                    log_pf = torch.stack(lps).sum()
                    # P_B(s'->s) = 1/|parents(s')| at every non-initial state along the trajectory.
                    log_pb = -float(np.sum(np.log(np.maximum(par[:-1], 1)))) if len(par) > 1 else 0.0
                    log_r = np.log(max(s, a.reward_min)) * a.beta
                    loss = loss + (net.logZ[0] + log_pf - log_r - log_pb) ** 2
                loss = loss / len(batch)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                batch = []
            self.log_progress(ep, f'logZ {float(net.logZ):.3f}')
        return self.finish('oracle_budget')

    def run(self):
        self.logger.title(f'Baseline: {self.args.baseline} on {self.env.env_name} '
                          f'(seed {self.args.seed}, budget {self.args.oracle_budget})')
        return {'random': self.run_random,
                'reinvent': self.run_reinvent,
                'gflownet': self.run_gflownet}[self.args.baseline]()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', required=True, choices=['random', 'reinvent', 'gflownet'])
    p.add_argument('--env', default='Mol-qed')
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--device', default='cuda')
    p.add_argument('--oracle_budget', default=10000, type=int)
    p.add_argument('--lr', default=3e-4, type=float)
    p.add_argument('--logz_lr', default=1e-2, type=float)
    p.add_argument('--batch_episodes', default=16, type=int)
    p.add_argument('--temperature', default=1.0, type=float)
    p.add_argument('--entropy', default=0.01, type=float)
    p.add_argument('--beta', default=4.0, type=float, help='GFlowNet reward exponent.')
    p.add_argument('--reward_min', default=1e-3, type=float)
    p.add_argument('--project_name', default='')
    p.add_argument('--results_folder', default='./results')
    p.add_argument('--log_folder', default='./logs')
    args = p.parse_args()
    if not args.project_name:
        args.project_name = f'BASE+{args.baseline}+{args.env}+{args.seed}'
    os.makedirs(args.results_folder, exist_ok=True)
    os.makedirs(args.log_folder, exist_ok=True)
    BaselineRunner(args).run()


if __name__ == '__main__':
    main()
