"""MSc.Q experiment driver.

Run one (env, seed, configuration) experiment. The configuration is what selects a phase; see
`PHASES` in `configs.py` and `scripts/make_jobs.py` for the named presets used by the Slurm arrays.

Two conventions that differ from MR.Q's `main.py`, both forced by the chemistry setting:

* **The budget is oracle calls, not timesteps.** A run stops when the oracle budget is spent, and
  every curve is plotted against unique oracle calls. `--total_timesteps` remains as a safety cap.

* **The learning curve is read off the oracle, not off evaluation episodes.** `Oracle.history`
  records (unique call index, SMILES, score) for every molecule ever scored, so the top-k trace and
  its AUC come for free and cost no extra calls. Evaluation episodes are still run, but only to
  measure the greedy policy -- and they draw on the same budget, because pretending evaluation is
  free is how sample-efficiency claims get inflated.
"""

import argparse
import ast
import dataclasses
import os
import time

import numpy as np
import torch

import chem
import env_preprocessing
import MSCQ
import utils


def parse_overrides(pairs: list[str]) -> dict:
    """`['arch=feature', 'enc_horizon=3']` -> dict with literals parsed where possible."""
    out = {}
    for p in pairs or []:
        if '=' not in p:
            raise ValueError(f'expected key=value, got {p!r}')
        k, v = p.split('=', 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def build_args():
    p = argparse.ArgumentParser()
    # Experiment
    p.add_argument('--env', default='Mol-qed', type=str)
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--device', default='cuda', type=str)
    p.add_argument('--oracle_budget', default=10000, type=int,
                   help='Unique oracle calls allowed. The real budget axis.')
    p.add_argument('--total_timesteps', default=int(2e5), type=int,
                   help='Safety cap on environment steps; the oracle budget normally binds first.')
    # Agent / env configuration
    p.add_argument('--hp', nargs='*', default=[], help='Agent hyperparameter overrides, key=value.')
    p.add_argument('--env_hp', nargs='*', default=[], help='Environment hyperparameter overrides.')
    p.add_argument('--config', default='', type=str, help='Named preset from configs.PHASES.')
    # D2: pretraining
    p.add_argument('--pretrained', default='', type=str, help='Path to a pretrained encoder .pt')
    p.add_argument('--freeze_encoder', default=0, type=int,
                   help='Training steps to keep the pretrained encoder frozen.')
    # D6: offline
    p.add_argument('--offline_data', default='', type=str)
    p.add_argument('--offline_steps', default=0, type=int)
    p.add_argument('--offline_only', default=False, action=argparse.BooleanOptionalAction)
    # Evaluation
    p.add_argument('--eval_freq', default=10000, type=int, help='Environment steps between evals.')
    p.add_argument('--eval_eps', default=10, type=int)
    # Files
    p.add_argument('--project_name', default='', type=str)
    p.add_argument('--results_folder', default='./results', type=str)
    p.add_argument('--log_folder', default='./logs', type=str)
    p.add_argument('--save_folder', default='./checkpoint', type=str)
    p.add_argument('--save_experiment', default=False, action=argparse.BooleanOptionalAction)
    p.add_argument('--save_freq', default=20000, type=int)
    p.add_argument('--save_buffer', default=False, action=argparse.BooleanOptionalAction,
                   help='Include the replay buffer in checkpoints (needed for exact resume).')
    p.add_argument('--load_experiment', default=False, action=argparse.BooleanOptionalAction)
    p.add_argument('--dump_molecules', default=True, action=argparse.BooleanOptionalAction)
    return p.parse_args()


def main():
    args = build_args()

    agent_hp = parse_overrides(args.hp)
    env_hp = parse_overrides(args.env_hp)
    if args.config:
        import configs
        preset = configs.PHASES[args.config]
        # Explicit --hp/--env_hp win over the preset, so a sweep can vary one knob off a preset.
        agent_hp = {**preset.get('hp', {}), **agent_hp}
        env_hp = {**preset.get('env_hp', {}), **env_hp}
        args.pretrained = args.pretrained or preset.get('pretrained', '')
        args.freeze_encoder = args.freeze_encoder or preset.get('freeze_encoder', 0)

    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    if args.project_name == '':
        tag = args.config or 'custom'
        args.project_name = f'MSCQ+{tag}+{args.env}+{args.seed}'

    for d in [args.results_folder, args.log_folder]:
        os.makedirs(d, exist_ok=True)
    ckpt_dir = f'{args.save_folder}/{args.project_name}'
    if args.save_experiment:
        os.makedirs(ckpt_dir, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    logger = utils.Logger(f'{args.log_folder}/{args.project_name}.txt')

    # The fragment library is deterministic and not cheap to build, so it is constructed once and
    # shared by both environments. Sharing it also guarantees the eval env's action indices mean
    # exactly what the training env's mean.
    library = None
    if args.env.startswith('Mol-') or args.env.startswith('Retro-'):
        library = chem.FragmentLibrary(n_bits=env_hp.get('frag_bits', 128),
                                       max_sites=env_hp.get('max_sites', 8))

    env = env_preprocessing.Env(args.env, args.seed, eval_env=False, hp=env_hp,
                                oracle_budget=args.oracle_budget, library=library)
    # The eval env shares the training env's oracles: one budget, one cache, no free lunch.
    eval_env = env_preprocessing.Env(args.env, args.seed + 100, eval_env=True, hp=env_hp,
                                     oracle_budget=args.oracle_budget,
                                     oracle=env.oracles or None, library=library)

    agent = MSCQ.Agent(env.obs_shape, env.action_dim, env.max_action, env.pixel_obs, env.discrete,
                       device, env.history, agent_hp,
                       action_features=env.action_features, aux_indices=env.aux_indices)

    exp = Experiment(agent, env, eval_env, logger, args, device, library)

    resumable = os.path.exists(f'{ckpt_dir}/exp_var.npy')
    if resumable and args.save_buffer and not os.path.exists(f'{ckpt_dir}/buffer_data.npz'):
        # Refusing is the safe branch: resuming here would advance `t` past the warmup while the
        # agent retrained from an empty buffer, and the run would finish looking complete.
        logger.title(f'Checkpoint at {ckpt_dir} has no replay buffer; starting fresh instead '
                     f'of resuming into an empty buffer')
        resumable = False
    if args.load_experiment and resumable:
        exp.load(ckpt_dir)
        logger.title(f'Loaded experiment\nResuming at step {exp.t}, '
                     f'{env.n_oracle_calls} oracle calls')
    elif args.pretrained:
        report = agent.load_encoder(args.pretrained, args.freeze_encoder)
        logger.log_print(f'Pretrained encoder: {report}')

    exp.banner()

    if args.offline_data:
        exp.run_offline()
    if not args.offline_only:
        exp.run()

    exp.finish()


class Experiment:
    def __init__(self, agent, env, eval_env, logger, args, device, library):
        self.agent, self.env, self.eval_env = agent, env, eval_env
        self.logger, self.args, self.device = logger, args, device
        self.library = library

        self.t = 0
        self.evals: list[dict] = []
        self.episode_scores: list[float] = []
        self.time_passed = 0.0
        self.start_time = time.time()
        self.stop_reason = 'running'

    # -- reporting ----------------------------------------------------------------------------

    def banner(self):
        lg = self.logger
        lg.title('MSc.Q experiment')
        lg.log_print(f'Algorithm:\t{self.agent.name}')
        lg.log_print(f'Config:\t\t{self.args.config or "custom"}')
        lg.log_print(f'Env:\t\t{self.env.env_name}')
        lg.log_print(f'Seed:\t\t{self.env.seed}')
        lg.log_print(f'Device:\t\t{self.device}')
        lg.log_print(f'Oracle budget:\t{self.args.oracle_budget}')
        lg.title('Environment')
        if hasattr(self.env.env, 'hp'):
            lg.log_print(self.env.env.hp)
        lg.log_print(f'Obs shape:\t\t{self.env.obs_shape}')
        lg.log_print(f'Action dim:\t\t{self.env.action_dim}')
        lg.log_print(f'Discrete:\t\t{self.env.discrete}')
        lg.log_print(f'Structured actions:\t{self.env.structured_actions}')
        lg.log_print(f'Action feature dim:\t{self.env.action_feature_dim}')
        if self.library is not None:
            lg.log_print(f'Fragments:\t\t{self.library.n_frags} '
                         f'({self.library.n_actions} composite actions)')
        if getattr(self.env.env, 'holdout_frac', 0) > 0:
            lg.log_print(f'Held-out fragments:\t{int(self.env.env.held_out.sum())} '
                         f'(hidden in training, revealed at eval)')
        lg.title('Agent hyperparameters')
        lg.log_print(self.agent.hp)
        lg.log_print('-' * 40)

    def metrics(self, full: bool = False) -> dict:
        out = {
            'project': self.args.project_name,
            'config': self.args.config or 'custom',
            'env': self.env.env_name,
            'seed': self.args.seed,
            'steps': self.t,
            'oracle_budget': self.args.oracle_budget,
            'oracle_calls': self.env.n_oracle_calls,
            'training_steps': self.agent.training_steps,
            'minutes': round((time.time() - self.start_time + self.time_passed) / 60.0, 2),
            'stop_reason': self.stop_reason,
            'episode_score_mean_last100': float(np.mean(self.episode_scores[-100:]))
            if self.episode_scores else 0.0,
            'n_episodes': len(self.episode_scores),
            'evals': self.evals,
            'losses': {k: v for k, v in self.agent.last_losses.items()},
        }
        per_task = {}
        for name, oracle in (self.env.oracles or {}).items():
            per_task[name] = utils.summarize(oracle, self.args.oracle_budget, full=full)
        out['tasks'] = per_task
        if per_task:
            out['top_10_auc_mean'] = float(np.mean([v['top_10_auc'] for v in per_task.values()]))
            out['top_10_mean'] = float(np.mean([v['top_10'] for v in per_task.values()]))
        return out

    def write_results(self, full: bool = False):
        utils.write_json(f'{self.args.results_folder}/{self.args.project_name}.json',
                         self.metrics(full=full))

    def dump_molecules(self):
        """Full (call index, SMILES, score) trace per objective -- the raw material for every plot
        and for any post-hoc metric we have not thought of yet."""
        if not self.args.dump_molecules:
            return
        for name, oracle in (self.env.oracles or {}).items():
            path = f'{self.args.results_folder}/{self.args.project_name}+{name}.molecules.csv'
            with open(path, 'w') as f:
                f.write('oracle_call,smiles,score\n')
                for n, smi, score in oracle.history:
                    f.write(f'{n},{smi},{score:.6f}\n')

    # -- online loop ---------------------------------------------------------------------------

    def run(self):
        state, _ = self.env.reset()
        mask = self.env.action_mask()

        while self.t < self.args.total_timesteps:
            if self.env.oracle_exhausted:
                self.stop_reason = 'oracle_budget'
                self.logger.title(f'Oracle budget exhausted at step {self.t}')
                break

            self.maybe_evaluate()
            self.maybe_save()

            action = self.agent.select_action(np.array(state), mask)
            if action is None:
                action = self.env.sample_action(mask)

            next_state, reward, terminated, truncated, info = self.env.step(action)
            next_mask = self.env.action_mask()

            novelty = 1.0
            if self.agent.novelty_beta > 0 and 'smiles' in info:
                # D4: down-weight replay of scaffolds the buffer already over-represents.
                novelty = self.agent.replay_buffer.novelty_of(utils.scaffold(info['smiles']),
                                                              self.agent.novelty_beta)
            self.agent.replay_buffer.add(state, action, next_state, reward, terminated, truncated,
                                         mask, next_mask, novelty)
            state, mask = next_state, next_mask

            self.agent.train()

            if terminated or truncated:
                self.episode_scores.append(float(info.get('final_score', 0.0)))
                if self.env.ep_num % 50 == 0:
                    self.logger.log_print(
                        f'T: {self.t + 1}  calls: {self.env.n_oracle_calls}  '
                        f'ep: {self.env.ep_num}  ep_len: {self.env.ep_timesteps}  '
                        f'R: {self.env.ep_total_reward:.3f}  '
                        f'score: {info.get("final_score", 0.0):.3f}  '
                        f'mean100: {np.mean(self.episode_scores[-100:]):.3f}'
                        + (f'  {info.get("final_smiles", "")}' if 'final_smiles' in info else ''))
                state, _ = self.env.reset()
                mask = self.env.action_mask()

            self.t += 1
        else:
            self.stop_reason = 'timestep_cap'

    # -- offline (D6) --------------------------------------------------------------------------

    def run_offline(self):
        n = self.agent.replay_buffer.load_offline(self.args.offline_data)
        self.logger.title(f'Offline: loaded {n} transitions from {self.args.offline_data}')
        steps = self.args.offline_steps or 10 * n
        self.agent.train_offline(steps, log_every=max(1, steps // 20), logger=self.logger)
        self.stop_reason = 'offline_done'
        self.evaluate(tag='after_offline')
        self.write_results()

    # -- evaluation ----------------------------------------------------------------------------

    def maybe_evaluate(self):
        if self.args.eval_freq <= 0 or self.t % self.args.eval_freq != 0:
            return
        self.evaluate()
        self.write_results()

    def evaluate(self, tag: str = ''):
        """Greedy episodes with the current policy.

        These cost oracle calls from the same budget. They answer a question the oracle history
        cannot: whether the *policy* is good, as opposed to whether the search happened to stumble
        on good molecules along the way.
        """
        scores, smiles = [], []
        for _ in range(self.args.eval_eps):
            state, _ = self.eval_env.reset()
            mask = self.eval_env.action_mask()
            terminated = truncated = False
            info = {}
            while not (terminated or truncated):
                action = self.agent.select_action(np.array(state), mask, use_exploration=False)
                if action is None:
                    action = self.eval_env.sample_action(mask)
                state, _, terminated, truncated, info = self.eval_env.step(action)
                mask = self.eval_env.action_mask()
            scores.append(float(info.get('final_score', 0.0)))
            if 'final_smiles' in info:
                smiles.append(info['final_smiles'])

        rec = {
            'step': self.t,
            'oracle_calls': self.env.n_oracle_calls,
            'greedy_mean': float(np.mean(scores)) if scores else 0.0,
            'greedy_max': float(np.max(scores)) if scores else 0.0,
            'greedy_unique': len(set(smiles)),
            'n_eps': self.args.eval_eps,
        }
        if tag:
            rec['tag'] = tag
        self.evals.append(rec)
        self.logger.title(
            f'Eval at step {self.t} ({self.env.n_oracle_calls} oracle calls)\n'
            f'greedy mean {rec["greedy_mean"]:.4f}  max {rec["greedy_max"]:.4f}  '
            f'unique {rec["greedy_unique"]}/{self.args.eval_eps}\n'
            f'minutes {round((time.time() - self.start_time + self.time_passed) / 60.0, 2)}')
        if smiles:
            self.logger.log_print('  eval molecules: ' + ', '.join(sorted(set(smiles))[:5]))

    # -- checkpointing -------------------------------------------------------------------------

    def maybe_save(self):
        if not self.args.save_experiment or self.args.save_freq <= 0:
            return
        if self.t == 0 or self.t % self.args.save_freq != 0:
            return
        self.save(f'{self.args.save_folder}/{self.args.project_name}')

    def save(self, folder: str):
        """Checkpoint by *specification*, not by pickling the environment.

        RDKit reaction and molecule objects do not pickle reliably across versions, and MR.Q's
        approach of pickling the env was already patched in this repo for dm_control for the same
        reason. Saving (env_name, seed, hp) plus the oracle caches reconstructs the environment
        exactly, since the only mutable state that matters is the oracle cache and the RNG.
        """
        os.makedirs(folder, exist_ok=True)
        self.agent.save(folder, save_buffer=self.args.save_buffer)
        oracle_states = {name: o.state_dict() for name, o in (self.env.oracles or {}).items()}
        np.save(f'{folder}/exp_var.npy', {
            't': self.t,
            'evals': self.evals,
            'episode_scores': self.episode_scores,
            'time_passed': self.time_passed + time.time() - self.start_time,
            'np_seed': np.random.get_state(),
            'torch_seed': torch.get_rng_state(),
            'oracles': oracle_states,
            'ep_num': self.env.ep_num,
        })
        self.write_results()
        self.logger.title(f'Saved checkpoint at step {self.t}')

    def load(self, folder: str):
        d = np.load(f'{folder}/exp_var.npy', allow_pickle=True).item()
        self.t = d['t']
        self.evals = d['evals']
        self.episode_scores = d['episode_scores']
        self.time_passed = d['time_passed']
        np.random.set_state(d['np_seed'])
        torch.set_rng_state(d['torch_seed'])
        for name, sd in d.get('oracles', {}).items():
            if name in self.env.oracles:
                self.env.oracles[name].load_state_dict(sd)
        self.env.ep_num = d.get('ep_num', 1)
        self.agent.load(folder, load_buffer=self.args.save_buffer)

    def finish(self):
        if self.stop_reason == 'running':
            self.stop_reason = 'timestep_cap'
        self.evaluate(tag='final')
        self.write_results(full=True)
        self.dump_molecules()
        m = self.metrics(full=True)
        self.logger.title('Final')
        if not m.get('tasks'):
            # Retro-* and Cond-* score episodes directly rather than through a molecule oracle.
            self.logger.log_print(
                f'{self.env.env_name}: budget units used={m["oracle_calls"]} '
                f'episodes={m["n_episodes"]} '
                f'episode score (last 100)={m["episode_score_mean_last100"]:.4f} '
                f'final greedy={self.evals[-1]["greedy_mean"] if self.evals else float("nan"):.4f}')
        for name, t in m.get('tasks', {}).items():
            self.logger.log_print(
                f'{name}: calls={t["oracle_calls"]} top1={t["top_1"]:.4f} '
                f'top10={t["top_10"]:.4f} auc10={t["top_10_auc"]:.4f} '
                f'div100={t["top100_diversity"]:.3f} circles={t["top100_n_circles"]} '
                f'scaffolds={t["n_scaffolds_top100"]} SA={t["top50_sa_mean"]:.2f}')
            self.logger.log_print(f'  best: {t["best_smiles"]}')
        self.logger.log_print(f'stop_reason={self.stop_reason}')
        self.logger.log_print(f'results -> {self.args.results_folder}/'
                              f'{self.args.project_name}.json')


if __name__ == '__main__':
    main()
