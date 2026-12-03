"""Phase 1: measure MR.Q's domain assumptions against the chemistry MDP, before changing anything.

Four of MR.Q's design choices are tuned against 1000-step episodes with dense rewards spanning
orders of magnitude. Molecular design has 8-step episodes and a single terminal reward in [0, 1].
Rather than assert that this matters, this script measures it and writes numbers:

  1. reward-bin resolution   How many of the 65 two-hot bins actually fall inside [0, 1]? What is
                             the quantization error of the reward head under each bin mode?
  2. reward normalization    What does `reward_scale = mean|r|` evaluate to on a terminal-reward
                             buffer, and how does it move with episode length?
  3. horizon vs episode      What fraction of each episode does a 5-step encoder unroll cover, and
                             how much of the buffer does MR.Q's truncation masking discard?
  4. action-space validity   What fraction of the composite action space is valid per state --
                             i.e. how much of a random warmup is spent on penalized no-ops?

Everything here is cheap and oracle-free (except section 2, which needs rewards and so is run on a
small budget). Output is a JSON file plus a readable table.
"""

import argparse
import json

import numpy as np
import torch

import chem
import env_preprocessing
import MSCQ
import utils


def bin_resolution(lower=-10.0, upper=10.0, num_bins=65, reward_range=(0.0, 1.0)) -> dict:
    """How much two-hot resolution lands in the range the rewards actually occupy."""
    device = torch.device('cpu')
    out = {}
    for mode in ('symexp', 'linear'):
        lo, hi = (lower, upper) if mode == 'symexp' else (-1.0, 2.0)
        th = MSCQ.TwoHot(device, lo, hi, num_bins, mode)
        bins = th.bins.numpy()
        inside = int(((bins >= reward_range[0]) & (bins <= reward_range[1])).sum())
        # Quantization error. Two-hot interpolation between adjacent bins is exact, so the
        # interesting number is the error the *classification* head can actually resolve: if the
        # head commits to one bin (its argmax, which is what a confident head produces), how far
        # can the decoded reward be from the truth?
        grid = torch.linspace(reward_range[0], reward_range[1], 501).reshape(-1, 1)
        nearest = th.bins[(grid - th.bins.reshape(1, -1)).abs().argmin(1)].reshape(-1, 1)
        err = (nearest - grid).abs()
        spacing = np.diff(bins)
        near_zero = spacing[np.argmin(np.abs(bins[:-1]))]
        out[mode] = {
            'bin_mode': mode, 'lower': lo, 'upper': hi, 'num_bins': num_bins,
            'bins_inside_reward_range': inside,
            'frac_bins_inside': inside / num_bins,
            'spacing_near_zero': float(near_zero),
            'min_spacing': float(spacing.min()),
            'max_abs_argmax_error': float(err.max()),
            'mean_abs_argmax_error': float(err.mean()),
            'effective_bits': float(np.log2(max(inside, 1))),
        }
    return out


def reward_scale_study(env_name: str, seed: int, budget: int, max_steps_list=(4, 8, 16)) -> dict:
    """What `reward_scale` evaluates to for each mode, as episode length varies.

    MR.Q's `mean|r|` over a terminal-reward buffer is `E|R| / episode_length`, so the normalizer is
    governed by the schedule rather than by reward magnitude. This measures that directly.
    """
    out = {}
    library = chem.FragmentLibrary(verbose=False)
    for max_steps in max_steps_list:
        env = env_preprocessing.Env(env_name, seed, hp={'max_steps': max_steps},
                                    oracle_budget=budget, library=library)
        import buffer as buffer_mod
        buf = buffer_mod.ReplayBuffer(env.obs_shape, env.action_dim, env.max_action, False,
                                      torch.device('cpu'), 1, 3, 50000, 256, True,
                                      discrete=True, n_actions=env.action_dim,
                                      store_masks=False, reward_scale_mode='mrq')
        state, _ = env.reset()
        mask = env.action_mask()
        steps = 0
        terminal_rewards, all_rewards = [], []
        while not env.oracle_exhausted and steps < 20000:
            action = env.sample_action(mask)
            next_state, reward, term, trunc, info = env.step(action)
            next_mask = env.action_mask()
            buf.add(state, action, next_state, reward, term, trunc)
            all_rewards.append(reward)
            if term or trunc:
                terminal_rewards.append(reward)
                next_state, _ = env.reset()
                next_mask = env.action_mask()
            state, mask = next_state, next_mask
            steps += 1

        scales = {}
        for mode in ('mrq', 'nonzero', 'terminal', 'fixed'):
            buf.reward_scale_mode = mode
            scales[mode] = buf.reward_scale()
        out[f'max_steps_{max_steps}'] = {
            'steps': steps,
            'episodes': len(terminal_rewards),
            'mean_episode_length': steps / max(1, len(terminal_rewards)),
            'mean_terminal_reward': float(np.mean(terminal_rewards)) if terminal_rewards else 0.0,
            'frac_nonzero_rewards': float(np.mean(np.array(all_rewards) != 0)),
            'reward_scale': scales,
            # The ratio that makes the coupling explicit: with terminal-only reward, mrq/terminal
            # should track 1/mean_episode_length.
            'mrq_over_terminal': scales['mrq'] / max(scales['terminal'], 1e-9),
        }
    return out


def horizon_and_masking(env_name: str, seed: int, n_episodes: int = 300,
                        horizons=(1, 2, 3, 5)) -> dict:
    """Episode-length statistics, and how much of the buffer each horizon makes unsampleable.

    MR.Q masks the last `horizon` transitions of every episode until the horizon completes, and
    masks truncated subtrajectories out entirely. On 1000-step episodes that is a rounding error;
    on 8-step episodes it is most of the data -- which is why `mol_env` labels the step budget a
    termination rather than a truncation.
    """
    library = chem.FragmentLibrary(verbose=False)
    env = env_preprocessing.Env(env_name, seed, oracle_budget=1, library=library)
    lengths, invalids = [], []
    for _ in range(n_episodes):
        state, _ = env.reset()
        mask = env.action_mask()
        terminated = truncated = False
        info = {}
        while not (terminated or truncated):
            action = env.sample_action(mask)
            state, _, terminated, truncated, info = env.step(action)
            mask = env.action_mask()
        lengths.append(env.ep_timesteps)
        invalids.append(info.get('n_invalid', 0))
    lengths = np.array(lengths)
    out = {
        'mean_episode_length': float(lengths.mean()),
        'median_episode_length': float(np.median(lengths)),
        'min_episode_length': int(lengths.min()),
        'max_episode_length': int(lengths.max()),
        'mean_invalid_actions_per_episode': float(np.mean(invalids)),
        'per_horizon': {},
    }
    for h in horizons:
        # Transitions made unsampleable if the episode ends before the horizon completes, plus the
        # final h-1 of every episode. Expressed as a fraction of all transitions.
        lost = np.minimum(lengths, h - 1).sum()
        out['per_horizon'][str(h)] = {
            'horizon': h,
            'frac_episode_covered_by_unroll': float(min(1.0, h / lengths.mean())),
            'frac_transitions_masked_if_truncated': float(lost / lengths.sum()),
            'episodes_shorter_than_horizon': int((lengths < h).sum()),
        }
    return out


def action_validity(env_name: str, seed: int, n_states: int = 2000) -> dict:
    """Fraction of composite actions valid per state -- the cost of running MR.Q unmasked."""
    library = chem.FragmentLibrary(verbose=False)
    env = env_preprocessing.Env(env_name, seed, oracle_budget=1, library=library)
    out = {'n_actions': int(env.action_dim)}
    for tag, use_mask in (('masked', True), ('unmasked', False)):
        fracs, n_sites, invalid, steps = [], [], 0, 0
        state, _ = env.reset()
        mask = env.action_mask()
        for _ in range(n_states):
            fracs.append(float(mask.mean()))
            if hasattr(env.env, 'sites'):
                n_sites.append(len(env.env.sites))
            before = getattr(env.env, 'n_invalid', 0)
            action = env.sample_action(mask if use_mask else None)
            state, _, term, trunc, info = env.step(action)
            invalid += int(info.get('n_invalid', 0) > before)
            steps += 1
            mask = env.action_mask()
            if term or trunc:
                state, _ = env.reset()
                mask = env.action_mask()
        out[tag] = {
            'mean_frac_valid': float(np.mean(fracs)),
            'min_frac_valid': float(np.min(fracs)),
            'mean_attachment_sites': float(np.mean(n_sites)) if n_sites else 0.0,
            # The number that matters: how much of a random warmup is spent on penalized no-ops
            # that teach the agent nothing about chemistry.
            'frac_steps_wasted_on_noops': invalid / max(1, steps),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', default='Mol-qed')
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--budget', default=3000, type=int)
    p.add_argument('--out', default='./results/diagnostics.json')
    p.add_argument('--log_folder', default='./logs')
    args = p.parse_args()

    logger = utils.Logger(f'{args.log_folder}/diagnostics+{args.env}+{args.seed}.txt')
    logger.title(f'Phase 1 diagnostics: {args.env} (seed {args.seed})')

    report = {'env': args.env, 'seed': args.seed, 'budget': args.budget}

    logger.title('1. Reward-bin resolution')
    report['bins'] = bin_resolution()
    for mode, d in report['bins'].items():
        logger.log_print(f'{mode:8s} range [{d["lower"]}, {d["upper"]}]  '
                         f'bins inside [0,1]: {d["bins_inside_reward_range"]}/{d["num_bins"]} '
                         f'({d["frac_bins_inside"]:.1%})  spacing near 0: '
                         f'{d["spacing_near_zero"]:.4f}  '
                         f'max argmax err: {d["max_abs_argmax_error"]:.4f}')

    logger.title('2. Reward normalization vs episode length')
    report['reward_scale'] = reward_scale_study(args.env, args.seed, args.budget)
    for k, d in report['reward_scale'].items():
        logger.log_print(f'{k}: mean ep len {d["mean_episode_length"]:.2f}  '
                         f'nonzero rewards {d["frac_nonzero_rewards"]:.1%}  '
                         f'mrq {d["reward_scale"]["mrq"]:.5f}  '
                         f'terminal {d["reward_scale"]["terminal"]:.5f}  '
                         f'nonzero {d["reward_scale"]["nonzero"]:.5f}  '
                         f'mrq/terminal {d["mrq_over_terminal"]:.3f}')

    logger.title('3. Horizon vs episode length, and masking loss')
    report['horizon'] = horizon_and_masking(args.env, args.seed)
    d = report['horizon']
    logger.log_print(f'episode length: mean {d["mean_episode_length"]:.2f} '
                     f'median {d["median_episode_length"]:.0f} '
                     f'range [{d["min_episode_length"]}, {d["max_episode_length"]}]')
    logger.log_print(f'invalid actions per episode (random policy): '
                     f'{d["mean_invalid_actions_per_episode"]:.2f}')
    for h, hd in d['per_horizon'].items():
        logger.log_print(f'  horizon {h}: unroll covers '
                         f'{hd["frac_episode_covered_by_unroll"]:.1%} of an episode; '
                         f'{hd["frac_transitions_masked_if_truncated"]:.1%} of transitions '
                         f'masked if episode ends were labelled truncations; '
                         f'{hd["episodes_shorter_than_horizon"]} episodes shorter than horizon')

    logger.title('4. Action-space validity')
    report['action_validity'] = action_validity(args.env, args.seed)
    d = report['action_validity']
    logger.log_print(f'{d["n_actions"]} composite actions')
    for tag in ('masked', 'unmasked'):
        t = d[tag]
        logger.log_print(f'  {tag:9s} random policy: mean valid {t["mean_frac_valid"]:.1%} '
                         f'(min {t["min_frac_valid"]:.1%})  mean sites '
                         f'{t["mean_attachment_sites"]:.2f}  '
                         f'steps wasted on no-ops {t["frac_steps_wasted_on_noops"]:.1%}')

    utils.write_json(args.out, report)
    logger.title(f'Diagnostics written to {args.out}')
    print(json.dumps({k: v for k, v in report.items() if k in ('env', 'seed')}, indent=2))


if __name__ == '__main__':
    main()
