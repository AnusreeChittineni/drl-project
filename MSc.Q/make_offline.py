"""Build an offline dataset (D6).

The offline setting is the one that matches how a lab would actually adopt this: there is already a
pile of assayed molecules, and the question is whether a policy can be learned from it without
running anything new. The dataset here is collected once, with a documented behaviour policy, and
every molecule in it is scored -- so the dataset's oracle cost is explicit and is what the offline
agent is charged, rather than being hidden inside training.

Behaviour policies, selected with --policy:

    random     uniform over valid actions. The hardest case: broad coverage, uniformly mediocre
               returns, so the agent must extrapolate rather than imitate.
    epsilon    random, but restarts from the best molecule found so far with probability `restart`.
               A crude stand-in for a medicinal-chemistry campaign: mostly exploitation of a
               working series, with occasional exploration.
    mixed      half of each, which is closest to a real historical dataset.
"""

import argparse
import os

import numpy as np

import chem
import env_preprocessing
import utils


def collect(env, n_transitions: int, policy: str, restart: float, rng, logger):
    obs, actions, rewards, terminals, next_obs, masks, next_masks = [], [], [], [], [], [], []
    best_score, best_smiles = -1.0, ''
    n = 0
    while n < n_transitions and not env.oracle_exhausted:
        use_best = (policy in ('epsilon', 'mixed') and best_smiles
                    and rng.random() < (restart if policy == 'epsilon' else restart / 2))
        if use_best:
            # Restart from the current best molecule: the env's start is overridden for one episode.
            env.env.start_smiles = best_smiles
        state, _ = env.reset()
        env.env.start_smiles = ''
        mask = env.action_mask()
        terminated = truncated = False
        info = {}
        while not (terminated or truncated):
            action = env.sample_action(mask)
            next_state, reward, terminated, truncated, info = env.step(action)
            next_mask = env.action_mask()
            obs.append(state)
            actions.append(action)
            rewards.append(reward)
            terminals.append(terminated)
            next_obs.append(next_state)
            masks.append(mask)
            next_masks.append(next_mask)
            state, mask = next_state, next_mask
            n += 1
        score = float(info.get('final_score', 0.0))
        if score > best_score:
            best_score, best_smiles = score, info.get('final_smiles', best_smiles)
        if logger and n % 10000 < 10:
            logger.log_print(f'  {n}/{n_transitions} transitions, '
                             f'{env.n_oracle_calls} oracle calls, best {best_score:.4f}')
    return (np.asarray(obs, dtype=np.float32), np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32), np.asarray(terminals, dtype=bool),
            np.asarray(next_obs, dtype=np.float32), np.asarray(masks, dtype=bool),
            np.asarray(next_masks, dtype=bool))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', default='Mol-qed')
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--transitions', default=50000, type=int)
    p.add_argument('--oracle_budget', default=10000, type=int,
                   help="The dataset's oracle cost; the offline agent is charged exactly this.")
    p.add_argument('--policy', default='mixed', choices=['random', 'epsilon', 'mixed'])
    p.add_argument('--restart', default=0.5, type=float)
    p.add_argument('--out', default='./offline')
    p.add_argument('--log_folder', default='./logs')
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logger = utils.Logger(f'{args.log_folder}/make_offline+{args.env}+{args.policy}.txt')
    logger.title(f'Offline dataset: {args.env} policy={args.policy} '
                 f'budget={args.oracle_budget}')

    rng = np.random.default_rng(args.seed)
    library = chem.FragmentLibrary()
    env = env_preprocessing.Env(args.env, args.seed, oracle_budget=args.oracle_budget,
                                library=library)

    data = collect(env, args.transitions, args.policy, args.restart, rng, logger)
    obs, actions, rewards, terminals, next_obs, masks, next_masks = data

    path = os.path.join(args.out, f'{args.env}.npz')
    np.savez_compressed(path, obs=obs, actions=actions, rewards=rewards, terminals=terminals,
                        next_obs=next_obs, masks=masks, next_masks=next_masks)

    stats = {
        'env': args.env, 'policy': args.policy, 'seed': args.seed,
        'transitions': int(len(rewards)),
        'episodes': int(terminals.sum()),
        'oracle_calls': env.n_oracle_calls,
        'mean_terminal_reward': float(rewards[terminals].mean()) if terminals.any() else 0.0,
        'max_terminal_reward': float(rewards[terminals].max()) if terminals.any() else 0.0,
        'path': path,
        'bytes': os.path.getsize(path),
    }
    for name, o in (env.oracles or {}).items():
        stats[f'{name}_summary'] = utils.summarize(o, args.oracle_budget)
    utils.write_json(path.replace('.npz', '.json'), stats)
    logger.title(f'Wrote {stats["transitions"]} transitions -> {path}')
    logger.log_print(stats)


if __name__ == '__main__':
    main()
