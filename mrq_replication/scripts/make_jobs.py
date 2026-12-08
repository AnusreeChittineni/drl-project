# Writes one "env seed" line per run, used by run_mrq.sbatch as a Slurm array.
# run_all.sh calls it to filter a fixed list in mrq_replication/jobs/ down to the runs not finished yet:
#   python mrq_replication/scripts/make_jobs.py --from_list mrq_replication/jobs/gym.txt --skip_done ~/scratch/mrq/evals --out gym_todo.txt
# The lists in jobs/ were generated from MRQ-modified/utils.py (the paper's full suite, seed-major) with:
#   python mrq_replication/scripts/make_jobs.py --benchmarks atari --seeds 10 --out mrq_replication/jobs/atari.txt
# With --skip_done, runs whose eval file already has the full number of evaluations are left out,
# so the same command builds a "resubmit what's unfinished" list after timeouts.
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'MRQ-modified'))
import utils  # noqa: E402

# results/atari_results.txt has 57 games, but utils.atari lists only 55.
ATARI_MISSING = ['Atari-Defender-v5', 'Atari-Surround-v5']

BENCHMARKS = {
    'gym': utils.gym,
    'dmc': utils.dmc,
    'dmc-visual': utils.dmc_visual,
    'atari': sorted(utils.atari + ATARI_MISSING),
}

# Must match DefaultExperimentArguments in MRQ-modified/main.py. Evals happen at t=0, eval_freq, ..., total.
EXPECTED_EVALS = {
    'Gym': int(1e6 // 5e3) + 1,
    'Dmc': int(5e5 // 5e3) + 1,
    'Atari': int(25e5 // 1e5) + 1,
}

EVAL_FREQ = {'Gym': int(5e3), 'Dmc': int(5e3), 'Atari': int(1e5)}


def is_done(eval_dir: str, env: str, seed: int, total_timesteps: int = -1) -> bool:
    path = os.path.join(eval_dir, f'MRQ+{env}+{seed}.txt')
    if not os.path.exists(path):
        return False
    with open(path) as f:
        n = sum(1 for line in f if line.strip())
    env_type = env.split('-', 1)[0]
    if total_timesteps > 0:
        return n >= total_timesteps // EVAL_FREQ[env_type] + 1
    return n >= EXPECTED_EVALS[env_type]


parser = argparse.ArgumentParser()
parser.add_argument('--benchmarks', nargs='+', default=list(BENCHMARKS), choices=list(BENCHMARKS))
parser.add_argument('--seeds', type=int, default=10, help='Seeds first_seed..seeds-1.')
parser.add_argument('--first_seed', type=int, default=0)
parser.add_argument('--from_list', default=None, help='Read "env seed" lines from this file instead of generating them.')
parser.add_argument('--envs', nargs='*', default=None, help='Optional explicit env subset (overrides benchmarks).')
parser.add_argument('--skip_done', default=None, help='Eval folder; leave out runs that already finished.')
parser.add_argument('--total_timesteps', type=int, default=-1, help='Shortened run length (match TOTAL_STEPS in run_mrq.sbatch).')
parser.add_argument('--out', default='jobs.txt')
args = parser.parse_args()

if args.from_list:
    with open(args.from_list) as f:
        runs = [(e, int(s)) for e, s in (line.split() for line in f if line.strip() and not line.startswith('#'))]
else:
    envs = args.envs if args.envs else [e for b in args.benchmarks for e in BENCHMARKS[b]]
    # Seed-major order: every env gets seed 0 before any env gets seed 1, so whatever finishes by the
    # deadline covers all tasks evenly instead of exhausting the first env's seeds.
    runs = [(env, seed) for seed in range(args.first_seed, args.seeds) for env in envs]
n_total = len(runs)
if args.skip_done:
    runs = [(e, s) for e, s in runs if not is_done(os.path.expanduser(args.skip_done), e, s, args.total_timesteps)]

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, 'w', newline='\n') as f:
    f.write(''.join(f'{e} {s}\n' for e, s in runs))

print(f'Wrote {len(runs)} runs ({n_total - len(runs)} already done) to {args.out}')
if runs:
    print(f'Submit with: sbatch --array=1-{len(runs)}%8 mrq_replication/scripts/run_mrq.sbatch {args.out}')
