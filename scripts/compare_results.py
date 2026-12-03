# Compares our MR.Q eval curves against the paper's per-seed results in MRQ-OG/results/*.txt.
#   python scripts/compare_results.py --evals runs/evals --out analysis
# Writes analysis/summary_<benchmark>.csv (final score: ours vs paper, per env) and
# analysis/curves_<benchmark>.png (mean +- 95% CI learning curves, ours vs paper).
# Per env, a two-sided Welch's t-test compares our seeds with the paper's seeds at the last step all our
# seeds reached; "consistent" = no significant difference at --alpha. With few seeds this is a weak test:
# "consistent" means no detectable difference, not proven equality, so report it alongside the CIs.
import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
PAPER = {
    'gym': 'gym_results.txt',
    'dmc': 'dmc_results.txt',
    'dmc-visual': 'dmc-visual_results.txt',
    'atari': 'atari_results.txt',
}


def benchmark_of(env: str) -> str:
    if env.startswith('Dmc-visual-'): return 'dmc-visual'
    return env.split('-', 1)[0].lower()


def load_paper(path: str):
    """env -> (timesteps [T], scores [T, seeds]) with NaN where a seed has no entry."""
    out, env, rows = {}, None, []

    def flush():
        if env is None: return
        n = max(len(r) - 1 for r in rows)
        arr = np.full((len(rows), n), np.nan)
        for i, r in enumerate(rows): arr[i, :len(r) - 1] = r[1:]
        out[env] = (np.array([r[0] for r in rows]), arr)

    for line in open(path):
        line = line.strip()
        if not line or line.startswith('----') or line.startswith('Timestep'): continue
        if line.startswith('Env:'):
            flush(); env, rows = line.split()[1], []
        else:
            rows.append([float(x) for x in line.split()])
    flush()
    return out


def load_ours(eval_dir: str):
    """env -> {seed: scores [T]}"""
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(eval_dir, 'MRQ+*.txt')):
        m = re.match(r'MRQ\+(.+)\+(\d+)\.txt$', os.path.basename(f))
        if m: out[m.group(1)][int(m.group(2))] = np.atleast_1d(np.loadtxt(f))
    return out


def ci95(x: np.ndarray, axis=-1):
    n = np.sum(~np.isnan(x), axis=axis)
    return 1.96 * np.nanstd(x, axis=axis, ddof=1) / np.sqrt(np.maximum(n, 1)) if np.all(n > 1) else np.zeros_like(np.nanmean(x, axis=axis))


def welch(ours: np.ndarray, paper: np.ndarray):
    """Two-sided Welch's t-test, our seeds vs the paper's seeds at the same step. (t, p), NaN if a side has <2 seeds."""
    from scipy import stats
    paper = paper[~np.isnan(paper)]
    if len(ours) < 2 or len(paper) < 2: return np.nan, np.nan
    if np.std(ours) == 0 and np.std(paper) == 0:          # e.g. every seed scores 0 early in training
        return (0.0, 1.0) if np.mean(ours) == np.mean(paper) else (np.inf, 0.0)
    r = stats.ttest_ind(ours, paper, equal_var=False)
    return float(r.statistic), float(r.pvalue)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evals', default=os.path.join(ROOT, 'runs', 'evals'))
    p.add_argument('--out', default=os.path.join(ROOT, 'analysis'))
    p.add_argument('--no_plots', action='store_true')
    p.add_argument('--alpha', type=float, default=0.05, help='Significance level for the Welch test.')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ours = load_ours(args.evals)
    if not ours:
        print(f'No eval files in {args.evals}'); return

    for bench, fname in PAPER.items():
        envs = sorted(e for e in ours if benchmark_of(e) == bench)
        if not envs: continue
        paper = load_paper(os.path.join(ROOT, 'MRQ-OG', 'results', fname))

        lines = ['env,our_seeds,our_steps_done,paper_steps,our_final_mean,our_final_ci95,'
                 'paper_mean_same_step,paper_ci95_same_step,paper_final_mean,ratio_same_step,'
                 'welch_t,p_value,consistent']
        ratios, verdicts = [], []
        for env in envs:
            seeds = ours[env]
            T = min(len(v) for v in seeds.values())          # common progress across our seeds
            ours_arr = np.stack([v[:T] for v in seeds.values()])
            pt, ps = paper[env]
            ours_final = ours_arr[:, -1]
            paper_same = ps[T - 1] if T <= len(pt) else ps[-1]
            ratio = np.mean(ours_final) / np.nanmean(paper_same) if np.nanmean(paper_same) != 0 else np.nan
            ratios.append(ratio)
            step = int(pt[min(T, len(pt)) - 1])
            t, pv = welch(ours_final, paper_same)
            verdict = 'n/a' if np.isnan(pv) else ('yes' if pv >= args.alpha else 'no')
            verdicts.append(verdict)
            lines.append(f'{env},{len(seeds)},{step},{int(pt[-1])},{ours_final.mean():.2f},'
                         f'{ci95(ours_final):.2f},{np.nanmean(paper_same):.2f},{ci95(paper_same):.2f},'
                         f'{np.nanmean(ps[-1]):.2f},{ratio:.3f},{t:.3f},{pv:.4f},{verdict}')
            print(f'{env:40s} seeds={len(seeds):2d} step={step:>8d}  ours={ours_final.mean():9.2f}  '
                  f'paper={np.nanmean(paper_same):9.2f}  ratio={ratio:.3f}  p={pv:.3f} ({verdict})')

        with open(os.path.join(args.out, f'summary_{bench}.csv'), 'w', newline='\n') as f:
            f.write('\n'.join(lines) + '\n')
        tested = [v for v in verdicts if v != 'n/a']
        print(f'== {bench}: {len(envs)} envs, median ours/paper ratio {np.nanmedian(ratios):.3f}, '
              f'consistent with paper (Welch p >= {args.alpha}) in {tested.count("yes")}/{len(tested)} tested envs\n')

        if not args.no_plots: plot(bench, envs, ours, paper, args.out)


def plot(bench, envs, ours, paper, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cols = min(6, len(envs)); rows = int(np.ceil(len(envs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
    for ax, env in zip(axes.flat, envs):
        pt, ps = paper[env]
        m, c = np.nanmean(ps, 1), ci95(ps, 1)
        ax.plot(pt, m, color='#888888', label='paper'); ax.fill_between(pt, m - c, m + c, color='#888888', alpha=0.25)
        T = min(len(v) for v in ours[env].values())
        arr = np.stack([v[:T] for v in ours[env].values()])
        x = pt[:T] if T <= len(pt) else np.arange(T) * (pt[1] - pt[0])
        m, c = arr.mean(0), ci95(arr, 0)
        ax.plot(x, m, color='#1f6fd1', label=f'ours (n={len(arr)})'); ax.fill_between(x, m - c, m + c, color='#1f6fd1', alpha=0.25)
        ax.set_title(env.split('-', 1)[1].replace('visual-', ''), fontsize=9); ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(envs):]: ax.axis('off')
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f'MR.Q replication: {bench}'); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'curves_{bench}.png'), dpi=120); plt.close(fig)


if __name__ == '__main__':
    main()
