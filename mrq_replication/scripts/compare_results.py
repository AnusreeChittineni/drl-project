# Compares our MR.Q eval curves against the paper's per-seed results in MRQ-modified/MRQ-OG/results/*.txt,
# following the paper's reporting (Fujimoto et al., 2025, Sec. 5 and App. C):
#   python mrq_replication/scripts/compare_results.py      (defaults: results/evals -> results/analysis)
#
# Outputs per benchmark:
#   final_<bench>.csv    Final score at the benchmark's last step (1M Gym, 500k DMC, 2.5M Atari), as in the paper's
#                        Tables 4-5: mean [95% bootstrap CI] over the seeds that reached it, next to the paper's
#                        MR.Q value. Aggregate rows (mean, median, IQM with stratified bootstrap CIs) are computed
#                        over the same tasks for ours and the paper, normalized as in App. B.3 (TD3 for Gym,
#                        raw/1000 for DMC, human for Atari).
#   summary_<bench>.csv  Step-matched check: our seeds vs the paper's at the last step ALL our seeds reached,
#                        with a two-sided Welch's t-test. "consistent" = no significant difference at --alpha.
#                        With few seeds this is a weak test (no detectable difference, not proven equality).
#   curves_<bench>.png   Learning curves: mean and 95% bootstrap CI over the seeds that reached each step (as in
#                        the paper's Figs. 3-6). Our curve stops where fewer than --min_seeds seeds remain.
import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPL = os.path.dirname(HERE)                  # mrq_replication/
ROOT = os.path.dirname(REPL)                  # repo root
RESULTS_DIR = os.path.join(ROOT, 'MRQ-modified', 'MRQ-OG', 'results')   # the paper's per-seed results
PAPER = {
    'gym': 'gym_results.txt',
    'dmc': 'dmc_results.txt',
    'dmc-visual': 'dmc-visual_results.txt',
    'atari': 'atari_results.txt',
}

# App. B.3: TD3-Normalized(x) = (x - random) / (TD3 - random).
GYM_NORM = {
    'Gym-Ant-v4': (-70.288, 3942),
    'Gym-HalfCheetah-v4': (-289.415, 10574),
    'Gym-Hopper-v4': (18.791, 3226),
    'Gym-Humanoid-v4': (120.423, 5165),
    'Gym-Walker2d-v4': (2.791, 3946),
}
NORM_NAME = {'gym': 'TD3-normalized', 'dmc': 'reward/1000', 'dmc-visual': 'reward/1000', 'atari': 'raw (no human scores loaded)'}


def benchmark_of(env: str) -> str:
    if env.startswith('Dmc-visual-'): return 'dmc-visual'
    return env.split('-', 1)[0].lower()


def normalize(env: str, x: np.ndarray) -> np.ndarray:
    bench = benchmark_of(env)
    if bench == 'gym':
        lo, hi = GYM_NORM[env]
        return (x - lo) / (hi - lo)
    if bench in ('dmc', 'dmc-visual'): return x / 1000.
    return x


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


def padded(seeds: dict) -> np.ndarray:
    """{seed: [T_i]} -> [seeds, max T] with NaN after each seed's last eval."""
    T = max(len(v) for v in seeds.values())
    arr = np.full((len(seeds), T), np.nan)
    for i, v in enumerate(seeds.values()): arr[i, :len(v)] = v
    return arr


def boot_ci(x: np.ndarray, rng, n_boot: int, stat=np.mean):
    """Percentile 95% bootstrap CI of stat over the non-NaN values of x. (nan, nan) with fewer than 2 values."""
    x = x[~np.isnan(x)]
    if len(x) < 2: return np.nan, np.nan
    samples = stat(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return tuple(np.percentile(samples, [2.5, 97.5]))


def curve_with_ci(arr: np.ndarray, rng, n_boot: int, min_seeds: int):
    """arr [seeds, T] with NaN -> mean, lo, hi over the seeds present at each step, cut where < min_seeds remain."""
    n = np.sum(~np.isnan(arr), axis=0)
    T = int(np.max(np.nonzero(n >= min_seeds)[0])) + 1 if np.any(n >= min_seeds) else 0
    mean = np.array([np.nanmean(arr[:, t]) for t in range(T)])
    ci = np.array([boot_ci(arr[:, t], rng, n_boot) for t in range(T)]).reshape(T, 2)
    lo = np.where(np.isnan(ci[:, 0]), mean, ci[:, 0])
    hi = np.where(np.isnan(ci[:, 1]), mean, ci[:, 1])
    return mean, lo, hi


def iqm(x: np.ndarray, axis=-1):
    from scipy import stats
    return stats.trim_mean(x, 0.25, axis=axis)


def aggregate(task_scores: list, rng, n_boot: int):
    """Aggregate normalized final scores over tasks like rliable (Agarwal et al., 2021), which the paper's
    mean/median/IQM rows follow: mean = mean of task means, median = median of task means, IQM = 25% trimmed
    mean of all runs pooled. CIs use a stratified bootstrap (seeds resampled within each task).
    task_scores: list of 1D arrays (one per task, one value per seed). Returns {name: (point, lo, hi)}."""
    def stats_of(ts):
        task_means = np.array([t.mean() for t in ts])
        return np.array([task_means.mean(), np.median(task_means), float(iqm(np.concatenate(ts)))])

    point = stats_of(task_scores)
    boots = np.array([stats_of([t[rng.integers(0, len(t), len(t))] for t in task_scores]) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {name: (point[i], lo[i], hi[i]) for i, name in enumerate(['Mean', 'Median', 'IQM'])}


def welch(ours: np.ndarray, paper: np.ndarray):
    """Two-sided Welch's t-test, our seeds vs the paper's seeds at the same step. (t, p), NaN if a side has <2 seeds."""
    from scipy import stats
    paper = paper[~np.isnan(paper)]
    if len(ours) < 2 or len(paper) < 2: return np.nan, np.nan
    if np.std(ours) == 0 and np.std(paper) == 0:          # e.g. every seed scores 0 early in training
        return (0.0, 1.0) if np.mean(ours) == np.mean(paper) else (np.inf, 0.0)
    r = stats.ttest_ind(ours, paper, equal_var=False)
    return float(r.statistic), float(r.pvalue)


def fmt_ci(m, lo, hi, d=0):
    return f'{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]' if not np.isnan(lo) else f'{m:.{d}f} [n/a]'


def step_matched(bench, envs, ours, paper, alpha, out_dir):
    """Our seeds vs the paper's at the last step every one of our seeds reached (Welch's t-test)."""
    lines = ['env,our_seeds,our_steps_done,paper_steps,our_mean,paper_mean_same_step,ratio_same_step,'
             'welch_t,p_value,consistent']
    ratios, verdicts = [], []
    print(f'-- {bench}: step-matched check (all our seeds, at the last step every seed reached)')
    for env in envs:
        seeds = ours[env]
        pt, ps = paper[env]
        T = min(min(len(v) for v in seeds.values()), len(pt))
        ours_now = np.array([v[T - 1] for v in seeds.values()])
        paper_same = ps[T - 1]
        pm = np.nanmean(paper_same)
        ratio = ours_now.mean() / pm if pm != 0 else np.nan
        ratios.append(ratio)
        t, pv = welch(ours_now, paper_same)
        verdict = 'n/a' if np.isnan(pv) else ('yes' if pv >= alpha else 'no')
        verdicts.append(verdict)
        step = int(pt[T - 1])
        lines.append(f'{env},{len(seeds)},{step},{int(pt[-1])},{ours_now.mean():.2f},{pm:.2f},{ratio:.3f},'
                     f'{t:.3f},{pv:.4f},{verdict}')
        print(f'   {env:36s} seeds={len(seeds):2d} step={step:>8d}  ours={ours_now.mean():9.2f}  '
              f'paper={pm:9.2f}  ratio={ratio:.3f}  p={pv:.3f} ({verdict})')
    with open(os.path.join(out_dir, f'summary_{bench}.csv'), 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    tested = [v for v in verdicts if v != 'n/a']
    print(f'   median ours/paper ratio {np.nanmedian(ratios):.3f}, consistent (Welch p >= {alpha}) in '
          f'{tested.count("yes")}/{len(tested)} tested envs')


def final_results(bench, envs, ours, paper, rng, n_boot, out_dir):
    """Paper-style final results (Tables 4-5): final-step mean [95% bootstrap CI] over the seeds that finished."""
    final_step = None
    lines = ['env,seeds_finished,seeds_total,final_step,our_final_mean,our_ci_lo,our_ci_hi,'
             'paper_final_mean,paper_ci_lo,paper_ci_hi,ratio']
    ours_norm, paper_norm, agg_envs = [], [], []
    print(f'-- {bench}: final results at the last step (seeds that finished; paper Tables 4-5 format)')
    for env in envs:
        pt, ps = paper[env]
        final_step = int(pt[-1])
        done = np.array([v[len(pt) - 1] for v in ours[env].values() if len(v) >= len(pt)])
        p_final = ps[-1][~np.isnan(ps[-1])]
        pm, (plo, phi) = p_final.mean(), boot_ci(p_final, rng, n_boot)
        if len(done) == 0:
            lines.append(f'{env},0,{len(ours[env])},{final_step},,,,{pm:.2f},{plo:.2f},{phi:.2f},')
            print(f'   {env:36s} finished 0/{len(ours[env])}  ours=     (none yet)          paper={fmt_ci(pm, plo, phi)}')
            continue
        om, (olo, ohi) = done.mean(), boot_ci(done, rng, n_boot)
        ratio = om / pm if pm != 0 else np.nan
        lines.append(f'{env},{len(done)},{len(ours[env])},{final_step},{om:.2f},{olo:.2f},{ohi:.2f},'
                     f'{pm:.2f},{plo:.2f},{phi:.2f},{ratio:.3f}')
        print(f'   {env:36s} finished {len(done):2d}/{len(ours[env]):<2d} ours={fmt_ci(om, olo, ohi):24s} '
              f'paper={fmt_ci(pm, plo, phi):24s} ratio={ratio:.3f}')
        ours_norm.append(normalize(env, done)); paper_norm.append(normalize(env, p_final)); agg_envs.append(env)

    if len(agg_envs) == len(envs) and len(envs) > 1:
        a_ours, a_paper = aggregate(ours_norm, rng, n_boot), aggregate(paper_norm, rng, n_boot)
        print(f'   aggregate over the same {len(envs)} tasks ({NORM_NAME[bench]}):')
        for k in ['Mean', 'Median', 'IQM']:
            lines.append(f'{k} ({NORM_NAME[bench]}),,,{final_step},{a_ours[k][0]:.4f},{a_ours[k][1]:.4f},'
                         f'{a_ours[k][2]:.4f},{a_paper[k][0]:.4f},{a_paper[k][1]:.4f},{a_paper[k][2]:.4f},'
                         f'{a_ours[k][0] / a_paper[k][0]:.3f}')
            print(f'   {k:36s}                ours={fmt_ci(*a_ours[k], d=2):24s} paper={fmt_ci(*a_paper[k], d=2):24s}')
    elif envs:
        print(f'   aggregate skipped: only {len(agg_envs)}/{len(envs)} tasks have a finished seed')

    with open(os.path.join(out_dir, f'final_{bench}.csv'), 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


def plot(bench, envs, ours, paper, out_dir, rng, n_boot, min_seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cols = min(6, len(envs)); rows = int(np.ceil(len(envs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
    for ax, env in zip(axes.flat, envs):
        pt, ps = paper[env]
        m, lo, hi = curve_with_ci(ps.T, rng, n_boot, 1)
        ax.plot(pt[:len(m)], m, color='#888888', label='paper'); ax.fill_between(pt[:len(m)], lo, hi, color='#888888', alpha=0.25)
        arr = padded(ours[env])[:, :len(pt)]
        m, lo, hi = curve_with_ci(arr, rng, n_boot, min(min_seeds, arr.shape[0]))
        n_done = int(np.sum(~np.isnan(arr[:, -1]))) if arr.shape[1] == len(pt) else 0
        ax.plot(pt[:len(m)], m, color='#1f6fd1', label=f'ours (n={arr.shape[0]}, {n_done} done)')
        ax.fill_between(pt[:len(m)], lo, hi, color='#1f6fd1', alpha=0.25)
        ax.set_title(env.split('-', 1)[1].replace('visual-', ''), fontsize=9); ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc='lower right')
    for ax in list(axes.flat)[len(envs):]: ax.axis('off')
    fig.suptitle(f'MR.Q replication: {bench} (mean, 95% bootstrap CI; ours over seeds reaching each step, '
                 f'cut below {min_seeds} seeds)', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'curves_{bench}.png'), dpi=120); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evals', default=os.path.join(REPL, 'results', 'evals'))
    p.add_argument('--out', default=os.path.join(REPL, 'results', 'analysis'))
    p.add_argument('--no_plots', action='store_true')
    p.add_argument('--alpha', type=float, default=0.05, help='Significance level for the Welch test.')
    p.add_argument('--n_boot', type=int, default=2000, help='Bootstrap resamples for CIs.')
    p.add_argument('--min_seeds', type=int, default=3, help='Stop our curve where fewer seeds remain.')
    p.add_argument('--seed', type=int, default=0, help='RNG seed for the bootstrap.')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    ours = load_ours(args.evals)
    if not ours:
        print(f'No eval files in {args.evals}'); return

    for bench, fname in PAPER.items():
        paper = load_paper(os.path.join(RESULTS_DIR, fname))
        envs = sorted(e for e in ours if benchmark_of(e) == bench and e in paper)
        missing = sorted(e for e in ours if benchmark_of(e) == bench and e not in paper)
        if missing: print(f'(skipping envs not in the paper results: {", ".join(missing)})')
        if not envs: continue
        print(f'== {bench}: {len(envs)} envs')
        final_results(bench, envs, ours, paper, rng, args.n_boot, args.out)
        step_matched(bench, envs, ours, paper, args.alpha, args.out)
        if not args.no_plots: plot(bench, envs, ours, paper, args.out, rng, args.n_boot, args.min_seeds)
        print()


if __name__ == '__main__':
    main()
