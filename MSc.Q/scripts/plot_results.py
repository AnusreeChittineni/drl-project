"""Figures for the MSc.Q phases.

The molecule traces (`*.molecules.csv`, one row per unique oracle call) are the raw material, so
every curve is drawn against oracle calls rather than environment steps. Three figures:

  1. learning curves  mean-of-top-10 vs oracle calls, one panel per objective, one line per
                      configuration, shaded across seeds. This is the figure the whole repo is for.
  2. phase bars       top-10 AUC per configuration within a phase, so the headline comparison for
                      each phase is one chart.
  3. score/diversity  final top-10 score against #Circles. A method in the top-left corner is a
                      maximizer that collapsed; the top-right is what we actually want, and this is
                      where the GFlowNet baseline earns its place.

    python scripts/plot_results.py --results ~/mscq_results/results --out ./figures
    python scripts/plot_results.py --results ... --phase phase2 --objectives qed_sa
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')  # No display on a compute node.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# A colour-blind-safe qualitative palette (Okabe-Ito), so configurations stay distinguishable in
# print and for readers with colour vision deficiency.
PALETTE = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00',
           '#56B4E9', '#F0E442', '#000000', '#7F7F7F']

TRACE_RE = re.compile(r'^(?P<kind>MSCQ|BASE)\+(?P<config>[^+]+)\+(?P<env>[^+]+)\+'
                      r'(?P<seed>\d+)\+(?P<task>.+)\.molecules\.csv$')


def load_traces(results_dir: str):
    """-> {(config, task): {seed: (calls, scores)}}"""
    out = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(results_dir, '*.molecules.csv'))):
        m = TRACE_RE.match(os.path.basename(path))
        if not m:
            continue
        calls, scores = [], []
        with open(path) as f:
            next(f, None)
            for line in f:
                parts = line.rstrip('\n').rsplit(',', 2)
                if len(parts) != 3:
                    continue
                try:
                    calls.append(int(parts[0]))
                    scores.append(float(parts[2]))
                except ValueError:
                    continue
        if calls:
            out[(m['config'], m['task'])][int(m['seed'])] = (np.array(calls),
                                                             np.array(scores))
    return out


def top_k_curve(calls: np.ndarray, scores: np.ndarray, grid: np.ndarray, k: int = 10):
    """Mean of the best k scores seen by each point on `grid`."""
    order = np.argsort(calls)
    calls, scores = calls[order], scores[order]
    curve = np.zeros(len(grid))
    best: list[float] = []
    i = 0
    for g, x in enumerate(grid):
        while i < len(calls) and calls[i] <= x:
            best.append(scores[i])
            best.sort(reverse=True)
            del best[k:]
            i += 1
        curve[g] = np.mean(best) if best else 0.0
    return curve


def plot_learning_curves(traces, configs, tasks, budget, k, out_path):
    tasks = [t for t in tasks if any((c, t) in traces for c in configs)]
    if not tasks:
        print('  learning curves: nothing to plot')
        return
    ncol = min(3, len(tasks))
    nrow = int(np.ceil(len(tasks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.8 * nrow), squeeze=False)
    grid = np.linspace(1, budget, 200)
    for ax, task in zip(axes.flat, tasks):
        for ci, config in enumerate(configs):
            seeds = traces.get((config, task))
            if not seeds:
                continue
            curves = np.stack([top_k_curve(c, s, grid, k) for c, s in seeds.values()])
            mean = curves.mean(0)
            color = PALETTE[ci % len(PALETTE)]
            ax.plot(grid, mean, label=f'{config} (n={len(seeds)})', color=color, lw=1.8)
            if len(curves) > 1:
                # Standard error: the question is whether the means separate, and s.d. across 3
                # seeds invites reading noise as effect.
                se = curves.std(0, ddof=1) / np.sqrt(len(curves))
                ax.fill_between(grid, mean - se, mean + se, color=color, alpha=0.18, lw=0)
        ax.set_title(task, fontsize=11)
        ax.set_xlabel('unique oracle calls')
        ax.set_ylabel(f'mean of top {k}')
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes.flat[len(tasks):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=min(4, len(labels)),
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f'Top-{k} score vs oracle calls', fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {out_path}')


def load_summaries(results_dir: str):
    """-> {(config, task): [per-seed summary dicts]}"""
    out = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(results_dir, '*.json'))):
        base = os.path.basename(path)
        if base.startswith('diagnostics') or base.startswith('encoder'):
            continue
        try:
            with open(path) as f:
                d = json.load(f)
        except Exception:
            continue
        for task, t in d.get('tasks', {}).items():
            out[(d.get('config', '?'), task)].append(t)
    return out


def plot_phase_bars(summaries, configs, tasks, metric, out_path):
    tasks = [t for t in tasks if any((c, t) in summaries for c in configs)]
    configs = [c for c in configs if any((c, t) in summaries for t in tasks)]
    if not tasks or not configs:
        print('  phase bars: nothing to plot')
        return
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(tasks) * len(configs) * 0.6), 4.2))
    width = 0.8 / len(configs)
    x = np.arange(len(tasks))
    for ci, config in enumerate(configs):
        means, errs = [], []
        for task in tasks:
            vals = np.array([s.get(metric, np.nan) for s in summaries.get((config, task), [])],
                            dtype=float)
            vals = vals[np.isfinite(vals)]
            means.append(vals.mean() if len(vals) else np.nan)
            errs.append(vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        ax.bar(x + ci * width - 0.4 + width / 2, means, width, yerr=errs, capsize=3,
               label=config, color=PALETTE[ci % len(PALETTE)], edgecolor='white', lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=20, ha='right')
    ax.set_ylabel(metric)
    ax.grid(alpha=0.25, axis='y', lw=0.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, ncol=min(3, len(configs)), fontsize=9)
    ax.set_title(f'{metric} by configuration (mean ± s.e. over seeds)', fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'  wrote {out_path}')


def plot_score_vs_diversity(summaries, out_path):
    """Score against diversity. The interesting failure -- a maximizer that found one good
    scaffold and stopped -- is invisible in a score table and obvious here."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    by_config = defaultdict(lambda: ([], []))
    for (config, _task), runs in summaries.items():
        for s in runs:
            d, v = s.get('top100_n_circles'), s.get('top_10')
            if d is None or v is None:
                continue
            by_config[config][0].append(d)
            by_config[config][1].append(v)
    for ci, (config, (xs, ys)) in enumerate(sorted(by_config.items())):
        ax.scatter(xs, ys, s=46, label=config, color=PALETTE[ci % len(PALETTE)],
                   alpha=0.8, edgecolor='white', lw=0.6)
    ax.set_xlabel('#Circles in the top 100 (distinct scaffolds)')
    ax.set_ylabel('mean of top 10')
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title('Score vs diversity (one point per run)', fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'  wrote {out_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='./results')
    p.add_argument('--out', default='./figures')
    p.add_argument('--phase', default='', help='Restrict to one phase group from configs.py.')
    p.add_argument('--configs', nargs='*', default=None)
    p.add_argument('--objectives', nargs='*', default=None)
    p.add_argument('--budget', default=10000, type=int)
    p.add_argument('--k', default=10, type=int)
    p.add_argument('--metric', default='top_10_auc')
    args = p.parse_args()

    results = os.path.expanduser(args.results)
    os.makedirs(args.out, exist_ok=True)
    traces = load_traces(results)
    summaries = load_summaries(results)
    if not traces and not summaries:
        print(f'No results found in {results}')
        return

    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    import configs as cfg_mod

    if args.configs:
        config_list = args.configs
    elif args.phase:
        config_list = cfg_mod.PHASE_GROUPS.get(args.phase, []) + cfg_mod.BASELINES
    else:
        config_list = sorted({c for c, _ in list(traces) + list(summaries)})
    present = {c for c, _ in list(traces) + list(summaries)}
    config_list = [c for c in config_list if c in present]

    tasks = args.objectives or sorted({t for _, t in list(traces) + list(summaries)})

    tag = args.phase or 'all'
    print(f'Plotting {len(config_list)} configs over {len(tasks)} objectives:')
    plot_learning_curves(traces, config_list, tasks, args.budget, args.k,
                         os.path.join(args.out, f'learning_curves_{tag}.png'))
    plot_phase_bars(summaries, config_list, tasks, args.metric,
                    os.path.join(args.out, f'{args.metric}_{tag}.png'))
    plot_score_vs_diversity(summaries, os.path.join(args.out, f'score_vs_diversity_{tag}.png'))


if __name__ == '__main__':
    main()
