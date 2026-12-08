"""Aggregate the per-run JSON files into the tables each phase is meant to answer.

One row per (config, env, seed) in the long CSV, and one row per (config, env) with mean +- s.e.
across seeds in the summary. Metrics are reported against oracle calls, which is the axis that
matters; `top_10_auc` is the headline number because it rewards finding good molecules early.

    python scripts/collect_results.py --results ~/mscq_results/results --out ./tables
    python scripts/collect_results.py --results ... --phase phase2    # one phase's comparison
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

METRICS = ['top_1', 'top_10', 'top_100', 'top_10_auc', 'top_1_auc', 'n_unique',
           'top100_diversity', 'top100_n_circles', 'n_scaffolds_top100', 'top50_sa_mean',
           'oracle_calls', 'calls_to_0.5', 'calls_to_0.7', 'calls_to_0.8', 'calls_to_0.9']


def load_runs(results_dir: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, '*.json'))):
        base = os.path.basename(path)
        if base.startswith('diagnostics') or base.startswith('encoder'):
            continue
        try:
            with open(path) as f:
                d = json.load(f)
        except Exception:
            continue
        if 'tasks' not in d:
            continue
        tasks = d['tasks']
        if not tasks:
            # Retro-* and Cond-* have no molecule oracle; their result is the episode score. Give
            # them a synthetic task row so they appear in the tables instead of vanishing.
            tasks = {'_episode': {
                'top_1': d.get('episode_score_mean_last100', float('nan')),
                'top_10': d.get('episode_score_mean_last100', float('nan')),
                'oracle_calls': d.get('oracle_calls', 0),
            }}
        for task, t in tasks.items():
            row = {
                'config': d.get('config', '?'),
                'env': d.get('env', '?'),
                'task': task,
                'seed': d.get('seed', -1),
                'stop_reason': d.get('stop_reason', '?'),
                'minutes': d.get('minutes', 0),
                'n_episodes': d.get('n_episodes', 0),
                'budget': d.get('oracle_budget', 0),
            }
            for m in METRICS:
                row[m] = t.get(m, float('nan'))
            # Greedy-policy quality at the end of training, where it was recorded.
            evals = d.get('evals', [])
            row['final_greedy_mean'] = evals[-1]['greedy_mean'] if evals else float('nan')
            row['final_greedy_unique'] = evals[-1].get('greedy_unique', float('nan')) if evals \
                else float('nan')
            rows.append(row)
    return rows


def write_long(rows: list[dict], path: str):
    if not rows:
        return
    cols = (['config', 'env', 'task', 'seed', 'stop_reason', 'minutes', 'n_episodes', 'budget']
            + METRICS + ['final_greedy_mean', 'final_greedy_unique'])
    with open(path, 'w') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(str(r.get(c, '')) for c in cols) + '\n')


def summarize(rows: list[dict]) -> list[dict]:
    """Mean and standard error across seeds. Standard error, not standard deviation: with 3-5 seeds
    the question is whether the means differ, and reporting s.d. invites reading noise as effect."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r['config'], r['env'], r['task'])].append(r)
    out = []
    for (config, env, task), rs in sorted(groups.items()):
        rec = {'config': config, 'env': env, 'task': task, 'n_seeds': len(rs)}
        for m in METRICS + ['final_greedy_mean']:
            vals = np.array([r[m] for r in rs], dtype=float)
            vals = vals[np.isfinite(vals)]
            # A -1 from calls_to_threshold means "never reached"; averaging it with real call
            # counts would be meaningless, so report the reach rate alongside the mean over
            # successes only.
            if m.startswith('calls_to'):
                reached = vals[vals >= 0]
                rec[f'{m}_reach_rate'] = len(reached) / max(1, len(vals))
                rec[m] = float(reached.mean()) if len(reached) else float('nan')
                continue
            rec[m] = float(vals.mean()) if len(vals) else float('nan')
            rec[f'{m}_se'] = (float(vals.std(ddof=1) / np.sqrt(len(vals)))
                              if len(vals) > 1 else 0.0)
        out.append(rec)
    return out


def write_summary(summary: list[dict], path: str):
    if not summary:
        return
    cols = list(summary[0].keys())
    with open(path, 'w') as f:
        f.write(','.join(cols) + '\n')
        for r in summary:
            f.write(','.join(f'{r.get(c, "")}' for c in cols) + '\n')


def print_table(summary: list[dict], metric: str = 'top_10_auc', configs=None):
    """Config x task table of one metric, for reading in a terminal."""
    tasks = sorted({r['task'] for r in summary})
    cfgs = configs or sorted({r['config'] for r in summary})
    by = {(r['config'], r['task']): r for r in summary}
    w = max(len(c) for c in cfgs) + 2
    # Tasks every printed config actually has a finite value for. Averaging a row over only the
    # tasks it happens to have finished rewards a config for its *missing* runs whenever the
    # absent tasks are the hard ones -- which is how p2_holdout_onehot came out ahead of
    # p2_feature while having run strictly fewer objectives.
    present = lambda c, t: (by.get((c, t)) is not None
                            and np.isfinite(by[(c, t)].get(metric, float('nan'))))
    common = [t for t in tasks if all(present(c, t) for c in cfgs)]
    mean_label = f'MEAN[{len(common)}]'
    head = ' ' * w + ''.join(f'{t[:16]:>18s}' for t in tasks) + f'{mean_label:>18s}'
    print(f'\n{metric} (mean +- s.e. over seeds)')
    print(head)
    print('-' * len(head))
    for c in cfgs:
        line = f'{c:<{w}s}'
        vals = []
        for t in tasks:
            r = by.get((c, t))
            if r is None or not np.isfinite(r.get(metric, float('nan'))):
                line += f'{"-":>18s}'
                continue
            if t in common:
                vals.append(r[metric])
            se = r.get(f'{metric}_se', 0.0)
            line += f'{r[metric]:>11.4f}±{se:<6.4f}'
        line += f'{np.mean(vals):>18.4f}' if vals else f'{"-":>18s}'
        print(line)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='./results')
    p.add_argument('--out', default='./tables')
    p.add_argument('--phase', default='', help='Restrict the printed table to one phase group.')
    p.add_argument('--include_unfinished', action='store_true',
                   help='average in runs that have not reached a terminal stop_reason')
    p.add_argument('--metric', default='top_10_auc')
    args = p.parse_args()

    rows = load_runs(os.path.expanduser(args.results))
    if not rows:
        print(f'No result files found in {args.results}')
        return
    os.makedirs(args.out, exist_ok=True)
    write_long(rows, os.path.join(args.out, 'runs_long.csv'))
    summary = summarize(rows)
    write_summary(summary, os.path.join(args.out, 'runs_summary.csv'))

    configs_filter = None
    if args.phase:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
        import configs as cfg_mod
        configs_filter = cfg_mod.PHASE_GROUPS.get(args.phase)

    n_runs = len({(r['config'], r['env'], r['seed']) for r in rows})
    print(f'{n_runs} runs, {len(rows)} (run, task) records -> {args.out}/runs_long.csv')
    TERMINAL = ('oracle_budget', 'timestep_cap', 'offline_done')
    incomplete = [r for r in rows if r['stop_reason'] not in TERMINAL]
    if incomplete:
        print(f'NOTE: excluded {len(incomplete)} records from runs that did not finish '
              f'(stop_reason: {sorted({r["stop_reason"] for r in incomplete})})')
    if args.include_unfinished:
        print('      --include_unfinished given: they are being averaged in anyway.')
    else:
        rows = [r for r in rows if r['stop_reason'] in TERMINAL]
        summary = summarize(rows)
    for metric in [args.metric, 'top_10', 'top100_n_circles']:
        print_table(summary, metric, configs_filter)


if __name__ == '__main__':
    main()
