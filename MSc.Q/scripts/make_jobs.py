"""Generate Slurm job lists for the MSc.Q phases.

Each line of a job file is a complete command tail: the script to run plus its arguments. The
sbatch wrapper appends the common flags (device, folders, budget), so a job file stays readable and
a single line can be re-run by hand to reproduce exactly one data point.

    python scripts/make_jobs.py --phases phase0 phase1 --seeds 3 --out jobs/phase01.txt
    python scripts/make_jobs.py --phases all --skip_done results --out jobs/rest.txt
    python scripts/make_jobs.py --phases pretrain --out jobs/pretrain.txt

With --skip_done, runs whose results JSON is already complete are left out, so the same command
rebuilds a "what is left" list after a timeout or a partial submission.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import configs  # noqa: E402

# The non-molecular tasks used for the single-configuration experiment (phase 5).
SUITE_ENVS = ['Mol-multi-all', 'Retro-default', 'Cond-default']

PRETRAINED_PATH = './pretrained/encoder_feature.pt'


def project_name(script: str, spec: dict) -> str:
    """Must match the names main.py / baselines.py derive, or --skip_done cannot find results."""
    if script == 'baselines.py':
        return f'BASE+{spec["baseline"]}+{spec["env"]}+{spec["seed"]}'
    return f'MSCQ+{spec["config"]}+{spec["env"]}+{spec["seed"]}'


def is_done(results_dir: str, name: str, budget: int) -> bool:
    """Complete means the run wrote a terminal stop_reason, not merely that a file exists."""
    path = os.path.join(results_dir, f'{name}.json')
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            d = json.load(f)
    except Exception:
        return False
    return d.get('stop_reason') in ('oracle_budget', 'timestep_cap', 'offline_done')


def jobs_for_phase(phase: str, seeds: range, budget: int) -> list[tuple[str, dict]]:
    out = []
    if phase == 'pretrain':
        for arch in ('feature', 'onehot'):
            out.append(('pretrain.py', {'arch': arch, 'seed': 0,
                                        'out': f'./pretrained/encoder_{arch}.pt',
                                        'cache': './pretrained/rollouts.npz'}))
        return out

    if phase == 'diagnostics':
        for env in ['Mol-qed', 'Mol-osimertinib_mpo']:
            for seed in seeds:
                out.append(('diagnostics.py', {'env': env, 'seed': seed,
                                               'out': f'./results/diagnostics+{env}+{seed}.json'}))
        return out

    if phase == 'baselines':
        for baseline in configs.BASELINES:
            for env_obj in configs.MAIN_OBJECTIVES:
                for seed in seeds:
                    out.append(('baselines.py', {'baseline': baseline,
                                                 'env': f'Mol-{env_obj}', 'seed': seed}))
        return out

    if phase == 'phase5':
        for cfg in configs.PHASE_GROUPS['phase5']:
            for env in SUITE_ENVS:
                for seed in seeds:
                    out.append(('main.py', {'config': cfg, 'env': env, 'seed': seed}))
        return out

    if phase == 'offline_data':
        # One dataset per objective, collected once and reused by every phase-6 condition.
        for obj in configs.SWEEP_OBJECTIVES:
            out.append(('make_offline.py', {'env': f'Mol-{obj}', 'seed': 0,
                                            'transitions': 60000, 'policy': 'mixed',
                                            'out': './offline'}))
        return out

    if phase == 'phase6':
        # Offline runs consume a dataset built by make_offline.py; the env name selects the task.
        for cfg in configs.PHASE_GROUPS['phase6']:
            for obj in configs.SWEEP_OBJECTIVES:
                for seed in seeds:
                    out.append(('main.py', {
                        'config': cfg, 'env': f'Mol-{obj}', 'seed': seed,
                        'offline_data': f'./offline/Mol-{obj}.npz',
                        'offline_steps': 50000, 'offline_only': True}))
        return out

    # Phases 0-4: molecular design. Phases with many conditions use the cheaper objective subset.
    objectives = (configs.MAIN_OBJECTIVES if phase in ('phase0', 'phase2', 'phase3')
                  else configs.SWEEP_OBJECTIVES)
    for cfg in configs.PHASE_GROUPS[phase]:
        for obj in objectives:
            for seed in seeds:
                spec = {'config': cfg, 'env': f'Mol-{obj}', 'seed': seed}
                if configs.PHASES[cfg].get('pretrained') == 'PRETRAINED':
                    spec['pretrained'] = PRETRAINED_PATH
                out.append(('main.py', spec))
    return out


def fmt(script: str, spec: dict) -> str:
    parts = [script]
    for k, v in spec.items():
        if isinstance(v, bool):
            parts.append(f'--{k}' if v else f'--no-{k}')
        else:
            parts.append(f'--{k} {v}')
    return ' '.join(parts)


def main():
    all_phases = ['diagnostics', 'pretrain', 'offline_data', 'phase0', 'phase1', 'phase2',
                  'phase3', 'phase4', 'phase5', 'phase6', 'baselines']
    p = argparse.ArgumentParser()
    p.add_argument('--phases', nargs='+', default=['phase0'],
                   choices=all_phases + ['all'])
    p.add_argument('--seeds', type=int, default=3, help='Seeds first_seed..seeds-1.')
    p.add_argument('--first_seed', type=int, default=0)
    p.add_argument('--budget', type=int, default=10000)
    p.add_argument('--skip_done', default=None, help='Results folder; omit completed runs.')
    p.add_argument('--out', default='jobs/jobs.txt')
    args = p.parse_args()

    phases = all_phases if 'all' in args.phases else args.phases
    seeds = range(args.first_seed, args.seeds)

    rows, n_total = [], 0
    for phase in phases:
        for script, spec in jobs_for_phase(phase, seeds, args.budget):
            n_total += 1
            if args.skip_done and script in ('main.py', 'baselines.py'):
                if is_done(os.path.expanduser(args.skip_done),
                           project_name(script, spec), args.budget):
                    continue
            rows.append(fmt(script, spec))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', newline='\n') as f:
        f.write(''.join(r + '\n' for r in rows))

    print(f'Wrote {len(rows)} jobs ({n_total - len(rows)} already done) to {args.out}')
    if rows:
        print(f'Submit with: sbatch --array=1-{len(rows)}%16 scripts/run_mscq.sbatch {args.out}')


if __name__ == '__main__':
    main()
