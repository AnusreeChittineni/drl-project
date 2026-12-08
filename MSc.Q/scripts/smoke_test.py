"""Exercise every code path quickly, so a Slurm array does not discover a crash at task 300.

Tiny networks, tiny budgets. This checks that things *run and learn-step*, not that they work well:
every phase config, both architectures, all three environments, the discrete and continuous paths,
masking, the reward ensemble, pretraining, checkpoint/resume, the offline pipeline, and all three
baselines.

    python scripts/smoke_test.py            # all sections
    python scripts/smoke_test.py --only agent offline
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# Small enough to run on a CPU in seconds, large enough that every tensor shape is exercised.
TINY = ['--hp', 'batch_size=32', 'target_update_freq=20', 'zs_dim=64', 'zsa_dim=64', 'za_dim=32',
        'enc_hdim=64', 'value_hdim=64', 'policy_hdim=64', 'buffer_size_before_training=60',
        'buffer_size=5000']
TINY_ENV = ['--env_hp', 'n_bits=128', 'frag_bits=32']

results = []


def record(name: str, ok: bool, detail: str = ''):
    results.append((name, ok, detail))
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'\n      {detail}' if detail and not ok
                                                   else ''), flush=True)


def run(name: str, args: list[str], timeout: int = 900):
    cmd = [sys.executable] + args
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    ok = p.returncode == 0
    detail = '' if ok else (p.stdout[-1500:] + '\n' + p.stderr[-2500:])
    record(f'{name} [{time.time() - t0:.0f}s]', ok, detail)
    return ok


def section_units(tmp):
    """Unit-level checks of the claims the architecture makes, not just that code runs."""
    import numpy as np
    import torch
    import chem
    import models
    import MSCQ

    try:
        # The feature encoder must reduce to MR.Q's lookup table when features are the identity.
        n, d = 7, 16
        ident = torch.eye(n)
        enc = models.ActionEncoder(ident, d, 32)
        tbl = enc.table()
        w = torch.zeros(3, n)
        w[0, 2] = w[1, 5] = w[2, 0] = 1.0
        by_weight = enc(weights=w)
        by_index = enc(index=torch.tensor([2, 5, 0]))
        record('ActionEncoder: one-hot weights == index lookup',
               torch.allclose(by_weight, by_index, atol=1e-5))
        record('ActionEncoder: table shape', tuple(tbl.shape) == (n, d))

        # Two-hot must round-trip a scalar reward exactly (it is an interpolation code).
        for mode in ('linear', 'symexp'):
            th = MSCQ.TwoHot(torch.device('cpu'), -1.0, 2.0, 65, mode)
            x = torch.tensor([[0.0], [0.37], [0.99], [-0.5], [1.5]])
            code = th.transform(x)
            recon = (code * th.bins.reshape(1, -1)).sum(-1, keepdim=True)
            record(f'TwoHot[{mode}]: round-trip exact',
                   bool(torch.allclose(recon, x, atol=1e-4)) and
                   bool(torch.allclose(code.sum(-1), torch.ones(5), atol=1e-5)),
                   f'max err {float((recon - x).abs().max()):.5f}')

        # cross_entropy_loss must broadcast over ensemble heads.
        th = MSCQ.TwoHot(torch.device('cpu'), -1.0, 2.0, 65, 'linear')
        pred = torch.randn(4, 5, 65)
        loss = th.cross_entropy_loss(pred, torch.rand(4, 1))
        record('TwoHot: ensemble CE shape', tuple(loss.shape) == (4, 5, 1))

        # realign must never return a masked-out action.
        mask = torch.zeros(4, 10, dtype=torch.bool)
        mask[:, 3] = True
        picked = MSCQ.realign(torch.randn(4, 10), True, mask)
        record('realign: respects the mask', bool((picked.argmax(1) == 3).all()))

        # The pre-activation regularizer must not see the mask fill.
        pol = models.FeaturePolicy(10, True, 10, 8, 32, 'relu', za_dim=8)
        table = torch.randn(10, 8)
        _, pre = pol(torch.randn(4, 8), mask, table)
        record('FeaturePolicy: pre-activation is unmasked',
               bool(pre.abs().max() < 1e4), f'max |pre_activ| {float(pre.abs().max()):.3g}')

        # The fragment-assembly tree must give a sane parent count.
        import env_preprocessing
        lib = chem.FragmentLibrary(verbose=False)
        env = env_preprocessing.Env('Mol-qed', 0, oracle_budget=1, library=lib)
        env.reset()
        m = env.action_mask()
        ps = []
        for _ in range(6):
            env.step(env.sample_action(m))
            m = env.action_mask()
            ps.append(env.n_parents())
        record('mol_env: n_parents >= 1 and bounded by fragments added',
               all(1 <= p <= i + 1 for i, p in enumerate(ps)), str(ps))

        # Masks stored in the buffer must come back aligned with the states they belong to.
        import buffer as buffer_mod
        buf = buffer_mod.ReplayBuffer((6,), 5, 1.0, False, torch.device('cpu'), 1, 2, 200, 4,
                                      True, discrete=True, n_actions=5, store_masks=True)
        for i in range(40):
            s = np.full(6, i, dtype=np.float32)
            mk = np.zeros(5, dtype=bool)
            mk[i % 5] = True
            nmk = np.zeros(5, dtype=bool)
            nmk[(i + 1) % 5] = True
            buf.add(s, i % 5, np.full(6, i + 1, dtype=np.float32), float(i % 3 == 0),
                    i % 7 == 6, False, mk, nmk)
        st, ac, ns, r, nd, sm, nm = buf.sample(2, include_intermediate=False)
        ok = True
        for b in range(st.shape[0]):
            i = int(st[b, 0])
            ok &= bool(sm[b, i % 5])
        record('buffer: stored masks align with their states', ok)
    except Exception:
        record('unit checks', False, traceback.format_exc())


def section_agent(tmp):
    import configs
    out = ['--results_folder', f'{tmp}/results', '--log_folder', f'{tmp}/logs',
           '--device', 'cpu', '--oracle_budget', '140', '--total_timesteps', '700',
           '--eval_freq', '600', '--eval_eps', '2']
    # Every named config, on the cheapest objective.
    for cfg in configs.PHASES:
        if configs.PHASES[cfg].get('pretrained') == 'PRETRAINED':
            continue  # covered by section_pretrain
        if cfg.startswith('p6_'):
            continue  # covered by section_offline
        run(f'main.py --config {cfg}',
            ['main.py', '--config', cfg, '--env', 'Mol-qed'] + out + TINY + TINY_ENV)


def section_envs(tmp):
    out = ['--results_folder', f'{tmp}/results', '--log_folder', f'{tmp}/logs',
           '--device', 'cpu', '--oracle_budget', '120', '--total_timesteps', '600',
           '--eval_freq', '500', '--eval_eps', '2']
    for env in ['Mol-multi-all', 'Retro-default', 'Cond-default', 'Mol-osimertinib_mpo']:
        extra = TINY_ENV if env.startswith('Mol-') else ['--env_hp', 'n_bits=128']
        if env.startswith('Cond-'):
            extra = []
        run(f'main.py p5_single_config on {env}',
            ['main.py', '--config', 'p5_single_config', '--env', env] + out + TINY + extra)


def section_pretrain(tmp):
    ok = run('pretrain.py (feature)',
             ['pretrain.py', '--env', 'Mol-qed', '--device', 'cpu', '--transitions', '600',
              '--steps', '60', '--batch_size', '32', '--horizon', '2', '--arch', 'feature',
              '--zs_dim', '64', '--za_dim', '32', '--zsa_dim', '64', '--hdim', '64',
              '--out', f'{tmp}/pretrained/encoder_feature.pt',
              '--cache', f'{tmp}/pretrained/rollouts.npz',
              '--log_folder', f'{tmp}/logs', '--target_update_freq', '20'])
    if not ok:
        return
    # Second run must read the cache rather than re-collecting: the real pretrain array shares one
    # cache between its tasks, so the write-then-load path has to work.
    run('pretrain.py (reuses the rollout cache)',
        ['pretrain.py', '--env', 'Mol-qed', '--device', 'cpu', '--transitions', '600',
         '--steps', '20', '--batch_size', '32', '--horizon', '2', '--arch', 'onehot',
         '--zs_dim', '64', '--za_dim', '32', '--zsa_dim', '64', '--hdim', '64',
         '--out', f'{tmp}/pretrained/encoder_onehot.pt',
         '--cache', f'{tmp}/pretrained/rollouts.npz',
         '--log_folder', f'{tmp}/logs', '--target_update_freq', '20'])
    # A reaction corpus, to exercise that branch.
    rxn = f'{tmp}/rxn.txt'
    with open(rxn, 'w') as f:
        f.write('CC(=O)O.NCc1ccccc1>>CC(=O)NCc1ccccc1\n'
                'c1ccccc1Br>>c1ccccc1\nCCO>>CC=O\n')
    run('pretrain.py (with reactions)',
        ['pretrain.py', '--env', 'Mol-qed', '--device', 'cpu', '--transitions', '400',
         '--steps', '40', '--batch_size', '32', '--horizon', '2', '--arch', 'feature',
         '--zs_dim', '64', '--za_dim', '32', '--zsa_dim', '64', '--hdim', '64',
         '--reactions', rxn, '--out', f'{tmp}/pretrained/encoder_rxn.pt',
         '--log_folder', f'{tmp}/logs', '--target_update_freq', '20'])

    out = ['--results_folder', f'{tmp}/results', '--log_folder', f'{tmp}/logs',
           '--device', 'cpu', '--oracle_budget', '140', '--total_timesteps', '700',
           '--eval_freq', '600', '--eval_eps', '2']
    tiny_match = ['--hp', 'batch_size=32', 'target_update_freq=20', 'zs_dim=64', 'zsa_dim=64',
                  'za_dim=32', 'enc_hdim=64', 'value_hdim=64', 'policy_hdim=64',
                  'buffer_size_before_training=60', 'buffer_size=5000']
    for cfg in ['p3_pretrained', 'p3_frozen']:
        run(f'main.py --config {cfg}',
            ['main.py', '--config', cfg, '--env', 'Mol-qed',
             '--pretrained', f'{tmp}/pretrained/encoder_feature.pt'] + out + tiny_match + TINY_ENV)


def section_offline(tmp):
    ok = run('make_offline.py',
             ['make_offline.py', '--env', 'Mol-qed', '--transitions', '600',
              '--oracle_budget', '120', '--policy', 'mixed',
              '--out', f'{tmp}/offline', '--log_folder', f'{tmp}/logs',
              '--seed', '0'])
    if not ok:
        return
    for cfg in ['p6_offline', 'p6_offline_pess']:
        run(f'main.py --config {cfg} (offline)',
            ['main.py', '--config', cfg, '--env', 'Mol-qed',
             '--offline_data', f'{tmp}/offline/Mol-qed.npz', '--offline_steps', '60',
             '--offline_only',
             '--results_folder', f'{tmp}/results', '--log_folder', f'{tmp}/logs',
             '--device', 'cpu', '--oracle_budget', '120', '--eval_eps', '2'] + TINY + TINY_ENV)


def section_baselines(tmp):
    for b in ['random', 'reinvent', 'gflownet']:
        run(f'baselines.py --baseline {b}',
            ['baselines.py', '--baseline', b, '--env', 'Mol-qed', '--device', 'cpu',
             '--oracle_budget', '100', '--batch_episodes', '4',
             '--results_folder', f'{tmp}/results', '--log_folder', f'{tmp}/logs'])


def section_resume(tmp):
    """Checkpoint then resume: the Slurm requeue path depends on this working."""
    base = ['main.py', '--config', 'p2_feature', '--env', 'Mol-qed',
            '--results_folder', f'{tmp}/results', '--log_folder', f'{tmp}/logs',
            '--save_folder', f'{tmp}/checkpoint', '--save_experiment', '--save_buffer',
            '--save_freq', '200', '--device', 'cpu', '--eval_freq', '100000', '--eval_eps', '1',
            '--oracle_budget', '400'] + TINY + TINY_ENV
    if not run('main.py checkpoint', base + ['--total_timesteps', '400']):
        return
    run('main.py resume from checkpoint',
        base + ['--total_timesteps', '700', '--load_experiment'])


def section_objectives(tmp):
    """Every objective must discriminate between molecules the agent can actually build.

    This is a regression test for a bug that produced no error and no crash: four MPO tasks had
    similarity ramps starting at 0.5-0.6, which fragment assembly never reaches, so each returned
    a constant (geo_mean's floor) for every molecule. The results tables showed a plausible score
    with zero variance across all configs and seeds, and nothing anywhere said the objective was
    dead. Scoring reference drugs would not have caught it either -- some of these tasks score
    their own reference low by design -- so the test is that the task *separates* reachable
    molecules.
    """
    import numpy as np
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    import oracles, mol_env, env_preprocessing

    hp = mol_env.MolHyperparameters()
    env = env_preprocessing.Env('Mol-qed', seed=0, eval_env=True)
    mols = []
    for _ in range(40):
        env.reset()
        for _ in range(hp.max_steps):
            env.step(env.sample_action(env.action_mask()))
            m = env.env.mol
            if m is not None and m.GetNumHeavyAtoms() >= 8:
                mols.append(Chem.Mol(m))
    if len(mols) < 50:
        raise AssertionError(f'only built {len(mols)} molecules to score')
    rep = oracles.assert_live_objectives(mols)
    for t, (n, lo, hi) in sorted(rep.items()):
        print(f'    {t:<20} {n:>4} distinct   range {lo:.4f}..{hi:.4f}')
    print(f'    all {len(rep)} objectives live over {len(mols)} molecules')


def section_diagnostics(tmp):
    run('diagnostics.py',
        ['diagnostics.py', '--env', 'Mol-qed', '--budget', '150',
         '--out', f'{tmp}/results/diagnostics.json', '--log_folder', f'{tmp}/logs'])


def section_collect(tmp):
    run('scripts/collect_results.py',
        ['scripts/collect_results.py', '--results', f'{tmp}/results', '--out', f'{tmp}/tables'])


def section_timing(tmp):
    """Measure the environment step rate, so the array --time limits come from data.

    This cannot be measured on a login node: PACE login nodes run at load ~60 on 64 cores, which
    inflated the same measurement by more than an order of magnitude. Run it where the array runs.
    """
    import time as _time
    import numpy as np
    try:
        import chem
        import env_preprocessing
        lib = chem.FragmentLibrary(verbose=False)
        lines = []
        for env_name in ('Mol-qed', 'Mol-osimertinib_mpo', 'Retro-default', 'Cond-default'):
            e = env_preprocessing.Env(env_name, 0, oracle_budget=-1,
                                      library=None if env_name.startswith('Cond') else lib)
            # Warm pass first: a cold feature cache is not what a 70k-step run looks like.
            for target in (300, 3000):
                t0 = _time.perf_counter()
                steps = eps = 0
                while steps < target:
                    st, _ = e.reset()
                    m = e.action_mask()
                    done = False
                    while not done:
                        st, r, term, trunc, info = e.step(e.sample_action(m))
                        m = e.action_mask()
                        done = term or trunc
                        steps += 1
                    eps += 1
                dt = _time.perf_counter() - t0
            ms = dt / steps * 1000
            per_call = steps / max(1, e.n_oracle_calls)
            est_min = per_call * 10000 * (dt / steps) / 60
            lines.append(f'{env_name:22s} {ms:6.2f} ms/step  {steps / dt:7.1f} steps/s  '
                         f'{steps / eps:4.1f} steps/ep  {per_call:4.1f} steps/call  '
                         f'-> ~{per_call * 10000:.0f} steps and ~{est_min:.0f} min of env time '
                         f'for a 10k-call run')
        for line in lines:
            print('      ' + line, flush=True)
        # The guard: if a single environment step costs more than 50 ms the array time limits in
        # run_mscq.sbatch are wrong, and the arrays would time out en masse rather than finish.
        record('timing: Mol step rate under 50 ms/step', ms < 50.0, '\n'.join(lines))
    except Exception:
        record('timing', False, traceback.format_exc())


def section_jobs(tmp):
    run('scripts/make_jobs.py --phases all',
        ['scripts/make_jobs.py', '--phases', 'all', '--seeds', '2',
         '--out', f'{tmp}/jobs/all.txt'])


SECTIONS = {
    'units': section_units,
    'agent': section_agent,
    'envs': section_envs,
    'pretrain': section_pretrain,
    'offline': section_offline,
    'baselines': section_baselines,
    'resume': section_resume,
    'objectives': section_objectives,
    'diagnostics': section_diagnostics,
    'collect': section_collect,
    'jobs': section_jobs,
    'timing': section_timing,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--only', nargs='*', default=None, choices=list(SECTIONS))
    p.add_argument('--tmp', default='')
    p.add_argument('--keep', action='store_true')
    args = p.parse_args()

    tmp = args.tmp or tempfile.mkdtemp(prefix='mscq_smoke_')
    os.makedirs(tmp, exist_ok=True)
    print(f'scratch: {tmp}\n')

    t0 = time.time()
    for name in (args.only or list(SECTIONS)):
        print(f'\n===== {name} =====', flush=True)
        try:
            SECTIONS[name](tmp)
        except Exception:
            record(f'section {name}', False, traceback.format_exc())

    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f'\n===== {len(results) - n_fail}/{len(results)} passed '
          f'in {time.time() - t0:.0f}s =====')
    for name, ok, detail in results:
        if not ok:
            print(f'\nFAILED: {name}\n{detail}')
    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
