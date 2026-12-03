"""Named configurations, one per experimental condition.

Each entry is a complete, reproducible condition: `--config p2_feature` is the whole specification.
They are ordered by phase, and later phases are built by `_with(...)` off earlier ones so the diff
between two conditions is visible in the source rather than buried in a shell script.

Phase 0  Unmodified MR.Q on the molecular MDP. The question is how far a general-purpose agent gets
         with no chemistry-specific changes at all.
Phase 1  One-knob-at-a-time diagnostics of MR.Q's domain assumptions (reward bins, reward
         normalization, horizons, warmup), then the combination of whatever each one shows.
Phase 2  D1: the action-feature encoder and action masking, including the held-out-fragment test.
Phase 3  D2: oracle-free encoder pretraining.
Phase 4  D3/D4: reward-ensemble uncertainty, and the three diversity levers.
Phase 5  D5: one configuration across the molecular, retrosynthetic and condition tasks.
Phase 6  D6: offline training with pessimistic targets.
Baselines Random search, REINVENT-style policy gradient, and a trajectory-balance GFlowNet, all in
         the same MDP with the same oracle budget -- the only way the comparison means anything.
"""

import copy

# MR.Q's published hyperparameters, as they appear in MRQ-OG/MRQ/MRQ.py. Phase 0 changes nothing
# here, so its numbers are a faithful "general-purpose agent, no chemistry knowledge" baseline.
MRQ_STOCK = {
    'arch': 'onehot',
    'use_action_mask': False,
    'buffer_size_before_training': 10000,
    'enc_horizon': 5,
    'Q_horizon': 3,
    'reward_scale_mode': 'mrq',
    'num_bins': 65,
    'lower': -10.0,
    'upper': 10.0,
    'bin_mode': 'symexp',
    'n_reward_heads': 1,
    'uncertainty': 'none',
    'policy_entropy_weight': 0.0,
    'novelty_beta': 0.0,
    'aux_weight': 0.0,
    'obs_dropout': 0.0,
    # MR.Q's default is 1e6. A 10k-oracle-call run reaches ~80k environment steps, and the
    # observation array is allocated upfront (max_size x 1042 float32), so 1e6 would reserve 4 GB
    # to hold at most 80k transitions. Reduced to fit the run, not to change the algorithm.
    'buffer_size': 100000,
}


def _with(base: dict, **changes) -> dict:
    out = copy.deepcopy(base)
    out.update(changes)
    return out


# Phase 1 found these three settings matter; `P1_TUNED` is their combination. See diagnostics.py.
#   bins      MR.Q's symexp bins over [-10,10] leave ~3 usable bins for rewards in [0,1]
#   warmup    10k random steps is most of a 10k-call budget
#   horizon   5-step encoder unrolls on 8-step episodes are near-Monte-Carlo
P1_TUNED = _with(MRQ_STOCK,
                 bin_mode='linear', lower=-1.0, upper=2.0, num_bins=65,
                 reward_scale_mode='terminal',
                 buffer_size_before_training=2000,
                 enc_horizon=3, Q_horizon=2)

# Phase 2: the action-feature encoder plus masking. This is MSc.Q's core architectural claim.
P2_FEATURE = _with(P1_TUNED, arch='feature', use_action_mask=True)

PHASES: dict[str, dict] = {
    # -- Phase 0: unmodified MR.Q ------------------------------------------------------------
    'p0_mrq': {'hp': MRQ_STOCK},
    # Masking alone, so phase 2 can attribute its gain to the encoder rather than to masking.
    'p0_mrq_masked': {'hp': _with(MRQ_STOCK, use_action_mask=True)},

    # -- Phase 1: one knob at a time ----------------------------------------------------------
    'p1_bins':      {'hp': _with(MRQ_STOCK, bin_mode='linear', lower=-1.0, upper=2.0)},
    'p1_rscale':    {'hp': _with(MRQ_STOCK, reward_scale_mode='terminal')},
    'p1_rscale_nz': {'hp': _with(MRQ_STOCK, reward_scale_mode='nonzero')},
    'p1_rscale_fix': {'hp': _with(MRQ_STOCK, reward_scale_mode='fixed')},
    'p1_warmup':    {'hp': _with(MRQ_STOCK, buffer_size_before_training=2000)},
    'p1_horizon':   {'hp': _with(MRQ_STOCK, enc_horizon=3, Q_horizon=2)},
    'p1_horizon1':  {'hp': _with(MRQ_STOCK, enc_horizon=1, Q_horizon=1)},
    'p1_dense':     {'hp': MRQ_STOCK, 'env_hp': {'reward_mode': 'dense'}},
    'p1_tuned':     {'hp': P1_TUNED},

    # -- Phase 2: D1, action-feature encoder --------------------------------------------------
    'p2_mask_only': {'hp': _with(P1_TUNED, use_action_mask=True)},
    'p2_feature':   {'hp': P2_FEATURE},
    # Generalization test: 20% of the vocabulary is hidden during training, revealed at eval. A
    # lookup-table embedding cannot score a column it never trained; a feature encoder can.
    'p2_holdout_onehot': {'hp': _with(P1_TUNED, use_action_mask=True),
                          'env_hp': {'holdout_frac': 0.2}},
    'p2_holdout_feature': {'hp': P2_FEATURE, 'env_hp': {'holdout_frac': 0.2}},
    # Augmentation analogue of MR.Q's random shift.
    'p2_dropout':   {'hp': _with(P2_FEATURE, obs_dropout=0.1)},

    # -- Phase 3: D2, pretraining -------------------------------------------------------------
    # `pretrained` is filled in by the job generator with the actual checkpoint path.
    'p3_pretrained': {'hp': _with(P2_FEATURE, aux_weight=0.1,
                                  buffer_size_before_training=500),
                      'pretrained': 'PRETRAINED', 'freeze_encoder': 0},
    'p3_frozen':     {'hp': _with(P2_FEATURE, aux_weight=0.1,
                                  buffer_size_before_training=500),
                      'pretrained': 'PRETRAINED', 'freeze_encoder': 5000},
    # Ablation: the auxiliary descriptor loss without any pretraining, to separate "chemistry in the
    # representation" from "weights transferred from a pretraining run".
    'p3_aux_only':   {'hp': _with(P2_FEATURE, aux_weight=0.1)},

    # -- Phase 4: D3 uncertainty, D4 diversity ------------------------------------------------
    'p4_ensemble':  {'hp': _with(P2_FEATURE, n_reward_heads=5, uncertainty='none')},
    'p4_bonus':     {'hp': _with(P2_FEATURE, n_reward_heads=5, uncertainty='bonus',
                                 uncertainty_weight=0.5)},
    'p4_novelty':   {'hp': _with(P2_FEATURE, novelty_beta=0.5)},
    'p4_entropy':   {'hp': _with(P2_FEATURE, policy_entropy_weight=0.01)},
    'p4_simpen':    {'hp': P2_FEATURE, 'env_hp': {'diversity_weight': 0.3}},
    'p4_all':       {'hp': _with(P2_FEATURE, n_reward_heads=5, uncertainty='bonus',
                                 uncertainty_weight=0.5, novelty_beta=0.5,
                                 policy_entropy_weight=0.01),
                     'env_hp': {'diversity_weight': 0.3}},

    # -- Phase 5: D5, one configuration across tasks ------------------------------------------
    # Identical hp to p2_feature. Run on Mol-multi-all, Retro-default and Cond-default.
    'p5_single_config': {'hp': P2_FEATURE},

    # -- Phase 6: D6, offline ------------------------------------------------------------------
    'p6_offline':      {'hp': _with(P2_FEATURE, uncertainty='none', n_reward_heads=5)},
    'p6_offline_pess': {'hp': _with(P2_FEATURE, n_reward_heads=5, uncertainty='pessimism',
                                    uncertainty_weight=1.0)},
}

# Baselines are not MSc.Q configurations: they are run by `baselines.py`, not `main.py`.
BASELINES = ['random', 'reinvent', 'gflownet']

# The configurations that make up each phase's headline comparison, used by the job generator.
PHASE_GROUPS = {
    'phase0': ['p0_mrq', 'p0_mrq_masked'],
    'phase1': ['p1_bins', 'p1_rscale', 'p1_rscale_nz', 'p1_rscale_fix', 'p1_warmup',
               'p1_horizon', 'p1_horizon1', 'p1_dense', 'p1_tuned'],
    'phase2': ['p2_mask_only', 'p2_feature', 'p2_dropout',
               'p2_holdout_onehot', 'p2_holdout_feature'],
    'phase3': ['p3_pretrained', 'p3_frozen', 'p3_aux_only'],
    'phase4': ['p4_ensemble', 'p4_bonus', 'p4_novelty', 'p4_entropy', 'p4_simpen', 'p4_all'],
    'phase5': ['p5_single_config'],
    'phase6': ['p6_offline', 'p6_offline_pess'],
}

# Objectives for the main molecular comparison. Chosen to span difficulty: `qed` and `druglike` are
# dense and easy, the MPO tasks are the hard, structurally constrained ones.
MAIN_OBJECTIVES = ['qed', 'qed_sa', 'druglike', 'sim_celecoxib',
                   'osimertinib_mpo', 'fexofenadine_mpo', 'ranolazine_mpo', 'albuterol_mpo']
# A cheap subset for the sweeps that have many conditions (phases 1 and 4).
SWEEP_OBJECTIVES = ['qed_sa', 'sim_celecoxib', 'osimertinib_mpo']
