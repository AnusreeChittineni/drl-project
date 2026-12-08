# MSc.Q — MR.Q extended to chemistry

MR.Q ([Fujimoto et al., 2025](https://arxiv.org/abs/2501.16142)) is a model-free RL agent whose
thesis is that what makes model-based methods general is the *representation*, not the planning: it
keeps a TD3-style learner but trains its encoder with latent dynamics, reward and termination
prediction, so the value function becomes approximately linear in the learned features. One
hyperparameter set covers Gym, DMC, DMC-visual and Atari.

MSc.Q asks whether that representation claim transfers to chemistry, and extends it where it does
not. The RL core is left alone deliberately — twin critics on `zsa`, a deterministic policy on `zs`,
multi-step targets, LAP prioritization, burst-mode encoder training against a frozen target. Every
difference reported here comes from the representation, the action parameterization, or the
environment interface.

The central observation: **in chemistry, MR.Q's auxiliary latent-dynamics model is a real,
pretrainable object.** `model_all(zs, a) -> next_zs` applied to a molecule and a fragment addition
*is* a forward-reaction predictor, and the data for it is free. In Atari, that model has no data
source outside the agent's own buffer.

## What is here

| File | Role |
|---|---|
| [chem.py](chem.py) | Fragment vocabulary (120 validated fragments), molecule assembly, featurization, the static composite-action feature table |
| [oracles.py](oracles.py) | Descriptor/similarity objectives (QED, penalized logP, GuacaMol-style MPO tasks) and the oracle-call budget |
| [mol_env.py](mol_env.py) | Fragment-addition design MDP — discrete, terminal reward |
| [retro_env.py](retro_env.py) | Retrosynthetic expansion MDP — discrete, sparse success |
| [cond_env.py](cond_env.py) | Reaction-condition optimization MDP — continuous, dense reward |
| [models.py](models.py) | MR.Q's networks plus the action encoder, masked policy, reward ensemble, auxiliary head |
| [MSCQ.py](MSCQ.py) | The agent |
| [buffer.py](buffer.py) | LAP buffer with index-stored actions, per-state masks, selectable reward normalization, novelty priority |
| [main.py](main.py) | Experiment driver |
| [baselines.py](baselines.py) | Random search, REINVENT-style policy gradient, trajectory-balance GFlowNet |
| [pretrain.py](pretrain.py) | Oracle-free encoder pretraining |
| [diagnostics.py](diagnostics.py) | Phase 1 measurements |
| [make_offline.py](make_offline.py) | Offline dataset construction |
| [configs.py](configs.py) | One named configuration per experimental condition |
| [scripts/smoke_test.py](scripts/smoke_test.py) | Pre-flight: unit checks of the architecture's claims, then every code path at tiny scale |
| [scripts/make_jobs.py](scripts/make_jobs.py) | Job lists per phase |
| [scripts/submit_all.sh](scripts/submit_all.sh) | Submits the programme under the QOS cap, in dependency order |
| [scripts/run_chunk.sbatch](scripts/run_chunk.sbatch) | Array runner: several runs per task, self-requeueing |
| [scripts/collect_results.py](scripts/collect_results.py) | Per-run JSON → long and summary CSV, terminal tables |
| [scripts/plot_results.py](scripts/plot_results.py) | Learning curves, phase bars, score-vs-diversity |

## The extensions

| | Change | Why |
|---|---|---|
| **D1** | Action-feature encoder: `za = Σ_k w_k φ(f_k)` replaces MR.Q's `za = Σ_k w_k W[:,k]` | Parameters stop scaling with vocabulary size; state-dependent action sets work through a mask; the policy can score fragments it has never selected. A strict generalization — identity features recover MR.Q exactly |
| **D2** | Pretrain the encoder on random rollouts with latent dynamics + descriptor heads | Zero oracle cost, and it removes the warmup that would otherwise consume the whole budget |
| **D3** | Ensemble of two-hot reward heads; disagreement as exploration bonus or offline pessimism | The reward *is* a noisy, expensive property estimate; the two-hot head already predicts a distribution |
| **D4** | Entropy bonus, novelty-aware replay priority, similarity penalty | A deterministic TD3 policy collapses onto one scaffold. Three independent levers, ablated separately |
| **D5** | One configuration across design / retrosynthesis / condition optimization | The chemistry analogue of MR.Q's cross-benchmark claim |
| **D6** | Offline training from a fixed dataset with pessimistic targets | Matches how a lab would actually adopt this |

## Phase 1 findings (measured, not assumed)

`python diagnostics.py --env Mol-qed` on this MDP, 8-step episodes, rewards in [0, 1]:

1. **Reward bins are mismatched.** MR.Q's 65 symexp bins over [-10, 10] put **3 of 65 bins inside
   [0, 1]**, with 0.367 spacing near zero — a head that commits to one bin can be off by **0.25**,
   a quarter of the whole reward range. Linear bins over [-1, 2] give 21 bins inside [0, 1] and a
   0.023 worst case. MSc.Q defaults to linear bins.

2. **`reward_scale = mean|r|` measures episode length, not reward.** With terminal-only reward the
   MR.Q normalizer is `E|R| / episode_length`: measured `mrq / terminal` = 0.250, 0.134, 0.126 at
   max_steps 4, 8, 16 — exactly `1/mean_episode_length`. The normalizer divides rewards by 0.037
   rather than 0.27, inflating TD targets ~7x for reasons that have nothing to do with the reward.

3. **A 5-step encoder unroll covers 67% of an episode.** MR.Q's `enc_horizon=5` and `Q_horizon=3`
   are tuned against 1000-step episodes. Here they are near-Monte-Carlo.

4. **Labelling the step budget a truncation would discard most of the data.** MR.Q masks truncated
   subtrajectories out of the buffer; at horizon 5 that is **53.8% of all transitions**, including
   the only transition that carries reward. `mol_env` therefore labels the budget a *termination*,
   which is also the chemically honest label.

5. **Unmasked random warmup wastes 14.9% of its steps** on penalized no-ops. Real, but smaller than
   expected — 81% of composite actions are valid in an average state (min 6.8%). Masking is a
   modest win here, and is reported as such rather than oversold.

A bug this surfaced, now fixed in [buffer.py](buffer.py): MR.Q's buffer writes one
observation-only row per episode (the terminal state), carrying no action and no reward, and those
rows fall inside `size`. Any statistic over `[:size]` averages them in. At 1000-step episodes that
dilutes `mean|r|` by 0.1%; at 8-step episodes it is 12%, and it made the terminal-reward statistic
wrong by exactly 2x. `is_transition` now marks real transitions.

## Running it

```bash
bash setup_env.sh                                    # one-time: conda env with torch + RDKit
python diagnostics.py --env Mol-qed                  # phase 1
python main.py --config p0_mrq --env Mol-qed         # a single run
python baselines.py --baseline gflownet --env Mol-qed
```

On Slurm:

```bash
sbatch scripts/run_smoke.sbatch                      # pre-flight: every code path, tiny scale
DRY=1 bash scripts/submit_all.sh                     # see the plan without submitting
bash scripts/submit_all.sh                           # submit everything, gated on the smoke test
python scripts/collect_results.py --results ~/mscq_results/results --out ./tables --phase phase2
python scripts/plot_results.py    --results ~/mscq_results/results --out ./figures --phase phase2
```

**The binding constraint is the QOS, not the hardware.** `coc-ice` allows 50 *submitted array
tasks* per user (`sacctmgr show qos coc-ice` → `MaxSubmitJobsPU=50`), and the programme is 485
runs, so one task per run cannot be submitted at all — the first attempt failed with
`QOSMaxSubmitJobPerUserLimit` after three arrays. [scripts/run_chunk.sbatch](scripts/run_chunk.sbatch)
therefore gives each array task a *chunk* of consecutive job-list lines:

| array | runs | tasks | chunk |
|---|---|---|---|
| `prereq` (diagnostics, pretraining, offline datasets) | 11 | 6 | 2 |
| `main` (phases 0–6 and the baselines) | 474 | 34 | 14 |
| smoke test | — | 1 | — |
| | **485** | **41 of 50** | |

Chunking also amortizes conda activation and the fragment-library build across a chunk. Three
properties make it safe to resubmit the same arrays as the recovery path:

* a run whose results JSON records a terminal `stop_reason` is skipped
  ([scripts/is_done.py](scripts/is_done.py)), so nothing is run twice;
* before each run a task checks the clock and requeues itself rather than starting a run it cannot
  finish, so a run is never killed halfway;
* the arrays execute from an immutable snapshot of the code in scratch, so editing the repo while
  485 runs are in flight cannot change what later tasks execute — which would otherwise make the
  later results quietly incomparable to the earlier ones.

`scripts/run_mscq.sbatch` (one task per run) is kept for re-running a single data point by hand.

## Metrics

Everything is reported against **unique oracle calls**, because that is the axis that costs money
in chemistry; environment steps are nearly free. `top_10_auc` is the headline number (PMO's
metric): the area under the mean-of-top-10 curve, which rewards finding good molecules *early*. It
is reported alongside `calls_to_threshold`, internal diversity, `#Circles`, distinct Murcko
scaffolds and the SA score of the top 50 — because one lucky molecule is not a result, and a high
score with one scaffold and SA 6 is not a useful one.

Evaluation episodes draw on the same oracle budget as training. Pretending evaluation is free is
how sample-efficiency claims get inflated.

## Honest limitations

* **The objectives are descriptor- and similarity-based.** No docking, no trained property models,
  nothing that needs a download. The MPO tasks follow GuacaMol in *form* and use its published
  target values where those are descriptor-only; they are labelled `*_mpo` and should be described
  as GuacaMol-style, not as reproductions of the GuacaMol suite. `plogp` is included because it is
  the most-reported single-objective task, and is degenerate — a high score there is not evidence
  of useful chemistry.
* **`cond_env`'s response surface is synthetic.** Arrhenius-style kinetics with a competing
  decomposition pathway and a substrate-dependent optimum. It reproduces the qualitative shape of
  real condition landscapes; it is not fitted to experimental data, and no result from it says
  anything about real chemistry.
* **`retro_env` is shallow.** Twelve hand-written templates; all ten targets are solvable in 1–3
  steps and a masked random policy solves 36%. It exercises the termination head and the
  single-configuration claim; it is not a synthesis planner.
* **The action mask is not exact.** It checks site existence and a heavy-atom budget but does not
  build all ~10³ products per state, which would cost thousands of RDKit calls per step. An action
  that passes the mask and then fails to sanitize becomes a penalized no-op.
* **The GFlowNet baseline's backward policy is exact here, but only because of the MDP's shape.**
  Fragment assembly is a tree, so `|parents(s)|` is the number of leaf fragments. That would not
  hold for an action space that fuses rings between fragments.
* **No claim is made that any molecule produced here is worth making.** The pipeline measures
  optimization behaviour under a budget.
