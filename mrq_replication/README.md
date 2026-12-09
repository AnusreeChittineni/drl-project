# MR.Q replication

This folder replicates MR.Q (Fujimoto et al., 2025, *Towards General-Purpose Model-Free Reinforcement Learning*) on its four benchmarks: Gym, DMC, DMC-visual and Atari. It has everything needed to run the full replication: one job list per benchmark covering the paper's whole suite, one command that runs them, every run's raw output so far, and the comparison with the paper.

The algorithm code is in `../MRQ-modified/`. It is the authors' code, run with the paper's default hyperparameters. It has one change from the original release: in `main.py`, `save_env`/`load_env` let DMC runs checkpoint and resume, because dm_control envs can't be pickled. The algorithm is unchanged. The paper's per-seed results are in `../MRQ-modified/MRQ-OG/results/`, and the package requirements are in `../MRQ-modified/MRQ-OG/requirements.txt`.

```
mrq_replication/
├── run_all.sh              THE pipeline: env setup -> submit every unfinished run -> compare with the paper
├── jobs/                   the full paper suite: one "env seed" per line, seeds 0-9, one file per benchmark
│   ├── gym.txt             5 tasks  x 10 seeds =  50 runs, 1M steps
│   ├── dmc.txt             28 tasks x 10 seeds = 280 runs, 500k steps
│   ├── dmc-visual.txt      28 tasks x 10 seeds = 280 runs, 500k steps
│   └── atari.txt           57 games x 10 seeds = 570 runs, 2.5M steps
├── scripts/
│   ├── setup_env.sh        conda env (torch 2.7.1+cu128, gymnasium[mujoco], dm_control, ale_py)
│   ├── pip_freeze.txt      the exact package versions our runs used
│   ├── make_jobs.py        filters a job list down to the runs not finished yet (run_all.sh calls it)
│   ├── run_mrq.sbatch      Slurm array task: one (env, seed); checkpoints and requeues itself in chunks
│   └── compare_results.py  our evals vs the paper: final scores, Welch tests, learning curves
├── results/
│   ├── evals/              MRQ+<env>+<seed>.txt: one eval return per line (every 5k steps; Atari every 100k)
│   ├── logs/               MRQ+<env>+<seed>.txt: full training log of every run (config, evals, timing)
│   └── analysis/           final_<bench>.csv, summary_<bench>.csv, curves_<bench>.png
```

## Running the replication

You need a Slurm cluster (we used Georgia Tech PACE ICE). Run everything from a login node, in the repo root.

**1. Clone and go to the repo root.**
```bash
git clone <this repo> drl-project && cd drl-project
```

**2. Point the pipeline at your cluster (only if it isn't PACE ICE).** The defaults are ICE's partition names. Override them with environment variables:
```bash
export GPU_PARTITION=<gpu partitions>  CPU_PARTITION=<cpu partition>  QOS=<qos, if any>
```
The DMC-visual and Atari GPU constraints are in `run_all.sh` (`BIG_GPUS`, and `RTX6000` for Atari). Edit those too if your cluster names its GPUs differently.

**3. Run the pipeline.**
```bash
bash mrq_replication/run_all.sh
```
That one command:
1. Creates the conda env the first time (`scripts/setup_env.sh`, in `~/scratch/envs/mrq`).
2. Reads `jobs/gym.txt`, `jobs/dmc.txt`, `jobs/dmc-visual.txt` and `jobs/atari.txt`, and drops every run whose eval file is already complete. The remaining runs go into `~/scratch/mrq/todo/<bench>.txt`, so the files in `jobs/` never change. The lists are seed-major: every task gets seed 0 before any task gets seed 1, so if you stop early, all tasks are covered evenly.
3. Submits one Slurm array per benchmark, with the resources we used. Gym and DMC run on CPU (8 cores, 32 GB). DMC-visual runs on a GPU with at least 40 GB, because its ~21 GB pixel replay buffer stays on the GPU. Atari runs on a GPU with 24 GB or more. Each task runs in 4-hour chunks: near the limit it waits for a checkpoint, stops, and requeues itself.
4. Submits an analysis job that starts after all the arrays end. It copies the evals and logs into `results/` and writes `results/analysis/`.

**4. Wait, and re-run the same command if anything fails.**
```bash
squeue -u $USER                    # progress; per-task output is in slurm_logs/
bash mrq_replication/run_all.sh    # after a TIMEOUT, FAILED or preemption: resubmits only what's unfinished
```
The command is safe to re-run at any time. Finished runs are always skipped.

**5. Read the results** in `results/analysis/`.

The full suite is about 1,180 runs, far more than one course allocation covers. To run a subset, name the benchmarks or delete lines from a job file (each line is `<env> <seed>`; env names are the ones in `MRQ-modified/utils.py`):

```bash
bash mrq_replication/run_all.sh gym dmc                   # only some benchmarks
ATARI_STEPS=1000000 bash mrq_replication/run_all.sh atari # Atari capped at 1M steps, as we ran it
STATE_DEVICE=cuda bash mrq_replication/run_all.sh gym     # Gym/DMC on GPU instead of CPU
bash mrq_replication/run_all.sh --local gym               # no Slurm: run sequentially on this machine
bash mrq_replication/run_all.sh --analyze                 # only collect results and redo the comparison
```

Every setting is an environment variable documented at the top of `run_all.sh`: `STATE_DEVICE`, `ATARI_STEPS`, `GPU_PARTITION`, `CPU_PARTITION`, `QOS`, `MAX_CONCURRENT`, `CHUNK`, `ENV_PREFIX`, `OUT_ROOT`, `RESULTS_COPY`.

**Caution about Atari length.** A run counts as finished only once it reaches the length it is run at. Our Atari runs stopped at 1M steps, so at the default 2.5M they count as unfinished. Their checkpoints were deleted, so they would restart from step 0, and the analysis step would overwrite their eval files in `results/evals/`. To keep our Atari results as they are, run Atari with `ATARI_STEPS=1000000`.

## Where our replication stopped

We ran the subset below, chosen to fit the course's compute and deadline (Dec 7, 2026). Gym and DMC ran on CPU, and DMC-visual and Atari ran on GPU. Every run we finished has its eval file in `results/evals/` and its log in `results/logs/`.

| Benchmark | Tasks run (of the suite) | Seeds finished | Length | Runs finished |
|---|---|---|---|---|
| Gym | all 5 | 0–9 for every task | 1M (paper) | 50 / 50 |
| DMC | 9 of 28: acrobot-swingup, cartpole-swingup, cheetah-run, finger-turn_hard, hopper-hop, humanoid-run, quadruped-run, reacher-hard, walker-run | 0–3 for every task, except acrobot-swingup (seed 0 only) | 500k (paper) | 33 / 280 |
| DMC-visual | 3 of 28: cartpole-swingup, cheetah-run, walker-run | cheetah-run and walker-run 0–2; cartpole-swingup 1–2 | 500k (paper) | 8 / 280 |
| Atari | 3 of 57: Breakout, Pong, Seaquest | 0–2 for every game | **1M** (paper: 2.5M) | 9 / 570 |

### Deviations from the paper's protocol

- **Atari was capped at 1M steps** instead of 2.5M, because of the Dec 7 deadline (about 30 GPU-hours per seed at full length). All Atari comparisons use the paper's scores at the same step. `compare_results.py` counts an Atari run as finished only at 2.5M, so the Atari plot legend shows "0 done".
- **Pong seed 0 is an earlier pilot run** that went to 1.4M steps. It is included, so Pong has 3 seeds.
- **Pong seed 2 restarted from step 0 once.** A chunk was killed (most likely by preemption) while it was writing a checkpoint. The script rejects partially written checkpoints, so the next chunk started fresh. Its eval file covers that single, continuous restarted run.
- **Fewer seeds than the paper** (10 per task) outside Gym: 1–4 per task for DMC, DMC-visual and Atari, as listed in the table above. Gym has all 10.

### Hardware

- Gym and DMC: CPU nodes, 8 cores and 32 GB per run.
- DMC-visual: NVIDIA L40S (46 GB) and RTX PRO 6000 Blackwell (96 GB). The ~21 GB pixel replay buffer stays on the GPU. That took about 50 GPU-hours for 8 runs.
- Atari: the same GPUs plus Quadro RTX 6000 (24 GB), about 74 GPU-hours for 8 runs, not counting the Pong seed 0 pilot.
- Python 3.11, torch 2.7.1+cu128 (the cu128 build runs on Blackwell GPUs), `PYTHONNOUSERSITE=1` for all jobs. The exact package versions are in `scripts/pip_freeze.txt`.

### Results for that subset

| Benchmark | Ours vs paper |
|---|---|
| Gym | TD3-normalized mean **1.48** [1.43, 1.53] vs 1.46 [1.41, 1.52] |
| DMC | reward/1000 mean **0.71** [0.71, 0.72] vs 0.72 [0.71, 0.73]; 8/8 tested tasks consistent |
| DMC-visual | reward/1000 mean **0.75** [0.73, 0.77] vs 0.75 [0.74, 0.77]; 3/3 consistent |
| Atari | at 1M steps: ratio to paper 0.91–0.98; 3/3 consistent |

Brackets are 95% bootstrap CIs, and the paper's numbers are over the same tasks. "Consistent" means no significant difference from the paper at the same step (Welch's t-test, α = 0.05). With only a few seeds this is a weak test: it shows no detectable difference, not proven equality. Per-task numbers are in `results/analysis/`.

### Analysis only

`results/evals/` is already populated, so the comparison runs anywhere with numpy, scipy and matplotlib:

```bash
python mrq_replication/scripts/compare_results.py   # reads results/evals, writes results/analysis
```

It writes three files per benchmark, following the paper's reporting (Sec. 5, App. C):
- `final_<bench>.csv`: the final-step score as mean [95% bootstrap CI] next to the paper's, plus normalized Mean, Median and IQM over tasks (App. B.3).
- `summary_<bench>.csv`: a Welch t-test of our seeds against the paper's, at the last step all our seeds reached.
- `curves_<bench>.png`: learning curves for ours and the paper's.
