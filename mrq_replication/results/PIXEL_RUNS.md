# MR.Q pixel replication: DMC-visual and Atari (PACE ICE)

These are the pixel-based replication runs from `archive/job_lists/todo_pixel.txt` (now folded into `jobs/dmc-visual.txt` and `jobs/atari.txt`). They were run on Georgia Tech PACE ICE on Dec 3–4, 2026, with the unmodified MR.Q code in `MRQ-modified/` and the paper's default hyperparameters.

| Benchmark | Runs | Length | Status |
|---|---|---|---|
| DMC-visual (cartpole-swingup, cheetah-run, walker-run) | 8 | 500k steps (paper default) | all finished |
| Atari (Breakout, Pong, Seaquest) | 8 | **1M steps** (paper: 2.5M) | all finished |

Seed 0 for cartpole-swingup and Pong is not in this batch, because it was not on the todo list. An earlier pilot run of Pong seed 0 (1.4M steps) is also in `evals/`, so the merged analysis has 3 Pong seeds.

## Results (`analysis/`)
These tables were produced by `python mrq_replication/scripts/compare_results.py`, which now covers all benchmarks in one pass. The tables below are from this batch alone; the numbers in `analysis/` now include the Pong seed-0 pilot (Pong at 500k: 10.6 vs the paper's 11.3, p = 0.87). The comparison is against the paper's per-seed results in `MRQ-modified/MRQ-OG/results/`.

**DMC-visual, at 500k steps:** mean with 95% bootstrap CI

| Task | Ours | Paper |
|---|---|---|
| cartpole-swingup (2 seeds) | 836 [794, 879] | 868 [861, 875] |
| cheetah-run (3 seeds) | 747 [722, 773] | 776 [752, 805] |
| walker-run (3 seeds) | 673 [655, 705] | 616 [573, 656] |
| Mean (reward/1000) | 0.75 [0.73, 0.77] | 0.75 [0.74, 0.77] |

**Atari, compared at the step all our seeds reached:**

| Game | Step | Ours | Paper | Welch p |
|---|---|---|---|---|
| Breakout | 1M | 23.8 | 25.6 | 0.86 |
| Seaquest | 1M | 2421 | 2660 | 0.66 |
| Pong | 1M | 12.9 | 15.0 | 0.10 |

None of the six tasks differ significantly from the paper (Welch t-test, α = 0.05). With 2–3 seeds this is a weak test: it shows no detectable difference, not proven equality. Plots: `analysis/curves_dmc-visual.png` and `analysis/curves_atari.png`. The script counts an Atari run as finished only at 2.5M, so the Atari plot legend shows "0 done".

## Hardware and environment
- Slurm array jobs 7517940 (DMC-visual) and 7517941 (Atari), in 4-hour chunks: about 50 GPU-hours for DMC-visual (16 chunks) and about 74 GPU-hours for Atari (26 chunks).
- GPUs: NVIDIA L40S (46 GB), RTX PRO 6000 Blackwell (96 GB) and Quadro RTX 6000 (24 GB, Atari only).
- Python 3.11.18, torch 2.7.1+cu128. The full package list is `../scripts/pip_freeze.txt`.
- The job lists submitted are in `../archive/job_lists/todo_pixel*.txt`.

Raw MR.Q outputs are in `evals/` (one return per eval: every 5k steps for DMC-visual, every 100k for Atari) and `logs/` (full training logs), alongside the Gym and DMC runs.

## How it was run (reproducibility)
1. **Environment.** Built in scratch on a login node:
   ```bash
   conda create -y -p ~/scratch/conda_envs/mrq python=3.11
   ~/scratch/conda_envs/mrq/bin/pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
   ~/scratch/conda_envs/mrq/bin/pip install "numpy>=2" "gymnasium[mujoco]>=1.0" "ale_py>=0.10.1" "dm_control>=1.0.25" imageio opencv-python-headless
   ```
   The cu128 build is used so it runs on Blackwell GPUs. `PYTHONNOUSERSITE=1` was set for all jobs.
2. **Job lists.** `archive/job_lists/todo_pixel.txt` is split into `todo_pixel_dmc.txt` and `todo_pixel_atari.txt`. Today `ATARI_STEPS=1000000 bash mrq_replication/run_all.sh dmc-visual atari` does steps 1–3 with the same settings, over the full suite in `jobs/` (trim those lists to run only these tasks).
3. **Submission.** Run from the repo root, using `scripts/pace/run_mrq.sbatch` (now `mrq_replication/scripts/run_mrq.sbatch`). Each job runs in 4-hour chunks, then checkpoints and requeues itself; 8 concurrent 4-hour jobs fit the ICE limit of 32 concurrent GPU-hours per user.
   ```bash
   export ENV_PREFIX=~/scratch/conda_envs/mrq OUT_ROOT=~/scratch/mrq RESULTS_COPY=~/scratch/mrq_results PYTHONNOUSERSITE=1
   PARTS=coc-gpu,ice-gpu,ice-bw-gpu
   BIG='A40|L40S|A100-40GB|A100-80GB|HX00|gpu-rtxpro-blackwell'   # >=40 GB: the DMC-visual pixel buffer (~21 GB) is kept on the GPU
   sbatch -p $PARTS --job-name=mrq-dmc --gres=gpu:1 -C "$BIG" --cpus-per-task=4 --mem=64G -t 4:00:00 \
     --array=1-8%8 --export=ALL,SAVE_FREQ=15000,MARGIN=2400 scripts/pace/run_mrq.sbatch jobs/todo_pixel_dmc.txt
   sbatch -p $PARTS --job-name=mrq-atari --gres=gpu:1 -C "RTX6000|$BIG" --cpus-per-task=4 --mem=64G -t 4:00:00 \
     --array=1-8%8 --export=ALL,TOTAL_STEPS=1000000 scripts/pace/run_mrq.sbatch jobs/todo_pixel_atari.txt
   ```

## Deviations and notes
- **Atari was capped at 1M steps** instead of 2.5M, because of the Dec 7 deadline (about 30 GPU-hours per seed at full length). Comparisons use the paper's scores at the same step.
- **Pong seed 2 restarted from step 0 once.** On Dec 4 at 07:11 a chunk was killed after 35 minutes (signal 15, most likely preemption) while it was writing a checkpoint. The script rejects partially written checkpoints, so the next chunk started fresh. Its eval file covers that single, continuous restarted run.
- **One DMC chunk ended with batch exit 1:0** (task 8, first chunk) during its requeue. It resumed from its checkpoint and finished all 500k steps.
- **Repo layout changed since these runs.** `scripts/pace/*` and `scripts/compare_results.py` moved to `mrq_replication/scripts/`, and `results/pixel_replication/` merged into `mrq_replication/results/`. The commands above use the paths from the time of the runs.
