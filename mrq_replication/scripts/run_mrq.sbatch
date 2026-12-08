#!/bin/bash
# Slurm array job: one MR.Q run (env, seed) per array task, read from a job list.
# Normally submitted by mrq_replication/run_all.sh. By hand, from the repo root:
#   sbatch --array=1-N%8 mrq_replication/scripts/run_mrq.sbatch mrq_replication/jobs/gym.txt
# Resumable: if a valid checkpoint exists it is loaded. Finished runs are skipped and their checkpoint deleted.
#
# Chunked runs: coc-ice caps the GPU-minutes *booked* by a user's running jobs (gres/gpu=1920), so short
# time limits let more jobs run at once. Near the time limit (MARGIN seconds before it) this script waits
# for the next checkpoint to finish, stops the run, and requeues the same array task, which resumes.
# If that ever misses, the task ends as TIMEOUT: rebuild the list with make_jobs.py --skip_done and resubmit.
#
# Partition/QOS/time are cluster-specific; override on the command line, e.g.
#   sbatch -p ice-gpu -q coc-ice -t 8:00:00 --array=... mrq_replication/scripts/run_mrq.sbatch mrq_replication/jobs/gym.txt
# Atari (1M-frame pixel buffer) needs more memory: add --mem=64G.
# Shorter runs than the paper: sbatch --export=ALL,TOTAL_STEPS=500000 ... (evals still line up with the paper's).
#SBATCH --job-name=mrq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx_6000:1   # NVIDIA only: ice-gpu also has AMD MI210 nodes, which CUDA torch can't use
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail

JOB_LIST=${1:-jobs.txt}
REPO=${SLURM_SUBMIT_DIR}
[[ $JOB_LIST == /* ]] || JOB_LIST=$REPO/$JOB_LIST   # absolute, or relative to the repo root
ENV_PREFIX=${ENV_PREFIX:-$HOME/scratch/envs/mrq}   # same path used in setup_env.sh
OUT_ROOT=${OUT_ROOT:-$HOME/scratch/mrq}            # scratch: big + fast, but purged; copy evals out
TOTAL_STEPS=${TOTAL_STEPS:--1}                     # -1 = paper default for the benchmark
RESULTS_COPY=${RESULTS_COPY:-$HOME/mrq_results}    # small eval/log files mirrored to home (not purged)
SAVE_FREQ=${SAVE_FREQ:-25000}                      # checkpoint every N steps (~10 min of Gym training)
MARGIN=${MARGIN:-1800}                             # start waiting for a checkpoint this many s before the limit
DEVICE=${DEVICE:-cuda}                             # cpu: CPU partitions (much slower; use a separate OUT_ROOT)

read -r ENV SEED < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$JOB_LIST" | tr -d '\r')
NAME="MRQ+${ENV}+${SEED}"
echo "Task ${SLURM_ARRAY_TASK_ID}: ${ENV} seed ${SEED} on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

unset CONDA_SHLVL CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate "$ENV_PREFIX"

# Fail fast without an NVIDIA GPU (e.g. an AMD MI210 node) instead of silently training on CPU.
if [[ $DEVICE == cuda ]] && ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "NO CUDA: host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset} restart=${SLURM_RESTART_COUNT:-0}"
    nvidia-smi -L || true
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); torch.cuda.init()" 2>&1 | tail -n 2
    echo "Request an NVIDIA GPU type, e.g. --gres=gpu:rtx_6000:1 (see: sinfo -p ice-gpu -o '%G' | sort -u)"
    exit 1
fi

# Skip runs that already finished (e.g. a resubmitted list that wasn't regenerated).
if python "$REPO/mrq_replication/scripts/make_jobs.py" --envs "$ENV" --seeds $((SEED + 1)) \
        --skip_done "$OUT_ROOT/evals" --total_timesteps "$TOTAL_STEPS" --out "/tmp/mrq_check_$$.txt" >/dev/null \
        && ! grep -q "^$ENV $SEED$" "/tmp/mrq_check_$$.txt"; then
    echo "Already finished: $NAME"; rm -f "/tmp/mrq_check_$$.txt"; exit 0
fi
rm -f "/tmp/mrq_check_$$.txt"


export PYTHONNOUSERSITE=1      # ignore ~/.local packages
export MUJOCO_GL=egl          # headless rendering for Dmc-visual (try osmesa if egl fails)
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p "$OUT_ROOT"/{evals,logs,checkpoint} "$RESULTS_COPY"/{evals,logs}
CKPT="$OUT_ROOT/checkpoint/$NAME"

# save_experiment writes exp_var.npy first and the replay buffer last. A save interrupted midway leaves
# exp_var.npy newer than buffer_var.npy, so reject only that case (a fast save can give both the same mtime).
RESUME=--no-load_experiment
if [[ -f "$CKPT/buffer_var.npy" && -f "$CKPT/exp_var.npy" && ! "$CKPT/exp_var.npy" -nt "$CKPT/buffer_var.npy" ]]; then
    RESUME=--load_experiment
    echo "Resuming from checkpoint $CKPT"
fi

# Mirror eval/log files to the repo every 10 min so progress survives scratch purges.
( while sleep 600; do
    cp -f "$OUT_ROOT/evals/$NAME.txt" "$RESULTS_COPY/evals/" 2>/dev/null || true
  done ) &
SYNC_PID=$!

# Seconds left before Slurm kills this job. Prefer SLURM_JOB_END_TIME; otherwise parse squeue %L
# ([D-]HH:MM:SS, MM:SS or SS), retrying because squeue can fail transiently when the controller is busy.
time_left() {
    if [[ -n ${SLURM_JOB_END_TIME:-} ]]; then echo $(( SLURM_JOB_END_TIME - $(date +%s) )); return; fi
    local t="" d=0 h=0 m=0 sec=0 i
    for i in 1 2 3 4 5 6 7 8 9 10; do
        t=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null) && [[ $t =~ ^[0-9:-]+$ ]] && break
        t=""; sleep 30
    done
    [[ -z $t ]] && { echo 3600; return; }   # could not ask Slurm: assume an hour left
    [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
    IFS=: read -r -a p <<< "$t"
    case ${#p[@]} in
        3) h=${p[0]}; m=${p[1]}; sec=${p[2]} ;;
        2) m=${p[0]}; sec=${p[1]} ;;
        *) sec=${p[0]} ;;
    esac
    echo $(( 10#$d*86400 + 10#$h*3600 + 10#$m*60 + 10#$sec ))
}

cd "$REPO/MRQ-modified"
rm -f "$CKPT.stopped"
python main.py \
    --env "$ENV" --seed "$SEED" --device "$DEVICE" --total_timesteps "$TOTAL_STEPS" \
    --eval_folder "$OUT_ROOT/evals" \
    --log_folder "$OUT_ROOT/logs" \
    --save_folder "$OUT_ROOT/checkpoint" \
    --save_experiment --save_freq "$SAVE_FREQ" \
    $RESUME &
PY_PID=$!

# Watcher: once within MARGIN of the limit, stop python right after the next checkpoint completes
# (buffer_var.npy is the last file a checkpoint writes), so no training is lost.
( set +e; LEFT=$(time_left); echo "Watcher: ${LEFT}s left, will stop after a checkpoint in the last ${MARGIN}s"; sleep $(( LEFT > MARGIN ? LEFT - MARGIN : 0 ))
  ref=$(stat -c %Y "$CKPT/buffer_var.npy" 2>/dev/null || echo 0)
  while kill -0 $PY_PID 2>/dev/null; do
      now=$(stat -c %Y "$CKPT/buffer_var.npy" 2>/dev/null || echo 0)
      if (( now > ref )); then
          sleep 20; touch "$CKPT.stopped"; kill $PY_PID; break
      fi
      sleep 10
  done ) &
WATCH_PID=$!

set +e
wait $PY_PID
STATUS=$?
set -e
kill $WATCH_PID 2>/dev/null || true

kill $SYNC_PID 2>/dev/null || true
cp -f "$OUT_ROOT/evals/$NAME.txt" "$RESULTS_COPY/evals/" 2>/dev/null || true
cp -f "$OUT_ROOT/logs/$NAME.txt" "$RESULTS_COPY/logs/" 2>/dev/null || true

if [[ -f "$CKPT.stopped" ]]; then
    rm -f "$CKPT.stopped"
    echo "Stopped after checkpoint at $(date); requeueing to continue"
    scontrol requeue "$SLURM_JOB_ID" && exit 0
    echo "Requeue failed; resubmit with make_jobs.py --skip_done"; exit 1
fi

# Free scratch space once the run is complete (Atari checkpoints are several GB each).
if [[ $STATUS -eq 0 ]]; then
    echo "Finished $NAME; removing checkpoint"
    rm -rf -- "$CKPT" "$OUT_ROOT/checkpoint/$NAME.txt"
fi
exit $STATUS
