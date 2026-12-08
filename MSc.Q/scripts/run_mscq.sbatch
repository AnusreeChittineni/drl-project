#!/bin/bash
# Slurm array job: one MSc.Q run per array task, read from a job list made by make_jobs.py.
#
# Submit from the MSc.Q directory:
#   python scripts/make_jobs.py --phases phase0 --out jobs/phase0.txt
#   sbatch --array=1-N%16 scripts/run_mscq.sbatch jobs/phase0.txt
#
# Each job-list line is a command tail ("main.py --config p0_mrq --env Mol-qed --seed 0"); this
# script appends the shared flags. Runs are resumable: a run that finds a checkpoint loads it, and
# a run whose results JSON is already complete exits immediately, so resubmitting a stale list is
# harmless.
#
# Resource notes for this workload, which is not shaped like MR.Q's:
#   * RDKit runs on the CPU and is a real share of the step time, so ask for several CPUs.
#   * The networks are small MLPs; any NVIDIA GPU is plenty and the job is often CPU-bound.
#   * Memory is modest because the buffer stores action *indices* rather than ~10^3-wide one-hots.
#
# Override on the command line as needed, e.g.
#   sbatch -p ice-gpu -q coc-ice -t 6:00:00 --array=1-48%12 scripts/run_mscq.sbatch jobs/phase0.txt
#SBATCH --job-name=mscq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail

JOB_LIST=${1:-jobs/jobs.txt}
# Run from an immutable snapshot of the code when one was passed (submit_all.sh makes one). A 485
# task array runs for hours; without this, editing a file in the repo mid-flight would silently
# change what later tasks execute, and the results would not be comparable to the earlier ones.
REPO=${CODE:-${SLURM_SUBMIT_DIR}}
ENV_PREFIX=${ENV_PREFIX:-$HOME/scratch/envs/mscq}
OUT_ROOT=${OUT_ROOT:-$HOME/scratch/mscq}          # scratch: big and fast, but purged
RESULTS_COPY=${RESULTS_COPY:-$HOME/mscq_results}  # small JSON/CSV mirrored to home
ORACLE_BUDGET=${ORACLE_BUDGET:-10000}
TOTAL_STEPS=${TOTAL_STEPS:-200000}
SAVE_FREQ=${SAVE_FREQ:-20000}
EVAL_FREQ=${EVAL_FREQ:-10000}
DEVICE=${DEVICE:-cuda}
MARGIN=${MARGIN:-900}                             # stop and requeue this many seconds before the limit

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$REPO/$JOB_LIST" | tr -d '\r')
if [[ -z $LINE ]]; then
    echo "No job on line ${SLURM_ARRAY_TASK_ID} of $JOB_LIST"; exit 1
fi
SCRIPT=${LINE%% *}
ARGS=${LINE#* }
echo "Task ${SLURM_ARRAY_TASK_ID}: $SCRIPT $ARGS"
echo "Host $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

unset CONDA_SHLVL CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate "$ENV_PREFIX"

# Fail loudly rather than silently training on CPU when an NVIDIA GPU was requested. ice-gpu has
# AMD MI210/R9700 nodes that CUDA torch cannot use.
if [[ $DEVICE == cuda ]] && ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "NO CUDA on $(hostname) (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
    nvidia-smi -L || true
    echo "Request an NVIDIA type, e.g. --gres=gpu:rtx_6000:1 (see: sinfo -p ice-gpu -o '%G' | sort -u)"
    exit 1
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p "$OUT_ROOT"/{results,logs,checkpoint,pretrained,offline} "$RESULTS_COPY"/{results,logs}
mkdir -p "$REPO/slurm_logs"

cd "$REPO"

COMMON=(--device "$DEVICE"
        --results_folder "$OUT_ROOT/results"
        --log_folder "$OUT_ROOT/logs")

case $SCRIPT in
  main.py)
    COMMON+=(--oracle_budget "$ORACLE_BUDGET" --total_timesteps "$TOTAL_STEPS"
             --eval_freq "$EVAL_FREQ"
             --save_folder "$OUT_ROOT/checkpoint" --save_experiment --save_freq "$SAVE_FREQ"
             --load_experiment)
    ;;
  baselines.py)
    COMMON+=(--oracle_budget "$ORACLE_BUDGET")
    ;;
  make_offline.py)
    # Dataset builders are CPU-only (RDKit plus the oracles) and write into scratch. The dataset's
    # oracle cost is the budget the phase-6 agent is charged, so it uses the same ORACLE_BUDGET.
    ARGS=${ARGS//.\/offline/$OUT_ROOT\/offline}
    COMMON=(--oracle_budget "$ORACLE_BUDGET" --log_folder "$OUT_ROOT/logs")
    ;;
  pretrain.py)
    # Takes --out/--cache from the job line; keep them inside scratch.
    ARGS=${ARGS//.\/pretrained\//$OUT_ROOT/pretrained/}
    COMMON=(--device "$DEVICE" --log_folder "$OUT_ROOT/logs")
    ;;
  diagnostics.py)
    # No --device argument: diagnostics is CPU-only measurement, and passing one would abort it.
    ARGS=${ARGS//.\/results\//$OUT_ROOT/results/}
    COMMON=(--log_folder "$OUT_ROOT/logs")
    ;;
  *)
    echo "Unexpected script: $SCRIPT"; exit 1 ;;
esac

# Rewrite any remaining in-repo relative paths in the job line to scratch.
ARGS=${ARGS//.\/offline\//$OUT_ROOT/offline/}
ARGS=${ARGS//.\/pretrained\//$OUT_ROOT/pretrained/}

# Mirror the small result files to $HOME every 10 minutes so progress survives a scratch purge.
( while sleep 600; do
    cp -f "$OUT_ROOT"/results/*.json "$RESULTS_COPY/results/" 2>/dev/null || true
    cp -f "$OUT_ROOT"/results/*.csv  "$RESULTS_COPY/results/" 2>/dev/null || true
  done ) &
SYNC_PID=$!

# Seconds remaining before Slurm kills this job.
time_left() {
    if [[ -n ${SLURM_JOB_END_TIME:-} ]]; then echo $(( SLURM_JOB_END_TIME - $(date +%s) )); return; fi
    local t=""
    for i in 1 2 3 4 5; do
        t=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null) && [[ $t =~ ^[0-9:-]+$ ]] && break
        t=""; sleep 20
    done
    [[ -z $t ]] && { echo 3600; return; }
    local d=0 h=0 m=0 sec=0
    [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
    IFS=: read -r -a p <<< "$t"
    case ${#p[@]} in
        3) h=${p[0]}; m=${p[1]}; sec=${p[2]} ;;
        2) m=${p[0]}; sec=${p[1]} ;;
        *) sec=${p[0]} ;;
    esac
    echo $(( 10#$d*86400 + 10#$h*3600 + 10#$m*60 + 10#$sec ))
}

python "$SCRIPT" $ARGS "${COMMON[@]}" &
PY_PID=$!

# Near the time limit, stop the run and requeue the task. main.py checkpoints every SAVE_FREQ
# steps, so a requeued task resumes rather than restarting; the other scripts simply rerun.
( set +e; LEFT=$(time_left)
  sleep $(( LEFT > MARGIN ? LEFT - MARGIN : 0 ))
  if kill -0 $PY_PID 2>/dev/null; then
      echo "Within ${MARGIN}s of the limit: stopping and requeueing"
      touch "$OUT_ROOT/.requeue_${SLURM_JOB_ID}"
      kill -TERM $PY_PID
  fi ) &
WATCH_PID=$!

set +e
wait $PY_PID
STATUS=$?
set -e
kill $WATCH_PID $SYNC_PID 2>/dev/null || true

cp -f "$OUT_ROOT"/results/*.json "$RESULTS_COPY/results/" 2>/dev/null || true
cp -f "$OUT_ROOT"/results/*.csv  "$RESULTS_COPY/results/" 2>/dev/null || true
cp -f "$OUT_ROOT"/logs/*.txt     "$RESULTS_COPY/logs/"    2>/dev/null || true

if [[ -f "$OUT_ROOT/.requeue_${SLURM_JOB_ID}" ]]; then
    rm -f "$OUT_ROOT/.requeue_${SLURM_JOB_ID}"
    echo "Requeueing task ${SLURM_ARRAY_TASK_ID} to continue from its checkpoint"
    scontrol requeue "$SLURM_JOB_ID" && exit 0
    echo "Requeue failed; rebuild the list with --skip_done and resubmit"; exit 1
fi

if [[ $STATUS -eq 0 && $SCRIPT == main.py ]]; then
    # Checkpoints include the replay buffer only when --save_buffer is set, but the model files are
    # still tens of MB per run; drop them once the results JSON is written.
    NAME=$(python - "$ARGS" <<'EOF'
import sys, shlex
a = shlex.split(sys.argv[1]); d = {}
for i, tok in enumerate(a):
    if tok.startswith('--') and i + 1 < len(a) and not a[i+1].startswith('--'):
        d[tok[2:]] = a[i+1]
print(f"MSCQ+{d.get('config','custom')}+{d.get('env','')}+{d.get('seed','0')}")
EOF
)
    echo "Finished $NAME; removing checkpoint"
    rm -rf -- "$OUT_ROOT/checkpoint/$NAME"
fi
exit $STATUS
