#!/bin/bash
# Slurm array job where each task runs a *chunk* of consecutive runs from a job list.
#
# Why chunks rather than one task per run: this account's QOS allows 50 submitted array tasks
# (MaxSubmitJobsPU=50), and the experiment programme is 485 runs. One task per run cannot be
# submitted at all. A task that walks 14 runs turns 474 runs into 34 tasks, fits the cap in a
# single submission, and amortizes conda activation and the fragment-library build across runs.
#
#   sbatch --array=1-34%12 --export=ALL,CHUNK=14 scripts/run_chunk.sbatch jobs/main.txt
#
# Task N handles lines [(N-1)*CHUNK + 1 .. N*CHUNK]. Before each run the task checks the clock and
# requeues itself if there is not enough time left for another one, so a run is never started and
# then killed halfway. Runs whose results JSON is already complete are skipped, which makes both
# the requeue path and a plain resubmission safe and idempotent.
#SBATCH --job-name=mscq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue

set -uo pipefail

JOB_LIST_ARG=${1:-jobs/main.txt}
REPO=${CODE:-${SLURM_SUBMIT_DIR}}
ENV_PREFIX=${ENV_PREFIX:-$HOME/scratch/envs/mscq}
OUT_ROOT=${OUT_ROOT:-$HOME/scratch/mscq}
RESULTS_COPY=${RESULTS_COPY:-$HOME/mscq_results}
ORACLE_BUDGET=${ORACLE_BUDGET:-10000}
TOTAL_STEPS=${TOTAL_STEPS:-200000}
EVAL_FREQ=${EVAL_FREQ:-10000}
SAVE_FREQ=${SAVE_FREQ:-20000}
DEVICE=${DEVICE:-cuda}
CHUNK=${CHUNK:-10}
# Don't start another run with less than this many seconds left. Measured, not guessed: over 310
# completed runs the median was 4711s (78.5 min), p90 5456s, max 6384s. The old 3000s (50 min)
# threshold was well under the median, so the guard cheerfully started a run it could not finish
# and the task died at the wall -- 13 TIMEOUTs and 30 requeues in the first pass. 6600s sits above
# the observed maximum, so a started run finishes.
MIN_SLOT=${MIN_SLOT:-6600}
# CHUNK must also fit the walltime, which is a separate constraint from the QOS task cap. At the
# median above, 10 runs need ~13.1h and 14 runs need ~18.3h; the first pass asked for 14 in an 8h
# wall, so no task could ever finish more than ~6 of them.

# The job list lives in the snapshot when one was made, so a mid-flight edit cannot change it.
JOB_LIST="$REPO/$JOB_LIST_ARG"
[[ -f $JOB_LIST ]] || JOB_LIST="${SLURM_SUBMIT_DIR}/$JOB_LIST_ARG"

FIRST=$(( (SLURM_ARRAY_TASK_ID - 1) * CHUNK + 1 ))
LAST=$(( SLURM_ARRAY_TASK_ID * CHUNK ))
N_LINES=$(grep -c '[^[:space:]]' "$JOB_LIST")
(( LAST > N_LINES )) && LAST=$N_LINES

echo "=============================================================="
echo "Task ${SLURM_ARRAY_TASK_ID}: lines ${FIRST}..${LAST} of ${N_LINES} in ${JOB_LIST}"
echo "Host $(hostname)  $(date)  restart=${SLURM_RESTART_COUNT:-0}"
echo "Code: $REPO"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "=============================================================="

if (( FIRST > N_LINES )); then
    echo "Nothing to do for this task."; exit 0
fi

unset CONDA_SHLVL CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate "$ENV_PREFIX"

if [[ $DEVICE == cuda ]] && ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "NO CUDA on $(hostname) (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
    nvidia-smi -L || true
    echo "Land on NVIDIA hardware with --gres=gpu:1 --constraint=nvidia-gpu (not a GPU model)"
    exit 1
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
mkdir -p "$OUT_ROOT"/{results,logs,checkpoint,pretrained,offline} "$RESULTS_COPY"/{results,logs}
mkdir -p "${SLURM_SUBMIT_DIR}/slurm_logs"
cd "$REPO"

time_left() {
    if [[ -n ${SLURM_JOB_END_TIME:-} ]]; then echo $(( SLURM_JOB_END_TIME - $(date +%s) )); return; fi
    local t=""
    for i in 1 2 3; do
        t=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null) && [[ $t =~ ^[0-9:-]+$ ]] && break
        t=""; sleep 15
    done
    [[ -z $t ]] && { echo 7200; return; }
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

sync_results() {
    cp -f "$OUT_ROOT"/results/*.json "$RESULTS_COPY/results/" 2>/dev/null
    cp -f "$OUT_ROOT"/results/*.csv  "$RESULTS_COPY/results/" 2>/dev/null
    cp -f "$OUT_ROOT"/logs/*.txt     "$RESULTS_COPY/logs/"    2>/dev/null
    return 0
}

# Name the results file a job line will produce, so finished runs can be skipped.
project_name() {
    python - "$1" <<'EOF'
import shlex, sys
a = shlex.split(sys.argv[1])
script = a[0] if a else ''
d = {}
for i, tok in enumerate(a):
    if tok.startswith('--') and i + 1 < len(a) and not a[i + 1].startswith('--'):
        d[tok[2:]] = a[i + 1]
if script == 'baselines.py':
    print(f"BASE+{d.get('baseline','')}+{d.get('env','')}+{d.get('seed','0')}")
elif script == 'main.py':
    print(f"MSCQ+{d.get('config','custom')}+{d.get('env','')}+{d.get('seed','0')}")
else:
    print('')
EOF
}

N_RUN=0; N_SKIP=0; N_FAIL=0
for (( LINE = FIRST; LINE <= LAST; LINE++ )); do
    RAW=$(sed -n "${LINE}p" "$JOB_LIST" | tr -d '\r')
    [[ -z ${RAW// /} ]] && continue
    SCRIPT=${RAW%% *}
    ARGS=${RAW#* }

    NAME=$(project_name "$RAW")
    if [[ -n $NAME ]] && python scripts/is_done.py "$OUT_ROOT/results/$NAME.json"; then
        echo "[line $LINE] SKIP (already complete): $NAME"
        N_SKIP=$((N_SKIP + 1))
        continue
    fi

    LEFT=$(time_left)
    if (( LEFT < MIN_SLOT )); then
        echo "[line $LINE] ${LEFT}s left, below MIN_SLOT=${MIN_SLOT}: requeueing this task"
        sync_results
        scontrol requeue "$SLURM_JOB_ID" && exit 0
        echo "requeue failed; rebuild with --skip_done and resubmit"; exit 1
    fi

    # Paths in the job lines are repo-relative; point them at scratch.
    A=$ARGS
    A=${A//.\/pretrained\//$OUT_ROOT/pretrained/}
    A=${A//.\/offline\//$OUT_ROOT/offline/}
    A=${A//.\/offline/$OUT_ROOT\/offline}
    A=${A//.\/results\//$OUT_ROOT/results/}

    case $SCRIPT in
      main.py)
        EXTRA=(--device "$DEVICE" --results_folder "$OUT_ROOT/results"
               --log_folder "$OUT_ROOT/logs" --oracle_budget "$ORACLE_BUDGET"
               --total_timesteps "$TOTAL_STEPS" --eval_freq "$EVAL_FREQ"
               --save_folder "$OUT_ROOT/checkpoint" --save_experiment --save_freq "$SAVE_FREQ"
               --load_experiment) ;;
      baselines.py)
        EXTRA=(--device "$DEVICE" --results_folder "$OUT_ROOT/results"
               --log_folder "$OUT_ROOT/logs" --oracle_budget "$ORACLE_BUDGET") ;;
      pretrain.py)
        EXTRA=(--device "$DEVICE" --log_folder "$OUT_ROOT/logs") ;;
      diagnostics.py)
        EXTRA=(--log_folder "$OUT_ROOT/logs") ;;        # no --device argument
      make_offline.py)
        EXTRA=(--log_folder "$OUT_ROOT/logs") ;;        # CPU only
      *)
        echo "[line $LINE] unexpected script: $SCRIPT"; N_FAIL=$((N_FAIL + 1)); continue ;;
    esac

    echo "--------------------------------------------------------------"
    echo "[line $LINE] $SCRIPT $A  (${LEFT}s left)"
    T0=$SECONDS
    # shellcheck disable=SC2086
    if python "$SCRIPT" $A "${EXTRA[@]}"; then
        echo "[line $LINE] OK in $((SECONDS - T0))s"
        N_RUN=$((N_RUN + 1))
        if [[ -n $NAME ]]; then rm -rf -- "$OUT_ROOT/checkpoint/$NAME"; fi
    else
        echo "[line $LINE] FAILED after $((SECONDS - T0))s"
        N_FAIL=$((N_FAIL + 1))
    fi
    sync_results
done

sync_results
echo "=============================================================="
echo "Task ${SLURM_ARRAY_TASK_ID} done: ran $N_RUN, skipped $N_SKIP, failed $N_FAIL"
echo "=============================================================="
exit $(( N_FAIL > 0 ? 1 : 0 ))
