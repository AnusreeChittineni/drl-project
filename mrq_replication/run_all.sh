#!/bin/bash
# One command for the whole MR.Q replication. Run it from anywhere inside the repo.
#
#   bash mrq_replication/run_all.sh                # Slurm: set up env, submit every unfinished run, then analyze
#   bash mrq_replication/run_all.sh gym dmc        # only some benchmarks (gym dmc dmc-visual atari)
#   bash mrq_replication/run_all.sh --local gym    # no Slurm: run sequentially on this machine, then analyze
#   bash mrq_replication/run_all.sh --analyze      # only collect finished evals and redo the comparison
#
# What runs is fixed by one file per benchmark: mrq_replication/jobs/{gym,dmc,dmc-visual,atari}.txt,
# one "env seed" per line. They hold the paper's full suite (every task, seeds 0-9). To run less, pass
# fewer benchmarks or delete lines; mrq_replication/README.md lists where our own replication stopped.
#
# It is idempotent: runs that already finished (full eval file in $OUT_ROOT/evals) are skipped, so after
# timeouts or preemptions just run the same command again. On Slurm, a last CPU job waits for every array
# (--dependency=afterany) and then copies the evals/logs into mrq_replication/results and runs the comparison.
#
# Settings (environment variables):
#   STATE_DEVICE=cpu    cpu or cuda for Gym/DMC (proprioceptive); cpu submits to $CPU_PARTITION without a GPU
#   ATARI_STEPS=-1      Atari run length; -1 = paper length (2.5M). Our Atari runs used 1000000 (see README, "Deviations").
#   GPU_PARTITION=coc-gpu,ice-gpu,ice-bw-gpu   CPU_PARTITION=ice-cpu   QOS= (e.g. coc-ice)
#   MAX_CONCURRENT=8    array tasks running at once per benchmark (ICE caps booked GPU-hours; extra tasks just pend)
#   CHUNK=4:00:00       Slurm time limit per chunk; runs checkpoint and requeue themselves (see run_mrq.sbatch)
#   ENV_PREFIX=~/scratch/envs/mrq   OUT_ROOT=~/scratch/mrq   RESULTS_COPY=~/mrq_results
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
cd "$REPO"   # run_mrq.sbatch resolves paths from the submit dir (repo root)

MODE=slurm
BENCHES=()
for a in "$@"; do
    case $a in
        --local) MODE=local ;;
        --analyze) MODE=analyze ;;
        gym|dmc|dmc-visual|atari) BENCHES+=("$a") ;;
        -h|--help) sed -n "2,23p" "$HERE/run_all.sh"; exit 0 ;;
        *) echo "Unknown argument: $a (try --help)"; exit 1 ;;
    esac
done
[[ ${#BENCHES[@]} -eq 0 ]] && BENCHES=(gym dmc dmc-visual atari)

ATARI_STEPS=${ATARI_STEPS:--1}
STATE_DEVICE=${STATE_DEVICE:-cpu}
GPU_PARTITION=${GPU_PARTITION:-coc-gpu,ice-gpu,ice-bw-gpu}
CPU_PARTITION=${CPU_PARTITION:-ice-cpu}
QOS=${QOS:-}
MAX_CONCURRENT=${MAX_CONCURRENT:-8}
CHUNK=${CHUNK:-4:00:00}
export ENV_PREFIX=${ENV_PREFIX:-$HOME/scratch/envs/mrq}
export OUT_ROOT=${OUT_ROOT:-$HOME/scratch/mrq}
export RESULTS_COPY=${RESULTS_COPY:-$HOME/mrq_results}
export PYTHONNOUSERSITE=1

RESULTS=$HERE/results
JOBS=$HERE/jobs
# GPUs with >= 40 GB: DMC-visual keeps its ~21 GB pixel replay buffer on the GPU.
BIG_GPUS='A40|L40S|A100-40GB|A100-80GB|HX00|gpu-rtxpro-blackwell'

steps_for() { [[ $1 == atari ]] && echo "$ATARI_STEPS" || echo -1; }

# Copy finished evals/logs from scratch into the repo and compare against the paper.
analyze() {
    mkdir -p "$RESULTS"/{evals,logs,analysis}
    for d in evals logs; do
        for src in "$RESULTS_COPY/$d" "$OUT_ROOT/$d"; do   # scratch last: it is the most up to date
            [[ -d $src ]] && cp -f "$src"/MRQ+*.txt "$RESULTS/$d/" 2>/dev/null || true
        done
    done
    python "$HERE/scripts/compare_results.py" --evals "$RESULTS/evals" --out "$RESULTS/analysis"
    echo "Results: $RESULTS/analysis (final_*.csv, summary_*.csv, curves_*.png)"
}

activate_env() {
    set +u   # /etc/profile and conda's activate scripts reference unset variables
    type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true   # batch shells may lack `module`
    type module >/dev/null 2>&1 && { module load anaconda3 2>/dev/null || true; }
    eval "$(conda shell.bash hook)"
    conda activate "$ENV_PREFIX"
    set -u
}

if [[ $MODE == analyze ]]; then
    [[ -d $ENV_PREFIX ]] && activate_env
    analyze; exit 0
fi

if [[ $MODE == slurm ]] && ! command -v sbatch >/dev/null; then
    echo "sbatch not found: run this on the cluster login node, or use --local"; exit 1
fi

# 1. Environment (one time).
if [[ ! -d $ENV_PREFIX ]]; then
    echo "== Creating conda env at $ENV_PREFIX"
    bash "$HERE/scripts/setup_env.sh"
fi
activate_env

# 2. To-do lists: the runs in jobs/<bench>.txt that have not finished yet. They are written to
#    $OUT_ROOT/todo/, so the committed lists never change.
declare -A LIST
mkdir -p "$OUT_ROOT/todo"
for b in "${BENCHES[@]}"; do
    LIST[$b]=$OUT_ROOT/todo/$b.txt
    python "$HERE/scripts/make_jobs.py" --from_list "$JOBS/$b.txt" --skip_done "$OUT_ROOT/evals" \
        --total_timesteps "$(steps_for "$b")" --out "${LIST[$b]}" | sed -n 1p
done

# 3a. Local: run everything here, one after another.
if [[ $MODE == local ]]; then
    export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
    DEVICE=$(python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")
    mkdir -p "$OUT_ROOT"/{evals,logs,checkpoint}
    for b in "${BENCHES[@]}"; do
        while read -r ENV SEED; do
            [[ -z ${ENV:-} ]] && continue
            echo "== $ENV seed $SEED ($DEVICE)"
            (cd "$REPO/MRQ-modified" && python main.py --env "$ENV" --seed "$SEED" --device "$DEVICE" \
                --total_timesteps "$(steps_for "$b")" --eval_folder "$OUT_ROOT/evals" \
                --log_folder "$OUT_ROOT/logs" --save_folder "$OUT_ROOT/checkpoint")
        done < "${LIST[$b]}"
    done
    analyze; exit 0
fi

# 3b. Slurm: one array per benchmark, then an analysis job after all of them.
mkdir -p "$REPO/slurm_logs"
QOS_ARG=(); [[ -n $QOS ]] && QOS_ARG=(-q "$QOS")
IDS=()
for b in "${BENCHES[@]}"; do
    n=$(grep -c . "${LIST[$b]}" || true)
    if [[ $n -eq 0 ]]; then echo "== $b: nothing left to run"; continue; fi
    case $b in
        gym|dmc)
            if [[ $STATE_DEVICE == cpu ]]; then
                RES=(-p "$CPU_PARTITION" --cpus-per-task=8 --mem=32G --gres=none); DEV=cpu
            else
                RES=(-p "$GPU_PARTITION" --gres=gpu:1 --mem=32G); DEV=cuda
            fi ;;
        dmc-visual) RES=(-p "$GPU_PARTITION" --gres=gpu:1 -C "$BIG_GPUS" --mem=64G); DEV=cuda ;;
        atari)      RES=(-p "$GPU_PARTITION" --gres=gpu:1 -C "RTX6000|$BIG_GPUS" --mem=64G); DEV=cuda ;;
    esac
    EXTRA=ALL,DEVICE=$DEV,TOTAL_STEPS=$(steps_for "$b")
    [[ $b == dmc-visual ]] && EXTRA+=,SAVE_FREQ=15000,MARGIN=2400   # big buffer: checkpoint more often, stop earlier
    id=$(sbatch --parsable --job-name="mrq-$b" "${RES[@]}" "${QOS_ARG[@]}" -t "$CHUNK" \
        --array=1-"$n"%"$MAX_CONCURRENT" --export="$EXTRA" \
        "$HERE/scripts/run_mrq.sbatch" "${LIST[$b]}")
    id=${id%%;*}
    echo "== $b: submitted $n runs as job $id"
    IDS+=("$id")
done

if [[ ${#IDS[@]} -eq 0 ]]; then
    echo "Everything has finished; collecting results."; analyze; exit 0
fi

DEP=$(IFS=:; echo "afterany:${IDS[*]}")
aid=$(sbatch --parsable --job-name=mrq-analyze -p "$CPU_PARTITION" "${QOS_ARG[@]}" --gres=none \
    --cpus-per-task=2 --mem=8G -t 1:00:00 --dependency="$DEP" --output="$REPO/slurm_logs/%x_%j.out" \
    --export=ALL --wrap="bash '$HERE/run_all.sh' --analyze")
echo "== analysis job $aid runs when jobs ${IDS[*]} are done"
echo "Watch:  squeue -u \$USER        Logs: slurm_logs/        Results: mrq_replication/results/analysis"
echo "If any run ends as TIMEOUT or FAILED, run this same command again to resubmit only what is unfinished."
