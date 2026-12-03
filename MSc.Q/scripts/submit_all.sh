#!/bin/bash
# Submit every MSc.Q phase, in dependency order, as chained Slurm arrays.
#
#   cd MSc.Q && bash scripts/submit_all.sh                 # submit everything
#   PHASES="phase0 phase1" bash scripts/submit_all.sh      # a subset
#   DRY=1 bash scripts/submit_all.sh                       # print what would be submitted
#
# Dependencies that matter and are enforced here:
#   * phase3 needs the pretrained encoder, so it waits on the pretrain array.
#   * phase6 needs the offline datasets, so it waits on the dataset array.
#   * diagnostics and the baselines depend on nothing and go first.
#
# Everything else is independent, so the arrays run concurrently up to the %N throttle. Pick the
# throttle from what the cluster will actually give you: on coc-ice, GPU-minutes booked by running
# jobs are capped, so a short --time with a modest %N gets more work done than the reverse.
set -euo pipefail

cd "$(dirname "$0")/.."

PHASES=${PHASES:-"diagnostics pretrain phase0 phase1 phase2 phase3 phase4 phase5 phase6 baselines"}
SEEDS=${SEEDS:-3}
BUDGET=${BUDGET:-10000}
THROTTLE=${THROTTLE:-16}
TIME=${TIME:-04:00:00}
PARTITION=${PARTITION:-}
QOS=${QOS:-}
GRES=${GRES:-gpu:1}
DRY=${DRY:-0}
RESULTS=${RESULTS:-$HOME/mscq_results/results}

SB_OPTS=(--time "$TIME" --gres "$GRES")
[[ -n $PARTITION ]] && SB_OPTS+=(-p "$PARTITION")
[[ -n $QOS ]] && SB_OPTS+=(-q "$QOS")

mkdir -p jobs slurm_logs

submit() {  # submit <name> <jobfile> [dependency-jobid]
    local name=$1 file=$2 dep=${3:-}
    local n
    n=$(wc -l < "$file" | tr -d ' ')
    if [[ $n -eq 0 ]]; then
        echo "  $name: nothing to do"; return
    fi
    local args=("${SB_OPTS[@]}" --job-name "mscq_$name" --array="1-${n}%${THROTTLE}")
    [[ -n $dep ]] && args+=(--dependency="afterany:$dep")
    if [[ $DRY == 1 ]]; then
        echo "  would run: sbatch ${args[*]} scripts/run_mscq.sbatch $file   ($n tasks)"
        echo "DRY"; return
    fi
    local out
    out=$(ORACLE_BUDGET=$BUDGET sbatch "${args[@]}" scripts/run_mscq.sbatch "$file")
    echo "  $name: $out ($n tasks)"
    echo "$out" | awk '{print $NF}'
}

make_list() {  # make_list <phase> <outfile>
    python scripts/make_jobs.py --phases "$1" --seeds "$SEEDS" --budget "$BUDGET" \
        --skip_done "$RESULTS" --out "$2" >/dev/null
    wc -l < "$2" | tr -d ' '
}

PRETRAIN_ID=""
OFFLINE_ID=""

for phase in $PHASES; do
    echo "== $phase"
    case $phase in
      pretrain)
        make_list pretrain jobs/pretrain.txt >/dev/null
        PRETRAIN_ID=$(submit pretrain jobs/pretrain.txt | tail -1)
        ;;
      phase6)
        # Build the offline datasets first: one array task per objective.
        : > jobs/offline.txt
        for obj in $(python -c "import configs; print(' '.join(configs.SWEEP_OBJECTIVES))"); do
            echo "make_offline.py --env Mol-$obj --oracle_budget $BUDGET --out ./offline" \
                >> jobs/offline.txt
        done
        OFFLINE_ID=$(submit offline jobs/offline.txt | tail -1)
        make_list phase6 jobs/phase6.txt >/dev/null
        submit phase6 jobs/phase6.txt "$OFFLINE_ID" >/dev/null
        ;;
      phase3)
        make_list phase3 jobs/phase3.txt >/dev/null
        submit phase3 jobs/phase3.txt "$PRETRAIN_ID" >/dev/null
        ;;
      *)
        make_list "$phase" "jobs/$phase.txt" >/dev/null
        submit "$phase" "jobs/$phase.txt" >/dev/null
        ;;
    esac
done

echo
echo "Watch with:   squeue -u \$USER"
echo "Collect with: python scripts/collect_results.py --results $RESULTS --out ./tables"
