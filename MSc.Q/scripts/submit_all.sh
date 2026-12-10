#!/bin/bash
# Submit the whole MSc.Q programme under this account's QOS cap.
#
#   bash scripts/submit_all.sh                     # submit a smoke test, gate everything on it
#   SMOKE_JOB=7499179 bash scripts/submit_all.sh   # reuse a smoke job already queued
#   SKIP_SMOKE=1 bash scripts/submit_all.sh        # no gate (only when the code is known good)
#   DRY=1 bash scripts/submit_all.sh               # print the plan, submit nothing
#
# The binding constraint is the QOS, not the hardware: coc-ice allows 50 *submitted array tasks*
# per user (MaxSubmitJobsPU=50, confirmed with `sacctmgr show qos coc-ice`), and the programme is
# 485 runs. One task per run simply cannot be submitted -- an earlier attempt failed with
# QOSMaxSubmitJobPerUserLimit after three arrays. Each array task therefore walks a chunk of
# consecutive job-list lines (see run_chunk.sbatch), which also amortizes conda activation and the
# fragment-library build across the runs in the chunk.
#
#   prereq  11 runs  (diagnostics, pretraining, offline datasets)  ->  6 tasks, chunk 2
#   main   474 runs  (phases 0-6 and the baselines)                -> 34 tasks, chunk 14
#   smoke                                                          ->  1 task
#                                                                      41 of 50
#
# Dependencies: everything waits on the smoke test, and `main` waits on `prereq`, because phase3
# loads the pretrained encoder and phase6 loads the offline datasets.
#
# Re-running is safe and is the intended recovery path. A run whose results JSON records a
# terminal stop_reason is skipped, so resubmitting the same arrays picks up only what is left.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p slurm_logs jobs

SEEDS=${SEEDS:-3}
BUDGET=${BUDGET:-10000}
PART=${PART:-ice-gpu}
QOS=${QOS:-coc-ice}
GRES=${GRES:-gpu:1}
# CUDA torch cannot use the MI210/R9700 nodes, so the AMD hardware has to be excluded.
# Do it with the node feature, not by naming a GPU model: `--gres=gpu:rtx_6000:1` pinned the
# two scarcest nodes in ice-gpu (8 GPUs, routinely all allocated) and left the ~30 other
# NVIDIA nodes ineligible, so the whole programme sat in PENDING/Priority behind idle h100s.
CONSTRAINT=${CONSTRAINT:-nvidia-gpu}
# ice-gpu allows 16h (scontrol show partition ice-gpu -> MaxTime=16:00:00). Use it: the probes in
# this queue showed walltime has no effect on the predicted start, because ranking here is by age
# under a flat QOS rather than by backfill fit. A longer wall therefore costs nothing in queue time
# and halves the number of queue entries the programme has to wait out.
TIME=${TIME:-16:00:00}
# The gate is a short test, not a run. Keeping it off the array walltime lets the backfill
# scheduler slot it into the gaps ahead of the PLANNED reservations that block an 8h ask.
SMOKE_TIME=${SMOKE_TIME:-01:30:00}
CONC=${CONC:-12}               # array tasks allowed to run at once
PREREQ_CHUNK=${PREREQ_CHUNK:-2}
MAIN_CHUNK=${MAIN_CHUNK:-10}   # ~13.1h of runs at the measured median; see MIN_SLOT in run_chunk.sbatch
QOS_CAP=${QOS_CAP:-50}
OUT_ROOT=${OUT_ROOT:-$HOME/scratch/mscq}
RESULTS=${RESULTS:-$HOME/mscq_results/results}
DRY=${DRY:-0}

# ---------------------------------------------------------------------------------------------
# Job lists.
# ---------------------------------------------------------------------------------------------
for ph in diagnostics pretrain phase0 phase1 phase2 phase3 phase4 phase5 phase6 baselines; do
    python scripts/make_jobs.py --phases "$ph" --seeds "$SEEDS" --budget "$BUDGET" \
        --out "jobs/$ph.txt" >/dev/null
done

# make_jobs.py does not emit the dataset builders (they are inputs, not experiments). Generate
# them from the same objective list phase6 uses so the two cannot drift apart.
python - <<'EOF' > jobs/offline_data.txt
import configs
for obj in configs.SWEEP_OBJECTIVES:
    print(f'make_offline.py --env Mol-{obj} --seed 0 --transitions 60000 '
          f'--policy mixed --out ./offline')
EOF

# Order inside prereq matters: the two pretraining runs land in one chunk so they run back to back
# and the second reuses the first's rollout cache instead of racing it.
cat jobs/diagnostics.txt jobs/pretrain.txt jobs/offline_data.txt > jobs/prereq.txt
cat jobs/phase0.txt jobs/phase1.txt jobs/phase2.txt jobs/phase4.txt jobs/phase5.txt \
    jobs/baselines.txt jobs/phase3.txt jobs/phase6.txt > jobs/main.txt

# Only phase3 and phase6 consume prereq's outputs (the pretrained encoder and the offline
# datasets). Gating all 474 main runs on prereq made the bulk of the programme wait out a second
# full queue traversal for nothing: a dependent job has AccrueTime=Unknown, so it earns no age
# priority at all until its dependency clears, and on this cluster age is the only thing
# separating users who all share the same flat coc-ice QOS. Split the list so the 384 runs that
# need nothing from prereq queue directly behind the smoke gate instead.
cat jobs/phase0.txt jobs/phase1.txt jobs/phase2.txt jobs/phase4.txt jobs/phase5.txt \
    jobs/baselines.txt > jobs/main_free.txt
cat jobs/phase3.txt jobs/phase6.txt > jobs/main_dep.txt

n_prereq=$(grep -c '[^[:space:]]' jobs/prereq.txt)
n_free=$(grep -c '[^[:space:]]' jobs/main_free.txt)
n_dep=$(grep -c '[^[:space:]]' jobs/main_dep.txt)
n_main=$(( n_free + n_dep ))
t_prereq=$(( (n_prereq + PREREQ_CHUNK - 1) / PREREQ_CHUNK ))
t_free=$(( (n_free + MAIN_CHUNK - 1) / MAIN_CHUNK ))
t_dep=$(( (n_dep + MAIN_CHUNK - 1) / MAIN_CHUNK ))
t_total=$(( t_prereq + t_free + t_dep + 1 ))

echo "prereq:    $n_prereq runs -> $t_prereq tasks (chunk $PREREQ_CHUNK)"
echo "main_free: $n_free runs -> $t_free tasks (chunk $MAIN_CHUNK, gated on smoke)"
echo "main_dep:  $n_dep runs -> $t_dep tasks (chunk $MAIN_CHUNK, gated on prereq)"
echo "submitted tasks: $t_total (QOS cap $QOS_CAP)"
# Two independent constraints bind here and the first pass honoured only one of them:
#   - the QOS cap limits how many array tasks may be *submitted* (50), which pushes chunks up;
#   - the walltime limits how many runs a task can *finish* (~12 at the measured median in 16h),
#     which pushes chunks down.
# MAIN_CHUNK defaults to the walltime-safe value. If that needs more tasks than the cap allows,
# raise it just enough to fit rather than failing, and say so -- a chunk above WALL_SAFE_CHUNK
# means tasks will requeue to finish their chunk, which is correct but costs a queue re-entry.
WALL_SAFE_CHUNK=$MAIN_CHUNK
while (( t_total > QOS_CAP )); do
    MAIN_CHUNK=$(( MAIN_CHUNK + 1 ))
    t_free=$(( (n_free + MAIN_CHUNK - 1) / MAIN_CHUNK ))
    t_dep=$(( (n_dep + MAIN_CHUNK - 1) / MAIN_CHUNK ))
    t_total=$(( t_prereq + t_free + t_dep + 1 ))
    if (( MAIN_CHUNK > n_free && MAIN_CHUNK > n_dep )); then
        echo "ERROR: cannot fit $t_total tasks under the QOS cap $QOS_CAP." >&2
        exit 1
    fi
done
if (( MAIN_CHUNK != WALL_SAFE_CHUNK )); then
    echo "NOTE: raised MAIN_CHUNK $WALL_SAFE_CHUNK -> $MAIN_CHUNK to fit the QOS cap ($QOS_CAP)."
    echo "      Chunks now exceed what one $TIME task finishes, so expect requeues;"
    echo "      submitting the programme in two waves instead would avoid them."
    echo "prereq:    $n_prereq runs -> $t_prereq tasks (chunk $PREREQ_CHUNK)"
    echo "main_free: $n_free runs -> $t_free tasks (chunk $MAIN_CHUNK, gated on smoke)"
    echo "main_dep:  $n_dep runs -> $t_dep tasks (chunk $MAIN_CHUNK, gated on prereq)"
    echo "submitted tasks: $t_total (QOS cap $QOS_CAP)"
fi

# ---------------------------------------------------------------------------------------------
# Code snapshot, so editing the repo mid-flight cannot change what later tasks run.
# ---------------------------------------------------------------------------------------------
SNAP=${SNAP:-$OUT_ROOT/code/$(date +%Y%m%dT%H%M%S)}
if [[ $DRY != 1 ]]; then
    mkdir -p "$SNAP/scripts" "$SNAP/jobs"
    cp ./*.py "$SNAP/"
    cp scripts/*.py scripts/*.sbatch "$SNAP/scripts/"
    cp jobs/*.txt "$SNAP/jobs/"
    echo "code snapshot: $SNAP"
fi

COMMON=(-p "$PART" -q "$QOS" --gres="$GRES" --constraint="$CONSTRAINT" -t "$TIME")
SMOKE_COMMON=(-p "$PART" -q "$QOS" --gres="$GRES" --constraint="$CONSTRAINT" -t "$SMOKE_TIME")

submit() {  # submit <name> <list> <n_tasks> <chunk> [dependency]
    local name=$1 list=$2 ntasks=$3 chunk=$4 dep=${5:-}
    local args=("${COMMON[@]}" --job-name="mscq_$name" --array="1-${ntasks}%${CONC}"
                --export="ALL,CODE=$SNAP,OUT_ROOT=$OUT_ROOT,CHUNK=$chunk,ORACLE_BUDGET=$BUDGET")
    [[ -n $dep && $dep != DRYRUN ]] && args+=(--dependency="afterok:$dep")
    if [[ $DRY == 1 ]]; then
        echo "  would submit: sbatch ${args[*]} scripts/run_chunk.sbatch $list" >&2
        echo "DRYRUN"; return
    fi
    local id
    id=$(sbatch --parsable "${args[@]}" scripts/run_chunk.sbatch "$list")
    echo "  $name: job $id ($ntasks tasks, chunk $chunk, dep=${dep:-none})" >&2
    echo "$id"
}

GATE=""
if [[ -n ${SMOKE_JOB:-} ]]; then
    GATE=$SMOKE_JOB
    echo "reusing smoke job $GATE as the gate"
elif [[ -z ${SKIP_SMOKE:-} ]]; then
    if [[ $DRY == 1 ]]; then
        GATE=DRYRUN
    else
        GATE=$(sbatch --parsable "${SMOKE_COMMON[@]}" scripts/run_smoke.sbatch)
        echo "smoke test: job $GATE"
    fi
else
    echo "WARNING: submitting with no smoke-test gate"
fi

echo "submitting:"
PRE=$(submit prereq jobs/prereq.txt "$t_prereq" "$PREREQ_CHUNK" "$GATE")
FREE=$(submit main_free jobs/main_free.txt "$t_free" "$MAIN_CHUNK" "$GATE")
DEP=$(submit main_dep jobs/main_dep.txt "$t_dep" "$MAIN_CHUNK" "$PRE")
MAIN="$FREE,$DEP"

if [[ $DRY != 1 ]]; then
    {
        echo "# MSc.Q submission $(date -Iseconds)"
        echo "snapshot=$SNAP smoke=$GATE prereq=$PRE main=$MAIN"
        echo "prereq_runs=$n_prereq main_runs=$n_main budget=$BUDGET seeds=$SEEDS"
    } | tee -a submissions.log
fi

cat <<EOF

Watch:    squeue -u \$USER -o '%.12i %.14j %.9T %.10M %R'
Progress: ls $RESULTS/*.json 2>/dev/null | wc -l   # of $(( n_prereq + n_main )) runs
Collect:  python scripts/collect_results.py --results $RESULTS --out ./tables --phase phase2
Figures:  python scripts/plot_results.py  --results $RESULTS --out ./figures --phase phase2
Left to do: resubmit the same arrays -- finished runs are skipped.
EOF
