#!/usr/bin/env bash
# T-SREF | G9 | build: matched small L references; training only.
# T-SREF2 | G9 | build: can restarts validate finals and bound trainer lifetime?
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
JEPA_PLAY_MAIN=${JEPA_PLAY_MAIN:-$PWD}
JEPA_MAIN=${JEPA_MAIN:-$JEPA_PLAY_MAIN/.venv/bin/python}
guard_python=${TSREF_PYTHON:-$JEPA_PLAY_MAIN/.venv/bin/python}
guard="$PWD/tools/tsref_guard.py"
script="$PWD/tools/tsref_run.sh"
TSREF_ROOT=${TSREF_ROOT:-$JEPA_PLAY_MAIN/.data/tsref-20270101}
TSREF_PAR=${TSREF_PAR:-2}
TSREF_SMOKE=${TSREF_SMOKE:-0}
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda PYTHONUNBUFFERED=1
GOAL_RULE='G9 L-ref (OR1 Q10, Q12, Q13): the matched small reference of the L cohort at every P tuple, training-only; never scored on eval; the production tuple is chosen under notes/results/p-diagnostic-plan.md (sha256 aed604486d5311dba256d41626d32fb2d11f057446fd0903a8932774cfd61c2b)'
# Copied from tools/ro02_p_plan.py TUPLES and fit_command (frozen P recipe).
rates=(0.001 0.0003 0.0001 0.0003 0.0001)
budgets=(160000 80000 80000 160000 160000)
dry=0
chain=0
if [[ ${1:-} == --dry && $# == 1 ]]; then dry=1
elif [[ ${1:-} == --chain && $# == 3 ]]; then chain=1
elif (( $# )); then echo 'usage: tsref_run.sh [--dry]' >&2; exit 2; fi
[[ $TSREF_PAR =~ ^[1-9][0-9]*$ ]] || { echo 'TSREF_PAR must be positive' >&2; exit 2; }
[[ $TSREF_SMOKE == 0 || $TSREF_SMOKE == 1 ]] || { echo 'TSREF_SMOKE must be 0 or 1' >&2; exit 2; }

make_command() {
    local seed=$1 loss=$2 tuple=$3
    rate=${rates[tuple]}; steps=${budgets[tuple]}; batch=128; chunk=200
    if [[ $TSREF_SMOKE == 1 ]]; then steps=200; batch=8; chunk=100; fi
    name="tsref-small-$loss-r$rate-n$steps-s$seed"
    directory="$TSREF_ROOT/ckpt/$name"
    printf -v final '%s/ckpt_%08d.npz' "$directory" "$steps"
    command=("$JEPA_MAIN" -m experiments.train_core_scale
        --corpus "$JEPA_PLAY_MAIN/.data/ladder-corpus/seed$seed"
        --preset none --width 128 --depth 4 --heads 4 --loss "$loss" --seed "$seed"
        --batch "$batch" --chunk "$chunk" --thinking 4
        --precision bf16 --dropout 0.1 --temperature 0.1 --weight-decay 0.05
        --ckpt-minutes 10 --keep-ckpts 1 --rate "$rate" --steps "$steps"
        --ckpt-dir "$directory" --goal-rule "$GOAL_RULE")
    # Hidden files and non-checkpoint remnants also make a directory non-fresh.
    if [[ ! -e $directory ]] || [[ -d $directory && -z $(find "$directory" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
        command+=(--fresh)
    fi
}

plan() {
    local seed loss tuple
    for seed in {0..4}; do
        for loss in infonce classes; do
            printf 'CHAIN seed%s-%s\n' "$seed" "$loss"
            for tuple in {0..4}; do
                make_command "$seed" "$loss" "$tuple"
                printf 'FIT T%s %s\n' "$((tuple + 1))" "$name"
                printf 'COMMAND '; printf '%q ' "${command[@]}"; printf '\n'
                [[ $TSREF_SMOKE == 0 ]] || return 0
            done
        done
    done
}
if (( dry )); then plan; exit 0; fi

run_chain() {
    local seed=$1 loss=$2 tuple available rc child=
    trap 'if [[ -n $child ]]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; fi; exit 143' TERM INT
    for tuple in {0..4}; do
        make_command "$seed" "$loss" "$tuple"
        if [[ -e $final || -L $final ]]; then
            "$guard_python" "$guard" validate "$final" "$steps" || return $?
            echo "skip $name: finished"
            cp "$directory/config.json" "$TSREF_ROOT/fit-configs/$name.json" || return $?
        else
            available=$(df --output=avail -B1 "$TSREF_ROOT" | tail -n 1)
            # Reserve 2 GB for every scheduler slot, including the proposed fit.
            if [[ ! $available =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] || (( available < 60000000000 + 2000000000 * TSREF_PAR )); then
                echo "REFUSED: disk floor (60 GB plus 2 GB per fit slot) for $name" >&2; return 1
            fi
            mkdir -p "$directory"
            printf 'START %s %s\n' "$(date -Is)" "$GOAL_RULE" >> "$TSREF_ROOT/logs/$name.log"
            "$guard_python" "$guard" exec "$$" "${command[@]}" >> "$TSREF_ROOT/logs/$name.log" 2>&1 &
            child=$!; rc=0; wait "$child" || rc=$?; child=
            if [[ -f $directory/config.json ]]; then
                cp "$directory/config.json" "$TSREF_ROOT/fit-configs/$name.json" || return $?
            fi
            printf 'FIT %s exit=%s\n' "$name" "$rc" >> "$TSREF_ROOT/chain-status.tsv"
            (( rc == 0 )) || return "$rc"
            [[ -f $final ]] || { echo "unfinished fit: $name" >&2; return 1; }
            "$guard_python" "$guard" validate "$final" "$steps" || return $?
        fi
        [[ $TSREF_SMOKE == 0 ]] || return 0
    done
}
if (( chain )); then run_chain "$2" "$3"; exit $?; fi

mkdir -p "$TSREF_ROOT"
# Keep orch-res's inherited lease fd 9; descendants retain both locks.
exec 8>"$TSREF_ROOT/.run.lock"
flock -n 8 || { echo "REFUSED: launcher already active at $TSREF_ROOT" >&2; exit 1; }
mkdir -p "$TSREF_ROOT/ckpt" "$TSREF_ROOT/logs" "$TSREF_ROOT/fit-configs"
if [[ ! -f $TSREF_ROOT/README ]]; then
    printf '%s\n' 'Owner: lukas; G9 matched small L reference, training-only; deletable only with owner approval.' > "$TSREF_ROOT/README"
fi
plan > "$TSREF_ROOT/PLAN.txt"
printf '\nRUN %s par=%s smoke=%s\n' "$(date -Is)" "$TSREF_PAR" "$TSREF_SMOKE" >> "$TSREF_ROOT/chain-status.tsv"
visible_gpu=${CUDA_VISIBLE_DEVICES:-0}
gpu_index=${TSREF_GPU_INDEX:-${visible_gpu%%,*}}
"$guard_python" "$guard" exec "$$" "$guard_python" "$guard" monitor "$gpu_index" >> "$TSREF_ROOT/gpu.csv" 2>&1 &
monitor=$!
declare -A running=()
cleanup() {
    local pid
    for pid in "${!running[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${!running[@]}"; do wait "$pid" 2>/dev/null || true; done
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
failed=0; completed=0
reap() {
    local pid= rc=0
    wait -n -p pid "${!running[@]}" || rc=$?
    printf 'CHAIN %s exit=%s\n' "${running[$pid]}" "$rc" | tee -a "$TSREF_ROOT/chain-status.tsv"
    unset 'running[$pid]'
    completed=$((completed + 1))
    if (( rc != 0 )); then failed=$((failed + 1)); fi
}
for seed in {0..4}; do
    for loss in infonce classes; do
        while (( ${#running[@]} >= TSREF_PAR )); do reap; done
        "$guard_python" "$guard" exec "$$" bash "$script" --chain "$seed" "$loss" &
        running[$!]="seed$seed-$loss"
        [[ $TSREF_SMOKE == 0 ]] || break
    done
    [[ $TSREF_SMOKE == 0 ]] || break
done
while (( ${#running[@]} )); do reap; done
printf 'SUMMARY chains=%s failed=%s\n' "$completed" "$failed" | tee -a "$TSREF_ROOT/chain-status.tsv"
(( failed == 0 ))
