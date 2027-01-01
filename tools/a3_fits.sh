#!/usr/bin/env bash
# A3F: reviewed/frozen code only; run under the orchestrator's HEAVY=1 lane.
# Usage: bash tools/a3_fits.sh [--dry-run] [--cpus LIST] SEALED_PANELS NEW_OUTPUT_DIRECTORY
# The output must be new. No retries, no dropped seeds, no held scores.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${JEPA_PLAY_MAIN:=$PWD}"
PYTHON="${PYTHON:-$JEPA_PLAY_MAIN/.venv/bin/python}"
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_COMPILATION_CACHE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
dry=0
cpulist="${A3_CPUS:-}"
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --dry-run) dry=1; shift ;;
        --cpus) cpulist="${2:?CPU list required}"; shift 2 ;;
        *) printf 'unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
PANELS="${1:?sealed panel directory required}"
OUT="${2:?new output directory required}"
[[ $# == 2 ]] || exit 2
if [[ -z $cpulist ]]; then
    while read -r name value _; do
        [[ $name == Cpus_allowed_list: ]] && cpulist="$value"
    done </proc/self/status
fi
cpus=()
declare -A seen=()
IFS=, read -ra ranges <<<"$cpulist"
for range in "${ranges[@]}"; do
    [[ $range =~ ^([0-9]+)(-([0-9]+))?$ ]] || { printf 'invalid CPU list\n' >&2; exit 2; }
    first=$((10#${BASH_REMATCH[1]}))
    last=$((10#${BASH_REMATCH[3]:-${BASH_REMATCH[1]}}))
    (( last >= first && last-first < 65536 )) || exit 2
    for (( cpu=first; cpu<=last; cpu++ )); do
        [[ ${seen[$cpu]:-} ]] && { printf 'duplicate CPU\n' >&2; exit 2; }
        seen[$cpu]=1; cpus+=("$cpu")
    done
done
(( ${#cpus[@]} >= 20 )) || { printf 'twenty logical CPUs required\n' >&2; exit 2; }
lanes=()
for (( lane=0; lane<4; lane++ )); do
    IFS=,; lanes+=("${cpus[*]:lane*5:5}"); unset IFS
done
export PYTHONPYCACHEPREFIX="$OUT/.no-bytecode"
command_for() {
    local arm=$1 seed=$2 lane=$3
    command=(taskset -c "${lanes[$lane]}" "$PYTHON" -B experiments/a3_audit.py
        --measure "$OUT" "$arm" "$seed" -- "$PYTHON" -B -m experiments.a3_audit
        --run --directory "$OUT" --arm "$arm" --seed "$seed")
    [[ $arm != J || $seed != 31 ]] || command+=(--sentinel)
}
arms=(J R S D)
if (( dry )); then
    for lane in 0 1 2 3; do
        for seed in 31 32 33 34 35; do
            command_for "${arms[$lane]}" "$seed" "$lane"
            printf '%q ' "${command[@]}"; printf '# lane=%s BLAS=1 OMP=1\n' "${arms[$lane]}"
        done
    done
    exit 0
fi
exec_task() { taskset -c "${cpus[0]}" "$PYTHON" -B experiments/a3_audit.py --exec "$PYTHON" -B -m "$@"; }
: "${A3_PRIOR_CPU_SECONDS:?declare review/fixture CPU already spent; never silently exclude it}"
exec_task experiments.a3_cohort prepare --panels "$PANELS" --directory "$OUT"
# Sentinel is the sole process until the process-CPU steady-state projection.
# On admission, all remaining seeds/arms co-start, interleaved within four lanes.
pids=()
cleanup() { for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done; wait || true; }
trap cleanup EXIT
command_for J 31 0
"${command[@]}" >"$OUT/J31.supervisor.log" 2>&1 &
pids+=("$!")
deadline=$((SECONDS + 360))  # independent wall watchdog; cores never multiply CPU cost
while [[ ! -f $OUT/release.ready ]]; do
    if ! kill -0 "${pids[0]}" 2>/dev/null || (( SECONDS >= deadline )); then
        printf 'A3 cohort REFUSED before other 19 fits: first-100 gate failed/timed out.\n' >&2
        exit 1
    fi
    sleep 0.1
done
for seed in 31 32 33 34 35; do
    for lane in 0 1 2 3; do
        arm=${arms[$lane]}
        [[ $arm != J || $seed != 31 ]] || continue
        command_for "$arm" "$seed" "$lane"
        "${command[@]}" >"$OUT/$arm$seed.supervisor.log" 2>&1 &
        pids+=("$!")
    done
done
touch "$OUT/fan.ready"
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
trap - EXIT
if (( failed )); then
    printf '%s\n' 'A3 cohort REFUSED: at least one fit/audit failed; preserve every artifact.' >&2
    exit 1
fi
exec_task experiments.a3_cohort pin --directory "$OUT"
printf '%s\n' 'Candidate cohort only. Lead review/trusted pin required; held admission remains closed.'
