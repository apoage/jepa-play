#!/usr/bin/env bash
# Heavy lane only. Supply four distinct allowed CPU IDs and the reviewed lock.
set -euo pipefail
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS='--xla_cpu_multi_thread_eigen=false'
py=${PYTHON:-.venv/bin/python}
root=.data/jx-fits
worlds=${1:?train parent with JXW manifest}
lock=${2:?reviewed lock ID}
shift 2
[[ $# == 4 && $(printf '%s\n' "$@" | sort -nu | wc -l) == 4 ]]
for cpu in "$@"; do [[ $cpu =~ ^[0-9]+$ ]]; taskset -c "$cpu" true; done
if [[ $worlds == seal ]]; then
    exec taskset -c "$1" "$py" -B -m tools.jx_lane seal "$root" --lock-id "$lock"
fi
mkdir -p .data
mkdir "$root"
actual=$(taskset -c "$1" "$py" -B -m tools.jx_lane lock "$root")
[[ $actual == "$lock" ]]
run() {
    (ulimit -t 4320 && exec taskset -c "$1" "$py" -B -m tools.jx_lane fit "$root" \
        --lock-id "$lock" --worlds "$worlds" --seed "$2") >"$root/$2.log" 2>&1
}
# Keep the pilot alone through the cold gate, refined dry gate and exit accounting.
run "$1" 31 || { cat "$root/31.log" >&2; exit 1; }
cat "$root/31/first100.json" >&2
pids=()
seed=32
for cpu in "$@"; do
    run "$cpu" "$seed" & pids+=("$!")
    ((seed+=1))
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
((failed == 0))
