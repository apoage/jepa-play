#!/usr/bin/env bash
set -eo pipefail
. /media/docker/work/jepa-play/env/env.sh
set -u
unset D3_REGISTRY
export JEPA_PLAY_MAIN=/media/docker/work/jepa-play
export XLA_PYTHON_CLIENT_PREALLOCATE=false
[ "$CUDA_DEVICE_ORDER" = PCI_BUS_ID ]
[ "$(df --output=avail -B1 /media/docker | tail -1)" -ge 424000000000 ]
m=$1
r="$RO02_RUN/d2t/$m"
t="extras/D1C-$m"
args=(--protocol v2.3 --seed 877002 --model "$m" --prompts "$t/prompts-smoke.json")
case "$2" in
  generate)
    [ "$CUDA_VISIBLE_DEVICES" = 0 ]
    mkdir -p "$RO02_RUN/d2t"
    mkdir "$r"
    exec "$JEPA_DONOR" -B -m experiments.d3_multistep_screen "${args[@]}" --freeze-record "$t/freeze.json" --mode generate --split smoke --root /media/docker/models/hf/Qwen --manifest "extras/$m.sha256" --output "$r/smoke" ;;
  smoke-report)
    [ -z "$CUDA_VISIBLE_DEVICES" ]
    export JAX_PLATFORMS=cpu
    # The frozen CLI writes beside its freeze even on a miss. Isolate that copy.
    mkdir "$r/check" "out/D1C-$m"
    cp "$t/freeze.json" "$r/check/"
    cp "$t/freeze.json" "out/D1C-$m/"
    "$JEPA_DONOR" -B -m experiments.d3_multistep_screen "${args[@]}" --freeze-record "$r/check/freeze.json" --mode smoke-report --replies "$r/smoke/replies.json" --output "$r/format" || {
      rc=$?
      if [ "$rc" = 2 ] && [ -f "$r/format/smoke.json" ]; then
        cp "$r/format/smoke.json" "out/D1C-$m/format-miss.json"
        exit 0  # completed format measurement; independent donor still needs review
      fi
      exit "$rc"
    }
    cp "$r/format/smoke.json" "out/D1C-$m/smoke.json" ;;
  *) exit 2 ;;
esac
