#!/usr/bin/env bash
# Stage only; never launches a job.
set -euo pipefail
[ "$#" -ge 2 ] || { echo 'usage: ro02_stage_p.sh RUN A|B [--par N] [--gated M] [--share] [--extra FILE.tsv]' >&2; exit 1; }
run=$1; call=$2
shift 2
opts=(); extra=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --par|--gated) [ "$#" -ge 2 ] || { echo "REFUSED: missing value for $1" >&2; exit 1; }; opts+=("$1" "$2"); shift 2 ;;
    --share) opts+=("$1"); shift ;;
    --extra) [ "$#" -ge 2 ] && [ -z "$extra" ] || { echo 'REFUSED: invalid --extra' >&2; exit 1; }; extra=$2; shift 2 ;;
    *) echo "REFUSED: unknown option $1" >&2; exit 1 ;;
  esac
done
case "$run" in ''|env|*/*|*..*|*[[:space:]]*|[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]-[0-9][0-9][0-9][0-9][0-9][0-9]) echo 'REFUSED: invalid run' >&2; exit 1;; esac
case "$call" in A|B) ;; *) echo 'REFUSED: invalid call' >&2; exit 1;; esac
main=${JEPA_PLAY_MAIN:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
python="$main/.venv/bin/python"
root=${P_STAGE_ROOT:-$main/.data}
corpus=${P_LADDER_CORPUS:-$main/.data/ladder-corpus/seed0}
stage="$root/$run/stage-$call"
[ ! -e "$stage" ] || { echo "REFUSED: stage exists: $stage" >&2; exit 1; }
[ -f "$main/orch/ro02-job.sh" ] || { echo 'REFUSED: runner missing' >&2; exit 1; }
if [ "$call" = A ]; then
  for file in meta.json vocab.json answers.json train.npz; do
    [ -f "$corpus/$file" ] || { echo "REFUSED: corpus missing $file" >&2; exit 1; }
  done
fi
# The generator checks both frozen source files and the note before staging.
"$python" tools/ro02_p_plan.py "$call" "${opts[@]}" >/dev/null
[ -z "$extra" ] || [ -f "$extra" ] || { echo 'REFUSED: extra file missing' >&2; exit 1; }
mkdir -p "$stage/orch"
cp "$main/orch/ro02-job.sh" "$stage/orch/"
rsync -a --delete --exclude __pycache__ --exclude .data jepa_play experiments "$stage/"
(cd "$stage" && printf '%s\n' \
  '1870e491bfaa190b4c27d3e76b298d616da0052ed5335d4f2ab03ea21978bd1a  experiments/train_core_scale.py' \
  '588d01f4c0b0fe93d99a9797ad5de10c9a58c88f4dfb9681a9f7585c4aff1963  jepa_play/core_scale.py' | sha256sum -c -)
git rev-parse --short HEAD > "$stage/git-head.txt"
if [ "$call" = A ]; then mkdir -p "$stage/corpus"; cp -r "$corpus" "$stage/corpus/seed0"; fi
"$python" tools/ro02_p_plan.py "$call" "${opts[@]}" > "$stage/tasks.tsv"
if [ -n "$extra" ]; then
  # awk also normalizes a missing final newline, so task records cannot merge.
  awk '{print}' "$extra" >> "$stage/tasks.tsv"
fi
awk -F '\t' 'NF != 4 || $1 !~ /^[A-Za-z0-9][A-Za-z0-9_.-]*$/ || $2 !~ /^([0-9]+|cpu)$/ || $3 == "" || $4 == "" { print "REFUSED: malformed task line " NR > "/dev/stderr"; exit 1 } seen[$1]++ { print "REFUSED: duplicate task " $1 > "/dev/stderr"; exit 1 }' "$stage/tasks.tsv"
bash -n "$0"
while IFS= read -r -d '' script; do bash -n "$script" || { echo "REFUSED: $script does not parse" >&2; exit 1; }; done < <(find "$stage" -type f -name '*.sh' -print0)
while IFS=$'\t' read -r name gpu ckptdir cmd; do
  printf '%s' "$cmd" | bash -n || { echo "REFUSED: task $name does not parse" >&2; exit 1; }
  # The exp launcher (systemd-run) blanks every ${...} that is not a plain name before bash runs the line.
  printf '%s' "$cmd" | grep -P '\$\{(?![A-Za-z_][A-Za-z0-9_]*\})' >/dev/null && { echo "REFUSED: task $name carries a parameter expansion the exp launcher blanks (not \${NAME})" >&2; exit 1; }
done < "$stage/tasks.tsv"
awk -F '\t' 'BEGIN { printf "GATES:" }
  $4 ~ /^until \[ -f out\/\.go-[0-9]+-[0-9]+ \]; do sleep 30; done && / {
    gate = $4; sub(/^until \[ -f out\/\.go-/, "", gate); sub(/ .*/, "", gate)
    fits = gsub(/-m experiments\.train_core_scale/, "&", $4)
    printf " %s(%s:%d)", gate, $1, fits
  }
  END { print ""; print "open every gate with: touch out/.go-<card>-<k> (wrapper scratch) or the runner waits until the cutoff" }' "$stage/tasks.tsv" > "$stage/GATES.txt"
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
printf 'staged %s\n' "$stage"
cat "$stage/GATES.txt"
