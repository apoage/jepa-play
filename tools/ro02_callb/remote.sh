#!/usr/bin/env bash
set -euo pipefail
sha256sum --quiet -c SHA256SUMS
export TZ=Europe/Prague CUDA_DEVICE_ORDER=PCI_BUS_ID
now=$(date +%s)
(( now >= $(date -d '2027-01-02 00:00' +%s) && now < $(date -d '2027-01-04 07:05' +%s) ))
[ "$(df --output=avail -B1 /media/docker | tail -1)" -ge 424000000000 ]
gpus=$(nvidia-smi -L)
grep -Eq '^GPU 0: .*170HX' <<< "$gpus"
for i in 1 2; do grep -Eq "^GPU $i: .*RTX 3090 " <<< "$gpus"; done
run=/media/docker/work/jepa-play/p-20270101
[ -d "$run/ckpt/p" ] && [ -f "$run/README" ] || exit 1
[ ! -e "$run/d2t" ]
[ ! -e "$run/p-w64-b.log" ]
for m in Qwen3-4B-Instruct-2507 Qwen3-8B; do
  [ -d "/media/docker/models/hf/Qwen/$m" ]
done
[ ! -e out/.go-0-1 ]
mkdir -p out
cp README "$run/README.call-b"
cp README out/README
exec bash orch/ro02-job.sh p-20270101 tasks.tsv
