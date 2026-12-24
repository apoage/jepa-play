#!/usr/bin/env bash
# Stage just this directory using orch-ro02. Pass the verified GPU UUID as $1.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${1:?170HX UUID required}"
nvidia-smi -i "$1" --query-gpu=name --format=csv,noheader | grep '170HX'
df -B1 /media/docker | awk 'NR==2 {exit !($4 > $2*.15 + 30000000000)}'
root=/media/docker/models
repo=meta-models/Muse-Glimmer-1.5-30B-GGUF
model="$root/hf/$repo/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
rev=916bf4e6737f6e99751310a7d4c569f21da516aa
sha=ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91
src=b3c478156041f545dc4f36a036e1a283ccac62b2
mkdir -p out
exec > >(tee out/log.txt) 2>&1
echo "$src $rev $sha"
git init -q engine
git -C engine fetch -q --depth=1 https://github.com/ggml-org/llama.cpp "$src"
git -C engine checkout -q FETCH_HEAD
cmake -S engine -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
cmake --build build --target llama-bench -j12 >build.log || { tail build.log; exit 1; }
if [[ ! -e "$model" ]]; then
    mkdir -p "$(dirname "$model")"
    curl -fsSL --retry 2 "https://huggingface.co/$repo/resolve/$rev/${model##*/}" -o weights.tmp
    echo "$sha  weights.tmp" | sha256sum -c -
    mv -n weights.tmp "$model"
    (cd "$root" && for d in */*/*; do printf "%-60s %s\n" "$d" "$(du -sh "$d" | cut -f1)"; done > INDEX.txt)
fi
echo "$sha  $model" | sha256sum -c -
build/bin/llama-bench -m "$model" -ngl 999 -fa 1 -p 512,2048 -n 128 -r 3 -o json > out/bench.json
cat out/bench.json
