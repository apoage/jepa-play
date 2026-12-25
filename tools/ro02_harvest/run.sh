#!/usr/bin/env bash
# Stage countries.json for facts mode or names.json/pairs.json for embedding modes. Supply no labels.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${1:?170HX UUID required}"
nvidia-smi -i "$1" --query-gpu=name --format=csv,noheader | grep '170HX'
df -B1 /media/docker | awk 'NR==2 {exit !($4 > $2*.15 + 15000000000)}'
model=/media/docker/models/hf/meta-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
sha=ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91
rev=b3c478156041f545dc4f36a036e1a283ccac62b2
mkdir -p out
echo "$sha  $model" | sha256sum -c -
git init -q engine
git -C engine fetch -q --depth=1 https://github.com/ggml-org/llama.cpp "$rev"
git -C engine checkout -q FETCH_HEAD
cmake -S engine -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build --target llama-server -j16 >build.log || { tail build.log; exit 1; }
case "${2:-facts}" in
  facts) python3 harvest.py "$model" ;;
  names|pairs) python3 embed_names.py "$model" "$2" ;;
  *) exit 2 ;;
esac
