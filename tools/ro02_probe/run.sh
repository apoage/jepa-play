#!/usr/bin/env bash
# Stage just tools/ro02_probe via orch-ro02. No GPU or forward pass.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
mkdir -p out
rev=b3c478156041f545dc4f36a036e1a283ccac62b2
model=/media/docker/models/hf/meta-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
test -r "$model"
git init -q engine
git -C engine fetch -q --filter=blob:none --depth=1 https://github.com/ggml-org/llama.cpp "$rev"
git -C engine checkout -q FETCH_HEAD -- gguf-py/gguf
# Reader only. Avoid loading optional writer and tokenizer dependencies.
mkdir gguf
touch gguf/__init__.py
cp engine/gguf-py/gguf/{constants,lazy,quants,gguf_reader}.py gguf/
if [[ ${1:-} == pieces ]]; then exec python3 pieces.py "$model"; fi
if [[ ${1:-} == rows ]]; then exec python3 rows.py "$model" "${2:-}"; fi
python3 probe.py "$model" | tee out/probe.json
OPENBLAS_NUM_THREADS=4 python3 challenge.py "$model" | tee out/challenge.json
