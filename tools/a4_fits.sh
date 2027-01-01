#!/usr/bin/env bash
# A4FB: one HEAVY job; P:41 alone, then up to four pinned fits.
set -euo pipefail
: "${JEPA_PLAY_MAIN:?checkout with reviews}" "${A4B_GRANITE:?sealed data parent}"
: "${A4B_PIN:?reviewed admission digest}" "${A4B_DRY_PIN:?reviewed dry digest}"
out=${1:?output directory outside Git}
width=${WIDTH:-4}
[[ $width == 4 && ${HEAVY:-0} == 1 ]] || exit 2
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python=$JEPA_PLAY_MAIN/.venv/bin/python
exec "$python" -B -m experiments.a4b_launch "$out"
