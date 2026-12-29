"""Minimal independent NumPy decoder for GGUF Q6_K super-blocks.

Format verified against local llama.cpp documentation:
- `llama.cpp/ggml/src/ggml-common.h` (`block_q6_K`)
- `llama.cpp/ggml/src/ggml-quants.c` (`dequantize_row_q6_K`)

Each Q6_K super-block encodes 256 float32 weights in 210 bytes:
- bytes [0:128]:   `ql` (uint8[128]) lower 4 bits of each 6-bit quant
- bytes [128:192]: `qh` (uint8[64])  upper 2 bits of each 6-bit quant
- bytes [192:208]: `scales` (int8[16]) signed 8-bit sub-block scales
- bytes [208:210]: `d` (little-endian float16) super-block scale

Limits:
- Decodes raw Q6_K block bytes only; does not parse GGUF containers or headers.
- NumPy CPU only; no JAX/GPU kernels, no real weights loaded, no teacher scoring.
- Does not handle other quantization formats (e.g. Q4_K, Q8_0, F16).
"""

from __future__ import annotations

import numpy as np

QK_K = 256
QL_BYTES = QK_K // 2       # 128
QH_BYTES = QK_K // 4       # 64
SCALES_BYTES = QK_K // 16  # 16
D_BYTES = 2                # float16
BLOCK_BYTES = QL_BYTES + QH_BYTES + SCALES_BYTES + D_BYTES  # 210

_QL_END = QL_BYTES
_QH_END = _QL_END + QH_BYTES
_SC_END = _QH_END + SCALES_BYTES


def _validate_blocks(data: np.ndarray | bytes | bytearray | memoryview) -> np.ndarray:
    """Validate and reshape input into a 2D uint8 array of shape (n_blocks, 210)."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(data, dtype=np.uint8)
    elif isinstance(data, np.ndarray):
        if data.dtype != np.uint8:
            raise ValueError(f"Expected uint8 array, got dtype={data.dtype}")
        arr = data
    else:
        raise ValueError(f"Expected bytes-like or uint8 ndarray, got {type(data).__name__}")

    if arr.ndim == 1:
        if arr.size % BLOCK_BYTES != 0:
            raise ValueError(
                f"Q6_K byte length must be a multiple of {BLOCK_BYTES}, got {arr.size}"
            )
        return arr.reshape(-1, BLOCK_BYTES)

    if arr.ndim >= 2:
        if arr.shape[-1] != BLOCK_BYTES:
            raise ValueError(
                f"Last dimension for Q6_K blocks must be {BLOCK_BYTES}, got shape {arr.shape}"
            )
        return arr.reshape(-1, BLOCK_BYTES)

    raise ValueError(f"Invalid Q6_K input ndim={arr.ndim}; expected 1 or more dimensions")


def dequantize_q6_k(data: np.ndarray | bytes | bytearray | memoryview) -> np.ndarray:
    """Dequantize GGUF Q6_K super-blocks into float32 weights.

    Args:
        data: Either a 1D byte buffer / uint8 array whose length is a multiple of
            210, or an N-D uint8 array with last dimension equal to 210.

    Returns:
        float32 ndarray with shape `(n_blocks * 256,)` for 1D input, or
        `(*data.shape[:-1], 256)` for N-D input.
    """
    is_nd = isinstance(data, np.ndarray) and data.ndim >= 2
    out_prefix = data.shape[:-1] if is_nd else None

    blocks = _validate_blocks(data)
    n_blocks = blocks.shape[0]
    if n_blocks == 0:
        out_shape = (*out_prefix, QK_K) if out_prefix is not None else (0,)
        return np.empty(out_shape, dtype=np.float32)

    ql_all = blocks[:, :_QL_END].reshape(n_blocks, 2, 64)
    qh_all = blocks[:, _QL_END:_QH_END].reshape(n_blocks, 2, 32)
    sc_all = blocks[:, _QH_END:_SC_END].view(np.int8).reshape(n_blocks, 2, 8).astype(np.float32)
    d_all = blocks[:, _SC_END:BLOCK_BYTES].copy().view("<f2").reshape(n_blocks).astype(np.float32)

    # Split each 64-byte ql half into [0:32] and [32:64].
    ql_lo = ql_all[:, :, :32]
    ql_hi = ql_all[:, :, 32:]

    # Reconstruct 6-bit unsigned values [0..63] then shift by -32 -> [-32..31].
    q1 = ((ql_lo & 0x0F) | (((qh_all >> 0) & 0x03) << 4)).astype(np.int16) - 32
    q2 = ((ql_hi & 0x0F) | (((qh_all >> 2) & 0x03) << 4)).astype(np.int16) - 32
    q3 = ((ql_lo >> 4) | (((qh_all >> 4) & 0x03) << 4)).astype(np.int16) - 32
    q4 = ((ql_hi >> 4) | (((qh_all >> 6) & 0x03) << 4)).astype(np.int16) - 32

    # Each group of 32 elements uses two consecutive sub-block scales (16 elements each).
    s1 = np.repeat(sc_all[:, :, 0:2], 16, axis=2)
    s2 = np.repeat(sc_all[:, :, 2:4], 16, axis=2)
    s3 = np.repeat(sc_all[:, :, 4:6], 16, axis=2)
    s4 = np.repeat(sc_all[:, :, 6:8], 16, axis=2)

    out = np.empty((n_blocks, 2, 128), dtype=np.float32)
    d = d_all[:, None, None]
    out[:, :, 0:32] = d * s1 * q1.astype(np.float32)
    out[:, :, 32:64] = d * s2 * q2.astype(np.float32)
    out[:, :, 64:96] = d * s3 * q3.astype(np.float32)
    out[:, :, 96:128] = d * s4 * q4.astype(np.float32)

    if out_prefix is not None:
        return out.reshape(*out_prefix, QK_K)
    return out.reshape(n_blocks * QK_K)
