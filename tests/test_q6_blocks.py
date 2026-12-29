"""Unit tests for the minimal NumPy GGUF Q6_K decoder."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.q6_blocks import (
    BLOCK_BYTES,
    QH_BYTES,
    QL_BYTES,
    QK_K,
    SCALES_BYTES,
    dequantize_q6_k,
)


def _reference_decode_block(block: np.ndarray) -> np.ndarray:
    """Independent scalar reference using explicit nested indexing."""
    assert block.shape == (BLOCK_BYTES,) and block.dtype == np.uint8
    ql = block[:QL_BYTES]
    qh = block[QL_BYTES : QL_BYTES + QH_BYTES]
    sc = block[QL_BYTES + QH_BYTES : QL_BYTES + QH_BYTES + SCALES_BYTES].view(np.int8)
    d = np.float32(block[QL_BYTES + QH_BYTES + SCALES_BYTES :].copy().view("<f2")[0])

    out = np.zeros(QK_K, dtype=np.float32)
    for half in range(2):
        y_off = half * 128
        ql_off = half * 64
        qh_off = half * 32
        sc_off = half * 8
        for idx in range(32):
            scale_group = idx // 16
            h_byte = int(qh[qh_off + idx])
            l0 = int(ql[ql_off + idx])
            l1 = int(ql[ql_off + idx + 32])

            q1 = ((l0 & 0x0F) | (((h_byte >> 0) & 0x03) << 4)) - 32
            q2 = ((l1 & 0x0F) | (((h_byte >> 2) & 0x03) << 4)) - 32
            q3 = (((l0 >> 4) & 0x0F) | (((h_byte >> 4) & 0x03) << 4)) - 32
            q4 = (((l1 >> 4) & 0x0F) | (((h_byte >> 6) & 0x03) << 4)) - 32

            out[y_off + idx + 0] = d * float(sc[sc_off + scale_group + 0]) * float(q1)
            out[y_off + idx + 32] = d * float(sc[sc_off + scale_group + 2]) * float(q2)
            out[y_off + idx + 64] = d * float(sc[sc_off + scale_group + 4]) * float(q3)
            out[y_off + idx + 96] = d * float(sc[sc_off + scale_group + 6]) * float(q4)
    return out


def _make_block(
    ql: np.ndarray | None = None,
    qh: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    d: float = 1.0,
) -> np.ndarray:
    blk = np.zeros(BLOCK_BYTES, dtype=np.uint8)
    if ql is not None:
        blk[:QL_BYTES] = ql
    if qh is not None:
        blk[QL_BYTES : QL_BYTES + QH_BYTES] = qh
    if scales is not None:
        blk[QL_BYTES + QH_BYTES : QL_BYTES + QH_BYTES + SCALES_BYTES] = np.asarray(
            scales, dtype=np.int8
        ).view(np.uint8)
    blk[QL_BYTES + QH_BYTES + SCALES_BYTES :] = np.array([d], dtype="<f2").view(np.uint8)
    return blk


def test_hand_derived_low_high_planes_and_negative_scales() -> None:
    """Verify exact hand-derived values across ql/qh planes and negative scales."""
    ql = np.zeros(QL_BYTES, dtype=np.uint8)
    qh = np.zeros(QH_BYTES, dtype=np.uint8)
    scales = np.zeros(SCALES_BYTES, dtype=np.int8)

    # Half 0, l = 0 (scale_group = 0):
    # q1: low=0x5, high=0b10 (2) -> 5 + 32 = 37 -> 37 - 32 = +5
    # q3: low=0xA, high=0b01 (1) -> 10 + 16 = 26 -> 26 - 32 = -6
    ql[0] = 0xA5
    # q2: low=0xF, high=0b11 (3) -> 15 + 48 = 63 -> 63 - 32 = +31
    # q4: low=0x0, high=0b00 (0) -> 0 + 0 = 0   -> 0 - 32 = -32
    ql[32] = 0x0F
    qh[0] = (0b10 << 0) | (0b11 << 2) | (0b01 << 4) | (0b00 << 6)

    scales[0] = 2
    scales[2] = -3
    scales[4] = -4
    scales[6] = 5

    # Half 1, l = 16 (scale_group = 1):
    # q1: low=0x0, high=0b10 (2) -> 32 - 32 = 0
    ql[64 + 16] = 0x00
    qh[32 + 16] = 0b10 << 0
    scales[8 + 1] = -7

    blk = _make_block(ql=ql, qh=qh, scales=scales, d=0.5)
    got = dequantize_q6_k(blk)
    assert got.shape == (QK_K,)
    assert got.dtype == np.float32

    assert got[0] == pytest.approx(0.5 * 2 * 5)      # +5.0
    assert got[32] == pytest.approx(0.5 * -3 * 31)   # -46.5
    assert got[64] == pytest.approx(0.5 * -4 * -6)   # +12.0
    assert got[96] == pytest.approx(0.5 * 5 * -32)   # -80.0
    assert got[128 + 16] == pytest.approx(0.0)


def test_matches_independent_scalar_indexing_random_blocks() -> None:
    """Compare vectorized decoder against independent scalar indexing on random bytes."""
    rng = np.random.default_rng(830)
    raw = rng.integers(0, 256, size=(4, BLOCK_BYTES), dtype=np.uint8)
    # Force finite moderate float16 super-block scales (including negative).
    d_vals = np.array([0.25, -0.5, 1.5, -2.0], dtype="<f2")
    raw[:, -2:] = d_vals.view(np.uint8).reshape(4, 2)

    got_2d = dequantize_q6_k(raw)
    assert got_2d.shape == (4, QK_K)
    got_1d = dequantize_q6_k(raw.reshape(-1))
    assert got_1d.shape == (4 * QK_K,)
    got_bytes = dequantize_q6_k(raw.tobytes())
    assert got_bytes.shape == (4 * QK_K,)

    expected = np.stack([_reference_decode_block(raw[i]) for i in range(4)], axis=0)
    np.testing.assert_array_equal(got_2d, expected)
    np.testing.assert_array_equal(got_1d, expected.reshape(-1))
    np.testing.assert_array_equal(got_bytes, expected.reshape(-1))


def test_fail_closed_bad_shapes_and_types() -> None:
    """Decoder must fail closed on invalid lengths, shapes, or dtypes."""
    with pytest.raises(ValueError, match="multiple of 210"):
        dequantize_q6_k(np.zeros(209, dtype=np.uint8))

    with pytest.raises(ValueError, match="Last dimension"):
        dequantize_q6_k(np.zeros((2, 100), dtype=np.uint8))

    with pytest.raises(ValueError, match="uint8"):
        dequantize_q6_k(np.zeros(BLOCK_BYTES, dtype=np.int8))

    with pytest.raises(ValueError, match="uint8"):
        dequantize_q6_k(np.zeros((1, BLOCK_BYTES), dtype=np.float32))

    with pytest.raises(ValueError, match="ndim"):
        dequantize_q6_k(np.array(0, dtype=np.uint8))

    with pytest.raises(ValueError, match="bytes-like"):
        dequantize_q6_k("not bytes")  # type: ignore[arg-type]


def test_empty_input() -> None:
    out_1d = dequantize_q6_k(b"")
    assert out_1d.shape == (0,) and out_1d.dtype == np.float32

    out_2d = dequantize_q6_k(np.empty((0, BLOCK_BYTES), dtype=np.uint8))
    assert out_2d.shape == (0, QK_K) and out_2d.dtype == np.float32
