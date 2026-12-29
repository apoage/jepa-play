"""Synthetic CPU tests for experiments.q6_table.read_rows."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest

from experiments.gguf_probe import (
    DEFAULT_ALIGNMENT,
    GGML_TYPE_Q6_K,
    GGUF_MAGIC,
    GGUF_VERSION_V3,
    GGUFProbeError,
)
from experiments.q6_blocks import BLOCK_BYTES, QK_K, dequantize_q6_k
from experiments.q6_table import MAX_ROW_REQUESTS, TOKEN_EMBD_NAME, read_rows


def _pack_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _make_q6_block(seed: int, scale: float = 0.25) -> bytes:
    rng = np.random.default_rng(seed)
    ql = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
    qh = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
    scales = rng.integers(-8, 9, size=16, dtype=np.int8).tobytes()
    d = np.float16(scale).tobytes()
    block = ql + qh + scales + d
    assert len(block) == BLOCK_BYTES
    return block


def _write_synthetic_gguf(
    path: Path,
    *,
    name: str = TOKEN_EMBD_NAME,
    dims: tuple[int, ...] = (QK_K, 4),
    type_id: int = GGML_TYPE_Q6_K,
    payload: bytes | None = None,
    alignment: int = DEFAULT_ALIGNMENT,
) -> tuple[Path, bytes]:
    if payload is None:
        n_elems = 1
        for dim in dims:
            n_elems *= dim
        n_blocks = n_elems // QK_K
        payload = b"".join(_make_q6_block(seed=100 + i) for i in range(n_blocks))

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", GGUF_VERSION_V3)
    header += struct.pack("<Q", 1)  # tensor_count
    header += struct.pack("<Q", 0)  # kv_count
    header += _pack_string(name)
    header += struct.pack("<I", len(dims))
    for dim in dims:
        header += struct.pack("<Q", dim)
    header += struct.pack("<I", type_id)
    header += struct.pack("<Q", 0)  # relative_offset

    rem = len(header) % alignment
    if rem != 0:
        header += b"\x00" * (alignment - rem)

    path.write_bytes(bytes(header) + payload)
    return path, payload


def test_read_rows_preserves_order_and_duplicates(tmp_path: Path) -> None:
    d = 2 * QK_K
    vocab = 5
    path, payload = _write_synthetic_gguf(tmp_path / "toy.gguf", dims=(d, vocab))
    row_bytes = (d // QK_K) * BLOCK_BYTES

    req = [3, 0, 3, 4, 0]
    out = read_rows(path, req)
    assert out.shape == (len(req), d)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))

    for i, row_id in enumerate(req):
        raw = payload[row_id * row_bytes : (row_id + 1) * row_bytes]
        expected = dequantize_q6_k(raw)
        np.testing.assert_array_equal(out[i], expected)


def test_read_rows_accepts_numpy_int_array_and_max_limit(tmp_path: Path) -> None:
    d = QK_K
    vocab = 2
    path, payload = _write_synthetic_gguf(tmp_path / "max.gguf", dims=(d, vocab))
    req = np.array([i % vocab for i in range(MAX_ROW_REQUESTS)], dtype=np.int32)
    out = read_rows(path, req)
    assert out.shape == (MAX_ROW_REQUESTS, d)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out[0], dequantize_q6_k(payload[:BLOCK_BYTES]))
    np.testing.assert_array_equal(out[1], dequantize_q6_k(payload[BLOCK_BYTES:]))


@pytest.mark.parametrize(
    "bad_ids",
    [
        [],
        np.array([], dtype=np.int64),
        [-1],
        [4],
        [True],
        np.array([True, False], dtype=np.bool_),
        [0.0],
        np.array([0.0], dtype=np.float32),
        ["0"],
        "0",
        b"0",
        np.array([[0, 1]], dtype=np.int64),
        np.array(0, dtype=np.int64),
        list(range(MAX_ROW_REQUESTS + 1)),
    ],
)
def test_read_rows_rejects_invalid_ids(tmp_path: Path, bad_ids: object) -> None:
    path, _ = _write_synthetic_gguf(tmp_path / "toy.gguf", dims=(QK_K, 4))
    with pytest.raises(ValueError):
        read_rows(path, bad_ids)  # type: ignore[arg-type]


def test_read_rows_rejects_wrong_tensor_name(tmp_path: Path) -> None:
    path, _ = _write_synthetic_gguf(
        tmp_path / "wrong_name.gguf",
        name="other.weight",
        dims=(QK_K, 2),
    )
    with pytest.raises(GGUFProbeError):
        read_rows(path, [0])


def test_read_rows_rejects_non_q6_k(tmp_path: Path) -> None:
    # GGML type 0 = F32 (4 bytes per element)
    payload = np.zeros(QK_K * 2, dtype=np.float32).tobytes()
    path, _ = _write_synthetic_gguf(
        tmp_path / "f32.gguf",
        dims=(QK_K, 2),
        type_id=0,
        payload=payload,
    )
    with pytest.raises(GGUFProbeError):
        read_rows(path, [0])


def test_read_rows_rejects_non_2d_tensor(tmp_path: Path) -> None:
    path, _ = _write_synthetic_gguf(tmp_path / "3d.gguf", dims=(QK_K, 2, 2))
    with pytest.raises(ValueError, match="2D"):
        read_rows(path, [0])


def test_read_rows_rejects_unaligned_row_dim(tmp_path: Path) -> None:
    payload = b"\x00" * (BLOCK_BYTES * 2)
    path, _ = _write_synthetic_gguf(
        tmp_path / "unaligned_d.gguf",
        dims=(128, 4),
        payload=payload,
    )
    with pytest.raises(GGUFProbeError):
        read_rows(path, [0])


def test_read_rows_rejects_non_finite_values(tmp_path: Path) -> None:
    nan_block = _make_q6_block(seed=7, scale=float("nan"))
    good_block = _make_q6_block(seed=8, scale=0.25)
    path, _ = _write_synthetic_gguf(
        tmp_path / "nan.gguf",
        dims=(QK_K, 2),
        payload=nan_block + good_block,
    )
    # Row 1 is finite and succeeds.
    assert np.all(np.isfinite(read_rows(path, [1])))
    # Row 0 has NaN and is rejected.
    with pytest.raises(ValueError, match="non-finite"):
        read_rows(path, [0])


def test_read_rows_rejects_short_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = _write_synthetic_gguf(tmp_path / "toy.gguf", dims=(QK_K, 2))
    import experiments.q6_table as mod

    def _short_read(stream: object, n: int, row_id: int) -> bytes:
        raise ValueError(f"short read for row {row_id}: expected {n} bytes, got {n - 1}")

    monkeypatch.setattr(mod, "_read_exact", _short_read)
    with pytest.raises(ValueError, match="short read"):
        read_rows(path, [0])


def test_read_exact_raises_on_truncated_stream() -> None:
    import io
    from experiments.q6_table import _read_exact

    stream = io.BytesIO(b"abc")
    with pytest.raises(ValueError, match="short read"):
        _read_exact(stream, 4, 0)
