"""Synthetic CPU tests for experiments/gguf_probe.py."""

from __future__ import annotations

import io
from pathlib import Path
import struct
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.gguf_probe import (
    DEFAULT_ALIGNMENT,
    GGML_TYPE_Q6_K,
    GGUFProbeError,
    Q6_K_BLOCK_SIZE,
    Q6_K_TYPE_SIZE,
    probe_gguf_stream,
    probe_gguf_tensors,
)


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf(
    *,
    version: int = 3,
    kvs: list[tuple[str, int, bytes]] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
    payload: bytes = b"",
    alignment: int = DEFAULT_ALIGNMENT,
) -> bytes:
    kvs = kvs or []
    tensors = tensors or []
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, len(tensors), len(kvs))
    for key, value_type, value_bytes in kvs:
        buf += _pack_string(key)
        buf += struct.pack("<I", value_type)
        buf += value_bytes
    for name, dims, type_id, rel_offset in tensors:
        buf += _pack_string(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", type_id, rel_offset)
    rem = len(buf) % alignment
    if rem:
        buf += b"\x00" * (alignment - rem)
    buf += payload
    return bytes(buf)


def test_locate_q6_k_tensor_and_skip_metadata(tmp_path: Path) -> None:
    kvs = [
        ("general.architecture", 8, _pack_string("llama")),
        ("general.alignment", 4, struct.pack("<I", 64)),
        ("tokenizer.scores", 9, struct.pack("<IQ", 6, 3) + struct.pack("<fff", 1.0, 2.0, 3.0)),
    ]
    # 2 blocks of Q6_K = 512 elements = 420 bytes
    q6_bytes = b"\xAB" * (2 * Q6_K_TYPE_SIZE)
    # 4 floats of F32 = 16 bytes, placed at aligned offset 448 (multiple of 64)
    f32_bytes = b"\xCD" * 16
    payload = q6_bytes + b"\x00" * (448 - len(q6_bytes)) + f32_bytes

    data = _build_synthetic_gguf(
        kvs=kvs,
        tensors=[
            ("blk.0.attn_q.weight", (256, 2), GGML_TYPE_Q6_K, 0),
            ("blk.0.attn_norm.weight", (4,), 0, 448),
        ],
        payload=payload,
        alignment=64,
    )
    path = tmp_path / "tiny.gguf"
    path.write_bytes(data)

    result = probe_gguf_tensors(path, ["blk.0.attn_q.weight"], require_q6_k=True)
    assert result.version == 3
    assert result.alignment == 64
    assert result.data_offset % 64 == 0
    assert result.tensor_count == 2
    assert result.metadata_kv_count == 3
    assert len(result.tensors) == 1

    loc = result.tensors[0]
    assert loc.name == "blk.0.attn_q.weight"
    assert loc.dims == (256, 2)
    assert loc.type_id == GGML_TYPE_Q6_K
    assert loc.type_name == "Q6_K"
    assert loc.relative_offset == 0
    assert loc.file_offset == result.data_offset
    assert loc.element_count == 2 * Q6_K_BLOCK_SIZE
    assert loc.block_count == 2
    assert loc.byte_length == 2 * Q6_K_TYPE_SIZE

    # Ensure result carries no raw metadata dump attributes
    assert not hasattr(result, "metadata")


def test_rejects_bad_magic_and_version() -> None:
    with pytest.raises(GGUFProbeError, match="bad GGUF magic"):
        probe_gguf_stream(io.BytesIO(b"NOPE" + b"\x00" * 32), 36)

    bad_ver = _build_synthetic_gguf(version=2)
    with pytest.raises(GGUFProbeError, match="unsupported GGUF version"):
        probe_gguf_stream(io.BytesIO(bad_ver), len(bad_ver))


def test_rejects_truncated_payload() -> None:
    data = _build_synthetic_gguf(
        tensors=[("blk.0.ffn_down.weight", (256, 2), GGML_TYPE_Q6_K, 0)],
        payload=b"\x00" * (2 * Q6_K_TYPE_SIZE - 1),
    )
    with pytest.raises(GGUFProbeError, match="exceeds file size"):
        probe_gguf_stream(io.BytesIO(data), len(data))


def test_rejects_unaligned_tensor_offset() -> None:
    data = _build_synthetic_gguf(
        tensors=[("blk.0.attn_k.weight", (256,), GGML_TYPE_Q6_K, 8)],
        payload=b"\x00" * (Q6_K_TYPE_SIZE + 64),
    )
    with pytest.raises(GGUFProbeError, match="not aligned"):
        probe_gguf_stream(io.BytesIO(data), len(data))


def test_rejects_bad_alignment_metadata() -> None:
    kvs = [("general.alignment", 4, struct.pack("<I", 48))]
    data = _build_synthetic_gguf(kvs=kvs)
    with pytest.raises(GGUFProbeError, match="invalid alignment"):
        probe_gguf_stream(io.BytesIO(data), len(data))


def test_rejects_block_indivisible_dims() -> None:
    data = _build_synthetic_gguf(
        tensors=[("blk.0.attn_v.weight", (300,), GGML_TYPE_Q6_K, 0)],
        payload=b"\x00" * 1024,
    )
    with pytest.raises(GGUFProbeError, match="not divisible by Q6_K block size"):
        probe_gguf_stream(io.BytesIO(data), len(data))


def test_rejects_non_q6_k_when_required() -> None:
    data = _build_synthetic_gguf(
        tensors=[("blk.0.attn_norm.weight", (4,), 0, 0)],
        payload=b"\x00" * 16,
    )
    with pytest.raises(GGUFProbeError, match="expected Q6_K"):
        probe_gguf_stream(io.BytesIO(data), len(data), require_q6_k=True)


def test_rejects_header_budget_exceeded() -> None:
    data = _build_synthetic_gguf(
        kvs=[("general.name", 8, _pack_string("x" * 128))],
    )
    with pytest.raises(GGUFProbeError, match="out of bounds"):
        probe_gguf_stream(io.BytesIO(data), len(data), max_header_bytes=64)


def test_rejects_missing_requested_tensor() -> None:
    data = _build_synthetic_gguf(
        tensors=[("blk.0.attn_q.weight", (256,), GGML_TYPE_Q6_K, 0)],
        payload=b"\x00" * Q6_K_TYPE_SIZE,
    )
    with pytest.raises(GGUFProbeError, match="not found"):
        probe_gguf_stream(io.BytesIO(data), len(data), requested_names=["blk.99.missing"])
