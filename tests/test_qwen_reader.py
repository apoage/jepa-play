"""Synthetic unit tests for experiments/qwen_reader.py."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.qwen_reader import reader


def _encode_bf16_from_f32(arr: np.ndarray) -> bytes:
    """Encode exact BF16-representable float32 values (upper 16 bits)."""
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    u16 = (u32 >> 16).astype("<u2")
    return u16.tobytes()


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def _write_config(directory: Path, extra: dict | None = None) -> dict:
    cfg = {"model_type": "qwen3", "hidden_size": 4}
    if extra:
        cfg.update(extra)
    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return cfg


def test_single_file_fp32_and_exact_bf16(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path)

    f32_arr = np.array([[1.25, -2.5], [0.0, 3.75]], dtype="<f4")
    # Exact BF16 values (lower 16 mantissa bits are zero)
    bf16_expected = np.array([0.0, -0.0, 1.0, -1.5, 3.5, 65504.0, 1.0e-38], dtype=np.float32)
    bf16_expected = ((bf16_expected.view(np.uint32) >> 16) << 16).view(np.float32)
    bf16_raw = _encode_bf16_from_f32(bf16_expected)

    _write_safetensors(
        tmp_path / "model.safetensors",
        {
            "model.f32": ("F32", [2, 2], f32_arr.tobytes()),
            "model.bf16": ("BF16", [len(bf16_expected)], bf16_raw),
        },
        metadata={"format": "pt"},
    )

    r = reader(tmp_path)
    assert r.config == cfg
    assert len(r) == 2
    assert "model.f32" in r
    assert "model.bf16" in r

    out_f32 = r("model.f32")
    assert out_f32.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(out_f32), f32_arr)

    out_bf16 = r("model.bf16")
    assert out_bf16.dtype == jnp.float32
    # Exact bit-for-bit equality for BF16 -> FP32
    np.testing.assert_array_equal(
        np.asarray(out_bf16).view(np.uint32),
        bf16_expected.view(np.uint32),
    )

    with pytest.raises(KeyError):
        r("does.not.exist")


def test_sharded_index_loading(tmp_path: Path) -> None:
    _write_config(tmp_path)
    t1 = np.array([1.0, 2.0, 3.0], dtype="<f4")
    t2 = np.array([-4.0, 5.0], dtype=np.float32)
    t2_raw = _encode_bf16_from_f32(t2)

    _write_safetensors(
        tmp_path / "model-00001-of-00002.safetensors",
        {"layer.0.weight": ("F32", [3], t1.tobytes())},
    )
    _write_safetensors(
        tmp_path / "model-00002-of-00002.safetensors",
        {"layer.1.weight": ("BF16", [2], t2_raw)},
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 16},
                "weight_map": {
                    "layer.0.weight": "model-00001-of-00002.safetensors",
                    "layer.1.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    r = reader(tmp_path)
    assert set(r.keys()) == {"layer.0.weight", "layer.1.weight"}
    np.testing.assert_array_equal(np.asarray(r("layer.0.weight")), t1)
    np.testing.assert_array_equal(np.asarray(r("layer.1.weight")), t2)


def test_rejects_quantized_dtype_and_config(tmp_path: Path) -> None:
    _write_config(tmp_path, extra={"quantization_config": {"quant_method": "awq"}})
    _write_safetensors(
        tmp_path / "model.safetensors",
        {"w": ("F32", [1], np.array([1.0], dtype="<f4").tobytes())},
    )
    with pytest.raises(ValueError, match="Quantized"):
        reader(tmp_path)

    # Clear quantization_config, test quantized tensor dtype
    _write_config(tmp_path)
    _write_safetensors(
        tmp_path / "model.safetensors",
        {"w_q": ("I8", [4], b"\x01\x02\x03\x04")},
    )
    with pytest.raises(ValueError, match="Unsupported or quantized dtype"):
        reader(tmp_path)


def test_rejects_unsafe_shard_paths(tmp_path: Path) -> None:
    _write_config(tmp_path)
    for bad_path in ("../outside.safetensors", "/etc/passwd.safetensors", "sub\\shard.safetensors"):
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": bad_path}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            reader(tmp_path)


def test_rejects_corrupt_header_and_offsets(tmp_path: Path) -> None:
    _write_config(tmp_path)

    # Bad header length exceeding file size
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", 9999) + b"{}")
    with pytest.raises(ValueError, match="exceeds file size"):
        reader(tmp_path)

    # Offset/shape mismatch
    header = {
        "bad": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 8],  # expected 16 bytes
        }
    }
    hb = json.dumps(header).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 16)
    with pytest.raises(ValueError, match="Byte size mismatch"):
        reader(tmp_path)
