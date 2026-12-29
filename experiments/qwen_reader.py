"""Read-only JAX adapter for dense BF16/FP32 Qwen3 safetensors checkpoints.

Streams a single named tensor per call without materializing full weight files.
Depends only on Python stdlib, numpy, and JAX.
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

MAX_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap
INDEX_FILENAME = "model.safetensors.index.json"
SINGLE_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"

_DTYPE_ITEMSIZE: dict[str, int] = {
    "BF16": 2,
    "F32": 4,
}


@dataclass(frozen=True)
class _TensorMeta:
    path: Path
    data_start: int
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


def _safe_resolve_under(base_dir: Path, relative: str) -> Path:
    """Resolve a relative path under base_dir and reject unsafe escapes."""
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"Unsafe or empty path: {relative!r}")
    if "\x00" in relative or "\\" in relative:
        raise ValueError(f"Unsafe characters in path: {relative!r}")
    rel_path = Path(relative)
    if rel_path.is_absolute():
        raise ValueError(f"Absolute path not allowed: {relative!r}")
    if ".." in rel_path.parts:
        raise ValueError(f"Parent traversal not allowed: {relative!r}")

    resolved = (base_dir / rel_path).resolve()
    try:
        resolved.relative_to(base_dir)
    except ValueError as exc:
        raise ValueError(f"Path escapes checkpoint directory: {relative!r}") from exc
    return resolved


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_header(path: Path) -> tuple[int, dict[str, _TensorMeta]]:
    """Read and validate only the header of a single safetensors file."""
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {path}")

    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors file too small ({file_size} bytes): {path}")

    with path.open("rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) != 8:
            raise ValueError(f"Failed to read 8-byte header length: {path}")
        (header_len,) = struct.unpack("<Q", len_bytes)

        if header_len == 0:
            raise ValueError(f"Empty safetensors header: {path}")
        if header_len > MAX_HEADER_BYTES:
            raise ValueError(
                f"Safetensors header exceeds {MAX_HEADER_BYTES} bytes ({header_len}): {path}"
            )
        if 8 + header_len > file_size:
            raise ValueError(
                f"Safetensors header length ({header_len}) exceeds file size ({file_size}): {path}"
            )

        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header: {path}")

    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid safetensors header JSON in {path}: {exc}") from exc

    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object: {path}")

    data_start = 8 + header_len
    data_size = file_size - data_start
    tensors: dict[str, _TensorMeta] = {}

    for key, entry in header.items():
        if key == "__metadata__":
            if not isinstance(entry, dict):
                raise ValueError(f"__metadata__ must be a dict in {path}")
            continue

        if not isinstance(key, str) or not key:
            raise ValueError(f"Invalid tensor key {key!r} in {path}")
        if not isinstance(entry, dict):
            raise ValueError(f"Tensor entry for {key!r} must be a dict in {path}")

        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")

        if dtype not in _DTYPE_ITEMSIZE:
            raise ValueError(
                f"Unsupported or quantized dtype {dtype!r} for tensor {key!r} in {path}"
            )

        if not isinstance(shape, list) or not all(_is_int(d) and d >= 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for tensor {key!r} in {path}")

        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(_is_int(o) and o >= 0 for o in offsets)
        ):
            raise ValueError(
                f"Invalid data_offsets {offsets!r} for tensor {key!r} in {path}"
            )

        start, end = offsets
        if start > end or end > data_size:
            raise ValueError(
                f"Out-of-bounds data_offsets {offsets!r} (data_size={data_size}) "
                f"for tensor {key!r} in {path}"
            )

        expected_bytes = math.prod(shape) * _DTYPE_ITEMSIZE[dtype]
        if end - start != expected_bytes:
            raise ValueError(
                f"Byte size mismatch for tensor {key!r} in {path}: "
                f"offsets span {end - start} bytes, expected {expected_bytes}"
            )

        tensors[key] = _TensorMeta(
            path=path,
            data_start=data_start,
            dtype=dtype,
            shape=tuple(shape),
            start=start,
            end=end,
        )

    return data_start, tensors


def _decode_to_fp32(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw little-endian BF16 or FP32 bytes into an FP32 numpy array."""
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported dtype: {dtype!r}")


class QwenReader:
    """Read-only streaming reader for a dense BF16/FP32 safetensors directory."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        base = Path(directory)
        if not base.exists() or not base.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {directory}")
        self.directory: Path = base.resolve()
        self.config: dict[str, Any] = self._load_config()
        self._tensors: dict[str, _TensorMeta] = self._load_index()

    def _load_config(self) -> dict[str, Any]:
        cfg_path = _safe_resolve_under(self.directory, CONFIG_FILENAME)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing {CONFIG_FILENAME} in {self.directory}")
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise ValueError(f"{CONFIG_FILENAME} must contain a JSON object")
        if cfg.get("quantization_config"):
            raise ValueError("Quantized checkpoints are not supported")
        return cfg

    def _load_index(self) -> dict[str, _TensorMeta]:
        index_path = self.directory / INDEX_FILENAME
        single_path = self.directory / SINGLE_FILENAME

        if index_path.exists():
            safe_index = _safe_resolve_under(self.directory, INDEX_FILENAME)
            with safe_index.open("r", encoding="utf-8") as f:
                index = json.load(f)
            if not isinstance(index, dict):
                raise ValueError(f"{INDEX_FILENAME} must contain a JSON object")
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"{INDEX_FILENAME} must contain a non-empty weight_map")

            shard_headers: dict[Path, dict[str, _TensorMeta]] = {}
            tensors: dict[str, _TensorMeta] = {}
            for key, shard_rel in weight_map.items():
                if not isinstance(key, str) or not key:
                    raise ValueError(f"Invalid tensor key in weight_map: {key!r}")
                shard_path = _safe_resolve_under(self.directory, shard_rel)
                if shard_path.suffix != ".safetensors":
                    raise ValueError(f"Unexpected shard extension: {shard_rel!r}")
                if shard_path not in shard_headers:
                    _, shard_headers[shard_path] = _read_header(shard_path)
                meta = shard_headers[shard_path].get(key)
                if meta is None:
                    raise ValueError(
                        f"Tensor {key!r} listed in {INDEX_FILENAME} not found in {shard_rel!r}"
                    )
                tensors[key] = meta
            return tensors

        if single_path.exists():
            safe_single = _safe_resolve_under(self.directory, SINGLE_FILENAME)
            _, tensors = _read_header(safe_single)
            return tensors

        raise FileNotFoundError(
            f"No {INDEX_FILENAME} or {SINGLE_FILENAME} found in {self.directory}"
        )

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def __contains__(self, name: object) -> bool:
        return name in self._tensors

    def __len__(self) -> int:
        return len(self._tensors)

    def __call__(self, name: str) -> jax.Array:
        meta = self._tensors.get(name)
        if meta is None:
            raise KeyError(f"Tensor not found: {name!r}")

        nbytes = meta.end - meta.start
        with meta.path.open("rb") as f:
            f.seek(meta.data_start + meta.start)
            raw = f.read(nbytes)
        if len(raw) != nbytes:
            raise ValueError(
                f"Short read for tensor {name!r}: got {len(raw)} bytes, expected {nbytes}"
            )

        arr = _decode_to_fp32(raw, meta.dtype, meta.shape)
        return jnp.asarray(arr, dtype=jnp.float32)


def reader(directory: str | os.PathLike[str]) -> QwenReader:
    """Create a read-only QwenReader for a local safetensors directory."""
    return QwenReader(directory)
