"""Standalone bounded stdlib GGUF v3 tensor locator for Q6_K verification.

Reads only the GGUF v3 header, skips metadata KV entries without storing or
returning raw metadata dumps, and returns validated byte offsets, dimensions,
types, and block/element counts for requested tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import BinaryIO, Sequence

GGUF_MAGIC = b"GGUF"
GGUF_VERSION_V3 = 3
DEFAULT_ALIGNMENT = 32

# GGUF metadata value type IDs
_KV_UINT8 = 0
_KV_INT8 = 1
_KV_UINT16 = 2
_KV_INT16 = 3
_KV_UINT32 = 4
_KV_INT32 = 5
_KV_FLOAT32 = 6
_KV_BOOL = 7
_KV_STRING = 8
_KV_ARRAY = 9
_KV_UINT64 = 10
_KV_INT64 = 11
_KV_FLOAT64 = 12

_KV_FIXED_SIZES: dict[int, int] = {
    _KV_UINT8: 1,
    _KV_INT8: 1,
    _KV_UINT16: 2,
    _KV_INT16: 2,
    _KV_UINT32: 4,
    _KV_INT32: 4,
    _KV_FLOAT32: 4,
    _KV_BOOL: 1,
    _KV_UINT64: 8,
    _KV_INT64: 8,
    _KV_FLOAT64: 8,
}

# GGML tensor type specs: type_id -> (name, block_size_elems, type_size_bytes)
GGML_TYPE_Q6_K = 14
Q6_K_BLOCK_SIZE = 256
Q6_K_TYPE_SIZE = 210

GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    GGML_TYPE_Q6_K: ("Q6_K", Q6_K_BLOCK_SIZE, Q6_K_TYPE_SIZE),
    15: ("Q8_K", 256, 292),
    30: ("BF16", 1, 2),
}

_MAX_DIMS = 8
_MAX_ALIGNMENT = 1 << 20


class GGUFProbeError(ValueError):
    """Raised when a GGUF file fails header, bounds, alignment, or block checks."""


@dataclass(frozen=True)
class TensorLocation:
    """Validated location and shape metadata for a single GGUF tensor."""

    name: str
    dims: tuple[int, ...]
    type_id: int
    type_name: str
    relative_offset: int
    file_offset: int
    element_count: int
    block_size: int
    type_size: int
    block_count: int
    byte_length: int


@dataclass(frozen=True)
class GGUFProbeResult:
    """Summary returned by probing a GGUF v3 file (no raw metadata values)."""

    version: int
    alignment: int
    data_offset: int
    file_size: int
    tensor_count: int
    metadata_kv_count: int
    tensors: tuple[TensorLocation, ...]


def _align_up(value: int, alignment: int) -> int:
    remainder = value % alignment
    return value if remainder == 0 else value + (alignment - remainder)


def _validate_alignment(alignment: int) -> int:
    if alignment <= 0 or alignment > _MAX_ALIGNMENT or (alignment & (alignment - 1)) != 0:
        raise GGUFProbeError(
            f"invalid alignment {alignment}: must be a power of 2 in [1, {_MAX_ALIGNMENT}]"
        )
    return alignment


class _BoundedReader:
    """Sequential binary reader with strict byte-budget and EOF checks."""

    def __init__(self, stream: BinaryIO, file_size: int, max_header_bytes: int) -> None:
        if file_size < 0:
            raise GGUFProbeError(f"negative file_size: {file_size}")
        if max_header_bytes <= 0:
            raise GGUFProbeError(f"max_header_bytes must be positive: {max_header_bytes}")
        self._stream = stream
        self._file_size = file_size
        self._limit = min(file_size, max_header_bytes)
        self._pos = 0

    @property
    def pos(self) -> int:
        return self._pos

    def read_exact(self, n: int) -> bytes:
        if n < 0:
            raise GGUFProbeError(f"negative read length: {n}")
        if self._pos + n > self._limit:
            raise GGUFProbeError(
                f"header read out of bounds at offset {self._pos} (need {n}, limit {self._limit})"
            )
        data = self._stream.read(n)
        if len(data) != n:
            raise GGUFProbeError(
                f"unexpected EOF at offset {self._pos}: expected {n} bytes, got {len(data)}"
            )
        self._pos += n
        return data

    def skip_exact(self, n: int) -> None:
        if n < 0:
            raise GGUFProbeError(f"negative skip length: {n}")
        if self._pos + n > self._limit:
            raise GGUFProbeError(
                f"header skip out of bounds at offset {self._pos} (need {n}, limit {self._limit})"
            )
        if n == 0:
            return
        self._stream.seek(n, 1)
        self._pos += n

    def read_u32(self) -> int:
        return struct.unpack("<I", self.read_exact(4))[0]

    def read_u64(self) -> int:
        return struct.unpack("<Q", self.read_exact(8))[0]

    def read_string(self, max_string_bytes: int) -> str:
        length = self.read_u64()
        if length > max_string_bytes:
            raise GGUFProbeError(
                f"string length {length} exceeds max_string_bytes {max_string_bytes}"
            )
        raw = self.read_exact(length)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFProbeError(f"invalid UTF-8 string at offset {self._pos - length}") from exc

    def skip_string(self, max_string_bytes: int) -> None:
        length = self.read_u64()
        if length > max_string_bytes:
            raise GGUFProbeError(
                f"string length {length} exceeds max_string_bytes {max_string_bytes}"
            )
        self.skip_exact(length)


def _skip_kv_value(
    reader: _BoundedReader,
    value_type: int,
    max_string_bytes: int,
    max_array_len: int,
) -> None:
    if value_type in _KV_FIXED_SIZES:
        reader.skip_exact(_KV_FIXED_SIZES[value_type])
        return
    if value_type == _KV_STRING:
        reader.skip_string(max_string_bytes)
        return
    if value_type == _KV_ARRAY:
        elem_type = reader.read_u32()
        count = reader.read_u64()
        if count > max_array_len:
            raise GGUFProbeError(f"array length {count} exceeds max_array_len {max_array_len}")
        if elem_type in _KV_FIXED_SIZES:
            reader.skip_exact(count * _KV_FIXED_SIZES[elem_type])
            return
        if elem_type == _KV_STRING:
            for _ in range(count):
                reader.skip_string(max_string_bytes)
            return
        if elem_type == _KV_ARRAY:
            for _ in range(count):
                _skip_kv_value(reader, _KV_ARRAY, max_string_bytes, max_array_len)
            return
        raise GGUFProbeError(f"unknown array element type: {elem_type}")
    raise GGUFProbeError(f"unknown metadata value type: {value_type}")


def _read_alignment_value(reader: _BoundedReader, value_type: int) -> int:
    if value_type == _KV_UINT32:
        value = reader.read_u32()
    elif value_type == _KV_INT32:
        value = struct.unpack("<i", reader.read_exact(4))[0]
    elif value_type == _KV_UINT64:
        value = reader.read_u64()
    elif value_type == _KV_INT64:
        value = struct.unpack("<q", reader.read_exact(8))[0]
    else:
        raise GGUFProbeError(f"invalid type {value_type} for general.alignment")
    return _validate_alignment(value)


def _compute_element_count(dims: tuple[int, ...], name: str) -> int:
    if not dims:
        raise GGUFProbeError(f"tensor {name!r} has zero dimensions")
    total = 1
    for dim in dims:
        if dim <= 0:
            raise GGUFProbeError(f"tensor {name!r} has non-positive dimension {dim}")
        total *= dim
    return total


def _build_tensor_location(
    *,
    name: str,
    dims: tuple[int, ...],
    type_id: int,
    relative_offset: int,
    data_offset: int,
    file_size: int,
    alignment: int,
) -> TensorLocation:
    if relative_offset % alignment != 0:
        raise GGUFProbeError(
            f"tensor {name!r} relative offset {relative_offset} is not aligned to {alignment}"
        )
    if type_id not in GGML_TYPES:
        raise GGUFProbeError(f"tensor {name!r} has unsupported GGML type id {type_id}")
    type_name, block_size, type_size = GGML_TYPES[type_id]
    element_count = _compute_element_count(dims, name)
    if dims[0] % block_size != 0:
        raise GGUFProbeError(
            f"tensor {name!r} innermost dim {dims[0]} is not divisible by "
            f"{type_name} block size {block_size}"
        )
    if element_count % block_size != 0:
        raise GGUFProbeError(
            f"tensor {name!r} element count {element_count} is not divisible by "
            f"{type_name} block size {block_size}"
        )
    block_count = element_count // block_size
    byte_length = block_count * type_size
    file_offset = data_offset + relative_offset
    if file_offset < data_offset or file_offset + byte_length > file_size:
        raise GGUFProbeError(
            f"tensor {name!r} payload [{file_offset}, {file_offset + byte_length}) "
            f"exceeds file size {file_size}"
        )
    return TensorLocation(
        name=name,
        dims=dims,
        type_id=type_id,
        type_name=type_name,
        relative_offset=relative_offset,
        file_offset=file_offset,
        element_count=element_count,
        block_size=block_size,
        type_size=type_size,
        block_count=block_count,
        byte_length=byte_length,
    )


def probe_gguf_stream(
    stream: BinaryIO,
    file_size: int,
    requested_names: Sequence[str] | None = None,
    *,
    require_q6_k: bool = False,
    max_header_bytes: int = 64 * 1024 * 1024,
    max_kv_count: int = 100_000,
    max_tensor_count: int = 100_000,
    max_string_bytes: int = 16 * 1024 * 1024,
    max_array_len: int = 1_000_000,
) -> GGUFProbeResult:
    """Parse and validate a GGUF v3 stream header without returning raw metadata."""
    reader = _BoundedReader(stream, file_size, max_header_bytes)

    magic = reader.read_exact(4)
    if magic != GGUF_MAGIC:
        raise GGUFProbeError(f"bad GGUF magic: {magic!r}")

    version = reader.read_u32()
    if version != GGUF_VERSION_V3:
        raise GGUFProbeError(f"unsupported GGUF version {version}; expected {GGUF_VERSION_V3}")

    tensor_count = reader.read_u64()
    if tensor_count > max_tensor_count:
        raise GGUFProbeError(
            f"tensor_count {tensor_count} exceeds max_tensor_count {max_tensor_count}"
        )

    kv_count = reader.read_u64()
    if kv_count > max_kv_count:
        raise GGUFProbeError(
            f"metadata_kv_count {kv_count} exceeds max_kv_count {max_kv_count}"
        )

    alignment = DEFAULT_ALIGNMENT
    for _ in range(kv_count):
        key = reader.read_string(max_string_bytes)
        value_type = reader.read_u32()
        if key == "general.alignment":
            alignment = _read_alignment_value(reader, value_type)
        else:
            _skip_kv_value(reader, value_type, max_string_bytes, max_array_len)

    wanted = set(requested_names) if requested_names is not None else None
    raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    seen_names: set[str] = set()

    for _ in range(tensor_count):
        name = reader.read_string(max_string_bytes)
        if name in seen_names:
            raise GGUFProbeError(f"duplicate tensor name: {name!r}")
        seen_names.add(name)

        n_dims = reader.read_u32()
        if n_dims == 0 or n_dims > _MAX_DIMS:
            raise GGUFProbeError(f"tensor {name!r} has invalid n_dims={n_dims}")
        dims = tuple(reader.read_u64() for _ in range(n_dims))
        type_id = reader.read_u32()
        relative_offset = reader.read_u64()

        if wanted is None or name in wanted:
            raw_tensors.append((name, dims, type_id, relative_offset))

    data_offset = _align_up(reader.pos, alignment)
    if data_offset > file_size:
        raise GGUFProbeError(
            f"aligned data_offset {data_offset} exceeds file size {file_size}"
        )

    if wanted is not None:
        missing = sorted(wanted - {t[0] for t in raw_tensors})
        if missing:
            raise GGUFProbeError(f"requested tensor(s) not found: {missing}")

    locations: list[TensorLocation] = []
    for name, dims, type_id, relative_offset in raw_tensors:
        loc = _build_tensor_location(
            name=name,
            dims=dims,
            type_id=type_id,
            relative_offset=relative_offset,
            data_offset=data_offset,
            file_size=file_size,
            alignment=alignment,
        )
        if require_q6_k and loc.type_id != GGML_TYPE_Q6_K:
            raise GGUFProbeError(
                f"tensor {name!r} has type {loc.type_name} ({loc.type_id}), expected Q6_K"
            )
        locations.append(loc)

    return GGUFProbeResult(
        version=version,
        alignment=alignment,
        data_offset=data_offset,
        file_size=file_size,
        tensor_count=tensor_count,
        metadata_kv_count=kv_count,
        tensors=tuple(locations),
    )


def probe_gguf_tensors(
    path: str | Path,
    requested_names: Sequence[str] | None = None,
    *,
    require_q6_k: bool = False,
    max_header_bytes: int = 64 * 1024 * 1024,
    max_kv_count: int = 100_000,
    max_tensor_count: int = 100_000,
    max_string_bytes: int = 16 * 1024 * 1024,
    max_array_len: int = 1_000_000,
) -> GGUFProbeResult:
    """Open a GGUF v3 file read-only and locate validated tensor payloads."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    with file_path.open("rb") as f:
        return probe_gguf_stream(
            f,
            file_size,
            requested_names=requested_names,
            require_q6_k=require_q6_k,
            max_header_bytes=max_header_bytes,
            max_kv_count=max_kv_count,
            max_tensor_count=max_tensor_count,
            max_string_bytes=max_string_bytes,
            max_array_len=max_array_len,
        )
