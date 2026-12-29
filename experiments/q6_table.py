"""Read selected Q6_K rows from a GGUF v3 `token_embd.weight` tensor.

Minimal reusable reader built on `experiments.gguf_probe.probe_gguf_tensors`
and `experiments.q6_blocks.dequantize_q6_k`.

Constraints:
- Reads only `token_embd.weight` with GGML type Q6_K and 2D dims `[d, vocab]`.
- `d` must be divisible by 256 (Q6_K super-block size).
- `ids` must be a strict 1D nonempty sequence/ndarray of integers in `[0, vocab)`,
  with at most 1024 requested rows. Order and duplicates are preserved.
- Seeks directly to requested rows and rejects short reads or non-finite values.
- Returns a finite float32 NumPy array of shape `[len(ids), d]`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np

from experiments.gguf_probe import GGML_TYPE_Q6_K, probe_gguf_tensors
from experiments.q6_blocks import BLOCK_BYTES, QK_K, dequantize_q6_k

TOKEN_EMBD_NAME = "token_embd.weight"
MAX_ROW_REQUESTS = 1024


def _validate_ids(ids: Sequence[int] | np.ndarray, vocab: int) -> np.ndarray:
    """Validate strict 1D nonempty integer row IDs in `[0, vocab)`."""
    if isinstance(ids, (str, bytes, bytearray)):
        raise ValueError(f"ids must be a 1D integer sequence, got {type(ids).__name__}")

    if isinstance(ids, np.ndarray):
        if ids.ndim != 1:
            raise ValueError(f"ids must be 1D, got shape {ids.shape}")
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"ids must have integer dtype, got {ids.dtype}")
        if ids.size == 0:
            raise ValueError("ids must be nonempty")
        if ids.size > MAX_ROW_REQUESTS:
            raise ValueError(
                f"requested {ids.size} rows, exceeds maximum {MAX_ROW_REQUESTS}"
            )
        row_ids = ids.astype(np.int64, copy=False)
    else:
        if not isinstance(ids, Sequence):
            raise ValueError(
                f"ids must be a 1D integer sequence or ndarray, got {type(ids).__name__}"
            )
        n = len(ids)
        if n == 0:
            raise ValueError("ids must be nonempty")
        if n > MAX_ROW_REQUESTS:
            raise ValueError(f"requested {n} rows, exceeds maximum {MAX_ROW_REQUESTS}")
        parsed: list[int] = []
        for idx, item in enumerate(ids):
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, (int, np.integer)
            ):
                raise ValueError(
                    f"ids[{idx}] must be an integer, got {type(item).__name__}"
                )
            parsed.append(int(item))
        row_ids = np.asarray(parsed, dtype=np.int64)

    if int(row_ids.min()) < 0 or int(row_ids.max()) >= vocab:
        raise ValueError(
            f"row IDs must be in [0, {vocab}), got min={int(row_ids.min())}, "
            f"max={int(row_ids.max())}"
        )
    return row_ids


def _read_exact(stream: BinaryIO, n: int, row_id: int) -> bytes:
    """Read exactly `n` bytes for a row, raising on short read."""
    data = stream.read(n)
    if len(data) != n:
        raise ValueError(
            f"short read for row {row_id}: expected {n} bytes, got {len(data)}"
        )
    return data


def read_rows(path: str | Path, ids: Sequence[int] | np.ndarray) -> np.ndarray:
    """Read and dequantize selected Q6_K rows from `token_embd.weight`.

    Args:
        path: Path to a GGUF v3 file containing a Q6_K `token_embd.weight` tensor
            with 2D dims `[d, vocab]` where `d % 256 == 0`.
        ids: Strict 1D nonempty integer sequence or ndarray of row indices in
            `[0, vocab)`, length at most 1024.

    Returns:
        Finite float32 NumPy array with shape `[len(ids), d]`.
    """
    probe = probe_gguf_tensors(
        path,
        requested_names=(TOKEN_EMBD_NAME,),
        require_q6_k=True,
    )
    if len(probe.tensors) != 1:
        raise ValueError(
            f"expected exactly one {TOKEN_EMBD_NAME!r} tensor, got {len(probe.tensors)}"
        )
    loc = probe.tensors[0]
    if loc.name != TOKEN_EMBD_NAME:
        raise ValueError(f"expected tensor {TOKEN_EMBD_NAME!r}, got {loc.name!r}")
    if loc.type_id != GGML_TYPE_Q6_K:
        raise ValueError(
            f"tensor {TOKEN_EMBD_NAME!r} must be Q6_K, got {loc.type_name} ({loc.type_id})"
        )
    if len(loc.dims) != 2:
        raise ValueError(
            f"tensor {TOKEN_EMBD_NAME!r} must be 2D [d, vocab], got dims {loc.dims}"
        )

    d, vocab = loc.dims
    if d <= 0 or vocab <= 0:
        raise ValueError(f"invalid tensor dims {loc.dims}")
    if d % QK_K != 0:
        raise ValueError(f"row dimension d={d} is not divisible by {QK_K}")

    row_ids = _validate_ids(ids, vocab)

    blocks_per_row = d // QK_K
    row_bytes = blocks_per_row * BLOCK_BYTES
    if loc.byte_length != vocab * row_bytes:
        raise ValueError(
            f"unexpected payload size for {TOKEN_EMBD_NAME!r}: "
            f"{loc.byte_length} != {vocab * row_bytes}"
        )

    out = np.empty((len(row_ids), d), dtype=np.float32)
    file_path = Path(path)
    with file_path.open("rb") as f:
        for out_idx, row_id_np in enumerate(row_ids):
            row_id = int(row_id_np)
            f.seek(loc.file_offset + row_id * row_bytes)
            raw = _read_exact(f, row_bytes, row_id)
            row = dequantize_q6_k(raw)
            if row.shape != (d,) or row.dtype != np.float32:
                raise ValueError(
                    f"unexpected dequantized row shape/dtype for row {row_id}: "
                    f"{row.shape}, {row.dtype}"
                )
            if not np.all(np.isfinite(row)):
                raise ValueError(f"non-finite value in dequantized row {row_id}")
            out[out_idx] = row

    return out
