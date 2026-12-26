"""Standalone exact-key FP32 vector memory with transparent scan costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VECTOR_DIM = 32


@dataclass(frozen=True)
class LookupResult:
    """Immutable result of a single exact-key lookup."""

    value: np.ndarray | None
    scans: int


def _validate_matrix(arr: object, name: str) -> np.ndarray:
    """Validate and copy a [M, 32] finite float32 matrix."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
    if arr.dtype != np.float32:
        raise ValueError(f"{name} must have dtype float32, got {arr.dtype}")
    if arr.ndim != 2 or arr.shape[1] != VECTOR_DIM:
        raise ValueError(f"{name} must have shape (M, {VECTOR_DIM}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    copy = np.array(arr, dtype=np.float32, copy=True)
    copy.setflags(write=False)
    return copy


def _validate_key(key: object) -> np.ndarray:
    """Validate a 1D (32,) finite float32 query key."""
    if not isinstance(key, np.ndarray):
        raise TypeError(f"key must be a numpy.ndarray, got {type(key).__name__}")
    if key.dtype != np.float32:
        raise ValueError(f"key must have dtype float32, got {key.dtype}")
    if key.shape != (VECTOR_DIM,):
        raise ValueError(f"key must have shape ({VECTOR_DIM},), got {key.shape}")
    if not np.all(np.isfinite(key)):
        raise ValueError("key must contain only finite values")
    return key


class VectorMemory:
    """Immutable FP32 exact-key store mapping unique 32D keys to 32D values."""

    def __init__(self, keys: np.ndarray, values: np.ndarray) -> None:
        keys_copy = _validate_matrix(keys, "keys")
        values_copy = _validate_matrix(values, "values")
        if keys_copy.shape[0] != values_copy.shape[0]:
            raise ValueError(
                f"keys and values must have the same number of rows, "
                f"got {keys_copy.shape[0]} and {values_copy.shape[0]}"
            )

        if keys_copy.shape[0] > 1:
            # Normalize -0.0 to +0.0 so IEEE-754 equal zeros deduplicate as identical keys.
            canonical = np.where(keys_copy == np.float32(0.0), np.float32(0.0), keys_copy)
            unique_rows = np.unique(canonical, axis=0)
            if unique_rows.shape[0] != keys_copy.shape[0]:
                raise ValueError("keys must be unique (including +0.0/-0.0 equivalence)")

        self._keys = keys_copy
        self._values = values_copy

    def __len__(self) -> int:
        return int(self._keys.shape[0])

    def lookup(self, key: np.ndarray) -> LookupResult:
        """Scan all stored rows once via exact FP32 equality."""
        query = _validate_key(key)
        num_rows = int(self._keys.shape[0])
        if num_rows == 0:
            return LookupResult(value=None, scans=0)

        matches = np.all(self._keys == query, axis=1)
        hit_indices = np.flatnonzero(matches)
        if hit_indices.size == 0:
            return LookupResult(value=None, scans=num_rows)

        out = np.array(self._values[int(hit_indices[0])], dtype=np.float32, copy=True)
        out.setflags(write=False)
        return LookupResult(value=out, scans=num_rows)
