"""Independent offline one-register memory over arbitrary literal label streams (J775, Goal #154).

Turns the frozen 33-parameter SAVE/RETURN comparator (J773, Goal #153) into a
standalone NumPy FP32 register. No fitting, no empty-register veto,
no equality branch, and no claims of semantics.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from typing import Any

import numpy as np

DIM = 32
_REQUIRED_PARAM_KEYS = frozenset({"gate_w", "gate_b"})


def _validate_finite_vector(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != (DIM,):
        raise ValueError(f"{name} must have shape ({DIM},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr.copy()


def _validate_finite_scalar(value: Any, name: str) -> np.float32:
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {arr.shape}")
    if not np.isfinite(arr):
        raise ValueError(f"{name} must be finite")
    return np.float32(arr.item())


def vector(text: str) -> np.ndarray:
    """Map a literal string to a deterministic float32[32] unit vector.

    Uses the first 8 bytes of SHA-256(text.encode('utf-8')) interpreted as a
    little-endian unsigned integer to seed numpy.random.default_rng, draws
    standard_normal(32), normalizes in float64, and casts to float32.
    """
    if not isinstance(text, str):
        raise TypeError(f"label must be str, got {type(text).__name__}")
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    raw = np.random.default_rng(seed).standard_normal(DIM).astype(np.float64)
    norm = float(np.linalg.norm(raw))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("generated vector has invalid norm")
    out = (raw / norm).astype(np.float32)
    return _validate_finite_vector(out, "vector")


class Register:
    """Frozen 33-parameter single-register comparator over literal labels."""

    def __init__(self, params: Mapping[str, Any], cue: str) -> None:
        if not isinstance(params, Mapping):
            raise TypeError(f"params must be a Mapping, got {type(params).__name__}")
        keys = set(params.keys())
        if keys != _REQUIRED_PARAM_KEYS:
            raise ValueError(
                f"params must contain only {sorted(_REQUIRED_PARAM_KEYS)}, got {sorted(keys)}"
            )
        self._gate_w = _validate_finite_vector(params["gate_w"], "gate_w")
        self._gate_b = _validate_finite_scalar(params["gate_b"], "gate_b")
        self._cue = vector(cue)
        self._state = np.zeros((DIM,), dtype=np.float32)

    def _apply_gate(self, product: np.ndarray) -> tuple[bool, np.ndarray, float]:
        prod = _validate_finite_vector(product, "product")
        logit = np.float32(np.dot(self._gate_w, prod) + self._gate_b)
        if not np.isfinite(logit):
            raise ValueError("gate logit is not finite")
        logit_py = float(logit)
        return (logit_py > 0.0), prod.copy(), logit_py

    def write(self, key: str, value: str) -> tuple[bool, np.ndarray, float]:
        """Evaluate key * cue; if logit > 0.0, overwrite register with vector(value)."""
        key_vec = vector(key)
        val_vec = vector(value)
        product = np.multiply(key_vec, self._cue, dtype=np.float32)
        should_write, prod_copy, logit = self._apply_gate(product)
        if should_write:
            self._state = val_vec.copy()
        return should_write, prod_copy, logit

    def read(self, query: str) -> tuple[bool, np.ndarray, float]:
        """Evaluate register * vector(query) with no empty veto or equality branch."""
        query_vec = vector(query)
        product = np.multiply(self._state, query_vec, dtype=np.float32)
        return self._apply_gate(product)

    def snapshot(self) -> np.ndarray:
        """Return an independent copy of the current register state."""
        return self._state.copy()
