"""Static relocation of J519 tuned probe weights/frames from channels 66/67 to 68/69.

Pure helper module for J523-channel-move. No training, I/O, or mutation of inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
from jepa_play import read_action

SRC_SLICE = slice(66, 68)
DST_SLICE = slice(68, 70)
PATCH_ROWS = slice(64, None)
W1_SHAPE = (88, 110)
FRAME_WIDTH = 78
FRAME_STEPS = 5


def _as_np_fp32(name: str, value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype != np.float32:
        raise ValueError(f"{name} must have dtype float32, got {arr.dtype}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def relocate(
    base: Mapping[str, Any],
    tuned: Mapping[str, Any],
) -> dict[str, jnp.ndarray]:
    """Relocate tuned ``w1[64:, 66:68]`` into ``w1[64:, 68:70]`` on a copy of ``base``.

    Validates that:
    - ``base`` and ``tuned`` have the exact same keys, including ``"w1"``.
    - Every array is ``float32``, finite, and has identical shape in both dicts.
    - ``w1`` has shape ``(88, 110)``.
    - All entries are identical between ``base`` and ``tuned`` except
      ``w1[64:, 66:68]``.

    Returns a new dict of JAX ``float32`` arrays without mutating ``base`` or ``tuned``.
    """
    base_keys = set(base.keys())
    tuned_keys = set(tuned.keys())
    if base_keys != tuned_keys:
        missing = sorted(base_keys - tuned_keys)
        extra = sorted(tuned_keys - base_keys)
        raise ValueError(f"Parameter keys mismatch: missing={missing}, extra={extra}")
    if "w1" not in base_keys:
        raise ValueError("Parameter dict must contain 'w1'")

    out: dict[str, jnp.ndarray] = {}
    for key in sorted(base_keys):
        b_arr = _as_np_fp32(f"base[{key!r}]", base[key])
        t_arr = _as_np_fp32(f"tuned[{key!r}]", tuned[key])
        if b_arr.shape != t_arr.shape:
            raise ValueError(
                f"Shape mismatch for {key!r}: base={b_arr.shape}, tuned={t_arr.shape}"
            )
        if key == "w1":
            if b_arr.shape != W1_SHAPE:
                raise ValueError(
                    f"w1 must have shape {W1_SHAPE}, got {b_arr.shape}"
                )
            diff_mask = b_arr != t_arr
            allowed = np.zeros_like(diff_mask, dtype=bool)
            allowed[PATCH_ROWS, SRC_SLICE] = True
            if np.any(diff_mask & ~allowed):
                raise ValueError(
                    "tuned['w1'] differs from base['w1'] outside allowed w1[64:, 66:68]"
                )
            patched = b_arr.copy()
            patched[PATCH_ROWS, DST_SLICE] = t_arr[PATCH_ROWS, SRC_SLICE]
            out[key] = jnp.asarray(patched, dtype=jnp.float32)
        else:
            if not np.array_equal(b_arr, t_arr):
                raise ValueError(
                    f"tuned[{key!r}] differs from base[{key!r}]"
                )
            out[key] = jnp.asarray(b_arr.copy(), dtype=jnp.float32)

    read_action.validate_params(base)
    read_action.validate_params(tuned)
    return out


def move_frames(x: np.ndarray) -> np.ndarray:
    """Relocate probe frame features from slots 66/67 to 68/69 and zero source.

    Validates that ``x`` is a numpy ``float32`` array of shape ``(N, 5, 78)``,
    finite, with nonzero values allowed only in slots ``66:68``.
    Returns a new numpy ``float32`` array without mutating ``x``.
    """
    if not isinstance(x, np.ndarray):
        raise ValueError(f"x must be a numpy.ndarray, got {type(x).__name__}")
    if x.dtype != np.float32:
        raise ValueError(f"x must have dtype float32, got {x.dtype}")
    if x.ndim != 3 or x.shape[1:] != (FRAME_STEPS, FRAME_WIDTH):
        raise ValueError(
            f"x must have shape (N, {FRAME_STEPS}, {FRAME_WIDTH}), got {x.shape}"
        )
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains non-finite values")

    other = x.copy()
    other[:, :, SRC_SLICE] = 0.0
    if np.any(other != 0.0):
        raise ValueError("x must be zero outside slots 66:68")

    out = x.copy()
    out[:, :, DST_SLICE] = x[:, :, SRC_SLICE]
    out[:, :, SRC_SLICE] = 0.0
    return out


def guard(obs: np.ndarray) -> np.ndarray:
    """Validate a single ``float32`` finite observation ``(78,)`` has zero slots 68/69.

    Returns ``obs`` unchanged if valid; raises ``ValueError`` otherwise.
    """
    arr = np.asarray(obs)
    if arr.dtype != np.float32:
        raise ValueError(f"obs must have dtype float32, got {arr.dtype}")
    if arr.shape != (FRAME_WIDTH,):
        raise ValueError(f"obs must have shape ({FRAME_WIDTH},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("obs contains non-finite values")
    if np.any(arr[DST_SLICE] != 0.0):
        raise ValueError("obs legacy slots 68:70 must be zero")
    return obs
