"""Mixed action-conditioned predictive world dataset builder (J606).

Calls ``experiments.predictive_world.build`` and independently transforms the
observed leaf pairs (``future``) and raw goal pairs (``goals``) using the
partner-dependent mixing law in FP32, without reading ``labels`` or modifying
pre-fork histories or metadata.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from experiments import predictive_world

PRIMARY_WEIGHT: np.float32 = np.float32(0.8)
PARTNER_WEIGHT: np.float32 = np.float32(0.6)
PARTNER_SHIFT: int = 7
OUTER_SHIFT: int = 11


def mix_pair(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Apply ``unit(roll(0.8 * first + 0.6 * roll(second, 7), 11))`` in FP32."""
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    combined = PRIMARY_WEIGHT * a + PARTNER_WEIGHT * np.roll(
        b, shift=PARTNER_SHIFT, axis=-1
    )
    shifted = np.roll(combined, shift=OUTER_SHIFT, axis=-1)
    norm = np.linalg.norm(shifted, axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("Cannot normalize zero vector in mixed_world transform")
    return (shifted / norm).astype(np.float32, copy=False)


def mix_pairs(pairs: np.ndarray) -> np.ndarray:
    """Transform paired vectors ``[..., 2, D]`` using each item's own and partner vector."""
    arr = np.asarray(pairs, dtype=np.float32)
    if arr.ndim < 2 or arr.shape[-2] != 2:
        raise ValueError(f"Expected shape [..., 2, D], got {arr.shape}")
    out0 = mix_pair(arr[..., 0, :], arr[..., 1, :])
    out1 = mix_pair(arr[..., 1, :], arr[..., 0, :])
    return np.stack([out0, out1], axis=-2).astype(np.float32, copy=False)


def build(
    seeds: Sequence[int],
    delays: Sequence[int],
    layouts: Sequence[int],
) -> Dict[str, np.ndarray]:
    """Build the mixed predictive dataset with the same API as ``predictive_world.build``."""
    base = predictive_world.build(seeds, delays, layouts)
    mixed_future = mix_pairs(base["future"])
    mixed_goals = mix_pairs(base["goals"])
    return {
        "x": base["x"],
        "mask": base["mask"],
        "future": mixed_future,
        "goals": mixed_goals,
        "labels": base["labels"],
        "seed": base["seed"],
        "delay": base["delay"],
        "layout": base["layout"],
        "order": base["order"],
    }
