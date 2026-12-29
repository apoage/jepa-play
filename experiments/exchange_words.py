"""Semantic goal transfer fixture for the exchange planner (J889, Ideas 01 & 09).

Pure NumPy fixture building paired canonical, synonym, and cyclically-shifted
synonym goal arrays from validated (16, 2, 2, 32) unit-length projected vectors.
No teacher calls, no normalization/alignment tricks, no oracle leakage.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

NUM_PAIRS: int = 16
NUM_OBJECTS: int = NUM_PAIRS * 2  # 32 distinct objects
PROJ_DIM: int = 32
UNIT_TOL: float = 1e-3
VALID_NS: Tuple[int, ...] = (3, 5, 8, 16)
PROJECTED_SHAPE: Tuple[int, ...] = (NUM_PAIRS, 2, 2, PROJ_DIM)


def _validate_projected(projected: np.ndarray) -> np.ndarray:
    arr = np.asarray(projected)
    if arr.dtype != np.float32:
        raise ValueError(f"projected must be float32, got {arr.dtype}")
    if arr.shape != PROJECTED_SHAPE:
        raise ValueError(f"projected must have shape {PROJECTED_SHAPE}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("projected contains NaN or Inf")
    norms = np.linalg.norm(arr, axis=-1)
    if not np.allclose(norms, 1.0, atol=UNIT_TOL):
        raise ValueError(
            f"projected vectors must be unit length (tol={UNIT_TOL}), "
            f"got min={norms.min():.6f} max={norms.max():.6f}"
        )
    return arr


def make(
    projected: np.ndarray,
    n: int,
    seed: int,
    batch: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build semantic goal transfer arrays for the exchange planner.

    Args:
        projected: Validated unit finite float32 array of shape (16, 2, 2, 32)
            from ``alias_inputs.project``, representing 32 distinct objects
            each with a canonical (index 0) and synonym (index 1) vector.
        n: Number of slots per row; must be one of (3, 5, 8, 16).
        seed: Seed for ``np.random.default_rng``.
        batch: Number of rows to generate (default 512).

    Returns:
        Tuple ``(start, exact, alias, shuffled, goal, ids)``:
        - start: float32 [batch, n, 32] sampled canonical vectors.
        - exact: float32 [batch, n, 32] canonical vectors permuted per goal.
        - alias: float32 [batch, n, 32] synonym vectors permuted per goal.
        - shuffled: float32 [batch, n, 32] synonym vectors cyclically shifted
          by one within the selected object set BEFORE goal permutation.
        - goal: int32 [batch, n] goal permutation of 0..n-1.
        - ids: int32 [batch, n] distinct object ids sampled from 0..31.
    """
    proj = _validate_projected(projected)
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or int(n) not in VALID_NS:
        raise ValueError(f"n must be one of {VALID_NS}, got {n!r}")
    if not isinstance(batch, (int, np.integer)) or isinstance(batch, bool) or int(batch) < 0:
        raise ValueError(f"batch must be a non-negative integer, got {batch!r}")

    slots = int(n)
    b = int(batch)
    q = b // 4

    objects = proj.reshape(NUM_OBJECTS, 2, PROJ_DIM)
    canon_bank = objects[:, 0, :]
    syn_bank = objects[:, 1, :]

    rng = np.random.default_rng(seed)
    start = np.empty((b, slots, PROJ_DIM), dtype=np.float32)
    exact = np.empty((b, slots, PROJ_DIM), dtype=np.float32)
    alias = np.empty((b, slots, PROJ_DIM), dtype=np.float32)
    shuffled = np.empty((b, slots, PROJ_DIM), dtype=np.float32)
    goal = np.empty((b, slots), dtype=np.int32)
    ids = np.empty((b, slots), dtype=np.int32)

    base = np.arange(slots, dtype=np.int32)
    for row in range(b):
        row_ids = rng.choice(NUM_OBJECTS, size=slots, replace=False).astype(np.int32)
        if row < q:
            row_goal = base.copy()
        elif row < 2 * q:
            row_goal = base.copy()
            i, j = rng.choice(slots, size=2, replace=False)
            row_goal[i], row_goal[j] = row_goal[j], row_goal[i]
        else:
            row_goal = rng.permutation(slots).astype(np.int32)

        row_canon = canon_bank[row_ids]
        row_syn = syn_bank[row_ids]
        row_syn_shifted = np.roll(row_syn, shift=1, axis=0)

        ids[row] = row_ids
        goal[row] = row_goal
        start[row] = row_canon
        exact[row] = row_canon[row_goal]
        alias[row] = row_syn[row_goal]
        shuffled[row] = row_syn_shifted[row_goal]

    return start, exact, alias, shuffled, goal, ids
