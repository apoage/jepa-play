"""Dense orthogonal observation-view transform for J427.

Preserves coordinates 0 and 2 in both the current state (0:32) and goal (32:64),
and rotates the remaining sorted 30 coordinates with the same per-seed orthogonal
matrix. Leaves all coordinates >= 64 (including action feedback) untouched.
"""

from __future__ import annotations

import numpy as np

SEED_TAG = 427000
OBS_DIM = 78
BLOCK_DIM = 32
PRESERVED_INDICES = (0, 2)
TRANSFORM_INDICES = np.array(
    [i for i in range(BLOCK_DIM) if i not in PRESERVED_INDICES],
    dtype=np.int64,
)
SUBSPACE_DIM = len(TRANSFORM_INDICES)  # 30


def matrix(seed: int) -> np.ndarray:
    """Return a deterministic 30x30 float32 orthogonal matrix for ``seed``."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED_TAG, int(seed)]))
    raw = rng.standard_normal((SUBSPACE_DIM, SUBSPACE_DIM))
    q, r = np.linalg.qr(raw)
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    q = q * signs
    return np.ascontiguousarray(q, dtype=np.float32)


def apply(obs: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Return a fresh float32 (78,) observation with ``mat`` applied to cur and goal."""
    out = np.array(obs, dtype=np.float32, copy=True)
    if out.shape != (OBS_DIM,):
        raise ValueError(f"expected obs shape ({OBS_DIM},), got {out.shape}")
    m = np.asarray(mat, dtype=np.float32)
    if m.shape != (SUBSPACE_DIM, SUBSPACE_DIM):
        raise ValueError(
            f"expected matrix shape ({SUBSPACE_DIM}, {SUBSPACE_DIM}), got {m.shape}"
        )

    for offset in (0, BLOCK_DIM):
        idx = TRANSFORM_INDICES + offset
        vec = np.ascontiguousarray(out[idx], dtype=np.float32)
        out[idx] = m @ vec

    return out
