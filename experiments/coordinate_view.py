"""J424-coordinate-view: Deterministic signed coordinate permutations.

Applies per-(epoch, task, world offset) signed permutations to the 30
non-landmark coordinates of ``current`` (``0:32``) and ``goal`` (``32:64``)
on memory (``task == 1``) and forced history-pair (``task == 2``) episodes.

Preserves:
  - Landmark coordinates 0 and 2 in both ``current`` and ``goal``.
  - All observation fields ``>= 64`` (including feedback slots 66/67).
  - All revision episodes (``task == 0``).
  - All labels (``actions``), ``valid``, ``reset``, ``keys``, and any other
    batch entries.

Always returns a new dict with freshly copied arrays (no shared mutable state).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

EXPERIMENT_ID: str = "J424-coordinate-view"
SEED_PREFIX: int = 424000

TASK_REVISION: int = 0
TASK_MEMORY: int = 1
TASK_FORCED: int = 2
TRANSFORM_TASKS: Tuple[int, ...] = (TASK_MEMORY, TASK_FORCED)

VEC_DIM: int = 32
PACK_DIM: int = 78
LANDMARK_INDICES: Tuple[int, ...] = (0, 2)
MOVABLE_INDICES: np.ndarray = np.array(
    [i for i in range(VEC_DIM) if i not in LANDMARK_INDICES],
    dtype=np.intp,
)
_SIGN_CHOICES: np.ndarray = np.array([-1, 1], dtype=np.int8)


def _validate_epoch(epoch: int) -> int:
    if isinstance(epoch, bool) or not isinstance(epoch, (int, np.integer)):
        raise ValueError(f"epoch must be a non-negative integer, got {epoch!r}")
    ep = int(epoch)
    if ep < 0:
        raise ValueError(f"epoch must be >= 0, got {ep}")
    return ep


def _copy_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray):
            out[k] = np.array(v, copy=True)
        else:
            out[k] = v
    return out


def sample_signed_permutation(
    epoch: int, task: int, offset: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(full_perm, full_signs)`` of shape ``(32,)`` for ``(epoch, task, offset)``.

    Uses ``np.random.default_rng(SeedSequence([424000, epoch, task, offset]))``,
    permutes the sorted 30 non-landmark indices, then draws ``choice([-1, 1], size=30)``.
    """
    ep = _validate_epoch(epoch)
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED_PREFIX, ep, int(task), int(offset)])
    )
    perm = rng.permutation(MOVABLE_INDICES)
    signs = rng.choice(_SIGN_CHOICES, size=len(MOVABLE_INDICES)).astype(
        np.float32, copy=False
    )

    full_perm = np.arange(VEC_DIM, dtype=np.intp)
    full_perm[MOVABLE_INDICES] = perm

    full_signs = np.ones((VEC_DIM,), dtype=np.float32)
    full_signs[MOVABLE_INDICES] = signs
    return full_perm, full_signs


def transform(
    batch: Dict[str, np.ndarray],
    epoch: int,
    *,
    identity: bool = False,
) -> Dict[str, np.ndarray]:
    """Return a new batch with deterministic signed coordinate permutations applied.

    Parameters
    ----------
    batch:
        Dict with at least ``obs`` ``[N, T, 78]`` and ``keys`` ``[N, >=2]``.
    epoch:
        Zero-based epoch index.
    identity:
        If True, return a fresh copy of ``batch`` without transforming any values.
    """
    ep = _validate_epoch(epoch)
    out = _copy_batch(batch)

    if identity:
        return out

    obs_src = np.asarray(batch["obs"])
    keys = np.asarray(batch["keys"])
    if obs_src.ndim != 3 or obs_src.shape[2] < 2 * VEC_DIM:
        raise ValueError(
            f"Expected obs shape [N, T, >= {2 * VEC_DIM}], got {obs_src.shape}"
        )
    if keys.ndim != 2 or keys.shape[0] != obs_src.shape[0] or keys.shape[1] < 2:
        raise ValueError(
            f"Expected keys shape [{obs_src.shape[0]}, >=2], got {keys.shape}"
        )

    obs_out = out["obs"]
    cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    for i in range(int(obs_src.shape[0])):
        task = int(keys[i, 0])
        if task not in TRANSFORM_TASKS:
            continue
        offset = int(keys[i, 1])
        key = (task, offset)
        if key not in cache:
            cache[key] = sample_signed_permutation(ep, task, offset)
        full_perm, full_signs = cache[key]

        row = obs_src[i]
        cur = row[:, :VEC_DIM][:, full_perm] * full_signs
        gol = row[:, VEC_DIM : 2 * VEC_DIM][:, full_perm] * full_signs
        obs_out[i, :, :VEC_DIM] = cur
        obs_out[i, :, VEC_DIM : 2 * VEC_DIM] = gol

    return out
