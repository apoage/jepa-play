"""Construct name-observation view dicts for frozen return_choice policies (J762)."""

from __future__ import annotations

from typing import Dict, Mapping

import numpy as np

NUM_PAIRS: int = 23
NUM_ITEMS: int = NUM_PAIRS * 2
VEC_DIM: int = 32
OUTPUT_KEYS = ("x", "actions", "mask", "current", "queries")


def _validate_bank(arr: object, name: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 2 or a.shape != (NUM_ITEMS, VEC_DIM):
        raise ValueError(f"{name} must have shape ({NUM_ITEMS}, {VEC_DIM}), got {a.shape}")
    if a.dtype != np.float32:
        raise ValueError(f"{name} must have dtype float32, got {a.dtype}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def view(
    data: Mapping[str, np.ndarray],
    canonical: np.ndarray,
    queries: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Return a new dict of ONLY ``x, actions, mask, current, queries``.

    Replaces ``x[:, 1]`` and ``x[:, 3]`` with the corresponding adjacent pair
    from ``canonical`` in presentation order (reversed for ``order == 1``).
    Sets query positions 0 and 1 to the corresponding ``queries`` pair in the
    same presentation order, and query position 2 to the first member of the
    next pair modulo 23 as an unrelated lure.

    Does not read ``labels``, ``slot``, or ``future`` and never mutates inputs.
    """
    can = _validate_bank(canonical, "canonical")
    qry = _validate_bank(queries, "queries")

    x_src = np.asarray(data["x"])
    actions_src = np.asarray(data["actions"])
    mask_src = np.asarray(data["mask"])
    current_src = np.asarray(data["current"])
    seed_src = np.asarray(data["seed"])
    order_src = np.asarray(data["order"])

    if x_src.ndim != 3 or x_src.shape[1] < 4 or x_src.shape[2] != VEC_DIM:
        raise ValueError(
            f"data['x'] must have shape (N, T>=4, {VEC_DIM}), got {x_src.shape}"
        )
    n = int(x_src.shape[0])
    t = int(x_src.shape[1])

    if actions_src.shape != (n, t):
        raise ValueError(
            f"data['actions'] must have shape ({n}, {t}), got {actions_src.shape}"
        )
    if mask_src.shape != (n, t):
        raise ValueError(
            f"data['mask'] must have shape ({n}, {t}), got {mask_src.shape}"
        )
    if current_src.shape != (n, VEC_DIM):
        raise ValueError(
            f"data['current'] must have shape ({n}, {VEC_DIM}), got {current_src.shape}"
        )
    if seed_src.shape != (n,):
        raise ValueError(f"data['seed'] must have shape ({n},), got {seed_src.shape}")
    if order_src.shape != (n,):
        raise ValueError(f"data['order'] must have shape ({n},), got {order_src.shape}")
    if not np.all((order_src == 0) | (order_src == 1)):
        raise ValueError("data['order'] must contain only 0 or 1")

    unique_seeds = np.unique(seed_src)
    if unique_seeds.shape[0] > NUM_PAIRS:
        raise ValueError(
            f"Expected at most {NUM_PAIRS} unique seeds, got {unique_seeds.shape[0]}"
        )
    seed_to_pair = {int(s): idx for idx, s in enumerate(unique_seeds)}

    x_out = x_src.copy()
    actions_out = actions_src.copy()
    mask_out = mask_src.copy()
    current_out = current_src.copy()
    queries_out = np.empty((n, 3, VEC_DIM), dtype=np.float32)

    for i in range(n):
        pair_idx = seed_to_pair[int(seed_src[i])]
        first = 2 * pair_idx
        second = first + 1
        if int(order_src[i]) == 0:
            p0, p1 = first, second
        else:
            p0, p1 = second, first
        lure_idx = 2 * ((pair_idx + 1) % NUM_PAIRS)

        x_out[i, 1] = can[p0]
        x_out[i, 3] = can[p1]
        queries_out[i, 0] = qry[p0]
        queries_out[i, 1] = qry[p1]
        queries_out[i, 2] = qry[lure_idx]

    return {
        "x": x_out,
        "actions": actions_out,
        "mask": mask_out,
        "current": current_out,
        "queries": queries_out,
    }
