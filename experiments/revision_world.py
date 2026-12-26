"""Model-owned checking and revision environment (J313).

Reuses experiments.memory_world.MemoryWorld and MemoryEnv unmodified.
No controller or scoring logic.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    _unit_vec,
)
from experiments.memory_world import MemoryEnv, MemoryWorld
from jepa_play.read_action import READ
from jepa_play.vector_memory import VectorMemory

MODES: Tuple[str, ...] = (
    "online_clean",
    "offline_clean",
    "flip",
    "keep",
    "absent",
    "offline_uncertain",
)
ONLINE_MODES: frozenset[str] = frozenset(
    {"online_clean", "flip", "keep", "absent"}
)
CLEAN_MODES: frozenset[str] = frozenset({"online_clean", "offline_clean"})
UNCERTAIN_MODES: frozenset[str] = frozenset(
    {"flip", "keep", "absent", "offline_uncertain"}
)

MEMORY_ROWS: int = 8
MAX_DELAY: int = 3
BUDGET: int = 16

# Fixed distinct local node identities.
START_ID: int = 0
PREVIEW_0_ID: int = 1
PREVIEW_1_ID: int = 2
D1_NEUTRAL_IDS: Tuple[int, ...] = (3, 4, 5)
Q_ID: int = 6
REPLY_FLIP_ID: int = 7
REPLY_KEEP_ID: int = 8
D2_NEUTRAL_IDS: Tuple[int, ...] = (9, 10, 11)
FORK_ID: int = 12
LEAF_IDS: Tuple[int, int] = (13, 14)

__all__ = [
    "BUDGET",
    "CLEAN_MODES",
    "D1_NEUTRAL_IDS",
    "D2_NEUTRAL_IDS",
    "FORK_ID",
    "LEAF_IDS",
    "MAX_DELAY",
    "MEMORY_ROWS",
    "MODES",
    "ONLINE_MODES",
    "PREVIEW_0_ID",
    "PREVIEW_1_ID",
    "Q_ID",
    "REPLY_FLIP_ID",
    "REPLY_KEEP_ID",
    "START_ID",
    "UNCERTAIN_MODES",
    "MemoryEnv",
    "MemoryWorld",
    "demo_actions",
    "make_world",
]


def _validate_factors(
    d1: int, d2: int, order: int, goal: int, mode: str
) -> None:
    if d1 not in (1, 2, 3):
        raise ValueError(f"d1 must be in 1..3, got {d1}")
    if d2 not in (1, 2, 3):
        raise ValueError(f"d2 must be in 1..3, got {d2}")
    if order not in (0, 1):
        raise ValueError(f"order must be 0 or 1, got {order}")
    if goal not in (0, 1):
        raise ValueError(f"goal must be 0 or 1, got {goal}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def make_world(
    seed: int,
    d1: int,
    d2: int,
    order: int,
    goal: int,
    mode: str,
) -> MemoryWorld:
    """Construct a deterministic revision-world MemoryWorld.

    All 32D FP32 unit vectors are drawn in invariant order across
    modes, order, goal, and delays.
    """
    _validate_factors(d1, d2, order, goal, mode)

    rng = np.random.default_rng(seed)
    eye = np.eye(32, dtype=np.float32)
    e0 = eye[0]
    e2 = eye[2]
    e3 = eye[3]

    vec_a = _unit_vec(rng)
    vec_b = _unit_vec(rng)
    d1_neutrals = [_unit_vec(rng) for _ in range(MAX_DELAY)]
    q_clean_vec = _unit_vec(rng)
    keep_val = _unit_vec(rng)
    d2_neutrals = [_unit_vec(rng) for _ in range(MAX_DELAY)]
    distractor_keys = [_unit_vec(rng) for _ in range(MEMORY_ROWS)]
    distractor_vals = [_unit_vec(rng) for _ in range(MEMORY_ROWS)]
    row_perm = rng.permutation(MEMORY_ROWS)

    p_vecs = (vec_a, vec_b) if order == 0 else (vec_b, vec_a)
    goal_vec = vec_a.copy() if goal == 0 else vec_b.copy()
    is_flip = mode == "flip"
    winning_side = order ^ goal ^ int(is_flip)
    goal_leaf_id = LEAF_IDS[winning_side]
    leaf_vecs = (p_vecs[1], p_vecs[0]) if is_flip else (p_vecs[0], p_vecs[1])
    q_vec = q_clean_vec if mode in CLEAN_MODES else e3

    node_vecs: Dict[int, np.ndarray] = {
        START_ID: e2.copy(),
        PREVIEW_0_ID: p_vecs[0].copy(),
        PREVIEW_1_ID: p_vecs[1].copy(),
        Q_ID: q_vec.copy(),
        REPLY_FLIP_ID: goal_vec.copy(),
        REPLY_KEEP_ID: keep_val.copy(),
        FORK_ID: e0.copy(),
        LEAF_IDS[0]: leaf_vecs[0].copy(),
        LEAF_IDS[1]: leaf_vecs[1].copy(),
    }

    edges: Dict[Tuple[int, int], int] = {
        (START_ID, 0): PREVIEW_0_ID,
        (PREVIEW_0_ID, 0): PREVIEW_1_ID,
    }

    prev = PREVIEW_1_ID
    for i in range(d1):
        nid = D1_NEUTRAL_IDS[i]
        node_vecs[nid] = d1_neutrals[i].copy()
        edges[(prev, 0)] = nid
        prev = nid
    edges[(prev, 0)] = Q_ID

    d2_start = D2_NEUTRAL_IDS[0]
    edges[(Q_ID, 0)] = d2_start
    edges[(REPLY_FLIP_ID, 0)] = d2_start
    edges[(REPLY_KEEP_ID, 0)] = d2_start

    prev = d2_start
    node_vecs[d2_start] = d2_neutrals[0].copy()
    for i in range(1, d2):
        nid = D2_NEUTRAL_IDS[i]
        node_vecs[nid] = d2_neutrals[i].copy()
        edges[(prev, 0)] = nid
        prev = nid
    edges[(prev, 0)] = FORK_ID

    edges[(FORK_ID, 0)] = LEAF_IDS[0]
    edges[(FORK_ID, 1)] = LEAF_IDS[1]

    w_vec_to_node = (
        (goal_vec.copy(), REPLY_FLIP_ID),
        (keep_val.copy(), REPLY_KEEP_ID),
    )

    memory: Optional[VectorMemory] = None
    if mode in ONLINE_MODES:
        keys = [k.copy() for k in distractor_keys]
        vals = [v.copy() for v in distractor_vals]
        if mode == "flip":
            keys[0] = e3.copy()
            vals[0] = goal_vec.copy()
        elif mode == "keep":
            keys[0] = e3.copy()
            vals[0] = keep_val.copy()

        keys_arr = np.stack(keys, axis=0).astype(np.float32)[row_perm]
        vals_arr = np.stack(vals, axis=0).astype(np.float32)[row_perm]
        memory = VectorMemory(keys_arr, vals_arr)

    return MemoryWorld(
        seed=seed,
        delay=d1 + d2,
        order=order,
        goal=goal,
        mode=mode,
        root_id=START_ID,
        fork_id=FORK_ID,
        goal_vec=goal_vec,
        goal_leaf_id=goal_leaf_id,
        node_vecs=node_vecs,
        edges=edges,
        w_vec_to_node=w_vec_to_node,
        memory=memory,
        budget=BUDGET,
    )


def demo_actions(
    d1: int,
    d2: int,
    order: int,
    goal: int,
    mode: str,
) -> Tuple[int, ...]:
    """Return the reference action sequence for a revision-world episode."""
    _validate_factors(d1, d2, order, goal, mode)

    actions = [INSPECT_0] * (d1 + 3)
    if mode == "offline_uncertain":
        actions.append(ABSTAIN)
        return tuple(actions)

    if mode in CLEAN_MODES:
        actions.extend([INSPECT_0] * (d2 + 1))
    elif mode == "absent":
        actions.append(READ)
        actions.append(ABSTAIN)
        return tuple(actions)
    else:
        # flip or keep
        actions.append(READ)
        actions.extend([INSPECT_0] * (d2 + 1))

    winning_side = order ^ goal ^ int(mode == "flip")
    actions.append(INSPECT_0 if winning_side == 0 else INSPECT_1)
    actions.append(ANSWER)
    return tuple(actions)
