"""Live two-update lookup and revision environment (J339).

Reuses experiments.revision_world.make_world (d2=1) and
experiments.memory_world.MemoryEnv (overriding only _match_w_node).
Includes public-observation scripted controls (reference, ignore, always).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from experiments import revision_world
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_MISSING_EDGE,
    VEC_DIM,
    _unit_vec,
)
from experiments.memory_world import INERT_NODE_ID, MemoryEnv, MemoryWorld
from jepa_play.read_action import MEM_REPLY_SLOT, READ
from jepa_play.vector_memory import VectorMemory

FIRST_MODES: Tuple[str, ...] = ("keep", "flip")
SECOND_MODES: Tuple[str, ...] = ("keep", "flip", "clean", "absent")
SCRIPT_VARIANTS: Tuple[str, ...] = ("reference", "ignore", "always")

MEMORY_ROWS: int = revision_world.MEMORY_ROWS
BUDGET: int = revision_world.BUDGET

# Fixed distinct local node identities.
START_ID: int = revision_world.START_ID
PREVIEW_0_ID: int = revision_world.PREVIEW_0_ID
PREVIEW_1_ID: int = revision_world.PREVIEW_1_ID
D1_NEUTRAL_IDS: Tuple[int, ...] = revision_world.D1_NEUTRAL_IDS
Q1_ID: int = revision_world.Q_ID
REPLY1_FLIP_ID: int = revision_world.REPLY_FLIP_ID
REPLY1_KEEP_ID: int = revision_world.REPLY_KEEP_ID
Q2_ID: int = 15
REPLY2_FLIP_ID: int = 16
REPLY2_KEEP_ID: int = 17
D2_NEUTRAL_ID: int = revision_world.D2_NEUTRAL_IDS[0]
FORK_ID: int = revision_world.FORK_ID
LEAF_IDS: Tuple[int, int] = revision_world.LEAF_IDS

_EYE = np.eye(VEC_DIM, dtype=np.float32)
E0 = _EYE[0]
E2 = _EYE[2]
E3 = _EYE[3]
E4 = _EYE[4]
_ALT_RAW = E3 + np.float32(0.125) * E4
KEY_ALT = (_ALT_RAW / np.linalg.norm(_ALT_RAW)).astype(np.float32)

__all__ = [
    "BUDGET",
    "D1_NEUTRAL_IDS",
    "D2_NEUTRAL_ID",
    "E0",
    "E2",
    "E3",
    "E4",
    "FIRST_MODES",
    "FORK_ID",
    "KEY_ALT",
    "LEAF_IDS",
    "MEMORY_ROWS",
    "PREVIEW_0_ID",
    "PREVIEW_1_ID",
    "Q1_ID",
    "Q2_ID",
    "REPLY1_FLIP_ID",
    "REPLY1_KEEP_ID",
    "REPLY2_FLIP_ID",
    "REPLY2_KEEP_ID",
    "SCRIPT_VARIANTS",
    "SECOND_MODES",
    "START_ID",
    "LiveUpdatesEnv",
    "Script",
    "demo_actions",
    "make_env",
    "make_world",
]


def _validate_factors(
    d1: int,
    goal: int,
    order: int,
    key_order: int,
    first: str,
    second: str,
) -> None:
    if d1 not in (1, 2):
        raise ValueError(f"d1 must be 1 or 2, got {d1}")
    if goal not in (0, 1):
        raise ValueError(f"goal must be 0 or 1, got {goal}")
    if order not in (0, 1):
        raise ValueError(f"order must be 0 or 1, got {order}")
    if key_order not in (0, 1):
        raise ValueError(f"key_order must be 0 or 1, got {key_order}")
    if first not in FIRST_MODES:
        raise ValueError(f"first must be one of {FIRST_MODES}, got {first!r}")
    if second not in SECOND_MODES:
        raise ValueError(f"second must be one of {SECOND_MODES}, got {second!r}")


def _vec_match(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.allclose(a, b, atol=1e-5, rtol=1e-5))


def _is_query_key(vec: np.ndarray) -> bool:
    return _vec_match(vec, E3) or _vec_match(vec, KEY_ALT)


def make_world(
    seed: int,
    d1: int,
    goal: int,
    order: int,
    key_order: int,
    first: str,
    second: str,
) -> MemoryWorld:
    """Construct a deterministic live two-update MemoryWorld.

    Reuses revision_world.make_world with d2=1, then installs Q2, distinct
    reply nodes for Q1/Q2, leaves set by final parity, and one fixed 8-row
    VectorMemory with deterministic distractors independent of outcomes.
    """
    _validate_factors(d1, goal, order, key_order, first, second)

    base = revision_world.make_world(
        seed=seed,
        d1=d1,
        d2=1,
        order=order,
        goal=goal,
        mode=first,
    )

    # Independent deterministic draws for Q2 clean vec and distractors so
    # they never depend on order, goal, key_order, first, or second.
    rng = np.random.default_rng(np.int64(seed) * np.int64(1000003) + np.int64(339))
    q2_clean_vec = _unit_vec(rng)
    distractor_keys = [_unit_vec(rng) for _ in range(MEMORY_ROWS)]
    distractor_vals = [_unit_vec(rng) for _ in range(MEMORY_ROWS)]
    row_perm = rng.permutation(MEMORY_ROWS)

    p0 = base.node_vecs[PREVIEW_0_ID]
    p1 = base.node_vecs[PREVIEW_1_ID]
    goal_vec = base.goal_vec.copy()
    keep_val = base.node_vecs[REPLY1_KEEP_ID].copy()

    q1_key, q2_key = (E3.copy(), KEY_ALT.copy()) if key_order == 0 else (KEY_ALT.copy(), E3.copy())
    q2_vec = q2_clean_vec.copy() if second == "clean" else q2_key.copy()

    first_flip = int(first == "flip")
    second_flip = int(second == "flip")
    final_flip = first_flip ^ second_flip
    winning_side = order ^ goal ^ first_flip ^ second_flip
    goal_leaf_id = LEAF_IDS[winning_side]
    leaf_vecs = (p1.copy(), p0.copy()) if final_flip else (p0.copy(), p1.copy())

    node_vecs: Dict[int, np.ndarray] = {k: v.copy() for k, v in base.node_vecs.items()}
    node_vecs[Q1_ID] = q1_key.copy()
    node_vecs[REPLY1_FLIP_ID] = goal_vec.copy()
    node_vecs[REPLY1_KEEP_ID] = keep_val.copy()
    node_vecs[Q2_ID] = q2_vec.copy()
    node_vecs[REPLY2_FLIP_ID] = goal_vec.copy()
    node_vecs[REPLY2_KEEP_ID] = keep_val.copy()
    node_vecs[LEAF_IDS[0]] = leaf_vecs[0].copy()
    node_vecs[LEAF_IDS[1]] = leaf_vecs[1].copy()

    edges: Dict[Tuple[int, int], int] = dict(base.edges)
    # Q1 / reply1 lead to Q2 instead of directly to D2_NEUTRAL_ID.
    edges[(Q1_ID, 0)] = Q2_ID
    edges[(REPLY1_FLIP_ID, 0)] = Q2_ID
    edges[(REPLY1_KEEP_ID, 0)] = Q2_ID
    # Q2 / reply2 lead to D2_NEUTRAL_ID (d2=1).
    edges[(Q2_ID, 0)] = D2_NEUTRAL_ID
    edges[(REPLY2_FLIP_ID, 0)] = D2_NEUTRAL_ID
    edges[(REPLY2_KEEP_ID, 0)] = D2_NEUTRAL_ID

    keys = [k.copy() for k in distractor_keys]
    vals = [v.copy() for v in distractor_vals]
    # Row 0: Q1 entry (always present).
    keys[0] = q1_key.copy()
    vals[0] = goal_vec.copy() if first == "flip" else keep_val.copy()
    # Row 1: Q2 entry (omitted for clean and absent).
    if second in ("keep", "flip"):
        keys[1] = q2_key.copy()
        vals[1] = goal_vec.copy() if second == "flip" else keep_val.copy()

    keys_arr = np.stack(keys, axis=0).astype(np.float32)[row_perm]
    vals_arr = np.stack(vals, axis=0).astype(np.float32)[row_perm]
    memory = VectorMemory(keys_arr, vals_arr)

    w_vec_to_node = (
        (goal_vec.copy(), REPLY1_FLIP_ID),
        (keep_val.copy(), REPLY1_KEEP_ID),
        (goal_vec.copy(), REPLY2_FLIP_ID),
        (keep_val.copy(), REPLY2_KEEP_ID),
    )

    return MemoryWorld(
        seed=seed,
        delay=d1 + 1,
        order=order,
        goal=goal,
        mode=f"{first}_{second}",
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


class LiveUpdatesEnv(MemoryEnv):
    """MemoryEnv subclass returning distinct reply nodes based on pre-READ cursor."""

    def __init__(self, world: MemoryWorld) -> None:
        super().__init__(world)
        self._goal_vec = world.goal_vec
        self._keep_vec = world.node_vecs[REPLY1_KEEP_ID]

    def _match_w_node(self, vec: np.ndarray) -> int:
        if self._cursor_node == Q1_ID:
            if np.array_equal(vec, self._goal_vec):
                return REPLY1_FLIP_ID
            if np.array_equal(vec, self._keep_vec):
                return REPLY1_KEEP_ID
        elif self._cursor_node == Q2_ID:
            if np.array_equal(vec, self._goal_vec):
                return REPLY2_FLIP_ID
            if np.array_equal(vec, self._keep_vec):
                return REPLY2_KEEP_ID
        return INERT_NODE_ID


def make_env(
    seed: int,
    d1: int,
    goal: int,
    order: int,
    key_order: int,
    first: str,
    second: str,
) -> LiveUpdatesEnv:
    """Return a fresh LiveUpdatesEnv instance for the given factors."""
    return LiveUpdatesEnv(
        make_world(
            seed=seed,
            d1=d1,
            goal=goal,
            order=order,
            key_order=key_order,
            first=first,
            second=second,
        )
    )


def demo_actions(
    d1: int,
    goal: int,
    order: int,
    first: str,
    second: str,
) -> Tuple[int, ...]:
    """Return the exact reference action sequence for a live-updates episode."""
    _validate_factors(d1, goal, order, 0, first, second)

    # Start -> preview0 -> preview1 -> d1 neutrals -> Q1
    actions = [INSPECT_0] * (d1 + 3)
    # Q1 READ -> reply1 -> inspect0 to Q2
    actions.append(READ)
    actions.append(INSPECT_0)

    if second == "clean":
        # Skip clean Q2 via inspect0 -> d2 neutral
        actions.append(INSPECT_0)
    elif second == "absent":
        # READ Q2 (miss) -> immediate ABSTAIN
        actions.append(READ)
        actions.append(ABSTAIN)
        return tuple(actions)
    else:
        # keep or flip: READ Q2 -> reply2 -> inspect0 to d2 neutral
        actions.append(READ)
        actions.append(INSPECT_0)

    # One neutral (d2=1) -> inspect0 to fork
    actions.append(INSPECT_0)

    winning_side = order ^ goal ^ int(first == "flip") ^ int(second == "flip")
    actions.append(INSPECT_0 if winning_side == 0 else INSPECT_1)
    actions.append(ANSWER)
    return tuple(actions)


class Script:
    """Public-observation controller for live two-update episodes.

    Variants:
    - "reference": reads Q1, skips clean Q2, reads uncertain Q2, abstains on miss.
    - "ignore": reads Q1, always skips Q2.
    - "always": reads Q1, always reads Q2 (including clean).
    """

    def __init__(self, variant: str) -> None:
        if variant not in SCRIPT_VARIANTS:
            raise ValueError(
                f"variant must be one of {SCRIPT_VARIANTS}, got {variant!r}"
            )
        self.variant = variant
        self._phase = "start"
        self._side: int = 0

    def act(self, obs: np.ndarray) -> int:
        arr = np.asarray(obs, dtype=np.float32)
        current_vec = arr[:VEC_DIM]
        goal_vec = arr[VEC_DIM : 2 * VEC_DIM]
        mem_reply = bool(arr[MEM_REPLY_SLOT] > 0.5)
        last_outcome = int(np.argmax(arr[70:77]))

        if self._phase == "start":
            self._phase = "p0"
            return INSPECT_0

        if self._phase == "p0":
            if _vec_match(current_vec, goal_vec):
                self._side = 0
            self._phase = "p1"
            return INSPECT_0

        if self._phase == "p1":
            if _vec_match(current_vec, goal_vec):
                self._side = 1
            self._phase = "wait_q1"
            return INSPECT_0

        if self._phase == "wait_q1":
            if _is_query_key(current_vec):
                self._phase = "after_r1"
                return READ
            return INSPECT_0

        if self._phase == "after_r1":
            if mem_reply and _vec_match(current_vec, goal_vec):
                self._side ^= 1
            self._phase = "at_q2"
            return INSPECT_0

        if self._phase == "at_q2":
            if self.variant == "ignore":
                self._phase = "wait_fork"
                return INSPECT_0
            if self.variant == "always":
                self._phase = "after_r2"
                return READ
            # reference
            if _is_query_key(current_vec):
                self._phase = "after_r2"
                return READ
            self._phase = "wait_fork"
            return INSPECT_0

        if self._phase == "after_r2":
            if not mem_reply or last_outcome == OUTCOME_MISSING_EDGE:
                return ABSTAIN
            if _vec_match(current_vec, goal_vec):
                self._side ^= 1
            self._phase = "wait_fork"
            return INSPECT_0

        if self._phase == "wait_fork":
            if _vec_match(current_vec, E0):
                self._phase = "at_leaf"
                return INSPECT_0 if self._side == 0 else INSPECT_1
            return INSPECT_0

        return ANSWER
