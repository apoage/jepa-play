"""Optional external-memory bridge-gap environment (J293).

DEV-only world and environment exposing a single READ=6 action backed by
jepa_play.vector_memory.VectorMemory and jepa_play.read_action.with_memory.
No controller or scoring logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from experiments.branch_clock import pack
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_DEAD_EDGE,
    OUTCOME_INITIAL,
    OUTCOME_INVALID,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    OUTCOME_RESTORED,
    OUTCOME_SAVED,
    RETURN,
    SAVE,
    VEC_DIM,
    Observation,
    _make_obs,
    _unit_vec,
)
from jepa_play.read_action import NUM_ACTIONS, READ, with_memory
from jepa_play.vector_memory import VectorMemory

MODES: Tuple[str, ...] = (
    "offline_complete",
    "online_complete",
    "offline_gap",
    "clean",
    "absent",
    "conflict",
    "spoof",
)
GAP_MODES: frozenset[str] = frozenset(
    {"offline_gap", "clean", "absent", "conflict", "spoof"}
)
ONLINE_MODES: frozenset[str] = frozenset(
    {"online_complete", "clean", "absent", "conflict", "spoof"}
)
MEMORY_ROWS: int = 8
MAX_DELAY: int = 3

# Fixed distinct local node identities (previews != leaves).
START_ID: int = 0
PREVIEW_0_ID: int = 1
PREVIEW_1_ID: int = 2
NEUTRAL_IDS: Tuple[int, ...] = (3, 4, 5)
FORK_ID: int = 6
U_IDS: Tuple[int, int] = (7, 8)
W_IDS: Tuple[int, int] = (9, 10)
LEAF_IDS: Tuple[int, int] = (11, 12)
INERT_NODE_ID: int = -1


@dataclass(frozen=True)
class MemoryWorld:
    """Immutable bridge-gap graph with optional VectorMemory."""

    seed: int
    delay: int
    order: int
    goal: int
    mode: str
    root_id: int
    fork_id: int
    goal_vec: np.ndarray
    goal_leaf_id: int
    node_vecs: Dict[int, np.ndarray]
    edges: Dict[Tuple[int, int], int]
    w_vec_to_node: Tuple[Tuple[np.ndarray, int], ...]
    memory: Optional[VectorMemory]
    budget: int


def make_world(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
) -> MemoryWorld:
    """Construct a deterministic bridge-gap MemoryWorld.

    The same opaque unit vectors are drawn per seed across all factor
    combinations (delay, order, goal, mode).
    """
    if delay not in (1, 2, 3):
        raise ValueError(f"delay must be in 1..3, got {delay}")
    if order not in (0, 1):
        raise ValueError(f"order must be 0 or 1, got {order}")
    if goal not in (0, 1):
        raise ValueError(f"goal must be 0 or 1, got {goal}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    # Draw a fixed pool of opaque unit vectors per seed so no factor shifts RNG.
    rng = np.random.default_rng(seed)
    # Shared landmarks identify the phase, never the correct side.
    e2 = np.eye(32, dtype=np.float32)[2]
    e0 = np.eye(32, dtype=np.float32)[0]
    vec_a = _unit_vec(rng)
    vec_b = _unit_vec(rng)
    neutral_vecs = [_unit_vec(rng) for _ in range(MAX_DELAY)]
    u_vecs = [_unit_vec(rng), _unit_vec(rng)]
    w_vecs = [_unit_vec(rng), _unit_vec(rng)]
    distractor_keys = [_unit_vec(rng) for _ in range(MEMORY_ROWS)]
    distractor_vals = [_unit_vec(rng) for _ in range(MEMORY_ROWS)]
    row_perm = rng.permutation(MEMORY_ROWS)

    p_vecs = (vec_a, vec_b) if order == 0 else (vec_b, vec_a)
    goal_vec = vec_a.copy() if goal == 0 else vec_b.copy()
    winning_side = 0 if (order == goal) else 1
    goal_leaf_id = LEAF_IDS[winning_side]

    node_vecs: Dict[int, np.ndarray] = {
        START_ID: e2.copy(),
        PREVIEW_0_ID: p_vecs[0].copy(),
        PREVIEW_1_ID: p_vecs[1].copy(),
        FORK_ID: e0.copy(),
        U_IDS[0]: u_vecs[0].copy(),
        U_IDS[1]: u_vecs[1].copy(),
        W_IDS[0]: w_vecs[0].copy(),
        W_IDS[1]: w_vecs[1].copy(),
        LEAF_IDS[0]: p_vecs[0].copy(),
        LEAF_IDS[1]: p_vecs[1].copy(),
    }
    edges: Dict[Tuple[int, int], int] = {
        (START_ID, 0): PREVIEW_0_ID,
        (PREVIEW_0_ID, 0): PREVIEW_1_ID,
    }

    prev = PREVIEW_1_ID
    for i in range(delay):
        nid = NEUTRAL_IDS[i]
        node_vecs[nid] = neutral_vecs[i].copy()
        edges[(prev, 0)] = nid
        prev = nid
    edges[(prev, 0)] = FORK_ID

    for side in (0, 1):
        edges[(FORK_ID, side)] = U_IDS[side]
        if mode not in GAP_MODES:
            edges[(U_IDS[side], 0)] = W_IDS[side]
        edges[(W_IDS[side], 0)] = LEAF_IDS[side]

    w_vec_to_node = (
        (w_vecs[0].copy(), W_IDS[0]),
        (w_vecs[1].copy(), W_IDS[1]),
    )

    memory: Optional[VectorMemory] = None
    if mode in ONLINE_MODES:
        keys = [k.copy() for k in distractor_keys[:MEMORY_ROWS]]
        vals = [v.copy() for v in distractor_vals[:MEMORY_ROWS]]
        if mode in ("online_complete", "clean"):
            keys[0] = u_vecs[0].copy()
            vals[0] = w_vecs[0].copy()
            keys[1] = u_vecs[1].copy()
            vals[1] = w_vecs[1].copy()
        elif mode == "conflict":
            keys[0] = u_vecs[0].copy()
            vals[0] = w_vecs[1].copy()
            keys[1] = u_vecs[1].copy()
            vals[1] = w_vecs[0].copy()
        elif mode == "spoof":
            keys[0] = u_vecs[0].copy()
            vals[0] = p_vecs[0].copy()
            keys[1] = u_vecs[1].copy()
            vals[1] = p_vecs[1].copy()
        elif mode == "absent":
            # Both u keys replaced by distractors.
            pass

        keys_arr = np.stack(keys, axis=0).astype(np.float32)[row_perm]
        vals_arr = np.stack(vals, axis=0).astype(np.float32)[row_perm]
        memory = VectorMemory(keys_arr, vals_arr)

    return MemoryWorld(
        seed=seed,
        delay=delay,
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
        budget=delay + 9,
    )


class MemoryEnv:
    """Single-episode environment for bridge-gap memory control."""

    def __init__(self, world: MemoryWorld) -> None:
        self._world = world
        self.budget: int = world.budget
        self._cursor_node: int = world.root_id
        self._cursor_vec: np.ndarray = world.node_vecs[world.root_id].copy()
        self._bookmark_node: Optional[int] = None
        self._bookmark_vec: Optional[np.ndarray] = None
        self._ops_used: int = 0
        self._done: bool = False
        self._terminated_by: str = ""
        self.reads: int = 0
        self.scans: int = 0
        self.invalid: int = 0

    @property
    def at_goal(self) -> bool:
        """Evaluator-only: True iff cursor is on the actual correct final leaf."""
        return self._cursor_node == self._world.goal_leaf_id

    def _pack_obs(
        self,
        last_action: Optional[int],
        last_outcome: int,
        *,
        available: bool,
        reply: bool,
    ) -> np.ndarray:
        obs_action = None if (last_action is None or last_action == READ) else last_action
        obs = _make_obs(
            current_vec=self._cursor_vec,
            goal_vec=self._world.goal_vec,
            last_action=obs_action,
            last_outcome=last_outcome,
            ops_used=self._ops_used,
            max_ops=self.budget,
        )
        return with_memory(pack(obs), available=available, reply=reply)

    def _match_w_node(self, vec: np.ndarray) -> int:
        for w_vec, w_id in self._world.w_vec_to_node:
            if np.array_equal(vec, w_vec):
                return w_id
        return INERT_NODE_ID

    def reset(self) -> np.ndarray:
        self._cursor_node = self._world.root_id
        self._cursor_vec = self._world.node_vecs[self._world.root_id].copy()
        self._bookmark_node = None
        self._bookmark_vec = None
        self._ops_used = 0
        self._done = False
        self._terminated_by = ""
        self.reads = 0
        self.scans = 0
        self.invalid = 0
        return self._pack_obs(
            last_action=None,
            last_outcome=OUTCOME_INITIAL,
            available=(self._world.memory is not None),
            reply=False,
        )

    def step(self, action: int) -> Tuple[np.ndarray, int, bool]:
        if self._done:
            raise RuntimeError("Episode already terminated.")
        if action not in range(NUM_ACTIONS):
            raise ValueError(f"Invalid action id: {action}")

        self._ops_used += 1
        outcome = OUTCOME_INVALID
        reply = False

        if action == SAVE:
            self._bookmark_node = self._cursor_node
            self._bookmark_vec = self._cursor_vec.copy()
            outcome = OUTCOME_SAVED

        elif action in (INSPECT_0, INSPECT_1):
            label = 0 if action == INSPECT_0 else 1
            edge = (self._cursor_node, label)
            if edge in self._world.edges:
                self._cursor_node = self._world.edges[edge]
                self._cursor_vec = self._world.node_vecs[self._cursor_node].copy()
                outcome = OUTCOME_MOVED
            elif (
                label == 1
                and self._cursor_node != self._world.root_id
                and self._cursor_node != self._world.fork_id
            ):
                outcome = OUTCOME_DEAD_EDGE
            else:
                outcome = OUTCOME_MISSING_EDGE

        elif action == RETURN:
            if self._bookmark_node is None or self._bookmark_vec is None:
                outcome = OUTCOME_INVALID
                self.invalid += 1
            else:
                self._cursor_node = self._bookmark_node
                self._cursor_vec = self._bookmark_vec.copy()
                outcome = OUTCOME_RESTORED

        elif action == READ:
            self.reads += 1
            if self._world.memory is None:
                outcome = OUTCOME_INVALID
                self.invalid += 1
            else:
                result = self._world.memory.lookup(self._cursor_vec)
                self.scans += result.scans
                if result.value is None:
                    outcome = OUTCOME_MISSING_EDGE
                else:
                    self._cursor_vec = result.value.copy()
                    self._cursor_node = self._match_w_node(self._cursor_vec)
                    outcome = OUTCOME_MOVED
                    reply = True

        elif action == ANSWER:
            self._done = True
            self._terminated_by = "ANSWER"
            outcome = OUTCOME_INITIAL

        elif action == ABSTAIN:
            self._done = True
            self._terminated_by = "ABSTAIN"
            outcome = OUTCOME_INITIAL

        if not self._done and self._ops_used >= self.budget:
            self._done = True
            self._terminated_by = "TIMEOUT"

        packed = self._pack_obs(
            last_action=action,
            last_outcome=outcome,
            available=False,
            reply=reply,
        )
        return packed, outcome, self._done
