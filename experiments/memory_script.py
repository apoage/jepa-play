"""Observation-only scripted control for the optional-memory branch world (J294).

This is a hand-coded ceiling and imitation-target generator, not a learned model.
It consumes only the 78-float FP32 packed observation vector produced by
``read_action.with_memory`` on a restricted ``branch_env`` pack:

- ``packed[0:32]``: current node unit vector
- ``packed[32:64]``: goal unit vector
- ``packed[64]``: memory availability bit (t0 only)
- ``packed[65]``: memory reply bit (observation immediately after a READ hit)
- ``packed[66:70]``: reserved zeros
- ``packed[70:77]``: last_outcome one-hot (branch_env ordering)
- ``packed[77]``: reserved zero

No metadata, time/budget, hidden flags, goal indices, simulator calls, or
action masks are used.

Limitations:
- Hand-coded skill; cannot infer provenance from identical observations.
- A *clean lie* (a memory reply that points to a decoy node whose edge 0 leads
  to a valid-looking node matching the goal vector) cannot be identified from
  observations alone because the reply is locally consistent with a true edge.
- A *spoof* (a reply that lands directly on the goal vector without a traversed
  edge 0) is caught by always issuing ``INSPECT_0`` after a READ hit and
  requiring ``OUTCOME_MOVED`` onto the goal vector before ``ANSWER``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_INITIAL,
    OUTCOME_INVALID,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    VEC_DIM,
)

READ: int = 6

OBS_DIM: int = 78
MEM_AVAILABLE_SLOT: int = 64
MEM_REPLY_SLOT: int = 65
OUTCOME_START: int = 70
OUTCOME_END: int = 77

FORK = np.eye(VEC_DIM, dtype=np.float32)[0]

Strategy = Literal["selective", "always", "never"]
_VALID_STRATEGIES = ("selective", "always", "never")


def _extract_outcome(packed: np.ndarray) -> int:
    return int(np.argmax(packed[OUTCOME_START:OUTCOME_END]))


def _vecs_match(a: np.ndarray, b: np.ndarray) -> bool:
    return np.array_equal(a, b)


class MemoryScript:
    """Fresh-per-episode observation-only scripted policy for J294.

    Strategies:
    - ``"selective"``: attempt one ``READ`` on the first missing edge only if
      the connectivity bit at t0 (``packed[64]``) was set; otherwise ``ABSTAIN``.
    - ``"always"``: always attempt one ``READ`` on the first missing edge
      irrespective of availability.
    - ``"never"``: always ``ABSTAIN`` on the first missing edge.
    """

    def __init__(self, strategy: Strategy = "selective") -> None:
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(
                f"Unknown strategy {strategy!r}; expected one of {_VALID_STRATEGIES}"
            )
        self.strategy: Strategy = strategy
        self.mem_available: bool = False
        self.side: int | None = None
        self.read_attempted: bool = False
        self.phase: str = "start"

    def act(self, packed: np.ndarray) -> int:
        arr = np.asarray(packed, dtype=np.float32)
        if arr.shape != (OBS_DIM,):
            raise ValueError(f"Expected packed shape ({OBS_DIM},), got {arr.shape}")

        cur_vec = arr[:VEC_DIM]
        goal_vec = arr[VEC_DIM : 2 * VEC_DIM]
        mem_avail = bool(arr[MEM_AVAILABLE_SLOT] > 0.5)
        mem_reply = bool(arr[MEM_REPLY_SLOT] > 0.5)
        outcome = _extract_outcome(arr)

        if self.phase == "start":
            if outcome != OUTCOME_INITIAL:
                # Defensive: if invoked mid-episode without reset, stay safe.
                return ABSTAIN
            self.mem_available = mem_avail
            self.phase = "preview_p0"
            return INSPECT_0

        if self.phase == "preview_p0":
            # First observation after start: match preview P0 to goal.
            self.side = 0 if _vecs_match(cur_vec, goal_vec) else 1
            self.phase = "seek_fork"
            return INSPECT_0

        if self.phase == "seek_fork":
            if np.array_equal(cur_vec, FORK):
                self.phase = "follow"
                return INSPECT_1 if self.side else INSPECT_0
            return INSPECT_0

        if self.phase == "follow":
            if outcome == OUTCOME_MISSING_EDGE:
                return self._handle_gap()
            if outcome == OUTCOME_MOVED:
                if _vecs_match(cur_vec, goal_vec):
                    return ANSWER
                return INSPECT_0
            return ABSTAIN

        if self.phase == "await_read":
            if mem_reply and outcome == OUTCOME_MOVED:
                # Always verify via INSPECT_0 after a READ hit, even if cur_vec
                # already matches goal_vec (direct goal spoof is unsupported).
                self.phase = "after_read_inspect"
                return INSPECT_0
            if outcome in (OUTCOME_MISSING_EDGE, OUTCOME_INVALID):
                return ABSTAIN
            return ABSTAIN

        if self.phase == "after_read_inspect":
            if outcome == OUTCOME_MOVED and _vecs_match(cur_vec, goal_vec):
                return ANSWER
            return ABSTAIN

        return ABSTAIN

    def _handle_gap(self) -> int:
        if self.read_attempted:
            return ABSTAIN
        if self.strategy == "never":
            return ABSTAIN
        if self.strategy == "always":
            self.read_attempted = True
            self.phase = "await_read"
            return READ
        # selective
        if self.mem_available:
            self.read_attempted = True
            self.phase = "await_read"
            return READ
        return ABSTAIN
