"""J498-reverse-route: Opposite-first observation-only routing policy and controls.

Provides ``make_policy(variant)`` returning a fresh observation-only controller
with ``.act(obs78) -> int`` for:
  - ``reverse``: remembers tentative side via preview, saves at fork, tries the
    opposite side first, answers on goal match; otherwise on missing edge (still
    at fork) tries tentative, or on moved mismatch returns and tries tentative.
    If tentative mismatches, inspects edge 0 once and answers only on moved
    match else abstains. No clock, no reads, no latent world/task fields.
  - ``immediate``: ``composed_run.ScriptController("never")`` (tentative-first
    with immediate return on mismatch, no reads).
  - ``explore``: ``revisit_run.ExploreScriptController()`` (tentative-first,
    always probing edge 0 once after mismatch).
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from experiments import composed_run, revisit_run
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    RETURN,
    SAVE,
    VEC_DIM,
)

EXPERIMENT_ID: str = "J498-reverse-route"
VARIANTS: Tuple[str, ...] = ("reverse", "immediate", "explore")


class ReverseController:
    """Observation-only opposite-first controller with no clock or reads."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._phase: str = "walk_to_fork"
        self._step_idx: int = 0
        self._tentative_side: int = 0

    def act(self, obs: np.ndarray) -> int:
        obs_arr = np.asarray(obs, dtype=np.float32)
        last_outcome = int(np.argmax(obs_arr[70:77]))
        cur = obs_arr[:VEC_DIM]
        goal = obs_arr[VEC_DIM : 2 * VEC_DIM]
        self._step_idx += 1

        if self._phase == "walk_to_fork":
            if composed_run._obs_vec_equal(cur, composed_run.FORK_VEC):
                self._phase = "after_save"
                return SAVE
            if self._step_idx == 1 and composed_run._obs_vec_equal(cur, goal):
                self._tentative_side = 0
            elif self._step_idx == 2 and composed_run._obs_vec_equal(cur, goal):
                self._tentative_side = 1
            return INSPECT_0

        if self._phase == "after_save":
            self._phase = "check_opposite"
            return INSPECT_1 if self._tentative_side == 0 else INSPECT_0

        if self._phase == "check_opposite":
            if last_outcome == OUTCOME_MOVED:
                if composed_run._obs_vec_equal(cur, goal):
                    return ANSWER
                self._phase = "at_fork_after_opp_return"
                return RETURN
            if last_outcome == OUTCOME_MISSING_EDGE:
                self._phase = "check_tentative"
                return INSPECT_0 if self._tentative_side == 0 else INSPECT_1
            return ABSTAIN

        if self._phase == "at_fork_after_opp_return":
            self._phase = "check_tentative"
            return INSPECT_0 if self._tentative_side == 0 else INSPECT_1

        if self._phase == "check_tentative":
            if last_outcome == OUTCOME_MOVED:
                if composed_run._obs_vec_equal(cur, goal):
                    return ANSWER
                self._phase = "check_tentative_leaf"
                return INSPECT_0
            return ABSTAIN

        if self._phase == "check_tentative_leaf":
            if last_outcome == OUTCOME_MOVED and composed_run._obs_vec_equal(cur, goal):
                return ANSWER
            return ABSTAIN

        return ABSTAIN


def make_policy(variant: str) -> Any:
    """Return a fresh observation-only controller for ``variant``."""
    if variant == "reverse":
        return ReverseController()
    if variant == "immediate":
        return composed_run.ScriptController("never")
    if variant == "explore":
        return revisit_run.ExploreScriptController()
    raise ValueError(f"Unsupported variant {variant!r}; expected one of {VARIANTS}")
