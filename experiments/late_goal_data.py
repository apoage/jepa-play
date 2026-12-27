"""J535-late-goal-data: Goal-free controlled-intervention dataset builder.

Builds ``(obs, y)`` pairs for testing whether a frozen recurrent state stores
which opaque destination follows each action when no goal was supplied:
- Uses ``memory_world.make_world(seed, delay, order, 0, 'offline_complete')``.
- Replaces ``goal_vec`` with an all-zero FP32 vector before any reset.
- Feeds observations through ``wait_stream._FeedbackMemoryEnv`` with the real
  ``feedback_batch.encode``.
- Takes ``delay + 3`` ``INSPECT_0`` moves to reach the fork (``delay + 4``
  frames including reset).
- From identical deep copies of the fork environment, runs ``INSPECT_0`` or
  ``INSPECT_1`` followed by two ``INSPECT_0`` moves to the actual leaves.
- Sets ``y = leaf_0 - leaf_1`` (FP32, 32D) from the observed leaf vectors only.

No fitting, no weights, no goal-metadata labels.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Sequence, Tuple

import numpy as np

from experiments import branch_env, feedback_batch, memory_world, wait_stream

EXPERIMENT_ID: str = "J535-late-goal-data"
MODE: str = "offline_complete"
ORDERS: Tuple[int, int] = (0, 1)
VEC_DIM: int = branch_env.VEC_DIM
PACK_DIM: int = feedback_batch.PACK_DIM
GOAL_SLICE = slice(VEC_DIM, 2 * VEC_DIM)
FEEDBACK_SLOT_0: int = feedback_batch.FEEDBACK_SLOT_0
FEEDBACK_SLOT_1: int = feedback_batch.FEEDBACK_SLOT_1


def _make_zero_goal_world(seed: int, delay: int, order: int) -> memory_world.MemoryWorld:
    """Construct an offline_complete world with an all-zero goal vector."""
    world = memory_world.make_world(int(seed), int(delay), int(order), 0, MODE)
    zero_goal = np.zeros((VEC_DIM,), dtype=np.float32)
    return replace(world, goal_vec=zero_goal)


def _run_branch(env: wait_stream._FeedbackMemoryEnv, first_action: int) -> np.ndarray:
    """Execute one controlled branch intervention and return observed 32D leaf vector."""
    branch = copy.deepcopy(env)
    obs, outcome, done = branch.step(int(first_action))
    if outcome != branch_env.OUTCOME_MOVED or done:
        raise RuntimeError(
            f"Unexpected outcome on branch action {first_action}: outcome={outcome}, done={done}"
        )
    for step_idx in range(2):
        obs, outcome, done = branch.step(branch_env.INSPECT_0)
        if outcome != branch_env.OUTCOME_MOVED or done:
            raise RuntimeError(
                f"Unexpected outcome on branch follow-up {step_idx}: outcome={outcome}, done={done}"
            )
    if not np.all(obs[GOAL_SLICE] == 0.0):
        raise AssertionError("Non-zero goal vector observed during branch intervention.")
    return np.array(obs[:VEC_DIM], dtype=np.float32, copy=True)


def build(seeds: Sequence[int], delay: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``(obs, y)`` FP32 arrays of shapes ``[n, 2, delay+4, 78]`` and ``[n, 2, 32]``.

    Axes are ``(seed, order, time, feature)`` for ``obs`` and
    ``(seed, order, dim)`` for ``y``.
    """
    d = int(delay)
    if d not in (1, 2, 3):
        raise ValueError(f"delay must be in (1, 2, 3), got {delay}")
    seed_list = [int(s) for s in seeds]
    n = len(seed_list)
    seq_len = d + 4

    obs_out = np.empty((n, len(ORDERS), seq_len, PACK_DIM), dtype=np.float32)
    y_out = np.empty((n, len(ORDERS), VEC_DIM), dtype=np.float32)

    for i, seed in enumerate(seed_list):
        for j, order in enumerate(ORDERS):
            world = _make_zero_goal_world(seed, d, order)
            env = wait_stream._FeedbackMemoryEnv(world, encode_fn=feedback_batch.encode)

            frames = np.empty((seq_len, PACK_DIM), dtype=np.float32)
            frames[0] = env.reset()
            for t in range(1, seq_len):
                frame, outcome, done = env.step(branch_env.INSPECT_0)
                if outcome != branch_env.OUTCOME_MOVED or done:
                    raise RuntimeError(
                        f"Unexpected prefix outcome at seed={seed}, d={d}, order={order}, t={t}: "
                        f"outcome={outcome}, done={done}"
                    )
                frames[t] = frame

            # Validate zero goal throughout prefix.
            if not np.all(frames[:, GOAL_SLICE] == 0.0):
                raise AssertionError(
                    f"Non-zero goal vector in prefix for seed={seed}, d={d}, order={order}."
                )
            # Validate feedback slots: reset is (0, 0), subsequent INSPECT_0 steps are (1, 0).
            if frames[0, FEEDBACK_SLOT_0] != 0.0 or frames[0, FEEDBACK_SLOT_1] != 0.0:
                raise AssertionError(
                    f"Non-zero feedback on reset for seed={seed}, d={d}, order={order}."
                )
            if not (
                np.all(frames[1:, FEEDBACK_SLOT_0] == 1.0)
                and np.all(frames[1:, FEEDBACK_SLOT_1] == 0.0)
            ):
                raise AssertionError(
                    f"Unexpected feedback encoding on prefix for seed={seed}, d={d}, order={order}."
                )

            leaf_0 = _run_branch(env, branch_env.INSPECT_0)
            leaf_1 = _run_branch(env, branch_env.INSPECT_1)

            # Actual observed leaves must match the earlier previews (frames 1 and 2).
            if not np.array_equal(leaf_0, frames[1, :VEC_DIM]):
                raise AssertionError(
                    f"leaf_0 does not match preview 0 for seed={seed}, d={d}, order={order}."
                )
            if not np.array_equal(leaf_1, frames[2, :VEC_DIM]):
                raise AssertionError(
                    f"leaf_1 does not match preview 1 for seed={seed}, d={d}, order={order}."
                )

            obs_out[i, j] = frames
            y_out[i, j] = leaf_0 - leaf_1

        # Paired checks across swapped preview orders.
        if not np.array_equal(obs_out[i, 0, -1], obs_out[i, 1, -1]):
            raise AssertionError(f"Fork frames differ across swapped orders for seed={seed}, d={d}.")
        if not np.array_equal(y_out[i, 0], -y_out[i, 1]):
            raise AssertionError(f"Swapped order y != -y for seed={seed}, d={d}.")

    return obs_out, y_out
