"""Action-conditioned predictive world dataset builder (J599).

Executes MemoryEnv in ``offline_complete`` mode for both fork actions on an
identical replayed prefix, recording only pre-fork ``current_vec`` histories
(canonical or displaced layout, zero right-padded), observed leaf vectors in
action order, raw goal vectors in goal-index order, and correct-side labels.
No policy or model logic.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from experiments.branch_env import INSPECT_0, INSPECT_1, VEC_DIM
from experiments.memory_world import MemoryEnv, make_world

MAX_SEQ_LEN: int = 6
MODE: str = "offline_complete"
FORK_ACTIONS: Tuple[int, int] = (INSPECT_0, INSPECT_1)
ORDERS: Tuple[int, int] = (0, 1)
GOALS: Tuple[int, int] = (0, 1)
VALID_DELAYS: Tuple[int, ...] = (1, 2, 3)
VALID_LAYOUTS: Tuple[int, ...] = (0, 1)


def _replay_to_fork(env: MemoryEnv, delay: int) -> list[np.ndarray]:
    """Reset env, collect pre-fork ``current_vec`` history, and step onto fork."""
    obs = env.reset()
    history: list[np.ndarray] = [obs[:VEC_DIM].copy()]
    # Preview 0, Preview 1, and `delay` neutral nodes precede the fork.
    for _ in range(2 + delay):
        obs, _outcome, _done = env.step(INSPECT_0)
        history.append(obs[:VEC_DIM].copy())
    # Advance from last neutral node onto the fork (excluded from history).
    _fork_obs, _outcome, _done = env.step(INSPECT_0)
    return history


def _apply_layout(history: list[np.ndarray], layout: int) -> Tuple[np.ndarray, np.ndarray]:
    """Arrange pre-fork history into canonical (0) or displaced (1) layout.

    Returns ``(x_row, mask_row)`` right-padded with zeros to ``MAX_SEQ_LEN``.
    """
    if layout == 0:
        seq = history
    elif layout == 1:
        # [neutral0, start, p0, p1, remaining neutrals]
        seq = [history[3], history[0], history[1], history[2], *history[4:]]
    else:
        raise ValueError(f"layout must be 0 or 1, got {layout}")

    length = len(seq)
    if length > MAX_SEQ_LEN:
        raise ValueError(f"history length {length} exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}")

    x_row = np.zeros((MAX_SEQ_LEN, VEC_DIM), dtype=np.float32)
    mask_row = np.zeros((MAX_SEQ_LEN,), dtype=bool)
    for t, vec in enumerate(seq):
        x_row[t] = vec
        mask_row[t] = True
    return x_row, mask_row


def _rollout_leaf(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    fork_action: int,
) -> Tuple[list[np.ndarray], np.ndarray, np.ndarray, bool]:
    """Execute one full prefix + fork continuation on a fresh MemoryEnv.

    Returns ``(history, leaf_vec, raw_goal_vec, at_goal)``.
    """
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=MODE)
    env = MemoryEnv(world)
    history = _replay_to_fork(env, delay)
    obs, _outcome, _done = env.step(fork_action)
    raw_goal = obs[VEC_DIM : 2 * VEC_DIM].copy()
    for _ in range(2):
        obs, _outcome, _done = env.step(INSPECT_0)
    leaf_vec = obs[:VEC_DIM].copy()
    return history, leaf_vec, raw_goal, env.at_goal


def build(
    seeds: Sequence[int],
    delays: Sequence[int],
    layouts: Sequence[int],
) -> Dict[str, np.ndarray]:
    """Build the paired action-conditioned predictive dataset.

    Row count is ``N = len(seeds) * len(delays) * len(layouts) * 2`` (orders 0, 1).
    """
    seeds_list = [int(s) for s in seeds]
    delays_list = [int(d) for d in delays]
    layouts_list = [int(l) for l in layouts]

    for d in delays_list:
        if d not in VALID_DELAYS:
            raise ValueError(f"delay must be in {VALID_DELAYS}, got {d}")
    for l in layouts_list:
        if l not in VALID_LAYOUTS:
            raise ValueError(f"layout must be in {VALID_LAYOUTS}, got {l}")

    n = len(seeds_list) * len(delays_list) * len(layouts_list) * len(ORDERS)
    x = np.zeros((n, MAX_SEQ_LEN, VEC_DIM), dtype=np.float32)
    mask = np.zeros((n, MAX_SEQ_LEN), dtype=bool)
    future = np.zeros((n, len(FORK_ACTIONS), VEC_DIM), dtype=np.float32)
    goals = np.zeros((n, len(GOALS), VEC_DIM), dtype=np.float32)
    labels = np.zeros((n, len(GOALS)), dtype=np.int32)
    seed_arr = np.zeros((n,), dtype=np.int32)
    delay_arr = np.zeros((n,), dtype=np.int32)
    layout_arr = np.zeros((n,), dtype=np.int32)
    order_arr = np.zeros((n,), dtype=np.int32)

    idx = 0
    for seed in seeds_list:
        for delay in delays_list:
            for layout in layouts_list:
                for order in ORDERS:
                    ref_history: list[np.ndarray] | None = None
                    ref_leaves: list[np.ndarray] | None = None

                    for goal_idx in GOALS:
                        leaves_for_goal: list[np.ndarray] = []
                        goal_vec_for_idx: np.ndarray | None = None
                        winning_sides: list[int] = []

                        for action_idx, fork_action in enumerate(FORK_ACTIONS):
                            hist, leaf_vec, raw_goal, at_goal = _rollout_leaf(
                                seed=seed,
                                delay=delay,
                                order=order,
                                goal=goal_idx,
                                fork_action=fork_action,
                            )
                            if ref_history is None:
                                ref_history = hist
                            else:
                                for h_ref, h_cur in zip(ref_history, hist):
                                    if not np.array_equal(h_ref, h_cur):
                                        raise AssertionError(
                                            "Pre-fork history changed across action or goal"
                                        )
                            if goal_vec_for_idx is None:
                                goal_vec_for_idx = raw_goal
                            elif not np.array_equal(goal_vec_for_idx, raw_goal):
                                raise AssertionError("Raw goal changed across fork actions")

                            leaves_for_goal.append(leaf_vec)
                            if at_goal:
                                winning_sides.append(action_idx)

                        if len(winning_sides) != 1:
                            raise AssertionError(
                                f"Expected exactly 1 winning action, got {winning_sides}"
                            )
                        labels[idx, goal_idx] = winning_sides[0]
                        goals[idx, goal_idx] = goal_vec_for_idx

                        if ref_leaves is None:
                            ref_leaves = leaves_for_goal
                        else:
                            for l_ref, l_cur in zip(ref_leaves, leaves_for_goal):
                                if not np.array_equal(l_ref, l_cur):
                                    raise AssertionError(
                                        "Observed leaves changed across goal settings"
                                    )

                    assert ref_history is not None and ref_leaves is not None
                    x[idx], mask[idx] = _apply_layout(ref_history, layout)
                    future[idx, 0] = ref_leaves[0]
                    future[idx, 1] = ref_leaves[1]
                    seed_arr[idx] = seed
                    delay_arr[idx] = delay
                    layout_arr[idx] = layout
                    order_arr[idx] = order
                    idx += 1

    return {
        "x": x,
        "mask": mask,
        "future": future,
        "goals": goals,
        "labels": labels,
        "seed": seed_arr,
        "delay": delay_arr,
        "layout": layout_arr,
        "order": order_arr,
    }
