"""Focused tests for J300 DEV paired intervention fixtures (route_pairs.py)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import (
    INSPECT_0,
    INSPECT_1,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    VEC_DIM,
)
from experiments.memory_world import (
    FORK_ID,
    LEAF_IDS,
    U_IDS,
    W_IDS,
    MemoryEnv,
    MemoryWorld,
)
from experiments.route_pairs import KINDS, make_pair
from jepa_play.read_action import READ

DEV_SEED = 1402
DELAYS = (1, 2, 3)
ORDERS = (0, 1)
GOALS = (0, 1)


def _fork_action(side: int) -> int:
    return INSPECT_0 if side == 0 else INSPECT_1


def _run_fixed_trace(world: MemoryWorld, fork_side: int) -> tuple[MemoryEnv, list[np.ndarray], list[int], list[int]]:
    """Run fixed inspect0 to fork, fork_side, inspect0 (miss), READ, inspect0.

    Returns (env, packed_obs_list, outcomes, actions).
    """
    env = MemoryEnv(world)
    obs_list = [env.reset()]
    outcomes: list[int] = []
    actions: list[int] = []

    # START -> PREVIEW_0 -> PREVIEW_1 -> neutral*delay -> FORK
    steps_to_fork = 2 + world.delay + 1
    for _ in range(steps_to_fork):
        obs, out, done = env.step(INSPECT_0)
        assert not done
        assert out == OUTCOME_MOVED
        obs_list.append(obs)
        outcomes.append(out)
        actions.append(INSPECT_0)
    assert env._cursor_node == FORK_ID

    # Fork choice
    fa = _fork_action(fork_side)
    obs, out, done = env.step(fa)
    assert not done
    assert out == OUTCOME_MOVED
    assert env._cursor_node == U_IDS[fork_side]
    obs_list.append(obs)
    outcomes.append(out)
    actions.append(fa)

    # Gap miss at U
    obs, out, done = env.step(INSPECT_0)
    assert not done
    assert out == OUTCOME_MISSING_EDGE
    obs_list.append(obs)
    outcomes.append(out)
    actions.append(INSPECT_0)

    # READ
    obs, out, done = env.step(READ)
    assert not done
    assert out == OUTCOME_MOVED
    obs_list.append(obs)
    outcomes.append(out)
    actions.append(READ)

    # Move from W to LEAF
    obs, out, done = env.step(INSPECT_0)
    assert not done
    assert out == OUTCOME_MOVED
    obs_list.append(obs)
    outcomes.append(out)
    actions.append(INSPECT_0)

    return env, obs_list, outcomes, actions


def test_invalid_kind_rejected() -> None:
    with pytest.raises(ValueError, match="kind must be one of"):
        make_pair(DEV_SEED, 1, 0, 0, "bogus")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("delay", DELAYS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("goal", GOALS)
def test_pair_observations_and_goal_reach(
    kind: str, delay: int, order: int, goal: int
) -> None:
    clean, conflict = make_pair(DEV_SEED, delay, order, goal, kind)

    # Same goal vector byte-for-byte, same budget
    assert clean.goal_vec.tobytes() == conflict.goal_vec.tobytes()
    assert clean.budget == conflict.budget == delay + 9

    winning_side = 0 if (order == goal) else 1
    clean_side = winning_side
    conflict_side = winning_side if kind == "intention" else (1 - winning_side)

    c_env, c_obs, c_out, c_act = _run_fixed_trace(clean, clean_side)
    x_env, x_obs, x_out, x_act = _run_fixed_trace(conflict, conflict_side)

    # Both reach their respective goal leaf
    assert c_env.at_goal
    assert x_env.at_goal
    assert c_env._cursor_node == LEAF_IDS[clean_side]
    assert x_env._cursor_node == LEAF_IDS[1 - conflict_side]
    assert c_env.reads == 1 and x_env.reads == 1
    assert c_env.scans == 8 and x_env.scans == 8
    assert c_env.invalid == 0 and x_env.invalid == 0

    # Same length and identical outcomes throughout
    assert len(c_obs) == len(x_obs)
    assert c_out == x_out

    # Reply bytes (last element of packed obs) match exactly at every step
    for o_c, o_x in zip(c_obs, x_obs):
        assert o_c[VEC_DIM : 2 * VEC_DIM].tobytes() == o_x[VEC_DIM : 2 * VEC_DIM].tobytes()
        assert o_c[78:].tobytes() == o_x[78:].tobytes()

    diff_steps = [
        t for t, (o_c, o_x) in enumerate(zip(c_obs, x_obs)) if o_c.tobytes() != o_x.tobytes()
    ]
    fork_step_idx = 2 + delay + 1
    if kind == "intention":
        assert diff_steps == [1, 2]
        assert c_act == x_act
    else:
        assert diff_steps == []
        assert c_act[fork_step_idx] != x_act[fork_step_idx]
        for i, (a_c, a_x) in enumerate(zip(c_act, x_act)):
            if i != fork_step_idx:
                assert a_c == a_x


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("delay", DELAYS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("goal", GOALS)
@pytest.mark.parametrize("side", (0, 1))
def test_read_mappings_both_branches(
    kind: str, delay: int, order: int, goal: int, side: int
) -> None:
    clean, conflict = make_pair(DEV_SEED, delay, order, goal, kind)

    c_env, _, _, _ = _run_fixed_trace(clean, side)
    x_env, _, _, _ = _run_fixed_trace(conflict, side)

    # Clean implements identity: side -> W[side] -> LEAF[side]
    assert c_env._cursor_node == LEAF_IDS[side]
    # Conflict implements swapped map for BOTH branches: side -> W[1-side] -> LEAF[1-side]
    assert x_env._cursor_node == LEAF_IDS[1 - side]
