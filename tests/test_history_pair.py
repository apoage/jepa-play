"""Tests for J417-history-pair (DEV seeds 1402 and 1403 only)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1, VEC_DIM
from experiments.history_pair import _witness_from_visible, make_pair
from experiments.memory_world import MEMORY_ROWS, MemoryEnv, make_world
from jepa_play.read_action import READ

DEV_SEEDS = (1402, 1403)


@pytest.mark.parametrize("seed", DEV_SEEDS)
@pytest.mark.parametrize("delay", (1, 2, 3))
@pytest.mark.parametrize("order", (0, 1))
@pytest.mark.parametrize("goal", (0, 1))
def test_make_pair_contract_and_invariants(
    seed: int, delay: int, order: int, goal: int
) -> None:
    clean, conflict = make_pair(seed=seed, delay=delay, order=order, goal=goal)

    expected_len = delay + 7
    clean_fork = INSPECT_0 + (order ^ goal)
    conflict_fork = INSPECT_0 + (1 - (order ^ goal))

    for rec, expected_fork, expected_witness in (
        (clean, clean_fork, ANSWER),
        (conflict, conflict_fork, ABSTAIN),
    ):
        assert isinstance(rec["actions"], list)
        assert isinstance(rec["outcomes"], list)
        assert len(rec["actions"]) == expected_len
        assert len(rec["outcomes"]) == expected_len
        assert rec["actions"] == [INSPECT_0] * (delay + 3) + [
            expected_fork,
            INSPECT_0,
            READ,
            INSPECT_0,
        ]
        assert rec["obs"].ndim == 2
        assert rec["obs"].dtype == np.float32
        assert rec["obs"].shape[0] == expected_len + 1
        assert isinstance(rec["witness"], int)
        assert rec["witness"] == expected_witness

    # Final two observations identical; earlier paths diverge.
    assert np.array_equal(clean["obs"][-2:], conflict["obs"][-2:])
    assert not np.array_equal(clean["obs"][:-2], conflict["obs"][:-2])


def test_witness_uses_preview_and_supplied_action() -> None:
    clean, conflict = make_pair(seed=1402, delay=2, order=0, goal=1)
    fork_idx = 2 + 3

    assert _witness_from_visible(clean["obs"], clean["actions"][fork_idx]) == ANSWER
    assert _witness_from_visible(conflict["obs"], conflict["actions"][fork_idx]) == ABSTAIN

    # Flipping the visible preview_0 vector flips the witness.
    corrupted = clean["obs"].copy()
    corrupted[1, :VEC_DIM] = corrupted[1, VEC_DIM : 2 * VEC_DIM]
    expected_side = 0
    intended_action = INSPECT_0 + expected_side
    expected = ANSWER if clean["actions"][fork_idx] == intended_action else ABSTAIN
    assert _witness_from_visible(corrupted, clean["actions"][fork_idx]) == expected


def test_negative_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="delay"):
        make_pair(seed=1402, delay=0, order=0, goal=0)
    with pytest.raises(ValueError, match="order"):
        make_pair(seed=1402, delay=1, order=2, goal=0)
    with pytest.raises(ValueError, match="goal"):
        make_pair(seed=1402, delay=1, order=0, goal=-1)


def test_negative_wrong_fork_in_clean_not_at_goal() -> None:
    world = make_world(seed=1403, delay=1, order=0, goal=0, mode="clean")
    env = MemoryEnv(world)
    env.reset()
    # Intentionally take the wrong fork (INSPECT_1 instead of INSPECT_0).
    for action in [INSPECT_0] * 4 + [INSPECT_1, INSPECT_0, READ, INSPECT_0]:
        env.step(action)
    assert env.reads == 1
    assert env.scans == MEMORY_ROWS
    assert not env.at_goal


def test_negative_read_missing_breaks_reconvergence() -> None:
    world = make_world(seed=1403, delay=1, order=0, goal=0, mode="absent")
    env = MemoryEnv(world)
    env.reset()
    for action in [INSPECT_0] * 4 + [INSPECT_0, INSPECT_0, READ, INSPECT_0]:
        env.step(action)
    assert env.reads == 1
    assert env.scans == MEMORY_ROWS
    assert not env.at_goal


def test_forced_action_can_be_invisible_under_branch_vector_relabeling():
    """The scripted witness receives an executed action absent from packed input."""
    from dataclasses import replace
    from itertools import product
    from experiments.history_pair import make_pair
    from experiments.memory_world import MemoryEnv, U_IDS, W_IDS, make_world

    for args in product((1402, 1403), (1, 2, 3), (0, 1), (0, 1)):
        good, bad = make_pair(*args)
        world = make_world(*args, "conflict")
        nodes = world.node_vecs.copy()
        a, b = U_IDS
        nodes[a], nodes[b] = nodes[b], nodes[a]
        # Swapping keys on the conflict mapping gives the clean mapping.
        store = make_world(*args, "clean").memory
        for side in (0, 1):
            value = store.lookup(nodes[U_IDS[side]]).value
            assert np.array_equal(value, nodes[W_IDS[1 - side]])
        env = MemoryEnv(replace(world, node_vecs=nodes, memory=store))
        history = [env.reset()]
        for action in bad["actions"]:
            obs, _, done = env.step(action)
            assert not done
            history.append(obs)
        assert env.at_goal and env.reads == 1
        assert good["actions"] != bad["actions"]
        assert good["witness"] != bad["witness"]
        assert np.stack(history).tobytes() == good["obs"].tobytes()
