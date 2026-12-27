"""Tests for experiments.predictive_world (J599)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import INSPECT_0, INSPECT_1, VEC_DIM
from experiments.memory_world import (
    LEAF_IDS,
    NEUTRAL_IDS,
    PREVIEW_0_ID,
    PREVIEW_1_ID,
    START_ID,
    MemoryEnv,
    make_world,
)
from experiments.predictive_world import build

DEV_SEEDS = (11, 12, 13)
EXPECTED_KEYS = {
    "x",
    "mask",
    "future",
    "goals",
    "labels",
    "seed",
    "delay",
    "layout",
    "order",
}


def test_shapes_dtypes_and_metadata() -> None:
    ds = build(DEV_SEEDS, delays=(1, 2, 3), layouts=(0, 1))
    assert set(ds.keys()) == EXPECTED_KEYS
    n = len(DEV_SEEDS) * 3 * 2 * 2
    assert ds["x"].shape == (n, 6, VEC_DIM)
    assert ds["x"].dtype == np.float32
    assert ds["mask"].shape == (n, 6)
    assert ds["mask"].dtype == bool
    assert ds["future"].shape == (n, 2, VEC_DIM)
    assert ds["future"].dtype == np.float32
    assert ds["goals"].shape == (n, 2, VEC_DIM)
    assert ds["goals"].dtype == np.float32
    assert ds["labels"].shape == (n, 2)
    assert ds["labels"].dtype == np.int32
    for k in ("seed", "delay", "layout", "order"):
        assert ds[k].shape == (n,)
        assert ds[k].dtype == np.int32


def test_reached_leaves_goals_and_labels_match_memory_env() -> None:
    ds = build((11, 12), delays=(1, 3), layouts=(0, 1))
    for i in range(ds["x"].shape[0]):
        seed = int(ds["seed"][i])
        delay = int(ds["delay"][i])
        order = int(ds["order"][i])

        for goal_idx in (0, 1):
            world = make_world(
                seed=seed, delay=delay, order=order, goal=goal_idx, mode="offline_complete"
            )
            np.testing.assert_array_equal(ds["goals"][i, goal_idx], world.goal_vec)

            for action_idx, fork_action in enumerate((INSPECT_0, INSPECT_1)):
                env = MemoryEnv(world)
                env.reset()
                for _ in range(3 + delay):
                    env.step(INSPECT_0)
                env.step(fork_action)
                env.step(INSPECT_0)
                obs, _outcome, _done = env.step(INSPECT_0)
                np.testing.assert_array_equal(ds["future"][i, action_idx], obs[:VEC_DIM])
                np.testing.assert_array_equal(
                    ds["future"][i, action_idx], world.node_vecs[LEAF_IDS[action_idx]]
                )
                assert env.at_goal == (ds["labels"][i, goal_idx] == action_idx)


def test_no_goal_influence_on_x_and_future() -> None:
    ds = build((13,), delays=(1, 2, 3), layouts=(0, 1))
    for i in range(ds["x"].shape[0]):
        seed = int(ds["seed"][i])
        delay = int(ds["delay"][i])
        order = int(ds["order"][i])
        w0 = make_world(seed=seed, delay=delay, order=order, goal=0, mode="offline_complete")
        w1 = make_world(seed=seed, delay=delay, order=order, goal=1, mode="offline_complete")
        assert not np.array_equal(w0.goal_vec, w1.goal_vec)
        assert not np.array_equal(ds["goals"][i, 0], ds["goals"][i, 1])
        # Leaves and pre-fork node vectors are identical across both goals.
        for side in (0, 1):
            np.testing.assert_array_equal(
                ds["future"][i, side], w0.node_vecs[LEAF_IDS[side]]
            )
            np.testing.assert_array_equal(
                ds["future"][i, side], w1.node_vecs[LEAF_IDS[side]]
            )


def test_paired_orders_swap_previews_and_leaves() -> None:
    ds = build(DEV_SEEDS, delays=(1, 3), layouts=(0,))
    by_key = {
        (int(ds["seed"][i]), int(ds["delay"][i]), int(ds["order"][i])): i
        for i in range(ds["x"].shape[0])
    }
    for seed in DEV_SEEDS:
        for delay in (1, 3):
            i0 = by_key[(seed, delay, 0)]
            i1 = by_key[(seed, delay, 1)]
            # Previews swapped in canonical layout positions 1 and 2.
            np.testing.assert_array_equal(ds["x"][i0, 1], ds["x"][i1, 2])
            np.testing.assert_array_equal(ds["x"][i0, 2], ds["x"][i1, 1])
            # Observed leaves swapped in action order.
            np.testing.assert_array_equal(ds["future"][i0, 0], ds["future"][i1, 1])
            np.testing.assert_array_equal(ds["future"][i0, 1], ds["future"][i1, 0])
            # Labels flip between orders for both goals.
            np.testing.assert_array_equal(ds["labels"][i0], 1 - ds["labels"][i1])


def test_marker_displacement_and_padding() -> None:
    ds = build((11,), delays=(1, 2, 3), layouts=(0, 1))
    by_key = {
        (int(ds["delay"][i]), int(ds["layout"][i]), int(ds["order"][i])): i
        for i in range(ds["x"].shape[0])
    }
    for delay in (1, 2, 3):
        length = 3 + delay
        w = make_world(seed=11, delay=delay, order=0, goal=0, mode="offline_complete")
        expected_canon = [
            w.node_vecs[START_ID],
            w.node_vecs[PREVIEW_0_ID],
            w.node_vecs[PREVIEW_1_ID],
            *[w.node_vecs[NEUTRAL_IDS[j]] for j in range(delay)],
        ]
        expected_disp = [
            w.node_vecs[NEUTRAL_IDS[0]],
            w.node_vecs[START_ID],
            w.node_vecs[PREVIEW_0_ID],
            w.node_vecs[PREVIEW_1_ID],
            *[w.node_vecs[NEUTRAL_IDS[j]] for j in range(1, delay)],
        ]
        for layout, expected in ((0, expected_canon), (1, expected_disp)):
            i = by_key[(delay, layout, 0)]
            assert np.array_equal(
                ds["mask"][i], np.array([t < length for t in range(6)], dtype=bool)
            )
            for t, vec in enumerate(expected):
                np.testing.assert_array_equal(ds["x"][i, t], vec)
            if length < 6:
                assert np.all(ds["x"][i, length:] == 0.0)


def test_invalid_delay_and_layout_raise() -> None:
    with pytest.raises(ValueError, match="delay"):
        build((11,), delays=(0,), layouts=(0,))
    with pytest.raises(ValueError, match="layout"):
        build((11,), delays=(1,), layouts=(2,))
