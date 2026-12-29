"""Unit tests for experiments.return_world (J751)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import INSPECT_0, INSPECT_1, SAVE, VEC_DIM
from experiments.memory_world import PREVIEW_0_ID, PREVIEW_1_ID, U_IDS, make_world
from experiments.return_world import build


def test_shapes_and_dtypes() -> None:
    seeds = [0, 1, 2]
    delays = [1, 2, 3]
    out = build(seeds, delays)

    expected_keys = {
        "x",
        "actions",
        "mask",
        "current",
        "future",
        "seed",
        "delay",
        "order",
        "slot",
    }
    assert set(out.keys()) == expected_keys

    n = len(seeds) * len(delays) * 4
    t = 6 + max(delays)

    assert out["x"].shape == (n, t, VEC_DIM)
    assert out["x"].dtype == np.float32
    assert out["actions"].shape == (n, t)
    assert out["actions"].dtype == np.int32
    assert out["mask"].shape == (n, t)
    assert out["mask"].dtype == bool
    assert out["current"].shape == (n, VEC_DIM)
    assert out["current"].dtype == np.float32
    assert out["future"].shape == (n, 2, VEC_DIM)
    assert out["future"].dtype == np.float32
    for key in ("seed", "delay", "order", "slot"):
        assert out[key].shape == (n,)
        assert out[key].dtype == np.int32


def test_deterministic() -> None:
    a = build([4, 7], [1, 3])
    b = build([4, 7], [1, 3])
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_right_padding_and_action_neutral_slots() -> None:
    out = build([10, 11], [1, 2, 3])
    n = out["x"].shape[0]
    for i in range(n):
        d = int(out["delay"][i])
        length = 6 + d
        assert np.all(out["mask"][i, :length])
        assert not np.any(out["mask"][i, length:])
        assert np.all(out["x"][i, length:] == 0.0)
        assert np.all(out["actions"][i, length:] == 0)

        # Exactly one SAVE and one INSPECT_1 at preview positions (t=1, t=3).
        valid_cmds = out["actions"][i, :length]
        assert int(np.sum(valid_cmds == SAVE)) == 1
        assert int(np.sum(valid_cmds == INSPECT_1)) == 1
        assert int(np.sum(valid_cmds == INSPECT_0)) == length - 2

        slot = int(out["slot"][i])
        if slot == 0:
            assert valid_cmds[1] == SAVE
            assert valid_cmds[3] == INSPECT_1
        else:
            assert valid_cmds[1] == INSPECT_1
            assert valid_cmds[3] == SAVE


def test_strict_pairing_across_slots_and_orders() -> None:
    out = build([5, 9], [1, 2, 3])
    index = {}
    for i in range(out["x"].shape[0]):
        key = (
            int(out["seed"][i]),
            int(out["delay"][i]),
            int(out["order"][i]),
            int(out["slot"][i]),
        )
        index[key] = i

    for seed in (5, 9):
        for delay in (1, 2, 3):
            for order in (0, 1):
                i0 = index[(seed, delay, order, 0)]
                i1 = index[(seed, delay, order, 1)]

                # Identical observation vectors and masks across slots.
                np.testing.assert_array_equal(out["x"][i0], out["x"][i1])
                np.testing.assert_array_equal(out["mask"][i0], out["mask"][i1])
                # Identical current node (U_0) after history ends.
                np.testing.assert_array_equal(out["current"][i0], out["current"][i1])
                # Counterfactual SAVE (index 0) equals current.
                np.testing.assert_array_equal(out["future"][i0, 0], out["current"][i0])
                np.testing.assert_array_equal(out["future"][i1, 0], out["current"][i1])
                # Counterfactual RETURN (index 1) differs across slots and matches preview vectors.
                assert not np.array_equal(out["future"][i0, 1], out["future"][i1, 1])

                world = make_world(seed, delay, order, goal=0, mode="offline_complete")
                np.testing.assert_array_equal(out["current"][i0], world.node_vecs[U_IDS[0]])
                np.testing.assert_array_equal(
                    out["future"][i0, 1], world.node_vecs[PREVIEW_0_ID]
                )
                np.testing.assert_array_equal(
                    out["future"][i1, 1], world.node_vecs[PREVIEW_1_ID]
                )

            # Swapping preview order swaps preview vectors and RETURN targets.
            a0 = index[(seed, delay, 0, 0)]
            b0 = index[(seed, delay, 1, 0)]
            a1 = index[(seed, delay, 0, 1)]
            b1 = index[(seed, delay, 1, 1)]
            np.testing.assert_array_equal(out["future"][a0, 1], out["future"][b1, 1])
            np.testing.assert_array_equal(out["future"][a1, 1], out["future"][b0, 1])


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        build([], [1])
    with pytest.raises(ValueError):
        build([0], [])
    with pytest.raises(ValueError):
        build([0], [4])
