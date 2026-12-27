"""Tests for experiments.wait_world (J663)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import mixed_world, wait_world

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


def test_invalid_condition_raises() -> None:
    with pytest.raises(ValueError, match="Unknown condition"):
        wait_world.make_world("bogus")


def test_base_matches_mixed_world_and_no_mutation() -> None:
    base_ref = mixed_world.build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))
    world = wait_world.make_world("base")
    out = world.build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))

    assert set(out.keys()) == EXPECTED_KEYS
    for key in EXPECTED_KEYS:
        np.testing.assert_array_equal(out[key], base_ref[key])
        assert out[key].dtype == base_ref[key].dtype
        assert not np.shares_memory(out[key], base_ref[key])


def test_train_appends_only_layout0_delay2() -> None:
    base_ref = mixed_world.build(DEV_SEEDS, delays=(1, 2), layouts=(0, 1))
    out = wait_world.make_world("train").build(DEV_SEEDS, delays=(1, 2), layouts=(0, 1))

    assert set(out.keys()) == EXPECTED_KEYS
    assert out["x"].shape == (base_ref["x"].shape[0], 8, base_ref["x"].shape[2])
    assert out["mask"].shape == (base_ref["mask"].shape[0], 8)
    assert out["x"].dtype == np.float32
    assert out["mask"].dtype == bool

    for key in ("future", "goals", "labels", "seed", "delay", "layout", "order"):
        np.testing.assert_array_equal(out[key], base_ref[key])

    for i in range(out["x"].shape[0]):
        orig_len = int(np.sum(base_ref["mask"][i]))
        np.testing.assert_array_equal(out["x"][i, :orig_len], base_ref["x"][i, :orig_len])
        np.testing.assert_array_equal(out["mask"][i, :orig_len], base_ref["mask"][i, :orig_len])
        if int(out["layout"][i]) == 0 and int(out["delay"][i]) == 2:
            assert orig_len == 5
            assert int(np.sum(out["mask"][i])) == 7
            assert np.all(out["mask"][i, 5:7])
            assert not out["mask"][i, 7]
            final_vec = base_ref["x"][i, orig_len - 1]
            np.testing.assert_array_equal(out["x"][i, 5], final_vec)
            np.testing.assert_array_equal(out["x"][i, 6], final_vec)
            np.testing.assert_array_equal(out["x"][i, 7], 0.0)
        else:
            assert int(np.sum(out["mask"][i])) == orig_len
            assert not np.any(out["mask"][i, orig_len:])
            np.testing.assert_array_equal(out["x"][i, orig_len:], 0.0)


def test_repeat_and_varied_on_eval_d1_d3_both_layouts() -> None:
    base_ref = mixed_world.build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))
    rep = wait_world.make_world("repeat").build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))
    var = wait_world.make_world("varied").build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))

    assert rep["x"].shape == (base_ref["x"].shape[0], 14, base_ref["x"].shape[2])
    assert var["x"].shape == rep["x"].shape
    np.testing.assert_array_equal(rep["mask"], var["mask"])

    for key in ("future", "goals", "labels", "seed", "delay", "layout", "order"):
        np.testing.assert_array_equal(rep[key], base_ref[key])
        np.testing.assert_array_equal(var[key], base_ref[key])

    diff_count = 0
    d3_count = 0
    for i in range(base_ref["x"].shape[0]):
        orig_len = int(np.sum(base_ref["mask"][i]))
        np.testing.assert_array_equal(rep["x"][i, :orig_len], base_ref["x"][i, :orig_len])
        np.testing.assert_array_equal(var["x"][i, :orig_len], base_ref["x"][i, :orig_len])
        if int(base_ref["delay"][i]) == 1:
            assert orig_len == 4
            assert int(np.sum(rep["mask"][i])) == 4
            assert not np.any(rep["mask"][i, 4:])
            np.testing.assert_array_equal(rep["x"][i, 4:], 0.0)
            np.testing.assert_array_equal(var["x"][i, 4:], 0.0)
        else:
            d3_count += 1
            assert orig_len == 6
            assert int(np.sum(rep["mask"][i])) == 14
            assert np.all(rep["mask"][i, 6:14])
            pen = base_ref["x"][i, 4]
            fin = base_ref["x"][i, 5]
            if not np.array_equal(pen, fin):
                diff_count += 1
            for k in range(8):
                np.testing.assert_array_equal(rep["x"][i, 6 + k], fin)
                np.testing.assert_array_equal(var["x"][i, 6 + k], pen if k % 2 == 0 else fin)

    assert d3_count > 0
    assert diff_count == d3_count, f"Expected varied neutral vectors to differ on all d3 rows, got {diff_count}/{d3_count}"
