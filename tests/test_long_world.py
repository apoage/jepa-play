"""Tests for experiments.long_world (J658)."""

from __future__ import annotations

import numpy as np

from experiments import long_world, mixed_world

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


def test_shapes_dtypes_and_keys() -> None:
    base = mixed_world.build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))
    ext = long_world.build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))

    assert set(ext.keys()) == EXPECTED_KEYS
    n = base["x"].shape[0]
    vec_dim = base["x"].shape[2]
    assert ext["x"].shape == (n, 14, vec_dim)
    assert ext["mask"].shape == (n, 14)
    assert ext["x"].dtype == np.float32
    assert ext["mask"].dtype == bool

    for key in ("future", "goals", "labels", "seed", "delay", "layout", "order"):
        assert ext[key].shape == base[key].shape
        assert ext[key].dtype == base[key].dtype
        np.testing.assert_array_equal(ext[key], base[key])


def test_d3_extension_and_d1_padding_both_layouts_and_orders() -> None:
    base = mixed_world.build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))
    ext = long_world.build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))

    seen = set()
    for i in range(ext["x"].shape[0]):
        seed = int(ext["seed"][i])
        delay = int(ext["delay"][i])
        layout = int(ext["layout"][i])
        order = int(ext["order"][i])
        seen.add((seed, delay, layout, order))

        # Prefix matches base exactly.
        np.testing.assert_array_equal(ext["x"][i, :6], base["x"][i])
        np.testing.assert_array_equal(ext["mask"][i, :6], base["mask"][i])

        if delay == 3:
            last_valid = int(np.flatnonzero(base["mask"][i])[-1])
            assert last_valid == 5
            expected_vec = base["x"][i, last_valid]
            for t in range(6, 14):
                assert bool(ext["mask"][i, t]) is True
                np.testing.assert_array_equal(ext["x"][i, t], expected_vec)
        elif delay == 1:
            assert int(np.sum(base["mask"][i])) == 4
            assert int(np.sum(ext["mask"][i])) == 4
            assert not np.any(ext["mask"][i, 6:])
            np.testing.assert_array_equal(ext["x"][i, 6:], 0.0)

    # Confirm both layouts and both orders are covered for all seeds and delays.
    assert len(seen) == len(DEV_SEEDS) * 2 * 2 * 2


def test_no_mutation_of_base_arrays() -> None:
    base_snapshot = mixed_world.build((11,), delays=(1, 3), layouts=(0, 1))
    ext = long_world.build((11,), delays=(1, 3), layouts=(0, 1))

    # Mutate returned extended arrays and ensure fresh base is untouched.
    ext["x"][:] = -999.0
    ext["mask"][:] = False
    ext["future"][:] = 0.0
    ext["goals"][:] = 0.0
    ext["labels"][:] = -1
    ext["delay"][:] = 99

    base_after = mixed_world.build((11,), delays=(1, 3), layouts=(0, 1))
    for key in EXPECTED_KEYS:
        np.testing.assert_array_equal(base_after[key], base_snapshot[key])


def test_no_future_goal_or_label_input_for_padding() -> None:
    base = mixed_world.build((11, 12), delays=(1, 3), layouts=(0, 1))
    ext = long_world.build((11, 12), delays=(1, 3), layouts=(0, 1))

    for i in range(ext["x"].shape[0]):
        if int(ext["delay"][i]) == 3:
            for t in range(6, 14):
                for side in (0, 1):
                    assert not np.allclose(ext["x"][i, t], ext["future"][i, side])
                    assert not np.allclose(ext["x"][i, t], ext["goals"][i, side])
    np.testing.assert_array_equal(ext["labels"], base["labels"])
