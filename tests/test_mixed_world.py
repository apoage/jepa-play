"""Tests for experiments.mixed_world (J606)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import mixed_world, predictive_world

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


def test_shapes_dtypes_and_unchanged_history_metadata() -> None:
    base = predictive_world.build(DEV_SEEDS, delays=(1, 2, 3), layouts=(0, 1))
    mixed = mixed_world.build(DEV_SEEDS, delays=(1, 2, 3), layouts=(0, 1))

    assert set(mixed.keys()) == EXPECTED_KEYS
    for key in EXPECTED_KEYS:
        assert mixed[key].shape == base[key].shape
        assert mixed[key].dtype == base[key].dtype

    for key in ("x", "mask", "labels", "seed", "delay", "layout", "order"):
        np.testing.assert_array_equal(mixed[key], base[key])

    assert mixed["future"].dtype == np.float32
    assert mixed["goals"].dtype == np.float32
    # Transformed destinations and goals are unit-norm along the final axis.
    np.testing.assert_allclose(
        np.linalg.norm(mixed["future"], axis=-1), 1.0, atol=1e-6
    )
    np.testing.assert_allclose(
        np.linalg.norm(mixed["goals"], axis=-1), 1.0, atol=1e-6
    )


def test_exact_formula_and_equivariance_on_order_swap() -> None:
    base = predictive_world.build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))
    mixed = mixed_world.build(DEV_SEEDS, delays=(1, 3), layouts=(0, 1))

    a = base["future"][:, 0]
    b = base["future"][:, 1]
    expected_0 = np.roll(
        np.float32(0.8) * a + np.float32(0.6) * np.roll(b, 7, axis=-1), 11, axis=-1
    )
    expected_0 = expected_0 / np.linalg.norm(expected_0, axis=-1, keepdims=True)
    expected_1 = np.roll(
        np.float32(0.8) * b + np.float32(0.6) * np.roll(a, 7, axis=-1), 11, axis=-1
    )
    expected_1 = expected_1 / np.linalg.norm(expected_1, axis=-1, keepdims=True)
    np.testing.assert_allclose(mixed["future"][:, 0], expected_0, atol=1e-6)
    np.testing.assert_allclose(mixed["future"][:, 1], expected_1, atol=1e-6)

    # Order 0 vs Order 1 swap both raw leaves and mixed destinations.
    by_key = {
        (
            int(mixed["seed"][i]),
            int(mixed["delay"][i]),
            int(mixed["layout"][i]),
            int(mixed["order"][i]),
        ): i
        for i in range(mixed["x"].shape[0])
    }
    for seed in DEV_SEEDS:
        for delay in (1, 3):
            for layout in (0, 1):
                i0 = by_key[(seed, delay, layout, 0)]
                i1 = by_key[(seed, delay, layout, 1)]
                np.testing.assert_allclose(
                    mixed["future"][i0, 0], mixed["future"][i1, 1], atol=1e-6
                )
                np.testing.assert_allclose(
                    mixed["future"][i0, 1], mixed["future"][i1, 0], atol=1e-6
                )


def test_label_independence_and_no_leakage() -> None:
    rng = np.random.default_rng(11)
    pairs = rng.normal(size=(4, 2, 32)).astype(np.float32)
    out = mixed_world.mix_pairs(pairs)
    assert out.shape == pairs.shape
    assert out.dtype == np.float32

    # Build uses only future and goals from base; labels are passed through untouched
    # and destinations never enter pre-fork history x.
    base = predictive_world.build((11,), delays=(1, 2), layouts=(0,))
    mixed = mixed_world.build((11,), delays=(1, 2), layouts=(0,))
    for i in range(mixed["x"].shape[0]):
        for t in range(mixed["x"].shape[1]):
            if mixed["mask"][i, t]:
                for side in (0, 1):
                    assert not np.allclose(mixed["x"][i, t], mixed["future"][i, side])
                    assert not np.allclose(mixed["x"][i, t], mixed["goals"][i, side])
    np.testing.assert_array_equal(mixed["labels"], base["labels"])


def test_changes_when_only_partner_changes() -> None:
    rng = np.random.default_rng(12)
    a = rng.normal(size=(32,)).astype(np.float32)
    b1 = rng.normal(size=(32,)).astype(np.float32)
    b2 = rng.normal(size=(32,)).astype(np.float32)

    out1 = mixed_world.mix_pair(a, b1)
    out2 = mixed_world.mix_pair(a, b2)
    assert out1.dtype == np.float32
    assert out2.dtype == np.float32
    assert not np.allclose(out1, out2)

    # Swapping partner in mix_pairs changes index 0 while leaving index 1's partner fixed.
    p1 = np.stack([a, b1], axis=0)
    p2 = np.stack([a, b2], axis=0)
    m1 = mixed_world.mix_pairs(p1)
    m2 = mixed_world.mix_pairs(p2)
    assert not np.allclose(m1[0], m2[0])
    assert not np.allclose(m1[1], m2[1])


def test_invalid_shape_and_zero_vector_raise() -> None:
    with pytest.raises(ValueError, match="Expected shape"):
        mixed_world.mix_pairs(np.ones((3, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="zero vector"):
        mixed_world.mix_pair(
            np.zeros((32,), dtype=np.float32),
            np.zeros((32,), dtype=np.float32),
        )
