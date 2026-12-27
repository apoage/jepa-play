"""Unit tests for experiments/channel_move.py (J523-channel-move)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.channel_move import guard, move_frames, relocate


def _make_base() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(2901)
    w1 = rng.standard_normal((88, 110), dtype=np.float32)
    w1[64:, 68:70] = 0.0
    b1 = rng.standard_normal((88,), dtype=np.float32)
    from jepa_play import read_action
    params = {k: np.zeros(shape, np.float32) for k, shape in read_action.PARAM_SHAPES.items()}
    params.update(w1=w1, b1=b1)
    return params


def test_relocate_copies_patch_without_mutation() -> None:
    base = _make_base()
    tuned = {k: v.copy() for k, v in base.items()}
    patch = np.arange(24 * 2, dtype=np.float32).reshape(24, 2) + 10.0
    tuned["w1"][64:, 66:68] = patch

    base_w1_orig = base["w1"].copy()
    tuned_w1_orig = tuned["w1"].copy()

    out = relocate(base, tuned)

    assert set(out.keys()) == set(base.keys())
    assert isinstance(out["w1"], jnp.ndarray)
    assert isinstance(out["b1"], jnp.ndarray)
    assert out["w1"].dtype == jnp.float32
    assert out["b1"].dtype == jnp.float32

    expected_w1 = base_w1_orig.copy()
    expected_w1[64:, 68:70] = patch
    np.testing.assert_array_equal(np.asarray(out["w1"]), expected_w1)
    np.testing.assert_array_equal(np.asarray(out["b1"]), base["b1"])

    # No mutation of inputs
    np.testing.assert_array_equal(base["w1"], base_w1_orig)
    np.testing.assert_array_equal(tuned["w1"], tuned_w1_orig)


def test_relocate_overwrites_unused_weights_in_68_69() -> None:
    base = _make_base()
    base["w1"][64, 68] = 1e-6
    tuned = {k: v.copy() for k, v in base.items()}
    tuned["w1"][64:, 66:68] = 1.0

    assert relocate(base, tuned)["w1"][64, 68] == 1.0


def test_relocate_rejects_disallowed_diff_in_w1() -> None:
    base = _make_base()
    tuned = {k: v.copy() for k, v in base.items()}
    tuned["w1"][0, 66] = base["w1"][0, 66] + 1.0

    with pytest.raises(ValueError, match="outside allowed"):
        relocate(base, tuned)


def test_relocate_rejects_diff_in_other_key() -> None:
    base = _make_base()
    tuned = {k: v.copy() for k, v in base.items()}
    tuned["b1"][0] = base["b1"][0] + 1.0

    with pytest.raises(ValueError, match="b1"):
        relocate(base, tuned)


def test_relocate_rejects_non_finite_and_key_mismatch() -> None:
    base = _make_base()
    tuned = {k: v.copy() for k, v in base.items()}
    tuned["w1"][64, 66] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        relocate(base, tuned)

    tuned_extra = {k: v.copy() for k, v in base.items()}
    tuned_extra["extra"] = np.zeros((1,), dtype=np.float32)
    with pytest.raises(ValueError, match="keys mismatch"):
        relocate(base, tuned_extra)


def test_relocate_rejects_wrong_w1_shape_and_dtype() -> None:
    base = {"w1": np.zeros((10, 10), dtype=np.float32)}
    tuned = {"w1": np.zeros((10, 10), dtype=np.float32)}
    with pytest.raises(ValueError, match="shape"):
        relocate(base, tuned)

    base64 = {"w1": np.zeros((88, 110), dtype=np.float64)}
    tuned64 = {"w1": np.zeros((88, 110), dtype=np.float64)}
    with pytest.raises(ValueError, match="float32"):
        relocate(base64, tuned64)


def test_move_frames_relocates_and_zeros_source() -> None:
    x = np.zeros((3, 5, 78), dtype=np.float32)
    x[:, :, 66:68] = np.arange(3 * 5 * 2, dtype=np.float32).reshape(3, 5, 2) + 1.0
    x_orig = x.copy()

    out = move_frames(x)

    assert out.dtype == np.float32
    assert out.shape == (3, 5, 78)
    np.testing.assert_array_equal(out[:, :, 68:70], x_orig[:, :, 66:68])
    np.testing.assert_array_equal(out[:, :, 66:68], 0.0)
    # Input not mutated
    np.testing.assert_array_equal(x, x_orig)


def test_move_frames_rejects_invalid_inputs() -> None:
    # Nonzero outside 66:68
    bad_other = np.zeros((1, 5, 78), dtype=np.float32)
    bad_other[0, 0, 10] = 1.0
    with pytest.raises(ValueError, match="outside slots 66:68"):
        move_frames(bad_other)

    # Non-finite
    bad_nan = np.zeros((1, 5, 78), dtype=np.float32)
    bad_nan[0, 0, 66] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        move_frames(bad_nan)

    # Wrong shape
    with pytest.raises(ValueError, match="shape"):
        move_frames(np.zeros((1, 4, 78), dtype=np.float32))

    # Wrong dtype
    with pytest.raises(ValueError, match="float32"):
        move_frames(np.zeros((1, 5, 78), dtype=np.float64))


def test_guard_returns_valid_obs_and_rejects_invalid() -> None:
    obs = np.ones((78,), dtype=np.float32)
    obs[68:70] = 0.0
    assert guard(obs) is obs

    bad_legacy = obs.copy()
    bad_legacy[69] = 0.5
    with pytest.raises(ValueError, match="68:70"):
        guard(bad_legacy)

    bad_nan = obs.copy()
    bad_nan[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        guard(bad_nan)

    with pytest.raises(ValueError, match="shape"):
        guard(np.zeros((77,), dtype=np.float32))

    with pytest.raises(ValueError, match="float32"):
        guard(np.zeros((78,), dtype=np.float64))


def test_reject_incomplete_or_wrong_schema():
    full = _make_base()
    for broken in ({"w1": full["w1"]}, dict(full, b1=full["b1"][:1])):
        with pytest.raises(ValueError):
            relocate(broken, broken)
