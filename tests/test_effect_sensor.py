"""Tiny unit tests for experiments/effect_sensor.py (NumPy only)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.effect_sensor import observe, projection, residual, train


def _unit_pair(rng: np.random.Generator, batch: int) -> np.ndarray:
    x = rng.standard_normal((batch, 2, 32)).astype(np.float32)
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def test_projection_shape_dtype_and_determinism() -> None:
    p1 = projection()
    p2 = projection()
    assert p1.shape == (32, 8)
    assert p1.dtype == np.float32
    assert np.all(np.isfinite(p1))
    np.testing.assert_array_equal(p1, p2)


def test_observe_and_residual_exact_and_failed() -> None:
    rng = np.random.default_rng(123)
    pair = _unit_pair(rng, 4)
    zeros = np.zeros((4, 2, 8), dtype=np.float32)
    proj = projection()

    # Exact swap match with zero noise -> zero residual
    obs_exact = observe(pair[:, ::-1, :], zeros)
    pred_obs = (pair[:, ::-1, :] @ proj).astype(np.float32)
    r_exact = residual(pred_obs, obs_exact)
    assert r_exact.shape == (4,)
    assert r_exact.dtype == np.float32
    np.testing.assert_allclose(r_exact, 0.0, atol=1e-12)

    # Failed swap (unchanged actual vs reversed prediction) -> positive residual
    obs_failed = observe(pair, zeros)
    r_failed = residual(pred_obs, obs_failed)
    assert r_failed.shape == (4,)
    assert np.all(r_failed > 0.0)


def test_train_shape_dtype_determinism_and_no_leak() -> None:
    r1, d1 = train()
    r2, d2 = train()
    assert r1.shape == (512,)
    assert d1.shape == (512,)
    assert r1.dtype == np.float32
    assert d1.dtype == np.float32
    assert np.all(np.isfinite(r1))
    assert np.all(np.isfinite(d1))
    np.testing.assert_array_equal(r1, r2)
    np.testing.assert_array_equal(d1, d2)

    # Both exact (distortion == 0) and failed (distortion > 0) worlds exist
    exact_mask = d1 == 0.0
    failed_mask = d1 > 0.0
    assert np.any(exact_mask)
    assert np.any(failed_mask)
    assert np.mean(r1[failed_mask]) > np.mean(r1[exact_mask])


def test_validation_rejects_bad_inputs() -> None:
    rng = np.random.default_rng(456)
    good = _unit_pair(rng, 2)
    good_noise = np.zeros((2, 2, 8), dtype=np.float32)

    # Mismatched shapes
    with pytest.raises(ValueError):
        observe(np.zeros((2, 2, 16), dtype=np.float32), good_noise)
    with pytest.raises(ValueError):
        observe(good, np.zeros((3, 2, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        residual(good_noise, np.zeros((3, 2, 8), dtype=np.float32))

    # Nonfinite
    bad_nan = good.copy()
    bad_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        observe(bad_nan, good_noise)
    bad_noise_inf = good_noise.copy()
    bad_noise_inf[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        observe(good, bad_noise_inf)
    with pytest.raises(ValueError):
        residual(bad_noise_inf, good_noise)

    # Zero slot
    bad_zero = good.copy()
    bad_zero[1, 0, :] = 0.0
    with pytest.raises(ValueError):
        observe(bad_zero, good_noise)

    # Non-unit slot
    bad_scale = good * 2.0
    with pytest.raises(ValueError):
        observe(bad_scale, good_noise)
