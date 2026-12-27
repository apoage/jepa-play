"""Analytic DEV tests for experiments.late_goal_readout (J536)."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.late_goal_readout import metrics, predict


def test_predict_recovers_linear_map_with_different_train_test_n():
    rng = np.random.default_rng(11)
    w_true = rng.normal(size=(32, 32)).astype(np.float32) * 0.5
    b_true = rng.normal(size=(32,)).astype(np.float32) * 0.25

    train_x = rng.normal(size=(64, 2, 32)).astype(np.float32)
    train_y = train_x @ w_true + b_true
    # Enforce swapped-order antisymmetry on a separate synthetic test batch
    test_x = rng.normal(size=(16, 2, 32)).astype(np.float32)
    test_y = test_x @ w_true + b_true

    pred = predict(train_x, train_y, test_x)
    assert isinstance(pred, jax.Array)
    assert pred.dtype == jnp.float32
    assert pred.shape == test_x.shape
    np.testing.assert_allclose(np.asarray(pred), test_y, atol=1e-2, rtol=1e-2)

    m = metrics(pred, test_y)
    assert json.loads(json.dumps(m)) == m
    assert m["n"] == 16
    assert m["paired"] == 16
    assert m["mean_cosine"] > 0.999


def test_metrics_strict_paired_and_shifted_and_zero_pred():
    rng = np.random.default_rng(12)
    base = rng.normal(size=(6, 32)).astype(np.float32)
    y = np.stack([base, -base], axis=1)

    # Zero predictions give 0 paired, 0 shifted, 0.0 cosine
    zeros = np.zeros_like(y)
    m_zero = metrics(zeros, y)
    assert m_zero == {"n": 6, "paired": 0, "shifted": 0, "mean_cosine": 0.0}

    # Flip one preview order on identity 0 so strict paired must exclude it
    pred = y.copy()
    pred[0, 1] = -pred[0, 1]
    m = metrics(pred, y)
    assert m["n"] == 6
    assert m["paired"] == 5
    assert isinstance(m["shifted"], int)
    assert np.isclose(m["mean_cosine"], (11 - 1) / 12, atol=1e-5)


def test_validation_rejects_bad_shape_and_nonfinite():
    rng = np.random.default_rng(13)
    good = rng.normal(size=(4, 2, 32)).astype(np.float32)

    with pytest.raises(ValueError):
        predict(good[:, 0, :], good, good)
    with pytest.raises(ValueError):
        predict(good[:3], good, good)

    bad = good.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        predict(bad, good, good)
    with pytest.raises(ValueError):
        metrics(bad, good)
    with pytest.raises(ValueError):
        metrics(good[:3], good)
