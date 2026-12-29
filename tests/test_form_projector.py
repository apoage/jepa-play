"""Tests for experiments/form_projector.py (J743)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.form_projector import OUT_DIM, fit, loss_fn, project


def _mini_fixture(seed: int = 0, n: int = 16, d: int = 40):
    key_a, key_n = jax.random.split(jax.random.PRNGKey(seed))
    a = jax.random.normal(key_a, (n, d), dtype=jnp.float32)
    a = a / jnp.linalg.norm(a, axis=-1, keepdims=True)
    noise = 0.05 * jax.random.normal(key_n, (n, d), dtype=jnp.float32)
    b = a + noise
    b = b / jnp.linalg.norm(b, axis=-1, keepdims=True)
    return a, b


def test_deterministic_and_identical_init():
    a, b = _mini_fixture()
    w_rand_1, losses_r1 = fit(a, b, "random", seed=11, steps=8)
    w_rand_2, losses_r2 = fit(a, b, "random", seed=11, steps=8)
    assert losses_r1 == []
    assert losses_r2 == []
    assert w_rand_1.shape == (a.shape[1], OUT_DIM)
    np.testing.assert_array_equal(np.asarray(w_rand_1), np.asarray(w_rand_2))

    # Zero-step fit for any arm matches random init identically.
    w_zero, losses_zero = fit(a, b, "paired", seed=11, steps=0)
    assert losses_zero == []
    np.testing.assert_array_equal(np.asarray(w_zero), np.asarray(w_rand_1))

    # Deterministic repeated fit.
    w_p1, l_p1 = fit(a, b, "paired", seed=11, steps=8)
    w_p2, l_p2 = fit(a, b, "paired", seed=11, steps=8)
    assert len(l_p1) == 8
    np.testing.assert_allclose(np.asarray(w_p1), np.asarray(w_p2), atol=0.0)
    np.testing.assert_allclose(np.asarray(l_p1), np.asarray(l_p2), atol=0.0)


@pytest.mark.parametrize("arm", ["paired", "shuffled", "supervised"])
def test_finite_gradients_and_loss_curve(arm: str):
    a, b = _mini_fixture()
    w_init, _ = fit(a, b, "random", seed=12, steps=1)
    val, grad = jax.value_and_grad(loss_fn)(w_init, a, b, arm)
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(grad)))

    w_fit, losses = fit(a, b, arm, seed=12, steps=12)
    assert w_fit.shape == (a.shape[1], OUT_DIM)
    assert len(losses) == 12
    assert np.all(np.isfinite(np.asarray(losses)))
    assert np.all(np.isfinite(np.asarray(w_fit)))
    assert losses[-1] < losses[0]


def test_project_zero_row_and_unit_norm():
    a, _ = _mini_fixture(n=4, d=12)
    w, _ = fit(a, a, "random", seed=13, steps=1)
    x = a.at[0].set(0.0)
    y = project(w, x)
    assert y.shape == (4, OUT_DIM)
    assert np.all(np.isfinite(np.asarray(y)))
    norms = np.linalg.norm(np.asarray(y[1:]), axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_rejects_mismatches_and_invalid_arm():
    a, b = _mini_fixture(n=8, d=16)
    with pytest.raises(ValueError, match="invalid arm"):
        fit(a, b, "bogus", seed=11, steps=4)
    with pytest.raises(ValueError, match="shape mismatch"):
        fit(a, b[:4], "paired", seed=11, steps=4)
    with pytest.raises(ValueError, match="shape mismatch"):
        fit(a, b[:, :8], "paired", seed=11, steps=4)
    with pytest.raises(ValueError, match="dimension mismatch"):
        w = jnp.zeros((10, OUT_DIM), dtype=jnp.float32)
        project(w, a)
