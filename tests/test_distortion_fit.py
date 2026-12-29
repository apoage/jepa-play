import jax
import jax.numpy as jnp
import numpy as np
from experiments import distortion_fit, effect_reader


def test_loss_matches_mse_formula():
    p = {"w": jnp.array(2.5, dtype=jnp.float32), "b": jnp.array(-0.05, dtype=jnp.float32)}
    x = jnp.array([0.0, 0.01, 0.04, 0.1], dtype=jnp.float32)
    distortion = jnp.array([0.0, 0.05, 0.15, 0.4], dtype=jnp.float32)

    got = distortion_fit.loss(p, x, distortion)
    pred = effect_reader.logits(p, x)
    expected = jnp.mean((pred - (distortion - effect_reader.READ_COST)) ** 2)

    assert got.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-6, atol=1e-7)


def test_gradients_match_analytic_mse():
    p = {"w": jnp.array(1.5, dtype=jnp.float32), "b": jnp.array(0.2, dtype=jnp.float32)}
    x = jnp.array([0.01, 0.02, 0.05, 0.08], dtype=jnp.float32)
    distortion = jnp.array([0.0, 0.1, 0.25, 0.5], dtype=jnp.float32)

    grads = jax.grad(distortion_fit.loss)(p, x, distortion)
    err = effect_reader.logits(p, x) - (distortion - effect_reader.READ_COST)
    expected_dw = jnp.mean(2.0 * err * x)
    expected_db = jnp.mean(2.0 * err)

    np.testing.assert_allclose(np.asarray(grads["w"]), np.asarray(expected_dw), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(np.asarray(grads["b"]), np.asarray(expected_db), rtol=1e-6, atol=1e-7)


def test_target_is_stop_gradient_isolated():
    p = {"w": jnp.array(1.5, dtype=jnp.float32), "b": jnp.array(-0.1, dtype=jnp.float32)}
    x = jnp.array([0.01, 0.03, 0.07], dtype=jnp.float32)
    distortion = jnp.array([0.02, 0.1, 0.3], dtype=jnp.float32)

    grad_distortion = jax.grad(distortion_fit.loss, argnums=2)(p, x, distortion)
    np.testing.assert_array_equal(np.asarray(grad_distortion), np.zeros_like(np.asarray(distortion)))
