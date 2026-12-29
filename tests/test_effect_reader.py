"""Unit tests for experiments.effect_reader (no optimization)."""

import jax
import jax.numpy as jnp

from experiments import effect_reader as er


def test_init_and_logits():
    p = er.init()
    assert set(p.keys()) == {"w", "b"}
    assert p["w"].shape == () and p["w"].dtype == jnp.float32
    assert p["b"].shape == () and p["b"].dtype == jnp.float32
    assert float(p["w"]) == 0.0
    assert float(p["b"]) == 0.0

    x = jnp.array([0.0, 2.0, -1.0], dtype=jnp.float32)
    assert jnp.allclose(er.logits(p, x), jnp.zeros_like(x))

    p2 = {"w": jnp.array(1.5, dtype=jnp.float32), "b": jnp.array(-0.5, dtype=jnp.float32)}
    assert jnp.allclose(er.logits(p2, x), jnp.array([-0.5, 2.5, -2.0], dtype=jnp.float32))


def test_loss_known_values():
    p = er.init()
    x = jnp.array([1.0, 2.0], dtype=jnp.float32)
    distortion = jnp.array([0.3, 0.5], dtype=jnp.float32)
    # sigmoid(0) = 0.5 => mean(0.5 * [0.3, 0.5] + 0.5 * 0.1) = mean([0.2, 0.3]) = 0.25
    val = er.loss(p, x, distortion)
    assert jnp.allclose(val, jnp.array(0.25, dtype=jnp.float32), atol=1e-6)


def test_gradient_direction_and_stop_gradient():
    p = er.init()
    x = jnp.array([2.0], dtype=jnp.float32)
    high_distortion = jnp.array([0.5], dtype=jnp.float32)

    # For distortion > 0.1 and x > 0, increasing w/b increases sigmoid(logit) and lowers loss.
    grad_p = jax.grad(er.loss, argnums=0)(p, x, high_distortion)
    assert float(grad_p["w"]) < 0.0
    assert float(grad_p["b"]) < 0.0

    # stop_gradient blocks gradients wrt distortion.
    grad_d = jax.grad(er.loss, argnums=2)(p, x, high_distortion)
    assert jnp.allclose(grad_d, jnp.zeros_like(high_distortion))
