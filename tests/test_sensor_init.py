"""Tests for analytic structured initialization in experiments/sensor_init.py."""
import math

import jax
import jax.numpy as jnp

from experiments import sensor_init


def _single_logit(p, log_d2, here):
    x = jnp.stack([log_d2, here], axis=-1)
    h = jnp.tanh(x @ p['w1'] + p['b1'])
    return (h @ p['w2'])[..., 0] + p['b2']


def _pooled_logit(p, log_d2_pair, here_pair):
    x = jnp.stack([log_d2_pair, here_pair], axis=-1)
    h = jnp.tanh(x @ p['w1'] + p['b1'])
    return (h @ p['w2'])[..., 0].max(axis=-1) + p['b2']


def test_parameter_layout_and_count():
    p = sensor_init.params()
    assert set(p.keys()) == {'w1', 'b1', 'w2', 'b2'}
    assert p['w1'].shape == (2, 16)
    assert p['b1'].shape == (16,)
    assert p['w2'].shape == (16, 1)
    assert p['b2'].shape == ()
    for v in p.values():
        assert v.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(v)))
    assert sum(v.size for v in p.values()) == 65


def test_single_sensor_log_space_grid():
    p = sensor_init.params()
    log_lo = math.log(1e-6)
    log_hi = math.log(100.0)
    log_small_max = math.log(0.01)
    log_far_min = math.log(0.16)

    small_grid = jnp.linspace(log_lo, log_small_max, 512, dtype=jnp.float32)
    far_grid = jnp.linspace(log_far_min, log_hi, 512, dtype=jnp.float32)

    s_small_diff = _single_logit(p, small_grid, jnp.zeros_like(small_grid))
    s_small_same = _single_logit(p, small_grid, jnp.ones_like(small_grid))
    s_far_diff = _single_logit(p, far_grid, jnp.zeros_like(far_grid))
    s_far_same = _single_logit(p, far_grid, jnp.ones_like(far_grid))

    assert bool(jnp.all(s_small_diff >= 3.0))
    assert bool(jnp.all(s_small_same <= -3.0))
    assert bool(jnp.all(s_far_diff <= -3.0))
    assert bool(jnp.all(s_far_same >= 3.0))

    for arr in (s_small_diff, s_small_same, s_far_diff, s_far_same):
        assert bool(jnp.all(jnp.isfinite(arr)))
        assert bool(jnp.all(jnp.abs(arr) <= 15.0))


def test_shared_max_pooling_two_readings():
    p = sensor_init.params()
    small = math.log(0.002)
    far = math.log(2.0)

    # Consistent readings: (small, here=1) and (far, here=0)
    # Discrepant readings: (small, here=0) and (far, here=1)
    readings = [
        (small, 1.0, False),
        (far, 0.0, False),
        (small, 0.0, True),
        (far, 1.0, True),
    ]
    for d0, h0, f0 in readings:
        for d1, h1, f1 in readings:
            score = _pooled_logit(
                p,
                jnp.array([d0, d1], dtype=jnp.float32),
                jnp.array([h0, h1], dtype=jnp.float32),
            )
            if f0 or f1:
                assert float(score) >= 3.0
            else:
                assert float(score) <= -3.0
            assert abs(float(score)) <= 15.0


def test_finite_differentiable_gradients():
    p = sensor_init.params()

    def loss_fn(params):
        log_d2 = jnp.array([[math.log(0.005), math.log(1.0)], [math.log(0.005), math.log(1.0)]], dtype=jnp.float32)
        here = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
        out = _pooled_logit(params, log_d2, here)
        return jnp.mean(out ** 2)

    val, grads = jax.value_and_grad(loss_fn)(p)
    assert bool(jnp.isfinite(val))
    for k, g in grads.items():
        assert g.shape == p[k].shape
        assert g.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(g)))
