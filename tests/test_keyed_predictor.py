"""Tiny CPU fixture tests for experiments/keyed_predictor.py (J769)."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from experiments import keyed_predictor as kp
from jepa_play import predictive


def _tiny_data(n: int = 8, seed: int = 0):
    rng = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(rng, 3)
    keys = jax.random.normal(k1, (n, 2, predictive.OBS_DIM), dtype=jnp.float32)
    values = jax.random.normal(k2, (n, 2, predictive.OBS_DIM), dtype=jnp.float32)
    cue = keys[:, 0, :]
    target = values[:, 0, :]
    return keys, cue, values, target


def test_gate_param_count_and_encoder_keys():
    params_jepa, ema_jepa = kp._init_params(seed=1, arm="jepa")
    assert params_jepa["gate_w"].size + params_jepa["gate_b"].size == 33
    assert set(ema_jepa.keys()) == set(predictive.ENCODER_KEYS)
    assert set(params_jepa.keys()) == {"gate_w", "gate_b", *predictive.ENCODER_KEYS}

    params_raw, ema_raw = kp._init_params(seed=1, arm="raw")
    assert set(params_raw.keys()) == {"gate_w", "gate_b"}
    assert ema_raw is None
    assert jnp.all(params_raw["gate_w"] == 0.0)
    assert params_raw["gate_b"] == 0.0


def test_ties_skip_at_inference():
    keys, cue, _, _ = _tiny_data(n=4, seed=2)
    params, _ = kp._init_params(seed=2, arm="raw")
    out = kp.writes(params, keys, cue, arm="raw")
    assert out.shape == (4, 2)
    assert out.dtype == jnp.bool_
    assert not bool(jnp.any(out))


def test_causal_independence():
    keys, cue, _, _ = _tiny_data(n=4, seed=3)
    params, _ = kp._init_params(seed=3, arm="raw")
    params["gate_w"] = jnp.ones((predictive.OBS_DIM,), dtype=jnp.float32)
    out_orig = kp.writes(params, keys, cue, arm="raw")

    keys_mod1 = keys.at[:, 1, :].set(-keys[:, 1, :] * 10.0)
    out_mod1 = kp.writes(params, keys_mod1, cue, arm="raw")
    assert jnp.array_equal(out_orig[:, 0], out_mod1[:, 0])

    keys_mod0 = keys.at[:, 0, :].set(-keys[:, 0, :] * 10.0)
    out_mod0 = kp.writes(params, keys_mod0, cue, arm="raw")
    assert jnp.array_equal(out_orig[:, 1], out_mod0[:, 1])


def test_erased_control_ignores_cue():
    keys, cue, values, target = _tiny_data(n=4, seed=4)
    params, ema = kp._init_params(seed=4, arm="erased")
    params["gate_w"] = jnp.ones((predictive.OBS_DIM,), dtype=jnp.float32)
    cue_alt = cue * -7.0 + 3.0

    w1 = kp.writes(params, keys, cue, arm="erased")
    w2 = kp.writes(params, keys, cue_alt, arm="erased")
    assert jnp.array_equal(w1, w2)

    skey = jax.random.PRNGKey(99)
    l1 = kp._loss_fn(params, ema, keys, cue, values, target, skey, "erased")
    l2 = kp._loss_fn(params, ema, keys, cue_alt, values, target, skey, "erased")
    assert jnp.allclose(l1, l2)


def test_straight_through_gradient():
    x = jnp.array([-1.0, 0.0, 2.0], dtype=jnp.float32)
    y = kp._straight_through_gate(x)
    assert jnp.array_equal(y, jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32))
    grad_st = jax.grad(lambda z: jnp.sum(kp._straight_through_gate(z)))(x)
    grad_sig = jax.grad(lambda z: jnp.sum(jax.nn.sigmoid(z)))(x)
    assert jnp.allclose(grad_st, grad_sig)


def test_fit_smoke_all_arms():
    keys, cue, values, target = _tiny_data(n=4, seed=5)
    for arm in kp.ARMS:
        params, ema, losses = kp.fit(keys, cue, values, target, seed=11, arm=arm, steps=2)
        assert losses.shape == (2,)
        assert bool(jnp.all(jnp.isfinite(losses)))
        w = kp.writes(params, keys, cue, arm=arm)
        assert w.shape == (4, 2)
        assert w.dtype == jnp.bool_
        if arm in ("jepa", "erased"):
            assert ema is not None
            assert set(ema.keys()) == set(predictive.ENCODER_KEYS)
        else:
            assert ema is None
