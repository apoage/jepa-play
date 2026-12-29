"""Focused unit tests for experiments/route_fit.py using mocked step."""

from __future__ import annotations

import types
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import route_fit


class _StepOut(NamedTuple):
    state: jax.Array
    logits: jax.Array


def _make_mock_route_memory():
    calls = {"arms": [], "augment_calls": 0}

    def augment(bundle, weights):
        calls["augment_calls"] += 1
        out = dict(bundle)
        out["router"] = weights
        return out

    def step(bundle, obs_t, state, *, arm="learned"):
        calls["arms"].append(arm)
        w = bundle["router"]
        prev_q = state[:, -1]
        goal = obs_t[:, 0:2]
        prev_reg = state[:, 0:2]
        dot_feat = jnp.sum(goal * prev_reg, axis=-1)
        if arm == "erased":
            feats = jnp.stack(
                [
                    jnp.ones_like(prev_q),
                    prev_q,
                    jnp.sum(goal**2, axis=-1),
                    jnp.sum(prev_reg**2, axis=-1),
                    jnp.zeros_like(dot_feat),
                ],
                axis=-1,
            )
        elif arm == "constant":
            feats = jnp.stack(
                [
                    jnp.ones_like(prev_q),
                    jnp.zeros_like(prev_q),
                    jnp.zeros_like(prev_q),
                    jnp.zeros_like(prev_q),
                    jnp.zeros_like(prev_q),
                ],
                axis=-1,
            )
        else:
            feats = jnp.stack(
                [
                    jnp.ones_like(prev_q),
                    prev_q,
                    jnp.sum(goal**2, axis=-1),
                    jnp.sum(prev_reg**2, axis=-1),
                    dot_feat,
                ],
                axis=-1,
            )
        q = jnp.tanh(feats @ w)
        mix = jax.nn.sigmoid(5.0 * q)[:, None]
        main_logits = jnp.broadcast_to(jnp.array([1.0, -1.0, 0.0]), (obs_t.shape[0], 3))
        learned_logits = jnp.broadcast_to(
            jnp.array([-1.0, 1.0, 0.0]), (obs_t.shape[0], 3)
        )
        logits = main_logits + mix * (learned_logits - main_logits)
        new_state = state.at[:, -1].set(q)
        return _StepOut(state=new_state, logits=logits)

    mod = types.SimpleNamespace(augment=augment, step=step, calls=calls)
    return mod


def test_build_batch_concatenates_original_and_pulse(monkeypatch):
    raw_obs = np.arange(4 * 3 * 2, dtype=np.float32).reshape(4, 3, 2)
    raw_act = np.array([[0, 1, 2], [1, 0, 2], [0, 0, 1], [2, 1, 0]], dtype=np.int32)
    raw_val = np.array(
        [[True, True, False], [True, True, True], [True, False, False], [True, True, True]],
        dtype=bool,
    )
    pulse_obs = raw_obs + 100.0
    pulse_act = raw_act.copy()
    pulse_val = raw_val.copy()

    fake_tb = types.SimpleNamespace(
        build=lambda seeds: {"obs": raw_obs, "actions": raw_act, "valid": raw_val}
    )
    fake_rf = types.SimpleNamespace(
        transform_timing_batch=lambda o, a, v, n_seeds: (pulse_obs, pulse_act, pulse_val)
    )
    monkeypatch.setattr(route_fit, "_get_timing_batch", lambda: fake_tb)
    monkeypatch.setattr(route_fit, "_get_register_fit", lambda: fake_rf)

    obs, act, val = route_fit.build_batch(seeds=(1, 2))
    assert obs.shape == (8, 3, 2)
    assert act.shape == (8, 3)
    assert val.shape == (8, 3)
    np.testing.assert_array_equal(obs[:4], raw_obs)
    np.testing.assert_array_equal(obs[4:], pulse_obs)
    np.testing.assert_array_equal(act[:4], raw_act)
    np.testing.assert_array_equal(act[4:], pulse_act)
    np.testing.assert_array_equal(val[:4], raw_val)
    np.testing.assert_array_equal(val[4:], pulse_val)


def test_loss_and_gradients_learned_and_constant():
    rm = _make_mock_route_memory()
    bundle = {"h0": jnp.array([0.5, -0.25, 0.0], dtype=jnp.float32)}
    obs = jnp.array(
        [
            [[1.0, 0.5], [0.5, 1.0]],
            [[-1.0, 0.25], [0.2, -0.5]],
        ],
        dtype=jnp.float32,
    )
    act = jnp.array([[1, 1], [0, 1]], dtype=jnp.int32)
    val = jnp.array([[True, True], [True, False]], dtype=bool)
    w0 = jnp.zeros((5,), dtype=jnp.float32)

    loss_l, grad_l = jax.value_and_grad(route_fit._loss_fn)(
        w0, bundle, obs, act, val, arm="learned", route_memory=rm
    )
    assert jnp.isfinite(loss_l)
    assert grad_l.shape == (5,)
    assert jnp.all(jnp.isfinite(grad_l))
    assert float(jnp.linalg.norm(grad_l)) > 0.0

    loss_c, grad_c = jax.value_and_grad(route_fit._loss_fn)(
        w0, bundle, obs, act, val, arm="constant", route_memory=rm
    )
    assert jnp.isfinite(loss_c)
    assert grad_c.shape == (5,)
    assert jnp.all(jnp.isfinite(grad_c))
    assert float(jnp.linalg.norm(grad_c[1:])) == 0.0


def test_fit_validates_arm():
    bundle = {"h0": jnp.zeros((3,), dtype=jnp.float32)}
    obs = np.zeros((2, 2, 2), dtype=np.float32)
    act = np.zeros((2, 2), dtype=np.int32)
    val = np.ones((2, 2), dtype=bool)
    with pytest.raises(ValueError, match="Expected arm"):
        route_fit.fit(bundle, obs, act, val, arm="erased", seed=2902)


def test_fit_runs_with_mock_step(monkeypatch):
    rm = _make_mock_route_memory()
    monkeypatch.setattr(route_fit, "_get_route_memory", lambda: rm)
    bundle = {"h0": jnp.array([0.5, 0.5, 0.0], dtype=jnp.float32)}
    obs = np.ones((6, 2, 2), dtype=np.float32)
    act = np.ones((6, 2), dtype=np.int32)
    val = np.ones((6, 2), dtype=bool)

    weights, metrics = route_fit.fit(
        bundle, obs, act, val, arm="learned", seed=2902, epochs=2, batch_size=4
    )
    assert weights.shape == (5,)
    assert weights.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(weights))
    assert metrics["arm"] == "learned"
    assert metrics["seed"] == 2902
    assert metrics["epochs"] == 2
    assert metrics["total_steps"] == 4
    assert len(metrics["epoch_losses"]) == 2
    assert metrics["final_loss"] <= metrics["epoch_losses"][0]
