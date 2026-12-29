"""Unit tests for experiments.return_policy using tiny synthetic fixtures."""
from __future__ import annotations


import jax
import jax.numpy as jnp
import pytest

from jepa_play import predictive

from experiments import return_policy


def _make_fake_forecast(output_by_arm=None):
    def fake_forecast(params, x, actions, mask, current, *, arm="jepa"):
        n = x.shape[0]
        if output_by_arm is not None:
            return output_by_arm(params, x, actions, mask, current, arm=arm)
        # Return shape [N, 2, 32], using params["bias"] so grad flow is testable.
        ret = jnp.broadcast_to(params["bias"], (n, 32))
        save = jnp.zeros((n, 32), dtype=jnp.float32)
        return jnp.stack([save, ret], axis=1)

    return fake_forecast


def test_features_shape_and_goal_dependence(monkeypatch):
    monkeypatch.setattr(return_policy.return_core, "forecast", _make_fake_forecast())
    k = jax.random.PRNGKey(0)
    params = {"bias": jax.random.normal(k, (32,), dtype=jnp.float32)}
    target = predictive.initial_target(predictive.init(k, width=38))
    x = jnp.zeros((4, 3, 32), dtype=jnp.float32)
    actions = jnp.zeros((4, 3), dtype=jnp.int32)
    mask = jnp.ones((4, 3), dtype=jnp.bool_)
    current = jnp.zeros((4, 32), dtype=jnp.float32)

    q1 = jax.random.normal(jax.random.PRNGKey(1), (4, 32), dtype=jnp.float32)
    q2 = -q1

    f1 = return_policy.features(params, target, x, actions, mask, current, q1, "jepa")
    f2 = return_policy.features(params, target, x, actions, mask, current, q2, "jepa")

    assert f1.shape == (4, 32)
    assert f2.shape == (4, 32)
    assert not jnp.allclose(f1, f2)


def test_features_supervised_skips_target(monkeypatch):
    monkeypatch.setattr(return_policy.return_core, "forecast", _make_fake_forecast())
    params = {"bias": jnp.ones((32,), dtype=jnp.float32)}
    x = jnp.zeros((2, 2, 32), dtype=jnp.float32)
    actions = jnp.zeros((2, 2), dtype=jnp.int32)
    mask = jnp.ones((2, 2), dtype=jnp.bool_)
    current = jnp.zeros((2, 32), dtype=jnp.float32)
    query = jnp.ones((2, 32), dtype=jnp.float32) * 3.0

    def fail_encode(*args, **kwargs):
        raise AssertionError("supervised arm must not call predictive.encode")

    monkeypatch.setattr(predictive, "encode", fail_encode)
    feat = return_policy.features(
        params, None, x, actions, mask, current, query, "supervised"
    )
    assert feat.shape == (2, 32)
    expected = jnp.full((2, 32), 1.0 / 32.0, dtype=jnp.float32)
    assert jnp.allclose(feat, expected, atol=1e-6)


def test_features_stop_gradient_to_core_and_target(monkeypatch):
    monkeypatch.setattr(return_policy.return_core, "forecast", _make_fake_forecast())
    k = jax.random.PRNGKey(2)
    params = {"bias": jax.random.normal(k, (32,), dtype=jnp.float32)}
    target = predictive.initial_target(predictive.init(k, width=38))
    x = jnp.zeros((3, 2, 32), dtype=jnp.float32)
    actions = jnp.zeros((3, 2), dtype=jnp.int32)
    mask = jnp.ones((3, 2), dtype=jnp.bool_)
    current = jnp.zeros((3, 32), dtype=jnp.float32)
    query = jax.random.normal(jax.random.PRNGKey(3), (3, 32), dtype=jnp.float32)

    def loss_fn(p, t):
        return jnp.sum(
            return_policy.features(p, t, x, actions, mask, current, query, "jepa")
        )

    g_p, g_t = jax.grad(loss_fn, argnums=(0, 1))(params, target)
    assert jnp.allclose(g_p["bias"], 0.0)
    for leaf in jax.tree_util.tree_leaves(g_t):
        assert jnp.allclose(leaf, 0.0)


def test_features_zero_inputs_finite(monkeypatch):
    monkeypatch.setattr(return_policy.return_core, "forecast", _make_fake_forecast())
    params = {"bias": jnp.zeros((32,), dtype=jnp.float32)}
    x = jnp.zeros((2, 2, 32), dtype=jnp.float32)
    actions = jnp.zeros((2, 2), dtype=jnp.int32)
    mask = jnp.zeros((2, 2), dtype=jnp.bool_)
    current = jnp.zeros((2, 32), dtype=jnp.float32)
    query = jnp.zeros((2, 32), dtype=jnp.float32)

    feat = return_policy.features(
        params, None, x, actions, mask, current, query, "supervised"
    )
    assert jnp.all(jnp.isfinite(feat))
    assert jnp.allclose(feat, 0.0)


def test_fit_and_decide_shapes_and_ties():
    k = jax.random.PRNGKey(4)
    feat = jax.random.normal(k, (16, 32), dtype=jnp.float32)
    labels = jnp.array([1, 0] * 8, dtype=jnp.float32)

    weights, losses = return_policy.fit(feat, labels, seed=7, steps=8)
    assert weights.shape == (33,)
    assert losses.shape == (8,)
    assert jnp.all(jnp.isfinite(weights))
    assert jnp.all(jnp.isfinite(losses))

    zero_w = jnp.zeros((33,), dtype=jnp.float32)
    tie_actions = return_policy.decide(zero_w, feat)
    assert tie_actions.shape == (16,)
    assert jnp.issubdtype(tie_actions.dtype, jnp.integer)
    assert jnp.all(tie_actions == return_policy.ABSTAIN_ACTION)

    pos_w = jnp.zeros((33,), dtype=jnp.float32).at[-1].set(1.0)
    pos_actions = return_policy.decide(pos_w, feat)
    assert jnp.all(pos_actions == return_policy.RETURN_ACTION)
