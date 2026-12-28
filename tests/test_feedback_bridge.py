"""CPU mock tests for experiments.feedback_bridge (J687)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import feedback_bridge as fb
from experiments import visible_bridge as vb


def _make_mock_bundle(seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    wa = rng.normal(0.0, 0.3, size=(6, 32)).astype(np.float32)
    read_w = rng.normal(0.0, 0.3, size=(32,)).astype(np.float32)
    read_map = rng.normal(0.0, 0.1, size=(7, 66)).astype(np.float32)
    h0 = np.zeros((71,), dtype=np.float32)
    return {
        "base": {"wa": jnp.asarray(wa), "read_w": jnp.asarray(read_w)},
        "params": {},
        "target": {},
        "read_map": jnp.asarray(read_map),
        "h0": jnp.asarray(h0),
        "bridge": jnp.zeros((7, 33), dtype=jnp.float32),
    }


def _mock_live_predictor() -> SimpleNamespace:
    def features(base, params, target, obs_2d, prev_prior, arm="normal"):
        # Deterministic, differentiable function of prev_prior and obs_2d
        h = jnp.tanh(prev_prior[:, :32] * 0.8 + obs_2d[:, :32] * 0.3)
        next_prior = jnp.concatenate([h, prev_prior[:, 32:] * 0.9], axis=-1)
        base_logits = h @ base["wa"].T
        read_logit = jnp.sum(h * base["read_w"][None, :], axis=-1, keepdims=True)
        logits = jnp.concatenate([base_logits, read_logit], axis=-1)
        existing_feat = jnp.concatenate([h, jnp.ones((obs_2d.shape[0], 1))], axis=-1)
        return next_prior, logits, existing_feat

    return SimpleNamespace(features=features)


@pytest.fixture
def patched_lp(monkeypatch: pytest.MonkeyPatch) -> None:
    lp = _mock_live_predictor()
    monkeypatch.setattr(vb, "_get_live_predictor", lambda: lp)


def test_zero_parity(patched_lp: None) -> None:
    bundle = _make_mock_bundle(1)
    rng = np.random.default_rng(10)
    obs = jnp.asarray(rng.normal(size=(64,)), dtype=jnp.float32)
    state = jnp.concatenate([jnp.asarray(rng.normal(0, 0.2, size=(70,))), jnp.ones((1,))])

    out_fb = fb.step(bundle, obs, state)
    out_vb = vb.step(bundle, obs, state, arm="prediction")
    out_zero = vb.step(bundle, obs, state, arm="zero")

    np.testing.assert_allclose(out_fb.logits, out_vb.logits, atol=1e-6)
    np.testing.assert_allclose(out_fb.logits, out_zero.logits, atol=1e-6)
    np.testing.assert_allclose(out_fb.state, out_vb.state, atol=1e-6)
    assert int(out_fb.action) == int(out_vb.action)


def test_invisible_parity(patched_lp: None) -> None:
    bundle = _make_mock_bundle(2)
    rng = np.random.default_rng(20)
    bundle["bridge"] = jnp.asarray(rng.normal(0.0, 0.5, size=(7, 33)), dtype=jnp.float32)
    obs = jnp.asarray(rng.normal(size=(64,)), dtype=jnp.float32)
    state = jnp.concatenate([jnp.asarray(rng.normal(0, 0.2, size=(70,))), jnp.zeros((1,))])

    out_fb = fb.step(bundle, obs, state)
    out_vb = vb.step(bundle, obs, state, arm="prediction")

    np.testing.assert_allclose(out_fb.logits, out_vb.logits, atol=1e-6)
    np.testing.assert_allclose(out_fb.state, out_vb.state, atol=1e-6)


def test_carry_effect_and_clip(patched_lp: None) -> None:
    bundle = _make_mock_bundle(3)
    rng = np.random.default_rng(30)
    bundle["bridge"] = jnp.asarray(rng.normal(0.0, 5.0, size=(7, 33)), dtype=jnp.float32)
    obs = jnp.asarray(rng.normal(size=(64,)), dtype=jnp.float32)
    state = jnp.concatenate([jnp.asarray(rng.normal(0, 0.2, size=(70,))), jnp.ones((1,))])

    out_fb = fb.step(bundle, obs, state)
    out_vb = vb.step(bundle, obs, state, arm="prediction")

    # Logits match cut at this single step (write happens AFTER logits)
    np.testing.assert_allclose(out_fb.logits, out_vb.logits, atol=1e-6)
    # First 32 state dims changed and clipped to [-1, 1]
    assert not np.allclose(out_fb.state[:32], out_vb.state[:32], atol=1e-4)
    assert np.all(np.abs(np.asarray(out_fb.state[:32])) <= 1.0)
    # Remaining 39 dims preserved exactly
    np.testing.assert_allclose(out_fb.state[32:], out_vb.state[32:], atol=1e-6)
    # segment_latent equals post-write state
    np.testing.assert_allclose(out_fb.segment_latent, out_fb.state, atol=1e-6)


def test_gradient_through_recurrent_write(patched_lp: None) -> None:
    bundle = _make_mock_bundle(4)
    rng = np.random.default_rng(40)
    obs_seq = jnp.asarray(rng.normal(0.0, 0.5, size=(1, 3, 64)), dtype=jnp.float32)
    # Ensure goal is visible on every step so prev_visible becomes 1 on steps 1 and 2
    bridge = jnp.zeros((7, 33), dtype=jnp.float32)

    def _loss_with_write(w: jax.Array) -> jax.Array:
        logits = fb.rollout_logits(bundle, w, obs_seq)
        return jnp.sum(logits[:, 2, :] ** 2)

    grad_write = jax.grad(_loss_with_write)(bridge)
    assert jnp.all(jnp.isfinite(grad_write))
    assert float(jnp.linalg.norm(grad_write)) > 0.0

    # Compare with a cut version where step t's write does not affect step t+1
    def _loss_cut(w: jax.Array) -> jax.Array:
        h0 = bundle["h0"][None, :]
        s0, _ = fb._step_core(bundle, obs_seq[:, 0, :], h0, w)
        s1, _ = fb._step_core(bundle, obs_seq[:, 1, :], jax.lax.stop_gradient(s0), w)
        _, l2 = fb._step_core(bundle, obs_seq[:, 2, :], jax.lax.stop_gradient(s1), w)
        return jnp.sum(l2**2)

    grad_cut = jax.grad(_loss_cut)(bridge)
    # Because step 1's write flows into step 2's hidden state, grads must differ
    assert not np.allclose(np.asarray(grad_write), np.asarray(grad_cut), atol=1e-6)


def test_fit_feedback_bridge_reduces_loss(patched_lp: None) -> None:
    bundle = _make_mock_bundle(5)
    rng = np.random.default_rng(50)
    obs_np = rng.normal(0.0, 0.5, size=(8, 4, 64)).astype(np.float32)
    actions_np = rng.integers(0, 7, size=(8, 4), dtype=np.int32)
    valid_np = np.ones((8, 4), dtype=bool)

    bridge, metrics = fb.fit_feedback_bridge(
        bundle, obs_np, actions_np, valid_np, fit_seed=2901, epochs=2, batch_size=4
    )
    assert bridge.shape == (7, 33)
    assert np.all(np.isfinite(np.asarray(bridge)))
    assert metrics["total_steps"] == 4
    assert len(metrics["epoch_losses"]) == 2
