"""CPU mock tests for J697-goal-register (augment and step)."""

from __future__ import annotations

import types
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import goal_register as gr


def _make_fake_lp():
    """Minimal mock for experiments.live_predictor.features."""
    mod = types.SimpleNamespace()

    def features(base, params, target, obs_2d, prev_prior, *, arm="normal"):
        assert arm == "normal"
        # Deterministic linear-ish transform depending on obs_2d and prev_prior.
        batch = obs_2d.shape[0]
        next_prior = jnp.concatenate(
            [
                prev_prior[:, :32] * 0.5 + obs_2d[:, :32] * 0.25 + obs_2d[:, 32:64] * 0.75,
                prev_prior[:, 32:] * 0.9 + 0.1,
            ],
            axis=-1,
        )
        base_logits = obs_2d[:, :7] + obs_2d[:, 32:39] * 2.0 + prev_prior[:, :7] * 0.3
        existing_feat = jnp.concatenate(
            [obs_2d[:, 32:64] * 0.5 + prev_prior[:, :32] * 0.1, jnp.ones((batch, 1))],
            axis=-1,
        )
        return next_prior, base_logits, existing_feat

    mod.features = features
    return mod


def _make_bundle() -> Dict[str, Any]:
    rng = np.random.default_rng(123)
    h0 = jnp.zeros((71,), dtype=jnp.float32).at[70].set(1.0)
    read_map = jnp.asarray(rng.normal(scale=0.1, size=(7, 66)), dtype=jnp.float32)
    return {
        "base": {"mock": True},
        "params": {"mock": True},
        "target": {"mock": True},
        "h0": h0,
        "read_map": read_map,
        "bridge": jnp.zeros((7, 33), dtype=jnp.float32),
    }


def _patch_lp(monkeypatch):
    fake_lp = _make_fake_lp()
    monkeypatch.setattr(gr, "_get_live_predictor", lambda: fake_lp)
    return fake_lp


def _reference_j678_step(fake_lp, bundle, obs_2d, st_2d):
    prev_prior = st_2d[:, :70]
    prev_visible = st_2d[:, 70:71]
    next_prior, base_logits, existing_feat = fake_lp.features(
        bundle["base"], bundle["params"], bundle["target"], obs_2d, prev_prior, arm="normal"
    )
    raw_goal = obs_2d[:, 32:64]
    visible = (jnp.sum(raw_goal**2, axis=-1, keepdims=True) > 0).astype(jnp.float32)
    next_base = next_prior[:, :32]
    aug = jnp.concatenate([next_base, jnp.ones_like(next_base[:, :1])], axis=-1)
    vis_feat = jnp.concatenate(
        [(1.0 - visible) * aug, (1.0 - prev_visible) * existing_feat], axis=-1
    )
    logits = base_logits + vis_feat @ bundle["read_map"].T
    next_state = jnp.concatenate([next_prior, visible], axis=-1)
    return next_state, logits


def test_augment_extends_h0_and_shallow_copies():
    orig = _make_bundle()
    gate = jnp.linspace(-0.5, 0.5, 65, dtype=jnp.float32)
    aug = gr.augment(orig, gate)

    assert aug is not orig
    assert orig["h0"].shape == (71,)
    assert "gate" not in orig
    assert aug["h0"].shape == (103,)
    assert aug["h0"].dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(aug["h0"][:71]), np.asarray(orig["h0"]))
    np.testing.assert_allclose(np.asarray(aug["h0"][71:]), np.zeros((32,)))
    assert aug["gate"].shape == (65,)
    assert aug["gate"].dtype == jnp.float32
    assert aug["base"] is orig["base"]


def test_cut_parity_with_j678(monkeypatch):
    fake_lp = _patch_lp(monkeypatch)
    orig = _make_bundle()
    aug = gr.augment(orig, jnp.zeros((65,), dtype=jnp.float32))

    # Goal present then absent
    obs_present = jnp.ones((64,), dtype=jnp.float32) * 0.5
    obs_absent = jnp.concatenate([jnp.ones((32,)) * 0.2, jnp.zeros((32,))], axis=0)

    out1 = gr.step(aug, obs_present, aug["h0"], arm="cut")
    ref_st1, ref_lg1 = _reference_j678_step(
        fake_lp, orig, obs_present[None, :], orig["h0"][None, :]
    )
    np.testing.assert_allclose(np.asarray(out1.state[:71]), np.asarray(ref_st1[0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(out1.logits), np.asarray(ref_lg1[0]), atol=1e-6)

    out2 = gr.step(aug, obs_absent, out1.state, arm="cut")
    ref_st2, ref_lg2 = _reference_j678_step(
        fake_lp, orig, obs_absent[None, :], ref_st1
    )
    np.testing.assert_allclose(np.asarray(out2.state[:71]), np.asarray(ref_st2[0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(out2.logits), np.asarray(ref_lg2[0]), atol=1e-6)
    assert out2.segment_latent.shape == (103,)


def test_register_retention_and_overwrite(monkeypatch):
    _patch_lp(monkeypatch)
    aug = gr.augment(_make_bundle(), jnp.zeros((65,), dtype=jnp.float32))

    goal_a = jnp.arange(32, dtype=jnp.float32) + 1.0
    goal_b = -jnp.arange(32, dtype=jnp.float32) - 2.0
    obs_a = jnp.concatenate([jnp.zeros((32,)), goal_a], axis=0)
    obs_zero = jnp.concatenate([jnp.ones((32,)) * 0.1, jnp.zeros((32,))], axis=0)
    obs_b = jnp.concatenate([jnp.zeros((32,)), goal_b], axis=0)

    # Write goal_a
    out1 = gr.step(aug, obs_a, aug["h0"], arm="always")
    np.testing.assert_allclose(np.asarray(out1.state[71:]), np.asarray(goal_a))
    assert float(out1.state[70]) == 1.0

    # Hold goal_a when raw goal is zero
    out2 = gr.step(aug, obs_zero, out1.state, arm="always")
    np.testing.assert_allclose(np.asarray(out2.state[71:]), np.asarray(goal_a))
    assert float(out2.state[70]) == 1.0

    # Overwrite with goal_b
    out3 = gr.step(aug, obs_b, out2.state, arm="always")
    np.testing.assert_allclose(np.asarray(out3.state[71:]), np.asarray(goal_b))
    assert float(out3.state[70]) == 1.0


def test_gate_ablation_arms(monkeypatch):
    _patch_lp(monkeypatch)
    # High positive gate -> r ~ 1 -> matches always
    gate_high = jnp.zeros((65,), dtype=jnp.float32).at[64].set(20.0)
    aug_high = gr.augment(_make_bundle(), gate_high)
    # High negative gate -> r ~ 0 -> matches cut when goal is absent
    gate_low = jnp.zeros((65,), dtype=jnp.float32).at[64].set(-20.0)
    aug_low = gr.augment(_make_bundle(), gate_low)

    obs_a = jnp.concatenate([jnp.zeros((32,)), jnp.ones((32,))], axis=0)
    obs_zero = jnp.zeros((64,), dtype=jnp.float32)

    s1 = gr.step(aug_high, obs_a, aug_high["h0"], arm="always").state
    out_high = gr.step(aug_high, obs_zero, s1, arm="learned")
    out_always = gr.step(aug_high, obs_zero, s1, arm="always")
    np.testing.assert_allclose(np.asarray(out_high.logits), np.asarray(out_always.logits), atol=1e-5)

    out_low = gr.step(aug_low, obs_zero, s1, arm="learned")
    out_cut = gr.step(aug_low, obs_zero, s1, arm="cut")
    np.testing.assert_allclose(np.asarray(out_low.logits), np.asarray(out_cut.logits), atol=1e-5)


def test_batched_matches_scalar(monkeypatch):
    _patch_lp(monkeypatch)
    gate = jnp.linspace(-0.2, 0.2, 65, dtype=jnp.float32)
    aug = gr.augment(_make_bundle(), gate)

    obs_b = jnp.stack(
        [
            jnp.concatenate([jnp.ones((32,)) * 0.3, jnp.ones((32,)) * 0.7]),
            jnp.concatenate([jnp.ones((32,)) * -0.2, jnp.zeros((32,))]),
        ],
        axis=0,
    )
    st_b = jnp.stack([aug["h0"], aug["h0"].at[71:].set(0.4)], axis=0)

    out_b = gr.step(aug, obs_b, st_b, arm="learned")
    assert out_b.state.shape == (2, 103)
    assert out_b.logits.shape == (2, 7)
    assert out_b.action.shape == (2,)
    assert out_b.margin.shape == (2,)
    assert out_b.segment_latent.shape == (2, 103)

    for i in range(2):
        out_s = gr.step(aug, obs_b[i], st_b[i], arm="learned")
        np.testing.assert_allclose(np.asarray(out_b.state[i]), np.asarray(out_s.state), atol=1e-6)
        np.testing.assert_allclose(np.asarray(out_b.logits[i]), np.asarray(out_s.logits), atol=1e-6)


def test_gradients_finite_and_segment_latent_detached(monkeypatch):
    _patch_lp(monkeypatch)
    base_bundle = _make_bundle()
    gate0 = jnp.zeros((65,), dtype=jnp.float32)
    obs = jnp.concatenate([jnp.ones((32,)) * 0.5, jnp.ones((32,)) * 0.2], axis=0)

    def loss_fn(g):
        b = gr.augment(base_bundle, g)
        out = gr.step(b, obs, b["h0"], arm="learned")
        return jnp.sum(out.logits**2)

    grad = jax.grad(loss_fn)(gate0)
    assert grad.shape == (65,)
    assert bool(jnp.all(jnp.isfinite(grad)))

    def latent_loss_fn(g):
        b = gr.augment(base_bundle, g)
        out = gr.step(b, obs, b["h0"], arm="learned")
        return jnp.sum(out.segment_latent**2)

    latent_grad = jax.grad(latent_loss_fn)(gate0)
    np.testing.assert_allclose(np.asarray(latent_grad), np.zeros((65,)))
