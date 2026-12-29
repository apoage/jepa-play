"""CPU mock tests for J709-protected-memory."""

from __future__ import annotations

import types
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

from experiments import checkpoint_panel as cp
from experiments import goal_register as gr


def _make_fake_lp():
    """Minimal mock for experiments.live_predictor.features."""
    mod = types.SimpleNamespace()

    def features(base, params, target, obs_2d, prev_prior, *, arm="normal"):
        assert arm == "normal"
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
    rng = np.random.default_rng(709)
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


def test_mixed_batch_visible_compact_parity_and_hidden_learned_parity(monkeypatch):
    _patch_lp(monkeypatch)
    # Negative bias ensures learned gate r != 1 on visible rows, isolating protection.
    gate = jnp.linspace(-0.2, 0.2, 65, dtype=jnp.float32).at[64].set(-2.0)
    aug = gr.augment(_make_bundle(), gate)

    obs_visible = jnp.concatenate([jnp.ones((32,)) * 0.4, jnp.ones((32,)) * 0.6], axis=0)
    obs_hidden = jnp.concatenate([jnp.ones((32,)) * -0.3, jnp.zeros((32,))], axis=0)
    obs_batch = jnp.stack([obs_visible, obs_hidden], axis=0)

    prior_vis = aug["h0"].at[:32].set(0.1).at[71:].set(0.9)
    prior_hid = aug["h0"].at[:32].set(-0.2).at[71:].set(0.5)
    st_batch = jnp.stack([prior_vis, prior_hid], axis=0)

    out_prot = gr.step(aug, obs_batch, st_batch, arm="protected")
    out_cut = gr.step(aug, obs_batch, st_batch, arm="cut")
    out_learned = gr.step(aug, obs_batch, st_batch, arm="learned")

    # Visible row (index 0): exact parity with cut (compact).
    np.testing.assert_allclose(
        np.asarray(out_prot.state[0, :71]), np.asarray(out_cut.state[0, :71]), atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(out_prot.logits[0]), np.asarray(out_cut.logits[0]), atol=0.0
    )
    assert float(out_prot.state[0, 70]) == 1.0

    # Hidden row (index 1): exact parity with learned given identical prior.
    np.testing.assert_allclose(
        np.asarray(out_prot.state[1]), np.asarray(out_learned.state[1]), atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(out_prot.logits[1]), np.asarray(out_learned.logits[1]), atol=0.0
    )

    # Confirm learned actually differed on the visible row.
    assert not np.allclose(np.asarray(out_learned.logits[0]), np.asarray(out_cut.logits[0]))


def test_gradients_finite_at_absent_goal(monkeypatch):
    _patch_lp(monkeypatch)
    base_bundle = _make_bundle()
    gate0 = jnp.zeros((65,), dtype=jnp.float32)
    obs_absent = jnp.concatenate([jnp.ones((32,)) * 0.5, jnp.zeros((32,))], axis=0)

    # Case 1: empty register (reg_norm_sq == 0)
    def loss_empty(g):
        b = gr.augment(base_bundle, g)
        out = gr.step(b, obs_absent, b["h0"], arm="protected")
        return jnp.sum(out.logits**2)

    grad_empty = jax.grad(loss_empty)(gate0)
    assert grad_empty.shape == (65,)
    assert bool(jnp.all(jnp.isfinite(grad_empty)))

    # Case 2: populated register with raw goal absent
    def loss_held(g):
        b = gr.augment(base_bundle, g)
        st = b["h0"].at[71:].set(0.3)
        out = gr.step(b, obs_absent, st, arm="protected")
        return jnp.sum(out.logits**2)

    grad_held = jax.grad(loss_held)(gate0)
    assert grad_held.shape == (65,)
    assert bool(jnp.all(jnp.isfinite(grad_held)))
    assert float(jnp.linalg.norm(grad_held)) > 0.0


def test_checkpoint_panel_supports_protected_model():
    assert "protected" in cp.VALID_MODELS
    assert cp.EXPECTED_ACTIVE_PARAMS["protected"] == cp.EXPECTED_ACTIVE_PARAMS["register"]
    assert cp.EXPECTED_STATE_WIDTH["protected"] == cp.EXPECTED_STATE_WIDTH["register"]
    parser = cp._build_parser()
    args = parser.parse_args(["--model", "protected", "--out", "/tmp/unused"])
    assert args.model == "protected"
