"""Unit tests for J588-read-cell (experiments.read_cell)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import experiments
from experiments import learned_write, read_cell
from jepa_play import policy_step, read_action, recurrent


def _aligned_base(seed: int = 11) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    out: dict[str, jax.Array] = {}
    for k, shape in read_action.PARAM_SHAPES.items():
        out[k] = jnp.asarray(rng.normal(scale=0.02, size=shape).astype(np.float32))
    out["h0"] = jnp.zeros((32,), dtype=jnp.float32)
    out["w1"] = out["w1"].at[:64, :].set(0.0)
    out["b1"] = out["b1"].at[:64].set(0.0)
    out["w1"] = out["w1"].at[:32, :32].set(jnp.eye(32, dtype=jnp.float32))
    out["w1"] = out["w1"].at[:32, 32:64].set(-jnp.eye(32, dtype=jnp.float32))
    out["w1"] = out["w1"].at[32:64, :32].set(-jnp.eye(32, dtype=jnp.float32))
    out["w1"] = out["w1"].at[32:64, 32:64].set(jnp.eye(32, dtype=jnp.float32))
    read_action.validate_params(out)
    policy_step.validate_alignment(out)
    return out


def _make_lw_params(seed: int = 11) -> dict[str, jax.Array]:
    return learned_write.init(_aligned_base(seed))


def test_init_and_validate():
    lw = _make_lw_params(11)
    full = read_cell.init(lw)
    read_cell.validate(full)
    assert full["read_map"].shape == (7, 33)
    assert full["read_map"].dtype == jnp.float32
    assert bool(jnp.all(full["read_map"] == 0.0))


def test_validate_rejects_bad_schema_dtype_nonfinite_h0_alignment():
    full = read_cell.init(_make_lw_params(12))

    # Missing key
    bad = {k: v for k, v in full.items() if k != "read_map"}
    with pytest.raises(ValueError):
        read_cell.validate(bad)

    # Extra key
    bad = dict(full, extra=jnp.zeros((1,), dtype=jnp.float32))
    with pytest.raises(ValueError):
        read_cell.validate(bad)

    # Wrong shape
    bad = dict(full, read_map=jnp.zeros((7, 32), dtype=jnp.float32))
    with pytest.raises(ValueError):
        read_cell.validate(bad)

    # Wrong dtype
    bad = dict(full, read_map=full["read_map"].astype(jnp.float16))
    with pytest.raises(ValueError):
        read_cell.validate(bad)

    # Non-finite
    bad = dict(full, read_map=full["read_map"].at[0, 0].set(jnp.nan))
    with pytest.raises(ValueError):
        read_cell.validate(bad)

    # Nonzero h0 tail
    bad = dict(full, h0=full["h0"].at[32].set(1.0))
    with pytest.raises(ValueError):
        read_cell.validate(bad)

    # Broken alignment
    bad = dict(full, w1=full["w1"].at[0, 0].set(99.0))
    with pytest.raises(ValueError):
        read_cell.validate(bad)


def test_zero_read_map_matches_learned_write_erased():
    lw = _make_lw_params(13)
    full = read_cell.init(lw)
    obs = jnp.zeros((78,), dtype=jnp.float32).at[0].set(1.0).at[32].set(1.0)
    state = full["h0"]

    expected = learned_write.step(lw, obs, state, arm="erased")
    actual = read_cell.step(full, obs, state, arm="normal")

    assert jnp.allclose(actual.state, expected.state, atol=1e-6)
    assert jnp.allclose(actual.logits, expected.logits, atol=1e-6)
    assert int(actual.action) == int(expected.action)
    assert jnp.allclose(actual.margin, expected.margin, atol=1e-6)
    assert jnp.allclose(actual.segment_latent, expected.segment_latent, atol=1e-6)


def test_features_arms_scalar_and_batched():
    rng = np.random.default_rng(11)
    out_state = jnp.asarray(rng.normal(size=(4, 64)).astype(np.float32))
    obs = jnp.asarray(rng.normal(size=(4, 78)).astype(np.float32))

    f_norm = read_cell.features(out_state, obs, arm="normal")
    f_rev = read_cell.features(out_state, obs, arm="reverse")
    f_er = read_cell.features(out_state, obs, arm="erased")
    f_shuf = read_cell.features(out_state, obs, arm="shuffled")

    assert f_norm.shape == (4, 33)
    assert jnp.allclose(f_rev, -f_norm, atol=1e-6)
    assert jnp.allclose(f_er, 0.0, atol=1e-6)

    # Shuffled rolls goal +1 along last axis
    acc = out_state[:, 32:]
    goal_rolled = jnp.roll(obs[:, 32:64], shift=1, axis=-1)
    dot_shuf = jnp.sum(acc * goal_rolled, axis=-1, keepdims=True)
    expected_shuf = dot_shuf * jnp.concatenate(
        [out_state[:, :32], jnp.ones((4, 1), dtype=jnp.float32)], axis=-1
    )
    assert jnp.allclose(f_shuf, expected_shuf, atol=1e-6)

    # Scalar parity
    f_s = read_cell.features(out_state[0], obs[0], arm="normal")
    assert f_s.shape == (33,)
    assert jnp.allclose(f_s, f_norm[0], atol=1e-6)

    with pytest.raises(ValueError):
        read_cell.features(out_state, obs, arm="bogus")


def test_step_scalar_batched_arms_and_lazy_patch(monkeypatch):
    lw = _make_lw_params(12)
    lw["write_b"] = jnp.asarray([0.5], dtype=jnp.float32)
    full = read_cell.init(lw)
    rng = np.random.default_rng(13)
    full["read_map"] = jnp.asarray(rng.normal(scale=0.5, size=(7, 33)).astype(np.float32))

    obs_b = jnp.asarray(rng.normal(size=(4, 78)).astype(np.float32))
    state_b = jnp.asarray(rng.normal(size=(4, 64)).astype(np.float32))

    out_norm = read_cell.step(full, obs_b, state_b, arm="normal")
    out_rev = read_cell.step(full, obs_b, state_b, arm="reverse")
    out_er = read_cell.step(full, obs_b, state_b, arm="erased")
    out_s = read_cell.step(full, obs_b[0], state_b[0], arm="normal")

    assert jnp.allclose(out_s.state, out_norm.state[0], atol=1e-6)
    assert jnp.allclose(out_s.logits, out_norm.logits[0], atol=1e-6)
    assert jnp.allclose(out_norm.logits - out_er.logits, -(out_rev.logits - out_er.logits), atol=1e-5)

    with pytest.raises(ValueError):
        read_cell.step(full, obs_b[0], state_b[0], arm="bogus")

    # Verify lazy import respects package attr patching
    seen_arms = []
    orig_step = learned_write.step

    class _Proxy:
        FULL_PARAM_SHAPES = learned_write.FULL_PARAM_SHAPES
        validate = staticmethod(learned_write.validate)

        @staticmethod
        def step(p, o, s, *, arm="normal"):
            seen_arms.append(arm)
            assert "read_map" not in p
            return orig_step(p, o, s, arm=arm)

    monkeypatch.setattr(experiments, "learned_write", _Proxy)
    read_cell.step(full, obs_b[0], state_b[0], arm="normal")
    assert seen_arms == ["erased"]


def test_gradient_and_detached_segment_latent():
    lw = _make_lw_params(11)
    lw["write_b"] = jnp.asarray([0.5], dtype=jnp.float32)
    full = read_cell.init(lw)
    obs = jnp.zeros((78,), dtype=jnp.float32).at[0].set(1.0).at[32].set(1.0)
    state = full["h0"].at[32].set(1.0)

    def loss_fn(rm: jax.Array) -> jax.Array:
        p = dict(full, read_map=rm)
        out = read_cell.step(p, obs, state, arm="normal")
        return out.logits[1] - out.logits[2]

    g_rm = jax.grad(loss_fn)(full["read_map"])
    assert float(jnp.linalg.norm(g_rm)) > 0.0

    def seg_loss(rm: jax.Array) -> jax.Array:
        p = dict(full, read_map=rm)
        out = read_cell.step(p, obs, state, arm="normal")
        return jnp.sum(out.segment_latent)

    g_seg = jax.grad(seg_loss)(full["read_map"])
    assert float(jnp.linalg.norm(g_seg)) == 0.0
