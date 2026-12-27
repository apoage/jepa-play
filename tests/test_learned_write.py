"""Unit tests for J584-learned-write (experiments.learned_write)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import learned_write
from jepa_play import policy_step, read_action, recurrent


def _make_base_params(seed: int = 11) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    params: dict[str, jax.Array] = {}
    for key, shape in read_action.PARAM_SHAPES.items():
        if key == "h0":
            params[key] = jnp.zeros(shape, dtype=jnp.float32)
        else:
            params[key] = jnp.asarray(
                rng.normal(scale=0.05, size=shape).astype(np.float32)
            )
    params = policy_step.enforce_alignment(params) if hasattr(policy_step, "enforce_alignment") else params
    # Zero out aligned rows manually if enforce_alignment is not present.
    if not hasattr(policy_step, "enforce_alignment"):
        params["w1"] = params["w1"].at[: policy_step.ALIGNED_ROWS].set(0.0)
        params["b1"] = params["b1"].at[: policy_step.ALIGNED_ROWS].set(0.0)
        params["ba"] = params["ba"].at[policy_step.ANSWER_INDEX].set(0.0) if params["ba"].shape[0] > policy_step.ANSWER_INDEX else params["ba"]
        params["wa"] = params["wa"]
    return params


def _make_valid_base(seed: int = 11) -> dict[str, jax.Array]:
    key = jax.random.PRNGKey(seed)
    params = read_action.init_params(key) if hasattr(read_action, "init_params") else None
    if params is not None:
        return params
    return _make_base_params(seed)


def _aligned_base(seed: int = 11) -> dict[str, jax.Array]:
    params = _make_valid_base(seed)
    try:
        policy_step.validate_alignment(params)
        return params
    except Exception:
        # Build minimal aligned params from read_action.PARAM_SHAPES
        out: dict[str, jax.Array] = {}
        rng = np.random.default_rng(seed)
        for k, shape in read_action.PARAM_SHAPES.items():
            out[k] = jnp.asarray(
                rng.normal(scale=0.02, size=shape).astype(np.float32)
            )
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


def test_init_and_validate():
    base = _aligned_base(11)
    full = learned_write.init(base)
    learned_write.validate(full)
    assert full["h0"].shape == (64,)
    assert full["write_w"].shape == (32,)
    assert full["write_b"].shape == (1,)
    assert bool(jnp.all(full["h0"][32:] == 0.0))
    assert bool(jnp.all(full["write_w"] == 0.0))
    assert bool(jnp.all(full["write_b"] == 0.0))


def test_validate_rejects_bad_schema_and_values():
    base = _aligned_base(12)
    full = learned_write.init(base)

    # Extra key
    bad = dict(full, extra=jnp.zeros((1,), dtype=jnp.float32))
    with pytest.raises(ValueError):
        learned_write.validate(bad)

    # Missing key
    bad = {k: v for k, v in full.items() if k != "write_b"}
    with pytest.raises(ValueError):
        learned_write.validate(bad)

    # Wrong dtype
    bad = dict(full, write_w=full["write_w"].astype(jnp.float16))
    with pytest.raises(ValueError):
        learned_write.validate(bad)

    # Non-finite
    bad = dict(full, write_b=jnp.asarray([np.nan], dtype=jnp.float32))
    with pytest.raises(ValueError):
        learned_write.validate(bad)

    # Wrong h0 shape
    bad = dict(full, h0=jnp.zeros((32,), dtype=jnp.float32))
    with pytest.raises(ValueError):
        learned_write.validate(bad)

    # Nonzero h0 tail
    bad = dict(full, h0=full["h0"].at[32].set(1.0))
    with pytest.raises(ValueError):
        learned_write.validate(bad)


def test_zero_write_matches_base_policy_step():
    base = _aligned_base(13)
    full = learned_write.init(base)
    obs = jnp.zeros((78,), dtype=jnp.float32).at[0].set(1.0)
    base_state = base["h0"]
    full_state = full["h0"]

    expected = policy_step.step(base, obs, base_state, aligned=True)
    actual = learned_write.step(full, obs, full_state, arm="normal")

    assert jnp.allclose(actual.state[:32], expected.state, atol=1e-6)
    assert jnp.allclose(actual.state[32:], 0.0, atol=1e-6)
    assert jnp.allclose(actual.logits, expected.logits, atol=1e-6)
    assert int(actual.action) == int(expected.action)
    assert jnp.allclose(actual.margin, expected.margin, atol=1e-6)


def test_scalar_and_batched_parity_and_arms():
    base = _aligned_base(11)
    full = learned_write.init(base)
    full["write_w"] = jnp.linspace(-0.2, 0.2, 32, dtype=jnp.float32)
    full["write_b"] = jnp.asarray([0.5], dtype=jnp.float32)

    rng = np.random.default_rng(12)
    obs_b = jnp.asarray(rng.normal(size=(4, 78)).astype(np.float32))
    obs_b = obs_b.at[:, 0].set(1.0)  # open read gate
    state_b = jnp.asarray(rng.normal(size=(4, 64)).astype(np.float32))

    out_norm = learned_write.step(full, obs_b, state_b, arm="normal")
    out_rev = learned_write.step(full, obs_b, state_b, arm="reverse")
    out_er = learned_write.step(full, obs_b, state_b, arm="erased")
    out_const = learned_write.step(full, obs_b, state_b, arm="constant")

    # Scalar parity
    out_s = learned_write.step(full, obs_b[0], state_b[0], arm="normal")
    assert jnp.allclose(out_s.state, out_norm.state[0], atol=1e-6)
    assert jnp.allclose(out_s.logits, out_norm.logits[0], atol=1e-6)

    # Erased has zero bonus -> matches base logits
    base_out = policy_step.step(base, obs_b, state_b[:, :32], aligned=True)
    assert jnp.allclose(out_er.logits, base_out.logits, atol=1e-6)

    # Reverse negates the bonus relative to erased
    bonus_norm = out_norm.logits[:, 1] - out_er.logits[:, 1]
    bonus_rev = out_rev.logits[:, 1] - out_er.logits[:, 1]
    assert jnp.allclose(bonus_rev, -bonus_norm, atol=1e-5)

    # Constant uses h0[:32] instead of prev_base_state -> differs when state != h0
    assert not bool(jnp.allclose(out_const.state[:, 32:], out_norm.state[:, 32:]))

    # Invalid arm raises
    with pytest.raises(ValueError):
        learned_write.step(full, obs_b[0], state_b[0], arm="bogus")


def test_nonzero_gradient_and_detached_segment_latent():
    base = _aligned_base(13)
    full = learned_write.init(base)
    obs = jnp.zeros((78,), dtype=jnp.float32).at[0].set(1.0).at[32].set(1.0)
    state = full["h0"].at[0].set(0.5)

    def loss_fn(w_b: tuple[jax.Array, jax.Array]) -> jax.Array:
        p = dict(full, write_w=w_b[0], write_b=w_b[1])
        out = learned_write.step(p, obs, state, arm="normal")
        return out.logits[1] - out.logits[2]

    gw, gb = jax.grad(loss_fn)((full["write_w"], full["write_b"]))
    assert float(jnp.linalg.norm(gw)) > 0.0
    assert float(jnp.linalg.norm(gb)) > 0.0

    # segment_latent is stop_gradient of base_out.state
    def seg_loss(w: jax.Array) -> jax.Array:
        p = dict(full, write_w=w)
        out = learned_write.step(p, obs, state, arm="normal")
        return jnp.sum(out.segment_latent)

    gs = jax.grad(seg_loss)(full["write_w"])
    assert float(jnp.linalg.norm(gs)) == 0.0
