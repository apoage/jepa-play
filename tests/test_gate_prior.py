"""Focused CPU tests for J318 gate-prior initialization (DEV seed 1402)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import gate_prior, memory_fit
from jepa_play import read_action

DEV_SEED = 1402
EXPECTED_TOTAL_PARAMS = 15_727


def _param_count(params: dict[str, jax.Array]) -> int:
    return sum(int(np.asarray(v).size) for v in params.values())


def _manual_step(
    params: dict[str, jax.Array],
    obs: jax.Array,
    state: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Manual forward gate formula matching read_action.step / recurrent.step."""
    x = jnp.concatenate([obs, state], axis=-1)
    u = jax.nn.relu(x @ params["w1"].T + params["b1"])
    z = jax.nn.sigmoid(u @ params["wz"].T + params["bz"])
    cand = jnp.tanh(u @ params["wh"].T + params["bh"])
    next_state = (1.0 - z) * state + z * cand
    base_logits = next_state @ params["wa"].T + params["ba"]
    read_logit = (
        jnp.sum(next_state * params["read_w"], axis=-1, keepdims=True)
        + params["read_b"]
    )
    logits = jnp.concatenate([base_logits, read_logit], axis=-1)
    return next_state, z, logits


def test_arms_and_validation() -> None:
    assert gate_prior.ARMS == ("aligned", "neutral", "closed", "open")
    with pytest.raises(ValueError, match="Unknown arm"):
        gate_prior.initialize(DEV_SEED, "invalid")


def test_names_counts_dtypes_and_byte_identity() -> None:
    ref = memory_fit.init_memory_params(DEV_SEED)
    aligned = gate_prior.initialize(DEV_SEED, "aligned")

    assert set(aligned.keys()) == set(read_action.PARAM_SHAPES.keys())
    assert _param_count(aligned) == EXPECTED_TOTAL_PARAMS

    for k in ref:
        assert aligned[k].dtype == jnp.float32
        assert np.asarray(aligned[k]).tobytes() == np.asarray(ref[k]).tobytes()

    expected_bz = {"neutral": 0.0, "closed": -3.0, "open": 3.0}
    for arm, bz_val in expected_bz.items():
        p = gate_prior.initialize(DEV_SEED, arm)
        assert set(p.keys()) == set(ref.keys())
        assert _param_count(p) == EXPECTED_TOTAL_PARAMS
        for k in ref:
            assert p[k].dtype == jnp.float32
            if k == "wz":
                assert np.all(np.asarray(p["wz"][:4, :]) == 0.0)
                assert (
                    np.asarray(p["wz"][4:, :]).tobytes()
                    == np.asarray(ref["wz"][4:, :]).tobytes()
                )
            elif k == "bz":
                assert np.all(np.asarray(p["bz"][:4]) == np.float32(bz_val))
                assert (
                    np.asarray(p["bz"][4:]).tobytes()
                    == np.asarray(ref["bz"][4:]).tobytes()
                )
            else:
                assert np.asarray(p[k]).tobytes() == np.asarray(ref[k]).tobytes()


def test_recurrent_step_matches_manual_gate_formula() -> None:
    key = jax.random.PRNGKey(DEV_SEED)
    obs = jax.random.normal(key, (5, read_action.OBS_DIM), dtype=jnp.float32)
    state = jax.random.normal(
        jax.random.fold_in(key, 1), (5, read_action.STATE_DIM), dtype=jnp.float32
    )

    for arm in gate_prior.ARMS:
        params = gate_prior.initialize(DEV_SEED, arm)
        out = read_action.step(params, obs, state)
        manual_state, _, manual_logits = _manual_step(params, obs, state)
        np.testing.assert_allclose(out.state, manual_state, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out.logits, manual_logits, rtol=1e-6, atol=1e-6)


def test_fixed_first_step_fractions_for_variable_observations() -> None:
    key = jax.random.PRNGKey(DEV_SEED)
    obs = jax.random.normal(key, (8, read_action.OBS_DIM), dtype=jnp.float32) * 3.0
    expected_z = {
        "neutral": 1.0 / (1.0 + math.exp(-0.0)),
        "closed": 1.0 / (1.0 + math.exp(3.0)),
        "open": 1.0 / (1.0 + math.exp(-3.0)),
    }

    for arm, z_val in expected_z.items():
        params = gate_prior.initialize(DEV_SEED, arm)
        h0 = jnp.broadcast_to(params["h0"], (obs.shape[0], read_action.STATE_DIM))
        _, z, _ = _manual_step(params, obs, h0)
        z_np = np.asarray(z[:, :4])
        np.testing.assert_allclose(z_np, z_val, rtol=1e-6, atol=1e-6)
        # Constant across variable observations.
        np.testing.assert_allclose(
            z_np, np.broadcast_to(z_np[:1], z_np.shape), rtol=0.0, atol=1e-7
        )


def test_comparison_mask_unchanged_and_nonzero_grads_into_closed_rows() -> None:
    key = jax.random.PRNGKey(DEV_SEED)
    obs = jax.random.normal(key, (4, 3, read_action.OBS_DIM), dtype=jnp.float32)
    target = jax.random.normal(
        jax.random.fold_in(key, 2), (4, read_action.STATE_DIM), dtype=jnp.float32
    )

    def _loss(p: dict[str, jax.Array]) -> jax.Array:
        states, logits = memory_fit.scan_policy(p, obs)
        return jnp.mean((states[:, -1, :] - target) ** 2) + 0.1 * jnp.mean(logits**2)

    params_closed = gate_prior.initialize(DEV_SEED, "closed")
    grads = jax.grad(_loss)(params_closed)
    masked = memory_fit.mask_grads(grads)

    # Frozen J273 comparison rows w1[:64], b1[:64] are zeroed by mask_grads.
    assert np.all(np.asarray(masked["w1"][:64]) == 0.0)
    assert np.all(np.asarray(masked["b1"][:64]) == 0.0)
    # Gate rows are unmasked and receive nonzero gradients even when closed.
    np.testing.assert_array_equal(masked["wz"], grads["wz"])
    np.testing.assert_array_equal(masked["bz"], grads["bz"])
    assert float(np.max(np.abs(np.asarray(masked["wz"][:4, :])))) > 0.0
    assert float(np.max(np.abs(np.asarray(masked["bz"][:4])))) > 0.0


def test_no_state_sharing() -> None:
    a = gate_prior.initialize(DEV_SEED, "closed")
    b = gate_prior.initialize(DEV_SEED, "closed")
    assert a is not b
    b["bz"] = b["bz"].at[:4].set(99.0)
    assert float(np.asarray(a["bz"][0])) == -3.0
    assert float(np.asarray(b["bz"][0])) == 99.0
    # Verify underlying buffers are not aliased via dict mutation.
    a["extra_key"] = jnp.zeros((1,), dtype=jnp.float32)
    assert "extra_key" not in b
