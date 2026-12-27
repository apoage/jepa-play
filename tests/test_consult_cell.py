"""Unit tests for experiments.consult_cell (J670)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import consult_cell, live_predictor
from jepa_play import policy_step, predictive, read_action, recurrent


def _make_aligned_base(seed: int = 0) -> dict[str, jax.Array]:
    base = recurrent.init_params(seed)
    k1 = jax.random.PRNGKey(seed + 1000)
    base["read_w"] = jax.random.normal(k1, (recurrent.STATE_DIM,), dtype=jnp.float32) * 0.1
    base["read_b"] = jnp.zeros((1,), dtype=jnp.float32)
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    base["w1"] = base["w1"].at[: policy_step.ALIGNED_ROWS, :].set(
        jnp.asarray(canon_w1, dtype=jnp.float32)
    )
    base["b1"] = base["b1"].at[: policy_step.ALIGNED_ROWS].set(
        jnp.asarray(canon_b1, dtype=jnp.float32)
    )
    read_action.validate_params(base)
    policy_step.validate_alignment(base)
    return base


def _make_predictor(seed: int = 11, width: int = 112):
    params = predictive.init(jax.random.PRNGKey(seed), width=width)
    target = predictive.initial_target(params)
    return params, target


def test_initial_state_matches_live_predictor_no_prev_bit() -> None:
    base = _make_aligned_base(0)
    params, _ = _make_predictor(11, width=112)
    h0 = consult_cell.initial_state(base, params)
    ref = live_predictor.initial_state(base, params)
    assert h0.shape == (144,)
    assert h0.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(h0), np.asarray(ref))


def test_zero_init_gate_equals_constant_half() -> None:
    base = _make_aligned_base(1)
    params, target = _make_predictor(11, width=112)
    gate_w = consult_cell.initial_gate_w()
    assert gate_w.shape == (33, 2)
    read_map = jax.random.normal(
        jax.random.PRNGKey(7),
        (read_action.NUM_ACTIONS, consult_cell.FEATURE_DIM),
        dtype=jnp.float32,
    )
    obs = jax.random.normal(
        jax.random.PRNGKey(9), (recurrent.OBS_DIM,), dtype=jnp.float32
    )
    state = consult_cell.initial_state(base, params)

    out_learned = consult_cell.step(
        base, params, target, read_map, gate_w, obs, state, arm="normal", constant=False
    )
    out_const = consult_cell.step(
        base, params, target, read_map, gate_w, obs, state, arm="normal", constant=True
    )
    assert isinstance(out_learned, recurrent.StepOutput)
    assert out_learned.state.shape == (144,)
    assert out_learned.logits.shape == (read_action.NUM_ACTIONS,)
    assert out_learned.segment_latent.shape == (144,)
    np.testing.assert_allclose(
        np.asarray(out_learned.logits), np.asarray(out_const.logits), atol=1e-6
    )


def test_constant_override_ignores_gate_w() -> None:
    base = _make_aligned_base(2)
    params, target = _make_predictor(12, width=112)
    gate_w = jax.random.normal(jax.random.PRNGKey(21), (33, 2), dtype=jnp.float32) * 3.0
    read_map = jax.random.normal(
        jax.random.PRNGKey(22),
        (read_action.NUM_ACTIONS, consult_cell.FEATURE_DIM),
        dtype=jnp.float32,
    )
    obs = jax.random.normal(
        jax.random.PRNGKey(23), (recurrent.OBS_DIM,), dtype=jnp.float32
    )
    obs = obs.at[32:64].set(obs[32:64] + 1.0)
    state = consult_cell.initial_state(base, params)

    ns_ref, lg_ref, existing_feat = live_predictor.features(
        base, params, target, obs, state, arm="normal"
    )
    expected_aug = jnp.concatenate([ns_ref[:32], jnp.ones((1,), dtype=jnp.float32)])
    expected_feat = jnp.concatenate([0.5 * expected_aug, 0.5 * existing_feat])

    ns_c, lg_c, feat_c = consult_cell.features(
        base, params, target, gate_w, obs, state, arm="normal", constant=True
    )
    np.testing.assert_array_equal(np.asarray(ns_c), np.asarray(ns_ref))
    np.testing.assert_array_equal(np.asarray(lg_c), np.asarray(lg_ref))
    np.testing.assert_allclose(np.asarray(feat_c), np.asarray(expected_feat), atol=1e-6)

    out_c = consult_cell.step(
        base, params, target, read_map, gate_w, obs, state, arm="normal", constant=True
    )
    expected_logits = lg_ref + expected_feat @ read_map.T
    np.testing.assert_allclose(
        np.asarray(out_c.logits), np.asarray(expected_logits), atol=1e-6
    )


def test_erased_and_reverse_controls() -> None:
    base = _make_aligned_base(3)
    params, target = _make_predictor(13, width=112)
    gate_w = jax.random.normal(jax.random.PRNGKey(31), (33, 2), dtype=jnp.float32)
    obs = jax.random.normal(
        jax.random.PRNGKey(32), (recurrent.OBS_DIM,), dtype=jnp.float32
    )
    obs = obs.at[32:64].set(obs[32:64] + 1.0)
    state = consult_cell.initial_state(base, params)

    _, _, feat_norm = consult_cell.features(
        base, params, target, gate_w, obs, state, arm="normal"
    )
    _, _, feat_rev = consult_cell.features(
        base, params, target, gate_w, obs, state, arm="reverse"
    )
    _, _, feat_erased = consult_cell.features(
        base, params, target, gate_w, obs, state, arm="erased"
    )
    # First half (g0 * aug) is identical across arms
    np.testing.assert_allclose(np.asarray(feat_norm[:33]), np.asarray(feat_rev[:33]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(feat_norm[:33]), np.asarray(feat_erased[:33]), atol=1e-6)
    # Second half (g1 * existing_feat) is negated for reverse and zero for erased
    np.testing.assert_allclose(np.asarray(feat_rev[33:]), -np.asarray(feat_norm[33:]), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(feat_erased[33:]), np.zeros(33, dtype=jnp.float32))


def test_gradients_flow_to_gate_w_and_read_map_not_segment_latent() -> None:
    base = _make_aligned_base(4)
    params, target = _make_predictor(11, width=112)
    gate_w = consult_cell.initial_gate_w()
    read_map = jax.random.normal(
        jax.random.PRNGKey(41),
        (read_action.NUM_ACTIONS, consult_cell.FEATURE_DIM),
        dtype=jnp.float32,
    )
    obs = jax.random.normal(
        jax.random.PRNGKey(42), (recurrent.OBS_DIM,), dtype=jnp.float32
    )
    obs = obs.at[32:64].set(obs[32:64] + 1.0)
    state = consult_cell.initial_state(base, params)

    def logit_loss(gw, rm):
        out = consult_cell.step(base, params, target, rm, gw, obs, state)
        return jnp.sum(out.logits**2)

    g_gw, g_rm = jax.grad(logit_loss, argnums=(0, 1))(gate_w, read_map)
    assert g_gw.shape == (33, 2)
    assert g_rm.shape == (read_action.NUM_ACTIONS, 66)
    assert float(jnp.linalg.norm(g_gw)) > 0.0
    assert float(jnp.linalg.norm(g_rm)) > 0.0

    def latent_loss(p):
        out = consult_cell.step(base, p, target, read_map, gate_w, obs, state)
        return jnp.sum(out.segment_latent**2)

    grads = jax.grad(latent_loss)(params)
    for g in grads.values():
        assert float(jnp.max(jnp.abs(g))) == 0.0


def test_batched_and_scalar_parity() -> None:
    base = _make_aligned_base(5)
    params, target = _make_predictor(13, width=112)
    gate_w = jax.random.normal(jax.random.PRNGKey(51), (33, 2), dtype=jnp.float32) * 0.5
    read_map = jax.random.normal(
        jax.random.PRNGKey(52),
        (read_action.NUM_ACTIONS, consult_cell.FEATURE_DIM),
        dtype=jnp.float32,
    )
    k1, k2 = jax.random.split(jax.random.PRNGKey(99))
    obs_b = jax.random.normal(k1, (4, recurrent.OBS_DIM), dtype=jnp.float32)
    obs_b = obs_b.at[0, 32:64].set(0.0)
    obs_b = obs_b.at[2, 32:64].set(obs_b[2, 32:64] + 1.0)
    st0 = consult_cell.initial_state(base, params)
    st_b = jnp.broadcast_to(st0, (4, st0.shape[0])) + 0.05 * jax.random.normal(
        k2, (4, st0.shape[0]), dtype=jnp.float32
    )

    out_b = consult_cell.step(
        base, params, target, read_map, gate_w, obs_b, st_b, arm="normal"
    )
    assert out_b.state.shape == (4, 144)
    assert out_b.logits.shape == (4, read_action.NUM_ACTIONS)

    for i in range(4):
        out_i = consult_cell.step(
            base, params, target, read_map, gate_w, obs_b[i], st_b[i], arm="normal"
        )
        np.testing.assert_allclose(np.asarray(out_i.state), np.asarray(out_b.state[i]), atol=1e-5)
        np.testing.assert_allclose(np.asarray(out_i.logits), np.asarray(out_b.logits[i]), atol=1e-5)


def test_unknown_arm_and_bad_gate_shape_raise() -> None:
    base = _make_aligned_base(6)
    params, target = _make_predictor(11, width=112)
    gate_w = consult_cell.initial_gate_w()
    obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
    state = consult_cell.initial_state(base, params)
    with pytest.raises(ValueError, match="Unknown arm"):
        consult_cell.features(base, params, target, gate_w, obs, state, arm="bogus")
    with pytest.raises(ValueError, match="gate_w shape"):
        consult_cell.features(
            base, params, target, jnp.zeros((33, 3), dtype=jnp.float32), obs, state
        )
