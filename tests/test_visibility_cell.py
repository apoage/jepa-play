"""Unit tests for experiments.visibility_cell (J621)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import live_predictor, visibility_cell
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


def test_initial_state_appends_prev_visible_one() -> None:
    base = _make_aligned_base(0)
    params, _ = _make_predictor(11, width=112)
    h0 = visibility_cell.initial_state(base, params)
    j611_h0 = live_predictor.initial_state(base, params)
    assert h0.shape == (145,)
    assert h0.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(h0[:-1]), np.asarray(j611_h0))
    assert float(h0[-1]) == 1.0


def test_always_visible_preserves_base_across_all_arms() -> None:
    base = _make_aligned_base(1)
    params, target = _make_predictor(11, width=112)
    read_map = jax.random.normal(
        jax.random.PRNGKey(7),
        (read_action.NUM_ACTIONS, visibility_cell.FEATURE_DIM),
        dtype=jnp.float32,
    )
    obs = jax.random.normal(
        jax.random.PRNGKey(9), (recurrent.OBS_DIM,), dtype=jnp.float32
    )
    # Ensure non-zero goal
    obs = obs.at[32:64].set(obs[32:64] + 1.0)
    state = visibility_cell.initial_state(base, params)
    base_out = policy_step.step(base, obs, state[:32], aligned=True)

    for arm in visibility_cell.VALID_ARMS:
        ns, lg, feat = visibility_cell.features(
            base, params, target, obs, state, arm=arm
        )
        assert feat.shape == (66,)
        assert float(ns[-1]) == 1.0
        np.testing.assert_array_equal(np.asarray(feat), np.zeros(66, dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(lg), np.asarray(base_out.logits))

        out = visibility_cell.step(base, params, target, read_map, obs, state, arm=arm)
        np.testing.assert_array_equal(np.asarray(out.logits), np.asarray(base_out.logits))
        np.testing.assert_array_equal(np.asarray(out.state[:32]), np.asarray(base_out.state))
        assert out.segment_latent.shape == (145,)
        assert float(out.state[-1]) == 1.0


def test_missing_goal_and_rising_edge() -> None:
    base = _make_aligned_base(2)
    params, target = _make_predictor(12, width=112)
    k1, k2 = jax.random.split(jax.random.PRNGKey(13))
    obs_missing = jax.random.normal(k1, (recurrent.OBS_DIM,), dtype=jnp.float32)
    obs_missing = obs_missing.at[32:64].set(0.0)
    obs_visible = jax.random.normal(k2, (recurrent.OBS_DIM,), dtype=jnp.float32)
    obs_visible = obs_visible.at[32:64].set(obs_visible[32:64] + 1.0)

    st0 = visibility_cell.initial_state(base, params)

    # Tick 1: missing goal -> first 33 = aug, last 33 = 0, next prev_visible = 0
    st1, _, feat1 = visibility_cell.features(
        base, params, target, obs_missing, st0, arm="normal"
    )
    assert float(st1[-1]) == 0.0
    expected_aug1 = np.concatenate([np.asarray(st1[:32]), np.array([1.0], dtype=np.float32)])
    np.testing.assert_array_equal(np.asarray(feat1[:33]), expected_aug1)
    np.testing.assert_array_equal(np.asarray(feat1[33:]), np.zeros(33, dtype=np.float32))

    # Tick 2: rising edge (prev_visible=0, visible=1) -> first 33 = 0, last 33 = existing J611 feat
    for arm in visibility_cell.VALID_ARMS:
        st2, lg2, feat2 = visibility_cell.features(
            base, params, target, obs_visible, st1, arm=arm
        )
        ns_ref, lg_ref, f_ref = live_predictor.features(
            base, params, target, obs_visible, st1[:-1], arm=arm
        )
        assert float(st2[-1]) == 1.0
        np.testing.assert_array_equal(np.asarray(st2[:-1]), np.asarray(ns_ref))
        np.testing.assert_array_equal(np.asarray(lg2), np.asarray(lg_ref))
        np.testing.assert_array_equal(np.asarray(feat2[:33]), np.zeros(33, dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(feat2[33:]), np.asarray(f_ref))


def test_batched_and_scalar_parity() -> None:
    base = _make_aligned_base(3)
    params, target = _make_predictor(13, width=112)
    k1, k2 = jax.random.split(jax.random.PRNGKey(99))
    obs_b = jax.random.normal(k1, (4, recurrent.OBS_DIM), dtype=jnp.float32)
    # Mix missing and visible goals across batch
    obs_b = obs_b.at[0, 32:64].set(0.0)
    obs_b = obs_b.at[1, 32:64].set(obs_b[1, 32:64] + 1.0)
    obs_b = obs_b.at[2, 32:64].set(obs_b[2, 32:64] + 1.0)
    obs_b = obs_b.at[3, 32:64].set(0.0)

    st0 = visibility_cell.initial_state(base, params)
    st_b = jnp.broadcast_to(st0, (4, st0.shape[0]))
    st_b = st_b.at[:, :-1].add(
        0.05 * jax.random.normal(k2, (4, st0.shape[0] - 1), dtype=jnp.float32)
    )
    # Mix prev_visible = 0 and 1
    st_b = st_b.at[1, -1].set(0.0)
    st_b = st_b.at[3, -1].set(0.0)

    ns_b, lg_b, feat_b = visibility_cell.features(
        base, params, target, obs_b, st_b, arm="normal"
    )
    assert ns_b.shape == (4, 145)
    assert lg_b.shape == (4, read_action.NUM_ACTIONS)
    assert feat_b.shape == (4, 66)

    for i in range(4):
        ns_i, lg_i, feat_i = visibility_cell.features(
            base, params, target, obs_b[i], st_b[i], arm="normal"
        )
        np.testing.assert_allclose(np.asarray(ns_i), np.asarray(ns_b[i]), atol=1e-5)
        np.testing.assert_allclose(np.asarray(lg_i), np.asarray(lg_b[i]), atol=1e-5)
        np.testing.assert_allclose(np.asarray(feat_i), np.asarray(feat_b[i]), atol=1e-5)


def test_stop_gradient_on_segment_latent() -> None:
    base = _make_aligned_base(4)
    params, target = _make_predictor(11, width=112)
    read_map = jnp.zeros(
        (read_action.NUM_ACTIONS, visibility_cell.FEATURE_DIM), dtype=jnp.float32
    )
    obs = jax.random.normal(
        jax.random.PRNGKey(5), (recurrent.OBS_DIM,), dtype=jnp.float32
    )
    state = visibility_cell.initial_state(base, params)

    def loss_fn(p):
        out = visibility_cell.step(base, p, target, read_map, obs, state)
        return jnp.sum(out.segment_latent**2)

    grads = jax.grad(loss_fn)(params)
    for g in grads.values():
        assert float(jnp.max(jnp.abs(g))) == 0.0


def test_unknown_arm_raises() -> None:
    base = _make_aligned_base(5)
    params, target = _make_predictor(11, width=112)
    obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
    state = visibility_cell.initial_state(base, params)
    with pytest.raises(ValueError, match="Unknown arm"):
        visibility_cell.features(base, params, target, obs, state, arm="bogus")
