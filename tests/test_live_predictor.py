"""Unit tests for experiments.live_predictor (J611)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import live_predictor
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


def test_initial_state_shape_and_values() -> None:
    base = _make_aligned_base(0)
    params, _ = _make_predictor(11, width=112)
    h0 = live_predictor.initial_state(base, params)
    assert h0.shape == (32 + 112,)
    assert h0.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(h0[:32]), np.asarray(base["h0"]))
    np.testing.assert_array_equal(np.asarray(h0[32:]), np.zeros(112, dtype=np.float32))


def test_prefix_parity_with_predictive_context() -> None:
    base = _make_aligned_base(1)
    params, target = _make_predictor(11, width=112)
    key = jax.random.PRNGKey(42)
    seq_len = 7
    obs_seq = jax.random.normal(key, (seq_len, recurrent.OBS_DIM), dtype=jnp.float32)

    state = live_predictor.initial_state(base, params)
    gru_states_before = []
    gru_states_after = []
    for t in range(seq_len):
        gru_states_before.append(state[32:])
        state, _, _ = live_predictor.features(base, params, target, obs_seq[t], state)
        gru_states_after.append(state[32:])

    for t in range(1, seq_len + 1):
        prefix_x = obs_seq[:t, :32][None, :, :]
        mask = jnp.ones((1, t), dtype=jnp.bool_)
        h_ref = predictive.context(params, prefix_x, mask)[0]
        np.testing.assert_allclose(
            np.asarray(gru_states_after[t - 1]), np.asarray(h_ref), atol=1e-5, rtol=1e-5
        )


def test_zero_bridge_exact_base_logits() -> None:
    base = _make_aligned_base(2)
    params, target = _make_predictor(12, width=112)
    read_map = jnp.zeros((read_action.NUM_ACTIONS, 33), dtype=jnp.float32)
    obs = jax.random.normal(jax.random.PRNGKey(7), (recurrent.OBS_DIM,), dtype=jnp.float32)
    state = live_predictor.initial_state(base, params)

    out = live_predictor.step(base, params, target, read_map, obs, state)
    base_out = policy_step.step(base, obs, state[:32], aligned=True)

    np.testing.assert_array_equal(np.asarray(out.logits), np.asarray(base_out.logits))
    np.testing.assert_array_equal(np.asarray(out.state[:32]), np.asarray(base_out.state))
    assert out.segment_latent.shape == state.shape


def test_arms_and_scalar_batch_parity() -> None:
    base = _make_aligned_base(3)
    params, target = _make_predictor(13, width=112)
    key = jax.random.PRNGKey(99)
    k1, k2 = jax.random.split(key)
    obs_b = jax.random.normal(k1, (4, recurrent.OBS_DIM), dtype=jnp.float32)
    st0 = live_predictor.initial_state(base, params)
    st_b = jnp.broadcast_to(st0, (4, st0.shape[0])) + 0.05 * jax.random.normal(
        k2, (4, st0.shape[0]), dtype=jnp.float32
    )

    ns_n, lg_n, f_n = live_predictor.features(base, params, target, obs_b, st_b, arm="normal")
    ns_r, lg_r, f_r = live_predictor.features(base, params, target, obs_b, st_b, arm="reverse")
    ns_e, lg_e, f_e = live_predictor.features(base, params, target, obs_b, st_b, arm="erased")
    ns_s, lg_s, f_s = live_predictor.features(base, params, target, obs_b, st_b, arm="shuffled")

    np.testing.assert_allclose(np.asarray(f_r), -np.asarray(f_n), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(f_e), np.zeros_like(np.asarray(f_n)))
    assert not np.allclose(np.asarray(f_s), np.asarray(f_n))
    # State and base logits are identical across arms
    for ns, lg in ((ns_r, lg_r), (ns_e, lg_e), (ns_s, lg_s)):
        np.testing.assert_array_equal(np.asarray(ns), np.asarray(ns_n))
        np.testing.assert_array_equal(np.asarray(lg), np.asarray(lg_n))

    # Scalar vs batch parity
    ns_0, lg_0, f_0 = live_predictor.features(base, params, target, obs_b[0], st_b[0], arm="normal")
    np.testing.assert_allclose(np.asarray(ns_0), np.asarray(ns_n[0]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(lg_0), np.asarray(lg_n[0]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_0), np.asarray(f_n[0]), atol=1e-5)


def test_stop_gradient_on_segment_latent() -> None:
    base = _make_aligned_base(4)
    params, target = _make_predictor(11, width=112)
    read_map = jnp.zeros((read_action.NUM_ACTIONS, 33), dtype=jnp.float32)
    obs = jax.random.normal(jax.random.PRNGKey(5), (recurrent.OBS_DIM,), dtype=jnp.float32)
    state = live_predictor.initial_state(base, params)

    def loss_fn(p):
        out = live_predictor.step(base, p, target, read_map, obs, state)
        return jnp.sum(out.segment_latent ** 2)

    grads = jax.grad(loss_fn)(params)
    for g in grads.values():
        assert float(jnp.max(jnp.abs(g))) == 0.0


def test_unknown_arm_raises() -> None:
    base = _make_aligned_base(5)
    params, target = _make_predictor(11, width=112)
    obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
    state = live_predictor.initial_state(base, params)
    with pytest.raises(ValueError, match="Unknown arm"):
        live_predictor.features(base, params, target, obs, state, arm="bogus")
