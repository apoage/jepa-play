"""Unit tests for experiments.contrast_cell."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import contrast_cell
from jepa_play import policy_step, read_action, recurrent


def _make_base_params(seed: int = 11) -> dict[str, jax.Array]:
    legacy = recurrent.init_params(seed)
    return read_action.upgrade(legacy)


def _make_obs(
    current: np.ndarray | None = None,
    goal: np.ndarray | None = None,
) -> jax.Array:
    obs = np.zeros((recurrent.OBS_DIM,), dtype=np.float32)
    if current is not None:
        obs[:32] = current
    if goal is not None:
        obs[32:64] = goal
    return jnp.asarray(obs, dtype=jnp.float32)


def test_init_extends_h0():
    base = _make_base_params(11)
    ext = contrast_cell.init(base)
    assert ext["h0"].shape == (67,)
    assert np.array_equal(np.asarray(ext["h0"][:32]), np.asarray(base["h0"]))
    assert np.all(np.asarray(ext["h0"][32:64]) == 0.0)
    assert np.array_equal(np.asarray(ext["h0"][64:67]), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    # Original params untouched
    assert base["h0"].shape == (32,)


def test_phase_shift_and_contrast_write():
    base = _make_base_params(11)
    params = contrast_cell.init(base)
    state = params["h0"]

    c0 = np.zeros(32, dtype=np.float32)
    c1 = np.ones(32, dtype=np.float32) * 2.0
    c2 = np.ones(32, dtype=np.float32) * 0.5
    c3 = np.ones(32, dtype=np.float32) * 3.0

    # Call 0: phase [1, 0, 0] -> p1-p2 = 0 -> contrast stays 0, phase -> [0, 1, 0]
    out0 = contrast_cell.step(params, _make_obs(c0), state, arm="normal")
    np.testing.assert_allclose(out0.state[64:67], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(out0.state[32:64], 0.0)

    # Call 1: phase [0, 1, 0] -> p1-p2 = +1 -> contrast += 0.5*c1, phase -> [0, 0, 1]
    out1 = contrast_cell.step(params, _make_obs(c1), out0.state, arm="normal")
    np.testing.assert_allclose(out1.state[64:67], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(out1.state[32:64], 0.5 * c1)

    # Call 2: phase [0, 0, 1] -> p1-p2 = -1 -> contrast += -0.5*c2, phase -> [0, 0, 0]
    out2 = contrast_cell.step(params, _make_obs(c2), out1.state, arm="normal")
    np.testing.assert_allclose(out2.state[64:67], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out2.state[32:64], 0.5 * (c1 - c2))

    # Call 3: phase [0, 0, 0] -> p1-p2 = 0 -> contrast unchanged, phase stays [0, 0, 0]
    out3 = contrast_cell.step(params, _make_obs(c3), out2.state, arm="normal")
    np.testing.assert_allclose(out3.state[64:67], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out3.state[32:64], 0.5 * (c1 - c2))


def test_bonus_gate_bounds_and_arms():
    base = _make_base_params(12)
    params = contrast_cell.init(base)
    goal = np.zeros(32, dtype=np.float32)
    goal[1] = 1.0
    contrast = np.zeros(32, dtype=np.float32)
    contrast[1] = 1.0
    # Phase [0, 0, 0] so contrast is not modified before read
    state = jnp.concatenate([params["h0"][:32], jnp.asarray(contrast), jnp.zeros(3, dtype=jnp.float32)])

    # Gate closed when current[0] <= 0.75
    cur_closed = np.zeros(32, dtype=np.float32)
    cur_closed[0] = 0.75
    obs_closed = _make_obs(cur_closed, goal)
    o_norm_c = contrast_cell.step(params, obs_closed, state, arm="normal")
    o_eras_c = contrast_cell.step(params, obs_closed, state, arm="erased")
    np.testing.assert_allclose(o_norm_c.logits, o_eras_c.logits)

    # Gate open when current[0] == 1.0 -> gate = relu(4*1 - 3) = 1.0, bonus = 128 * 1 * 1 = 128
    cur_open = np.zeros(32, dtype=np.float32)
    cur_open[0] = 1.0
    obs_open = _make_obs(cur_open, goal)
    o_norm = contrast_cell.step(params, obs_open, state, arm="normal")
    o_rev = contrast_cell.step(params, obs_open, state, arm="reverse")
    o_eras = contrast_cell.step(params, obs_open, state, arm="erased")

    np.testing.assert_allclose(o_norm.logits[contrast_cell.INSPECT_0] - o_eras.logits[contrast_cell.INSPECT_0], 128.0)
    np.testing.assert_allclose(o_norm.logits[contrast_cell.INSPECT_1] - o_eras.logits[contrast_cell.INSPECT_1], -128.0)
    np.testing.assert_allclose(o_rev.logits[contrast_cell.INSPECT_0] - o_eras.logits[contrast_cell.INSPECT_0], -128.0)
    np.testing.assert_allclose(o_rev.logits[contrast_cell.INSPECT_1] - o_eras.logits[contrast_cell.INSPECT_1], 128.0)
    assert int(o_norm.action) == contrast_cell.INSPECT_0
    assert int(o_rev.action) == contrast_cell.INSPECT_1


def test_parity_with_policy_step_and_control():
    base = _make_base_params(13)
    params = contrast_cell.init(base)
    rng = np.random.default_rng(13)
    obs = jnp.asarray(rng.normal(size=(recurrent.OBS_DIM,)).astype(np.float32))
    state67 = params["h0"]

    expected = policy_step.step(base, obs, state67[:32], aligned=True)
    actual_erased = contrast_cell.step(params, obs, state67, arm="erased")

    np.testing.assert_array_equal(np.asarray(actual_erased.state[:32]), np.asarray(expected.state))
    np.testing.assert_array_equal(np.asarray(actual_erased.logits), np.asarray(expected.logits))
    np.testing.assert_array_equal(np.asarray(actual_erased.action), np.asarray(expected.action))
    np.testing.assert_array_equal(np.asarray(actual_erased.margin), np.asarray(expected.margin))
    np.testing.assert_array_equal(np.asarray(actual_erased.segment_latent), np.asarray(expected.segment_latent))


def test_batched_matches_scalar_and_jit():
    base = _make_base_params(11)
    params = contrast_cell.init(base)
    rng = np.random.default_rng(12)
    obs_b = jnp.asarray(rng.normal(size=(4, recurrent.OBS_DIM)).astype(np.float32))
    state_b = jnp.broadcast_to(params["h0"], (4, 67))

    jitted = jax.jit(lambda p, o, s: contrast_cell.step(p, o, s, arm="normal"))
    out_b = jitted(params, obs_b, state_b)
    assert out_b.state.shape == (4, 67)
    assert out_b.logits.shape == (4, 7)
    assert out_b.action.shape == (4,)
    assert out_b.margin.shape == (4,)
    assert out_b.segment_latent.shape == (4, 32)

    for i in range(4):
        out_s = contrast_cell.step(params, obs_b[i], state_b[i], arm="normal")
        np.testing.assert_allclose(out_b.state[i], out_s.state, atol=1e-6)
        np.testing.assert_allclose(out_b.logits[i], out_s.logits, atol=1e-6)
        assert int(out_b.action[i]) == int(out_s.action)
        np.testing.assert_allclose(out_b.margin[i], out_s.margin, atol=1e-6)
        np.testing.assert_allclose(out_b.segment_latent[i], out_s.segment_latent, atol=1e-6)


def test_invalid_arm_raises():
    base = _make_base_params(11)
    params = contrast_cell.init(base)
    with pytest.raises(ValueError, match="Unsupported arm"):
        contrast_cell.step(params, _make_obs(), params["h0"], arm="bogus")
