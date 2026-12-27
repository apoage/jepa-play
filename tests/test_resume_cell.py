"""Unit tests for experiments.resume_cell (J634-resume-cell)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import resume_cell, visibility_cell
from jepa_play import recurrent


def _fake_step_factory(next_visible_val: jax.Array):
    """Return a fake visibility_cell.step returning deterministic StepOutput."""

    def fake_step(base, params, target, read_map, observation, state, *, arm="normal"):
        obs = jnp.asarray(observation, dtype=jnp.float32)
        st = jnp.asarray(state, dtype=jnp.float32)
        is_scalar = obs.ndim == 1
        if is_scalar:
            obs_2d = obs[None, :]
            st_2d = st[None, :]
        else:
            obs_2d = obs
            st_2d = st

        batch = obs_2d.shape[0]
        base_out = st_2d[:, :32] + 0.5
        pred_out = st_2d[:, 32:-1] + 0.25
        vis = jnp.broadcast_to(
            jnp.asarray(next_visible_val, dtype=jnp.float32).reshape(-1, 1),
            (batch, 1),
        )
        next_state = jnp.concatenate([base_out, pred_out, vis], axis=-1)
        logits = jnp.tile(jnp.arange(7, dtype=jnp.float32)[None, :], (batch, 1))
        logits = logits.at[:, 3].add(10.0)
        action = jnp.argmax(logits, axis=-1)
        top2, _ = jax.lax.top_k(logits, 2)
        margin = top2[:, 0] - top2[:, 1]
        seg = jax.lax.stop_gradient(next_state)

        if is_scalar:
            return recurrent.StepOutput(
                state=next_state[0],
                logits=logits[0],
                action=action[0],
                margin=margin[0],
                segment_latent=seg[0],
            )
        return recurrent.StepOutput(
            state=next_state,
            logits=logits,
            action=action,
            margin=margin,
            segment_latent=seg,
        )

    return fake_step


def _make_bundle(state_map: jax.Array) -> dict:
    return {
        "base": {},
        "params": {},
        "target": {},
        "read_map": jnp.zeros((7, 66), dtype=jnp.float32),
        "state_map": state_map,
    }


def test_design_shape_and_values_scalar_and_batch():
    ns = jnp.arange(40, dtype=jnp.float32)
    obs = jnp.arange(78, dtype=jnp.float32) * 0.1
    act = jnp.asarray(2, dtype=jnp.int32)

    d = resume_cell.design(ns, obs, act)
    assert d.shape == (72,)
    assert d.dtype == jnp.float32
    np.testing.assert_allclose(d[:32], ns[:32])
    np.testing.assert_allclose(d[32:64], obs[32:64])
    expected_oh = np.zeros(7, dtype=np.float32)
    expected_oh[2] = 1.0
    np.testing.assert_allclose(d[64:71], expected_oh)
    assert float(d[71]) == 1.0

    # Batch
    ns_b = jnp.stack([ns, ns + 1.0], axis=0)
    obs_b = jnp.stack([obs, obs + 1.0], axis=0)
    act_b = jnp.asarray([2, 5], dtype=jnp.int32)
    d_b = resume_cell.design(ns_b, obs_b, act_b)
    assert d_b.shape == (2, 72)
    assert d_b.dtype == jnp.float32
    np.testing.assert_allclose(d_b[0], d)
    assert float(d_b[1, 64 + 5]) == 1.0
    assert float(d_b[1, 71]) == 1.0


def test_no_rising_edge_exact_parity(monkeypatch):
    state_map = jnp.arange(32 * 72, dtype=jnp.float32).reshape(32, 72) * 0.01
    bundle = _make_bundle(state_map)
    obs = jnp.ones((78,), dtype=jnp.float32) * 0.2

    # 1 -> 1, 0 -> 0, 1 -> 0 should all leave output unchanged.
    for prev_v, next_v in [(1.0, 1.0), (0.0, 0.0), (1.0, 0.0)]:
        fake = _fake_step_factory(jnp.asarray(next_v, dtype=jnp.float32))
        monkeypatch.setattr(visibility_cell, "step", fake)

        st = jnp.zeros((45,), dtype=jnp.float32).at[-1].set(prev_v)
        base_out = fake({}, {}, {}, bundle["read_map"], obs, st)
        out = resume_cell.step(bundle, obs, st)

        assert isinstance(out, recurrent.StepOutput)
        np.testing.assert_array_equal(out.state, base_out.state)
        np.testing.assert_array_equal(out.logits, base_out.logits)
        np.testing.assert_array_equal(out.action, base_out.action)
        np.testing.assert_array_equal(out.margin, base_out.margin)
        np.testing.assert_array_equal(out.segment_latent, base_out.segment_latent)


def test_rising_edge_updates_only_first_32_and_segment_latent(monkeypatch):
    state_map = jnp.ones((32, 72), dtype=jnp.float32) * 0.1
    bundle = _make_bundle(state_map)
    obs = jnp.ones((78,), dtype=jnp.float32) * 0.2
    st = jnp.zeros((45,), dtype=jnp.float32).at[-1].set(0.0)

    fake = _fake_step_factory(jnp.asarray(1.0, dtype=jnp.float32))
    monkeypatch.setattr(visibility_cell, "step", fake)

    base_out = fake({}, {}, {}, bundle["read_map"], obs, st)
    out = resume_cell.step(bundle, obs, st)

    expected_delta = resume_cell.design(base_out.state, obs, base_out.action) @ state_map.T
    expected_state = base_out.state.at[:32].add(expected_delta)

    assert isinstance(out, recurrent.StepOutput)
    np.testing.assert_allclose(out.state[:32], expected_state[:32], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(out.state[32:], base_out.state[32:])
    np.testing.assert_array_equal(out.logits, base_out.logits)
    np.testing.assert_array_equal(out.action, base_out.action)
    np.testing.assert_array_equal(out.margin, base_out.margin)
    np.testing.assert_allclose(out.segment_latent, out.state, rtol=1e-6, atol=1e-6)


def test_batch_mixed_edges_and_jit(monkeypatch):
    state_map = jnp.ones((32, 72), dtype=jnp.float32) * 0.05
    bundle = _make_bundle(state_map)
    obs_b = jnp.ones((3, 78), dtype=jnp.float32) * 0.3
    # Row 0: 0->1 (rising), Row 1: 1->1 (no), Row 2: 0->0 (no)
    st_b = jnp.zeros((3, 45), dtype=jnp.float32).at[1, -1].set(1.0)
    next_v = jnp.asarray([1.0, 1.0, 0.0], dtype=jnp.float32)

    fake = _fake_step_factory(next_v)
    monkeypatch.setattr(visibility_cell, "step", fake)

    base_out = fake({}, {}, {}, bundle["read_map"], obs_b, st_b)
    jitted = jax.jit(lambda b, o, s: resume_cell.step(b, o, s))
    out = jitted(bundle, obs_b, st_b)

    expected_delta0 = (
        resume_cell.design(base_out.state[0], obs_b[0], base_out.action[0]) @ state_map.T
    )
    np.testing.assert_allclose(
        out.state[0, :32], base_out.state[0, :32] + expected_delta0, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(out.state[1], base_out.state[1])
    np.testing.assert_array_equal(out.state[2], base_out.state[2])
    np.testing.assert_array_equal(out.state[:, 32:], base_out.state[:, 32:])
    np.testing.assert_allclose(out.segment_latent, out.state, rtol=1e-6, atol=1e-6)


def test_segment_latent_is_stop_gradient(monkeypatch):
    state_map = jnp.ones((32, 72), dtype=jnp.float32) * 0.1
    bundle = _make_bundle(state_map)
    obs = jnp.ones((78,), dtype=jnp.float32) * 0.2
    st = jnp.zeros((45,), dtype=jnp.float32)

    fake = _fake_step_factory(jnp.asarray(1.0, dtype=jnp.float32))
    monkeypatch.setattr(visibility_cell, "step", fake)

    def loss_fn(sm):
        b = _make_bundle(sm)
        out = resume_cell.step(b, obs, st)
        return jnp.sum(out.segment_latent)

    grad = jax.grad(loss_fn)(state_map)
    np.testing.assert_array_equal(grad, jnp.zeros_like(state_map))
