"""Tests for experiments.route_memory (J732-router-step)."""

from __future__ import annotations

import types
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import route_memory as rm
from jepa_play import recurrent


def _make_dual_bundle(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    h0 = rng.normal(size=(rm.TOTAL_STATE_SIZE,)).astype(np.float32) * 0.1
    h0[-1] = 0.0
    return {
        "base": {"tag": "mock"},
        "params": {"tag": "mock"},
        "target": {"tag": "mock"},
        "read_map": jnp.zeros((7, 65), dtype=jnp.float32),
        "gate": jnp.zeros((65,), dtype=jnp.float32),
        "h0": jnp.asarray(h0, dtype=jnp.float32),
    }


def _install_mocks(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict], list[dict]]:
    """Install deterministic mocks for visible_bridge and goal_register."""
    vb_calls: list[dict] = []
    gr_calls: list[dict] = []

    def mock_vb_step(bundle, observation, state, *, arm="prediction"):
        assert arm == "zero"
        obs = jnp.asarray(observation, dtype=jnp.float32)
        st = jnp.asarray(state, dtype=jnp.float32)
        vb_calls.append({"obs": obs, "state": st, "arm": arm})

        prefix = obs[:, :32]
        goal = obs[:, 32:64]
        pad = jnp.zeros((obs.shape[0], 6), dtype=jnp.float32)
        next_main = st[:, :70] * 0.5 + jnp.concatenate([prefix, goal, pad], axis=-1)
        visible = (jnp.sum(goal**2, axis=-1, keepdims=True) > 0).astype(jnp.float32)
        next_state = jnp.concatenate([next_main, visible], axis=-1)

        logits = jnp.concatenate(
            [
                jnp.full((obs.shape[0], 1), 10.0, dtype=jnp.float32),
                jnp.zeros((obs.shape[0], 6), dtype=jnp.float32),
            ],
            axis=-1,
        )
        action = jnp.argmax(logits, axis=-1)
        top2, _ = jax.lax.top_k(logits, 2)
        return recurrent.StepOutput(
            state=next_state,
            logits=logits,
            action=action,
            margin=top2[..., 0] - top2[..., 1],
            segment_latent=jax.lax.stop_gradient(next_state),
        )

    def mock_gr_step(bundle, observation, state, *, arm="learned"):
        assert arm == "learned"
        obs = jnp.asarray(observation, dtype=jnp.float32)
        st = jnp.asarray(state, dtype=jnp.float32)
        gr_calls.append({"obs": obs, "state": st, "arm": arm})

        prefix = obs[:, :32]
        raw_goal = obs[:, 32:64]
        prev_reg = st[:, 71:103]
        raw_present = jnp.sum(raw_goal**2, axis=-1, keepdims=True) > 0
        reg = jnp.where(raw_present, raw_goal, prev_reg)

        pad = jnp.zeros((obs.shape[0], 6), dtype=jnp.float32)
        next_prior = st[:, :70] * 0.25 + jnp.concatenate([prefix, reg, pad], axis=-1) + 1.0
        visible = raw_present.astype(jnp.float32)
        next_state = jnp.concatenate([next_prior, visible, reg], axis=-1)

        logits = jnp.concatenate(
            [
                jnp.zeros((obs.shape[0], 1), dtype=jnp.float32),
                jnp.full((obs.shape[0], 1), 20.0, dtype=jnp.float32),
                jnp.zeros((obs.shape[0], 5), dtype=jnp.float32),
            ],
            axis=-1,
        )
        action = jnp.argmax(logits, axis=-1)
        top2, _ = jax.lax.top_k(logits, 2)
        return recurrent.StepOutput(
            state=next_state,
            logits=logits,
            action=action,
            margin=top2[..., 0] - top2[..., 1],
            segment_latent=jax.lax.stop_gradient(next_state),
        )

    monkeypatch.setattr(rm, "_get_visible_bridge", lambda: types.SimpleNamespace(step=mock_vb_step))
    monkeypatch.setattr(rm, "_get_goal_register", lambda: types.SimpleNamespace(step=mock_gr_step))
    return vb_calls, gr_calls


def _make_obs(
    prefix_val: float,
    goal_vec: np.ndarray | None = None,
    batch: int | None = None,
) -> jax.Array:
    prefix = np.full((32,), prefix_val, dtype=np.float32)
    goal = (
        np.zeros((32,), dtype=np.float32)
        if goal_vec is None
        else np.asarray(goal_vec, dtype=np.float32)
    )
    row = np.concatenate([prefix, goal], axis=0)
    if batch is None:
        return jnp.asarray(row)
    return jnp.asarray(np.broadcast_to(row[None, :], (batch, 64)).copy())


def test_augment_shallow_copy_and_validation():
    orig = _make_dual_bundle(1)
    weights = jnp.array([0.1, -0.2, 0.3, -0.4, 0.5], dtype=jnp.float32)
    aug = rm.augment(orig, weights)
    assert aug is not orig
    assert "router" not in orig
    assert aug["router"].shape == (5,)
    assert aug["router"].dtype == jnp.float32
    assert np.allclose(aug["router"], weights)
    assert aug["h0"].shape == (175,)

    bad_bundle = dict(orig)
    bad_bundle["h0"] = jnp.zeros((71,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="175"):
        rm.augment(bad_bundle, weights)

    with pytest.raises(ValueError, match="5"):
        rm.augment(orig, jnp.zeros((4,), dtype=jnp.float32))


def test_scalar_and_batch_shapes_and_no_latch(monkeypatch: pytest.MonkeyPatch):
    _install_mocks(monkeypatch)
    weights = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=jnp.float32)
    bundle = rm.augment(_make_dual_bundle(2), weights)

    goal_a = np.zeros((32,), dtype=np.float32)
    goal_a[0] = 2.0
    st = bundle["h0"].at[142:174].set(jnp.asarray(goal_a))

    # Scalar: dot = 4.0 -> q = tanh(4.0), mix = sigmoid(5*q)
    out_s = rm.step(bundle, _make_obs(1.0, goal_a), st, arm="learned")
    expected_q = float(np.tanh(4.0))
    expected_mix = float(1.0 / (1.0 + np.exp(-5.0 * expected_q)))
    assert out_s.state.shape == (175,)
    assert out_s.logits.shape == (7,)
    assert out_s.action.shape == ()
    assert out_s.margin.shape == ()
    assert np.isclose(float(out_s.state[174]), expected_q, atol=1e-5)
    assert np.isclose(float(out_s.logits[0]), 10.0 * (1.0 - expected_mix), atol=1e-5)
    assert np.isclose(float(out_s.logits[1]), 20.0 * expected_mix, atol=1e-5)

    # Batch matches scalar when rows are identical.
    obs_b = jnp.stack([_make_obs(1.0, goal_a), _make_obs(1.0, None)], axis=0)
    st_b = jnp.stack([st, st], axis=0)
    out_b = rm.step(bundle, obs_b, st_b, arm="learned")
    assert out_b.state.shape == (2, 175)
    assert out_b.logits.shape == (2, 7)
    assert out_b.action.shape == (2,)
    assert out_b.margin.shape == (2,)
    assert np.allclose(out_b.state[0], out_s.state, atol=1e-5)
    # Row 1 has raw_goal = 0, so dot = 0 -> q = 0.0 (not held_goal!)
    assert np.isclose(float(out_b.state[1, 174]), 0.0, atol=1e-5)


def test_feature_isolation_raw_goal_and_arms(monkeypatch: pytest.MonkeyPatch):
    vb_calls, gr_calls = _install_mocks(monkeypatch)
    weights = jnp.array([0.2, 0.3, 0.4, 0.5, 0.6], dtype=jnp.float32)
    bundle = rm.augment(_make_dual_bundle(3), weights)

    raw_goal = np.zeros((32,), dtype=np.float32)
    raw_goal[0] = 1.0
    prev_reg = np.zeros((32,), dtype=np.float32)
    prev_reg[0] = 2.0
    prev_q = 0.5

    st = bundle["h0"].at[142:174].set(jnp.asarray(prev_reg)).at[174].set(prev_q)
    obs = _make_obs(1.0, raw_goal)

    # learned: [1, 0.5, 1, 4, 2]
    out_l = rm.step(bundle, obs, st, arm="learned")
    q_l = np.tanh(0.2 * 1.0 + 0.3 * 0.5 + 0.4 * 1.0 + 0.5 * 4.0 + 0.6 * 2.0)
    assert np.isclose(float(out_l.state[174]), q_l, atol=1e-5)

    # erased: [1, 0.5, 1, 4, 0]
    out_e = rm.step(bundle, obs, st, arm="erased")
    q_e = np.tanh(0.2 * 1.0 + 0.3 * 0.5 + 0.4 * 1.0 + 0.5 * 4.0)
    assert np.isclose(float(out_e.state[174]), q_e, atol=1e-5)

    # constant: [1, 0, 0, 0, 0]
    out_c = rm.step(bundle, obs, st, arm="constant")
    q_c = np.tanh(0.2)
    assert np.isclose(float(out_c.state[174]), q_c, atol=1e-5)

    # Main branch still receives held_goal when raw_goal is absent; router uses raw_goal (0).
    vb_calls.clear()
    gr_calls.clear()
    obs_hidden = _make_obs(1.0, None)
    out_h = rm.step(bundle, obs_hidden, st, arm="learned")
    assert np.allclose(vb_calls[0]["obs"][0, 32:64], prev_reg)
    assert np.allclose(gr_calls[0]["obs"][0, 32:64], 0.0)
    q_h = np.tanh(0.2 * 1.0 + 0.3 * 0.5 + 0.4 * 0.0 + 0.5 * 4.0 + 0.6 * 0.0)
    assert np.isclose(float(out_h.state[174]), q_h, atol=1e-5)


def test_gradients_to_router_weights_and_segment_latent_stopped(
    monkeypatch: pytest.MonkeyPatch,
):
    _install_mocks(monkeypatch)
    weights = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    base_bundle = _make_dual_bundle(4)
    goal = np.zeros((32,), dtype=np.float32)
    goal[0] = 1.0
    st = base_bundle["h0"].at[142:174].set(jnp.asarray(goal)).at[174].set(0.25)
    obs = _make_obs(1.0, goal)

    def loss_fn(w):
        b = rm.augment(base_bundle, w)
        out = rm.step(b, obs, st, arm="learned")
        return jnp.sum(out.logits[1])

    grad_w = jax.grad(loss_fn)(weights)
    assert grad_w.shape == (5,)
    assert np.all(np.isfinite(grad_w))
    assert np.all(np.abs(grad_w) > 0)

    def seg_loss(w):
        b = rm.augment(base_bundle, w)
        out = rm.step(b, obs, st, arm="learned")
        return jnp.sum(out.segment_latent)

    assert np.allclose(jax.grad(seg_loss)(weights), 0.0)


def test_invalid_arm_raises():
    bundle = rm.augment(_make_dual_bundle(5), jnp.zeros((5,), dtype=jnp.float32))
    obs = _make_obs(1.0, None)
    st = jnp.zeros((175,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="Unknown arm"):
        rm.step(bundle, obs, st, arm="cold")
