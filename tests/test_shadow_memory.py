"""Tests for experiments.shadow_memory (J716-shadow-step)."""

from __future__ import annotations

import types
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import shadow_memory as sm
from jepa_play import recurrent


def _make_bundle(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    h0 = rng.normal(size=(sm.COMPACT_STATE_SIZE,)).astype(np.float32) * 0.1
    return {
        "base": {"tag": "mock"},
        "params": {"tag": "mock"},
        "target": {"tag": "mock"},
        "read_map": jnp.zeros((7, 65), dtype=jnp.float32),
        "h0": jnp.asarray(h0, dtype=jnp.float32),
    }


def _install_mock_visible_bridge(monkeypatch: pytest.MonkeyPatch) -> list:
    """Mock visible_bridge.step recording all calls.

    Deterministically combines obs[0:32], obs[32:64], and prev_state so that
    shadow, reset, and hold produce distinct outputs on a goal change.
    """
    calls: list[dict] = []

    def mock_step(bundle, observation, state, *, arm="prediction"):
        assert arm == "zero"
        obs = jnp.asarray(observation, dtype=jnp.float32)
        st = jnp.asarray(state, dtype=jnp.float32)
        calls.append({"obs": obs, "state": st, "arm": arm})

        prefix = obs[:, :32]
        goal = obs[:, 32:64]
        pad = jnp.zeros((obs.shape[0], 6), dtype=jnp.float32)
        next_main = st[:, :70] * 0.5 + jnp.concatenate([prefix, goal, pad], axis=-1)
        visible = (jnp.sum(goal**2, axis=-1, keepdims=True) > 0).astype(jnp.float32)
        next_state = jnp.concatenate([next_main, visible], axis=-1)

        base = jnp.sum(next_state, axis=-1, keepdims=True)
        logits = jnp.concatenate(
            [
                base,
                jnp.sum(goal, axis=-1, keepdims=True),
                jnp.sum(st, axis=-1, keepdims=True),
                jnp.zeros((obs.shape[0], 4), dtype=jnp.float32),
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

    fake_vb = types.SimpleNamespace(step=mock_step)
    monkeypatch.setattr(sm, "_get_visible_bridge", lambda: fake_vb)
    return calls


def _make_obs(prefix_val: float, goal_vec: np.ndarray | None = None, batch: int | None = None) -> jax.Array:
    prefix = np.full((32,), prefix_val, dtype=np.float32)
    goal = np.zeros((32,), dtype=np.float32) if goal_vec is None else np.asarray(goal_vec, dtype=np.float32)
    row = np.concatenate([prefix, goal], axis=0)
    if batch is None:
        return jnp.asarray(row)
    return jnp.asarray(np.broadcast_to(row[None, :], (batch, 64)).copy())


def test_augment_layout_and_shallow_copy():
    orig = _make_bundle(1)
    aug = sm.augment(orig)
    assert aug is not orig
    assert orig["h0"].shape == (71,)
    assert aug["h0"].shape == (174,)
    assert np.allclose(aug["h0"][:71], orig["h0"])
    assert np.allclose(aug["h0"][71:103], 0.0)
    assert np.allclose(aug["h0"][103:174], orig["h0"])
    assert set(aug.keys()) == set(orig.keys())


def test_causal_change_and_controls(monkeypatch: pytest.MonkeyPatch):
    calls = _install_mock_visible_bridge(monkeypatch)
    bundle = sm.augment(_make_bundle(2))
    goal_a = np.zeros((32,), dtype=np.float32)
    goal_a[0] = 1.0
    goal_b = np.zeros((32,), dtype=np.float32)
    goal_b[1] = 2.0

    # Step 1: initial goal A (register empty -> no goal_changed).
    obs1 = _make_obs(1.0, goal_a)
    s_shadow = sm.step(bundle, obs1, bundle["h0"], arm="shadow").state
    s_reset = sm.step(bundle, obs1, bundle["h0"], arm="reset").state
    s_hold = sm.step(bundle, obs1, bundle["h0"], arm="hold").state
    assert np.allclose(s_shadow, s_reset)
    assert np.allclose(s_shadow, s_hold)

    # Step 2: goal absent -> all arms feed held goal A, no change.
    obs2 = _make_obs(2.0, None)
    calls.clear()
    s_shadow = sm.step(bundle, obs2, s_shadow, arm="shadow").state
    assert np.allclose(calls[0]["obs"][:, 32:64], 0.0)  # shadow sees blank goal
    assert np.allclose(calls[1]["obs"][:, 32:64], goal_a)  # main sees held goal A
    s_reset = sm.step(bundle, obs2, s_reset, arm="reset").state
    s_hold = sm.step(bundle, obs2, s_hold, arm="hold").state
    assert np.allclose(s_shadow, s_reset)
    assert np.allclose(s_shadow, s_hold)

    # Step 3: goal changes A -> B -> shadow, reset, hold pick distinct priors.
    obs3 = _make_obs(3.0, goal_b)
    calls.clear()
    out_shadow = sm.step(bundle, obs3, s_shadow, arm="shadow")
    assert np.allclose(calls[1]["state"], s_shadow[103:174][None, :])

    calls.clear()
    out_reset = sm.step(bundle, obs3, s_reset, arm="reset")
    assert np.allclose(calls[1]["state"], bundle["h0"][:71][None, :])

    calls.clear()
    out_hold = sm.step(bundle, obs3, s_hold, arm="hold")
    assert np.allclose(calls[1]["state"], s_hold[:71][None, :])

    assert out_shadow.state.shape == (174,)
    assert out_shadow.segment_latent.shape == (174,)
    assert not np.allclose(out_shadow.state[:71], out_reset.state[:71])
    assert not np.allclose(out_shadow.state[:71], out_hold.state[:71])
    assert not np.allclose(out_reset.state[:71], out_hold.state[:71])


def test_repeated_goal_no_spurious_change(monkeypatch: pytest.MonkeyPatch):
    calls = _install_mock_visible_bridge(monkeypatch)
    bundle = sm.augment(_make_bundle(3))
    goal_a = np.zeros((32,), dtype=np.float32)
    goal_a[0] = 1.0

    s0 = sm.step(bundle, _make_obs(1.0, goal_a), bundle["h0"], arm="shadow").state
    calls.clear()
    # Exact repeat of goal A
    out = sm.step(bundle, _make_obs(2.0, goal_a), s0, arm="shadow")
    assert np.allclose(calls[1]["state"], s0[:71][None, :])
    assert out.state.shape == (174,)

    # Tiny perturbation with squared diff <= 1e-12
    goal_tiny = goal_a.copy()
    goal_tiny[1] = 1e-7  # sq diff = 1e-14 <= 1e-12
    calls.clear()
    sm.step(bundle, _make_obs(3.0, goal_tiny), out.state, arm="shadow")
    assert np.allclose(calls[1]["state"], out.state[:71][None, :])


def test_double_revision(monkeypatch: pytest.MonkeyPatch):
    calls = _install_mock_visible_bridge(monkeypatch)
    bundle = sm.augment(_make_bundle(4))
    goal_a = np.zeros((32,), dtype=np.float32)
    goal_a[0] = 1.0
    goal_b = np.zeros((32,), dtype=np.float32)
    goal_b[1] = 2.0

    s1 = sm.step(bundle, _make_obs(1.0, goal_a), bundle["h0"], arm="shadow").state
    s2 = sm.step(bundle, _make_obs(2.0, goal_b), s1, arm="shadow").state
    assert np.allclose(s2[71:103], goal_b)

    calls.clear()
    s3 = sm.step(bundle, _make_obs(3.0, goal_a), s2, arm="shadow").state
    assert np.allclose(calls[1]["state"], s2[103:174][None, :])
    assert np.allclose(s3[71:103], goal_a)


def test_batch_matches_scalar_and_stop_gradient(monkeypatch: pytest.MonkeyPatch):
    _install_mock_visible_bridge(monkeypatch)
    bundle = sm.augment(_make_bundle(5))
    goal_a = np.zeros((32,), dtype=np.float32)
    goal_a[0] = 1.0
    goal_b = np.zeros((32,), dtype=np.float32)
    goal_b[2] = 3.0

    obs1 = jnp.stack([_make_obs(1.0, goal_a), _make_obs(2.0, goal_b)], axis=0)
    st0 = jnp.broadcast_to(bundle["h0"][None, :], (2, 174))
    out_b = sm.step(bundle, obs1, st0, arm="shadow")
    out_0 = sm.step(bundle, obs1[0], st0[0], arm="shadow")
    out_1 = sm.step(bundle, obs1[1], st0[1], arm="shadow")

    assert out_b.state.shape == (2, 174)
    assert out_b.logits.shape == (2, 7)
    assert out_b.action.shape == (2,)
    assert out_b.margin.shape == (2,)
    assert out_b.segment_latent.shape == (2, 174)
    assert np.allclose(out_b.state[0], out_0.state)
    assert np.allclose(out_b.state[1], out_1.state)

    # Verify segment_latent is stop_gradient'd.
    grad = jax.grad(lambda o: jnp.sum(sm.step(bundle, o, st0[0], arm="shadow").segment_latent))(obs1[0])
    assert np.allclose(grad, 0.0)


def test_invalid_inputs():
    bundle = sm.augment(_make_bundle(6))
    with pytest.raises(ValueError, match="Unknown arm"):
        sm.step(bundle, _make_obs(1.0), bundle["h0"], arm="invalid")
    with pytest.raises(ValueError, match="Expected state size 174"):
        sm.step(bundle, _make_obs(1.0), jnp.zeros((71,), dtype=jnp.float32))
    with pytest.raises(ValueError, match="Expected h0 shape"):
        sm.augment({"h0": jnp.zeros((10,), dtype=jnp.float32)})
