"""Tests for experiments.dual_memory (J721-dual-state)."""

from __future__ import annotations

import types
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import dual_memory as dm
from jepa_play import recurrent


def _make_bundle(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    h0 = rng.normal(size=(dm.COMPACT_STATE_SIZE,)).astype(np.float32) * 0.1
    return {
        "base": {"tag": "mock"},
        "params": {"tag": "mock"},
        "target": {"tag": "mock"},
        "read_map": jnp.zeros((7, 65), dtype=jnp.float32),
        "h0": jnp.asarray(h0, dtype=jnp.float32),
    }


def _make_gate(seed: int = 0) -> jax.Array:
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.normal(size=(65,)).astype(np.float32) * 0.1)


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

        # Distinct logits signature for main branch (index 0 dominant).
        logits = jnp.concatenate(
            [
                jnp.full((obs.shape[0], 1), 1000.0, dtype=jnp.float32)
                + jnp.sum(next_state, axis=-1, keepdims=True) * 0.01,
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

    def mock_gr_augment(bundle, gate):
        out = dict(bundle)
        h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
        out["h0"] = jnp.concatenate([h0, jnp.zeros((32,), dtype=jnp.float32)], axis=0)
        out["gate"] = jnp.asarray(gate, dtype=jnp.float32)
        return out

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

        # Distinct logits signature for learned branch (index 1 dominant).
        logits = jnp.concatenate(
            [
                jnp.sum(reg, axis=-1, keepdims=True),
                jnp.full((obs.shape[0], 1), 2000.0, dtype=jnp.float32)
                + jnp.sum(st[:, :71], axis=-1, keepdims=True) * 0.01,
                jnp.sum(st[:, 71:], axis=-1, keepdims=True),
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

    monkeypatch.setattr(dm, "_get_visible_bridge", lambda: types.SimpleNamespace(step=mock_vb_step))
    monkeypatch.setattr(
        dm,
        "_get_goal_register",
        lambda: types.SimpleNamespace(augment=mock_gr_augment, step=mock_gr_step),
    )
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


def test_augment_layout(monkeypatch: pytest.MonkeyPatch):
    _install_mocks(monkeypatch)
    orig = _make_bundle(1)
    gate = _make_gate(1)
    aug = dm.augment(orig, gate)
    assert aug is not orig
    assert orig["h0"].shape == (71,)
    assert aug["h0"].shape == (175,)
    assert np.allclose(aug["h0"][:71], orig["h0"])
    assert np.allclose(aug["h0"][71:142], orig["h0"])
    assert np.allclose(aug["h0"][142:174], 0.0)
    assert np.allclose(aug["h0"][174:175], 0.0)
    assert np.allclose(aug["gate"], gate)


def test_scalar_hidden_repeated_revised_sticky_latch(monkeypatch: pytest.MonkeyPatch):
    vb_calls, gr_calls = _install_mocks(monkeypatch)
    bundle = dm.augment(_make_bundle(2), _make_gate(2))
    goal_a = np.zeros((32,), dtype=np.float32)
    goal_a[0] = 1.0
    goal_b = np.zeros((32,), dtype=np.float32)
    goal_b[1] = 2.0

    # 1) Initial visible goal A (empty register -> no change, latch stays 0, main logits).
    out1 = dm.step(bundle, _make_obs(1.0, goal_a), bundle["h0"], arm="dual")
    assert out1.state.shape == (175,)
    assert out1.logits.shape == (7,)
    assert out1.action.shape == ()
    assert out1.margin.shape == ()
    assert float(out1.state[174]) == 0.0
    assert int(out1.action) == 0

    # 2) Hidden goal (absent) -> main receives held goal A, latch stays 0, main logits.
    vb_calls.clear()
    gr_calls.clear()
    out2 = dm.step(bundle, _make_obs(2.0, None), out1.state, arm="dual")
    assert np.allclose(vb_calls[0]["obs"][0, 32:64], goal_a)
    assert np.allclose(gr_calls[0]["obs"][0, 32:64], 0.0)
    assert float(out2.state[174]) == 0.0
    assert int(out2.action) == 0

    # 3) Repeated goal A -> no change, latch stays 0, main logits.
    out3 = dm.step(bundle, _make_obs(3.0, goal_a), out2.state, arm="dual")
    assert float(out3.state[174]) == 0.0
    assert int(out3.action) == 0

    # 4) Revised goal B -> latch flips to 1 immediately, learned logits used on this tick.
    out4 = dm.step(bundle, _make_obs(4.0, goal_b), out3.state, arm="dual")
    assert float(out4.state[174]) == 1.0
    assert int(out4.action) == 1

    # 5) Subsequent hidden goal -> latch stays sticky at 1, learned logits remain active.
    out5 = dm.step(bundle, _make_obs(5.0, None), out4.state, arm="dual")
    assert float(out5.state[174]) == 1.0
    assert int(out5.action) == 1


def test_cold_ablation_replaces_first_71_only_on_first_change(
    monkeypatch: pytest.MonkeyPatch,
):
    vb_calls, gr_calls = _install_mocks(monkeypatch)
    bundle = dm.augment(_make_bundle(3), _make_gate(3))
    goal_a = np.zeros((32,), dtype=np.float32)
    goal_a[0] = 1.0
    goal_b = np.zeros((32,), dtype=np.float32)
    goal_b[2] = 3.0
    goal_c = np.zeros((32,), dtype=np.float32)
    goal_c[3] = 4.0

    s_dual = dm.step(bundle, _make_obs(1.0, goal_a), bundle["h0"], arm="dual").state
    s_cold = dm.step(bundle, _make_obs(1.0, goal_a), bundle["h0"], arm="cold").state
    assert np.allclose(s_dual, s_cold)

    # First revision: cold replaces learned prior[:71] with prev_main and preserves register.
    gr_calls.clear()
    out_dual = dm.step(bundle, _make_obs(2.0, goal_b), s_dual, arm="dual")
    dual_in = gr_calls[-1]["state"][0]
    out_cold = dm.step(bundle, _make_obs(2.0, goal_b), s_cold, arm="cold")
    cold_in = gr_calls[-1]["state"][0]

    assert not np.allclose(dual_in[:71], s_dual[:71])
    assert np.allclose(cold_in[:71], s_cold[:71])
    assert np.allclose(cold_in[71:103], s_cold[142:174])
    assert float(out_dual.state[174]) == 1.0
    assert float(out_cold.state[174]) == 1.0
    assert not np.allclose(out_dual.logits, out_cold.logits)

    # Second revision (already latched): cold does NOT overwrite learned prior again.
    gr_calls.clear()
    dm.step(bundle, _make_obs(3.0, goal_c), out_cold.state, arm="cold")
    cold_in2 = gr_calls[-1]["state"][0]
    assert np.allclose(cold_in2, out_cold.state[71:174])


def test_mixed_batch_independence(monkeypatch: pytest.MonkeyPatch):
    _install_mocks(monkeypatch)
    bundle = dm.augment(_make_bundle(4), _make_gate(4))
    goal_a = np.zeros((32,), dtype=np.float32)
    goal_a[0] = 1.0
    goal_b = np.zeros((32,), dtype=np.float32)
    goal_b[1] = 2.0

    # Seed both batch items with goal A.
    obs_a = _make_obs(1.0, goal_a, batch=2)
    h0_b = jnp.broadcast_to(bundle["h0"][None, :], (2, 175))
    s1 = dm.step(bundle, obs_a, h0_b, arm="dual").state

    # Row 0: hidden (no change -> latch 0, action 0); Row 1: revised B (latch 1, action 1).
    obs_mix = jnp.stack([_make_obs(2.0, None), _make_obs(2.0, goal_b)], axis=0)
    out2 = dm.step(bundle, obs_mix, s1, arm="dual")
    assert out2.state.shape == (2, 175)
    assert out2.logits.shape == (2, 7)
    assert out2.action.shape == (2,)
    assert out2.margin.shape == (2,)
    assert np.allclose(out2.state[:, 174], [0.0, 1.0])
    assert np.array_equal(out2.action, [0, 1])


def test_segment_latent_stop_gradient(monkeypatch: pytest.MonkeyPatch):
    _install_mocks(monkeypatch)
    bundle = dm.augment(_make_bundle(5), _make_gate(5))
    obs = _make_obs(1.0, None)

    def loss(st):
        out = dm.step(bundle, obs, st, arm="dual")
        return jnp.sum(out.segment_latent)

    grad = jax.grad(loss)(bundle["h0"])
    assert np.allclose(grad, 0.0)


def test_invalid_arm_raises():
    bundle = _make_bundle(6)
    obs = _make_obs(1.0, None)
    st = jnp.zeros((175,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="Unknown arm"):
        dm.step(bundle, obs, st, arm="invalid")
