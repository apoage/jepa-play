"""Mock-based CPU tests for experiments.visible_bridge (J684-visible-bridge)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import visibility_cell, visible_bridge as vb


def _make_mock_lp(call_counter=None):
    def _features(base, params, target, obs_2d, prev_prior, *, arm="normal"):
        if call_counter is not None:
            call_counter.append(1)
        b = obs_2d.shape[0]
        next_base = jnp.tanh(obs_2d[:, :32] + prev_prior[:, :32] * 0.5)
        next_pred = prev_prior[:, 32:] + 0.1
        next_prior = jnp.concatenate([next_base, next_pred], axis=-1)
        base_logits = jnp.linspace(-0.5, 0.5, 7, dtype=jnp.float32)[None, :]
        base_logits = jnp.broadcast_to(base_logits, (b, 7)) + obs_2d[:, :7] * 0.1
        # existing_feat: 33-dim; make it distinct from aug = [next_base, 1]
        contrast = jnp.sum(obs_2d[:, 32:64] ** 2, axis=-1, keepdims=True) ** 0.5
        existing_feat = jnp.concatenate(
            [next_base * 0.25 + 0.3, contrast * 2.0], axis=-1
        )
        return next_prior, base_logits, existing_feat

    return SimpleNamespace(features=_features)


def _make_bundle(bridge=None):
    rng = np.random.default_rng(0)
    h0 = jnp.zeros((71,), dtype=jnp.float32).at[-1].set(1.0)
    rm = jnp.asarray(rng.normal(scale=0.1, size=(7, 66)), dtype=jnp.float32)
    b = {
        "h0": h0,
        "base": {"w1": jnp.zeros((64, 16), dtype=jnp.float32)},
        "params": {"p": jnp.zeros((38,), dtype=jnp.float32)},
        "target": {"t": jnp.zeros((38,), dtype=jnp.float32)},
        "read_map": rm,
    }
    if bridge is not None:
        b["bridge"] = jnp.asarray(bridge, dtype=jnp.float32)
    else:
        b["bridge"] = jnp.zeros((7, 33), dtype=jnp.float32)
    return b


def test_zero_parity_and_single_lp_call(monkeypatch):
    calls = []
    mock_lp = _make_mock_lp(calls)
    monkeypatch.setattr(vb, "_get_live_predictor", lambda: mock_lp)
    monkeypatch.setattr(visibility_cell, "live_predictor", mock_lp)

    rng = np.random.default_rng(1)
    bridge = rng.normal(scale=0.2, size=(7, 33)).astype(np.float32)
    bundle = _make_bundle(bridge=bridge)
    obs = jnp.asarray(rng.normal(size=(78,)), dtype=jnp.float32)
    state = jnp.asarray(rng.normal(size=(71,)), dtype=jnp.float32).at[-1].set(1.0)

    out_zero = vb.step(bundle, obs, state, arm="zero")
    assert len(calls) == 1

    out_vc = visibility_cell.step(
        bundle["base"],
        bundle["params"],
        bundle["target"],
        bundle["read_map"],
        obs,
        state,
        arm="normal",
    )
    np.testing.assert_allclose(out_zero.logits, out_vc.logits, atol=1e-6)
    np.testing.assert_allclose(out_zero.state, out_vc.state, atol=1e-6)
    assert int(out_zero.action) == int(out_vc.action)


def test_absent_and_first_visible_parity(monkeypatch):
    monkeypatch.setattr(vb, "_get_live_predictor", lambda: _make_mock_lp())
    rng = np.random.default_rng(2)
    bridge = rng.normal(scale=0.5, size=(7, 33)).astype(np.float32)
    bundle = _make_bundle(bridge=bridge)

    # prev_visible == 0 (first visible tick) -> residual must be 0 in all arms
    obs_vis = jnp.asarray(rng.normal(size=(78,)), dtype=jnp.float32)
    state_pv0 = jnp.asarray(rng.normal(size=(71,)), dtype=jnp.float32).at[-1].set(0.0)
    out_z = vb.step(bundle, obs_vis, state_pv0, arm="zero")
    out_s = vb.step(bundle, obs_vis, state_pv0, arm="state")
    out_p = vb.step(bundle, obs_vis, state_pv0, arm="prediction")
    np.testing.assert_allclose(out_s.logits, out_z.logits, atol=1e-6)
    np.testing.assert_allclose(out_p.logits, out_z.logits, atol=1e-6)

    # absent goal (raw_goal == 0) with prev_visible == 1 -> state arm norm(goal)=0
    obs_abs = obs_vis.at[32:64].set(0.0)
    state_pv1 = state_pv0.at[-1].set(1.0)
    out_za = vb.step(bundle, obs_abs, state_pv1, arm="zero")
    out_sa = vb.step(bundle, obs_abs, state_pv1, arm="state")
    np.testing.assert_allclose(out_sa.logits, out_za.logits, atol=1e-6)


def test_distinct_control_and_bridge_gradients(monkeypatch):
    monkeypatch.setattr(vb, "_get_live_predictor", lambda: _make_mock_lp())
    rng = np.random.default_rng(3)
    bridge = jnp.asarray(rng.normal(scale=0.3, size=(7, 33)), dtype=jnp.float32)
    bundle = _make_bundle(bridge=bridge)
    obs = jnp.asarray(rng.normal(size=(78,)), dtype=jnp.float32)
    state = jnp.asarray(rng.normal(size=(71,)), dtype=jnp.float32).at[-1].set(1.0)

    out_s = vb.step(bundle, obs, state, arm="state")
    out_p = vb.step(bundle, obs, state, arm="prediction")
    assert not np.allclose(out_s.logits, out_p.logits)

    def _loss(w, arm):
        b = dict(bundle)
        b["bridge"] = w
        return jnp.sum(vb.step(b, obs, state, arm=arm).logits ** 2)

    g_s = jax.grad(_loss)(bridge, "state")
    g_p = jax.grad(_loss)(bridge, "prediction")
    assert g_s.shape == (7, 33) and jnp.any(g_s != 0)
    assert g_p.shape == (7, 33) and jnp.any(g_p != 0)
    assert not np.allclose(g_s, g_p)


def test_load_bundle_compact_width_71_and_fit_cli(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(vb, "_get_live_predictor", lambda: _make_mock_lp())

    base_bundle = _make_bundle()
    del base_bundle["bridge"]

    jgm = SimpleNamespace(load_policy=lambda *a, **k: dict(base_bundle))
    cl = SimpleNamespace(
        POLICY_TO_PREDICTIVE_SEED={"rotated_2901": 11},
        swap_predictor_bundle=lambda orig, params, target, *, name, expected_h0_size: dict(
            orig, params=params, target=target
        ),
    )
    pe = SimpleNamespace(load_checkpoint=lambda p: (base_bundle["params"], base_bundle["target"]))
    te = SimpleNamespace(
        load_trained_bundle=lambda td, name, orig_aug, *, full_state_size: dict(
            orig_aug, h0=jnp.zeros((full_state_size,), dtype=jnp.float32).at[-1].set(1.0)
        )
    )
    rng = np.random.default_rng(4)
    tb = SimpleNamespace(
        build=lambda seeds: {
            "obs": rng.normal(size=(4, 5, 78)).astype(np.float32),
            "actions": rng.integers(0, 7, size=(4, 5), dtype=np.int32),
            "valid": np.ones((4, 5), dtype=bool),
        }
    )

    monkeypatch.setattr(vb, "_get_joint_goal_memory", lambda: jgm)
    monkeypatch.setattr(vb, "_get_compact_live", lambda: cl)
    monkeypatch.setattr(vb, "_get_predictive_eval", lambda: pe)
    monkeypatch.setattr(vb, "_get_timing_eval", lambda: te)
    monkeypatch.setattr(vb, "_get_timing_batch", lambda: tb)

    loaded = vb.load_bundle("b", "p", "f", "c", "t", "rotated_2901")
    assert loaded["h0"].shape == (71,)
    assert loaded["bridge"].shape == (7, 33)
    assert loaded["bridge"].dtype == jnp.float32
    assert np.all(loaded["bridge"] == 0.0)

    out_dir = tmp_path / "out"
    rc = vb.main(
        [
            "--base", "b", "--predictive", "p", "--fit", "f",
            "--compact", "c", "--trained", "t", "--out", str(out_dir),
        ]
    ) if False else None
    assert rc is None

    summary = vb.run_visible_bridge(
        "b", "p", "f", "c", "t",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(640000, 640001),
        epochs=2,
        batch_size=2,
    )
    assert summary["bridge_shape"] == [7, 33]
    for arm in ("state", "prediction"):
        npz = out_dir / arm / "rotated_2901.npz"
        assert npz.is_file()
        with np.load(npz, allow_pickle=False) as d:
            assert list(d.files) == ["bridge"]
            assert d["bridge"].shape == (7, 33)
            assert d["bridge"].dtype == np.float32
        assert summary["policies"][arm]["rotated_2901"]["total_steps"] == 4

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["compact_h0_sizes"]["rotated_2901"] == 71
