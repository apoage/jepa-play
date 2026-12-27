"""CPU-only unit tests for experiments.timing_fit using synthetic arrays and mocks."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import timing_fit
from jepa_play import recurrent


def _make_fake_cell():
    mod = types.ModuleType("experiments.visibility_cell")

    def initial_state(base, params):
        return jnp.concatenate([base["h0"], jnp.zeros((1,), dtype=jnp.float32)], axis=-1)

    def step(base, params, target, read_map, obs, state, *, arm="normal"):
        assert arm == "normal"
        # Simple linear cell depending on base["w1"], base["b1"], base["w2"], base["h0"], read_map.
        h_prev = state[:, :4]
        x = obs[:, :8]
        # w1 has shape (80, 4); rows 0..63 are frozen, 64..79 are trainable.
        h_in = x @ base["w1"][64:72, :] + base["b1"][64:68]
        h_next = jnp.tanh(h_prev + h_in + base["h0"][None, :] * 0.1)
        feat = jnp.concatenate([h_next, obs[:, :2]], axis=-1)  # (B, 6)
        logits = h_next @ base["w2"] + feat @ read_map.T  # (B, 7)
        next_state = jnp.concatenate([h_next, jnp.ones((obs.shape[0], 1), dtype=jnp.float32)], axis=-1)
        action = jnp.argmax(logits, axis=-1)
        top2, _ = jax.lax.top_k(logits, 2)
        margin = top2[..., 0] - top2[..., 1]
        return recurrent.StepOutput(
            state=next_state,
            logits=logits,
            action=action,
            margin=margin,
            segment_latent=jax.lax.stop_gradient(next_state),
        )

    mod.initial_state = initial_state
    mod.step = step
    return mod


def _make_synthetic_bundle(seed: int = 0):
    rng = np.random.default_rng(seed)
    base = {
        "h0": jnp.asarray(rng.uniform(-0.5, 0.5, size=(4,)), dtype=jnp.float32),
        "w1": jnp.asarray(rng.normal(0.0, 0.1, size=(80, 4)), dtype=jnp.float32),
        "b1": jnp.asarray(rng.normal(0.0, 0.1, size=(80,)), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0.0, 0.1, size=(4, 7)), dtype=jnp.float32),
    }
    params = {"p": jnp.ones((2,), dtype=jnp.float32)}
    target = {"t": jnp.ones((2,), dtype=jnp.float32)}
    read_map = jnp.asarray(rng.normal(0.0, 0.05, size=(7, 6)), dtype=jnp.float32)
    return {
        "h0": jnp.zeros((5,), dtype=jnp.float32),
        "base": base,
        "params": params,
        "target": target,
        "read_map": read_map,
    }


def _make_synthetic_batch(n: int = 16, seq_len: int = 6, obs_dim: int = 8, seed: int = 1):
    rng = np.random.default_rng(seed)
    obs = rng.normal(0.0, 1.0, size=(n, seq_len, obs_dim)).astype(np.float32)
    actions = rng.integers(0, 7, size=(n, seq_len), dtype=np.int32)
    valid = np.ones((n, seq_len), dtype=bool)
    valid[:, -1] = False
    return {"obs": obs, "actions": actions, "valid": valid}


def test_zero_frozen_base_grads():
    grads = {
        "w1": jnp.ones((80, 4), dtype=jnp.float32),
        "b1": jnp.ones((80,), dtype=jnp.float32),
        "w2": jnp.ones((4, 7), dtype=jnp.float32),
    }
    out = timing_fit._zero_frozen_base_grads(grads)
    assert bool(jnp.all(out["w1"][:64] == 0.0))
    assert bool(jnp.all(out["w1"][64:] == 1.0))
    assert bool(jnp.all(out["b1"][:64] == 0.0))
    assert bool(jnp.all(out["b1"][64:] == 1.0))
    assert bool(jnp.all(out["w2"] == 1.0))


def test_train_policy_updates_trainable_and_clips_h0(monkeypatch):
    fake_cell = _make_fake_cell()
    monkeypatch.setattr(timing_fit, "_get_visibility_cell", lambda: fake_cell)

    bundle = _make_synthetic_bundle(seed=0)
    batch = _make_synthetic_batch(n=12, seq_len=5, obs_dim=8, seed=2)

    trained_base, trained_rm, metrics = timing_fit.train_policy(
        bundle,
        batch,
        fit_seed=2901,
        epochs=3,
        batch_size=4,
        learning_rate=1e-2,
    )

    # Frozen slices must remain exact.
    assert np.array_equal(
        np.asarray(trained_base["w1"][:64]),
        np.asarray(bundle["base"]["w1"][:64]),
    )
    assert np.array_equal(
        np.asarray(trained_base["b1"][:64]),
        np.asarray(bundle["base"]["b1"][:64]),
    )
    # Trainable slices should change.
    assert not np.array_equal(
        np.asarray(trained_base["w1"][64:72]),
        np.asarray(bundle["base"]["w1"][64:72]),
    )
    assert not np.array_equal(
        np.asarray(trained_rm),
        np.asarray(bundle["read_map"]),
    )
    # h0 must stay clipped to [-1, 1].
    assert bool(jnp.all(jnp.abs(trained_base["h0"]) <= 1.0))
    assert len(metrics["epoch_losses"]) == 3
    assert metrics["total_steps"] == 9
    assert metrics["total_valid_tokens"] == int(batch["valid"].sum()) * 3
    assert metrics["final_loss"] <= metrics["epoch_losses"][0]


def test_run_timing_fit_saves_npz_and_metrics(monkeypatch, tmp_path: Path):
    fake_cell = _make_fake_cell()
    monkeypatch.setattr(timing_fit, "_get_visibility_cell", lambda: fake_cell)

    fake_tb = types.SimpleNamespace(build=lambda seeds: _make_synthetic_batch(n=8, seq_len=4, obs_dim=8, seed=3))
    fake_jgm = types.SimpleNamespace(
        load_policy=lambda base, pred, fit, family, name: _make_synthetic_bundle(seed=int(name.split("_")[-1]))
    )
    monkeypatch.setattr(timing_fit, "_get_timing_batch", lambda: fake_tb)
    monkeypatch.setattr(timing_fit, "_get_joint_goal_memory", lambda: fake_jgm)

    out_dir = tmp_path / "out"
    summary = timing_fit.run_timing_fit(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        out_dir=out_dir,
        seeds=(640000, 640001),
        epochs=2,
        batch_size=4,
    )

    assert (out_dir / "metrics.json").is_file()
    loaded_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(loaded_metrics["policies"].keys()) == set(timing_fit.EXPECTED_POLICIES)

    for name in timing_fit.EXPECTED_POLICIES:
        npz_path = out_dir / f"{name}.npz"
        assert npz_path.is_file()
        with np.load(npz_path, allow_pickle=False) as data:
            assert set(data.files) == {"h0", "w1", "b1", "w2", "read_map"}
            for k in data.files:
                assert data[k].dtype != object
                assert np.all(np.isfinite(data[k]))
    assert summary["epochs"] == 2
