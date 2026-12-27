"""CPU-only unit tests for experiments.breadth_fit using synthetic arrays and mocks."""

from __future__ import annotations

import json
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import breadth_fit, compact_live, timing_fit
from jepa_play import recurrent


def _make_fake_cell(state_size: int = 71):
    mod = types.ModuleType("experiments.visibility_cell")

    def initial_state(base, params):
        h0 = base["h0"]
        pad = jnp.zeros((state_size - int(h0.shape[0]),), dtype=jnp.float32)
        return jnp.concatenate([h0, pad], axis=-1)

    def step(base, params, target, read_map, obs, state, *, arm="normal"):
        assert arm == "normal"
        h_prev = state[:, :4]
        x = obs[:, :8]
        h_in = x @ base["w1"][64:72, :] + base["b1"][64:68]
        h_next = jnp.tanh(h_prev + h_in + base["h0"][None, :] * 0.1)
        feat = jnp.concatenate([h_next, obs[:, :2]], axis=-1)
        logits = h_next @ base["w2"] + feat @ read_map.T
        pad = jnp.ones((obs.shape[0], state_size - 4), dtype=jnp.float32)
        next_state = jnp.concatenate([h_next, pad], axis=-1)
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
        "h0": jnp.zeros((145,), dtype=jnp.float32),
        "base": base,
        "params": params,
        "target": target,
        "read_map": read_map,
    }


def _make_synthetic_batch(n: int, seq_len: int = 4, obs_dim: int = 8, seed: int = 1):
    rng = np.random.default_rng(seed)
    obs = rng.normal(0.0, 1.0, size=(n, seq_len, obs_dim)).astype(np.float32)
    actions = rng.integers(0, 7, size=(n, seq_len), dtype=np.int32)
    valid = np.ones((n, seq_len), dtype=bool)
    valid[:, -1] = False
    return {"obs": obs, "actions": actions, "valid": valid}


def test_run_breadth_fit_swaps_compact_matches_budget_and_saves(
    monkeypatch, tmp_path: Path
):
    fake_cell = _make_fake_cell(state_size=71)
    monkeypatch.setattr(timing_fit, "_get_visibility_cell", lambda: fake_cell)
    monkeypatch.setattr(compact_live, "_get_visibility_cell", lambda: fake_cell)

    seen_ckpts = []

    def fake_load_checkpoint(path):
        seen_ckpts.append(str(path))
        return {"p": np.full((2,), 2.0, dtype=np.float32)}, {
            "t": np.full((2,), 3.0, dtype=np.float32)
        }

    fake_tb = types.SimpleNamespace(
        build=lambda seeds: _make_synthetic_batch(n=len(tuple(seeds)), seed=len(tuple(seeds)))
    )
    fake_jgm = types.SimpleNamespace(
        load_policy=lambda base, pred, fit, family, name: _make_synthetic_bundle(
            seed=int(name.split("_")[-1])
        )
    )
    fake_pe = types.SimpleNamespace(load_checkpoint=fake_load_checkpoint)

    monkeypatch.setattr(breadth_fit, "_get_timing_batch", lambda: fake_tb)
    monkeypatch.setattr(breadth_fit, "_get_joint_goal_memory", lambda: fake_jgm)
    monkeypatch.setattr(breadth_fit, "_get_predictive_eval", lambda: fake_pe)

    out_dir = tmp_path / "out"
    compact_dir = tmp_path / "compact"
    summary = breadth_fit.run_breadth_fit(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        compact_dir,
        out_dir=out_dir,
        narrow_seeds=range(640000, 640004),  # 4 examples * 8 epochs / batch_size 4 = 8 steps
        wide_seeds=range(640000, 640016),    # 16 examples * 2 epochs / batch_size 4 = 8 steps
        narrow_epochs=8,
        wide_epochs=2,
        batch_size=4,
    )

    assert summary["all_budgets_matched"] is True
    assert summary["compact_source"] == "augmented"
    assert summary["expected_h0_size"] == 71
    assert len(seen_ckpts) == len(breadth_fit.EXPECTED_POLICIES)
    for name in breadth_fit.EXPECTED_POLICIES:
        pred_seed = compact_live.POLICY_TO_PREDICTIVE_SEED[name]
        assert any(p.endswith(f"augmented/jepa/{pred_seed}.npz") for p in seen_ckpts)
        assert summary["compact_h0_sizes"][name] == 71
        assert summary["budgets_matched"][name] is True
        for cond in ("narrow", "wide"):
            npz_path = out_dir / cond / f"{name}.npz"
            assert npz_path.is_file()
            with np.load(npz_path, allow_pickle=False) as data:
                assert set(data.files) == {"h0", "w1", "b1", "w2", "read_map"}
                for k in data.files:
                    assert data[k].dtype != object
                    assert np.all(np.isfinite(data[k]))
            assert summary["policies"][cond][name]["total_steps"] == 8

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.is_file()
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded["all_budgets_matched"] is True


def test_run_breadth_fit_rejects_wrong_compact_width(monkeypatch, tmp_path: Path):
    fake_cell = _make_fake_cell(state_size=145)
    monkeypatch.setattr(compact_live, "_get_visibility_cell", lambda: fake_cell)
    monkeypatch.setattr(
        breadth_fit,
        "_get_timing_batch",
        lambda: types.SimpleNamespace(build=lambda seeds: _make_synthetic_batch(n=4)),
    )
    monkeypatch.setattr(
        breadth_fit,
        "_get_joint_goal_memory",
        lambda: types.SimpleNamespace(
            load_policy=lambda *args: _make_synthetic_bundle(seed=0)
        ),
    )
    monkeypatch.setattr(
        breadth_fit,
        "_get_predictive_eval",
        lambda: types.SimpleNamespace(
            load_checkpoint=lambda p: ({"p": np.ones((2,), np.float32)}, {"t": np.ones((2,), np.float32)})
        ),
    )

    with pytest.raises(ValueError, match="h0 shape"):
        breadth_fit.run_breadth_fit(
            tmp_path / "base",
            tmp_path / "pred",
            tmp_path / "fit",
            tmp_path / "compact",
            out_dir=tmp_path / "out_bad",
            narrow_seeds=range(640000, 640004),
            wide_seeds=range(640000, 640016),
            batch_size=4,
        )


def test_run_breadth_fit_refuses_nonempty_out(tmp_path: Path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        breadth_fit.run_breadth_fit(
            tmp_path / "base",
            tmp_path / "pred",
            tmp_path / "fit",
            tmp_path / "compact",
            out_dir=out_dir,
        )
