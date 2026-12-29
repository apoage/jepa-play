"""Tests for J722-dual-panel model options in experiments/checkpoint_panel.py."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import experiments
from jepa_play import recurrent

DUAL_MODELS = ("dual", "cold")


def _ensure_panel_import_stubs() -> None:
    """Provide minimal stubs for panel dependencies absent in isolated worktrees."""
    if "experiments.flagship_replay" not in sys.modules:
        try:
            __import__("experiments.flagship_replay")
        except ImportError:
            mod = types.ModuleType("experiments.flagship_replay")
            mod.DELAYS = (1,)
            mod.ORDERS = (0,)
            mod.GOALS = (0,)
            mod.VARIANTS = ("early", "never")
            mod.MODES = ("offline_complete",)
            mod.run_replay = lambda *args, **kwargs: {}
            sys.modules["experiments.flagship_replay"] = mod
            setattr(experiments, "flagship_replay", mod)

    if "experiments.goal_pulse" not in sys.modules:
        try:
            __import__("experiments.goal_pulse")
        except ImportError:
            mod = types.ModuleType("experiments.goal_pulse")
            mod.DELAYS = (1,)
            mod.ORDERS = (0,)
            mod.GOALS = (0, 1)
            mod.MODE = "offline_complete"
            mod.MEMORY_VARIANT = "memory"
            mod.FILE_NAMES = {}
            mod.SCORES_FILE = "scores.json"
            mod.RELATIONS = ()
            mod.SCHEDULE = ()
            mod.initial_goal_for = lambda rel, g: g
            mod.make_episode_encoder = lambda sched, init_vec, base_encode: base_encode
            sys.modules["experiments.goal_pulse"] = mod
            setattr(experiments, "goal_pulse", mod)

    if "experiments.pulse_score" not in sys.modules:
        try:
            __import__("experiments.pulse_score")
        except ImportError:
            mod = types.ModuleType("experiments.pulse_score")
            mod.score = lambda *args, **kwargs: {"ok": True}
            sys.modules["experiments.pulse_score"] = mod
            setattr(experiments, "pulse_score", mod)


_ensure_panel_import_stubs()

from experiments import checkpoint_panel as cp  # noqa: E402


def _mock_compact_bundle() -> dict[str, Any]:
    return {
        "h0": jnp.zeros((71,), dtype=jnp.float32),
        "nested": {
            "w": jnp.ones((4, 3), dtype=jnp.float32),
            "inert": jnp.zeros((2,), dtype=jnp.float32),
        },
        "read_map": jnp.zeros((6, 2), dtype=jnp.float32),
    }


def _make_mock_dual_module(calls: list[dict[str, Any]]):
    mod = types.ModuleType("experiments.dual_memory")

    def augment(bundle: dict[str, Any], gate: Any) -> dict[str, Any]:
        gate_arr = jnp.asarray(gate, dtype=jnp.float32)
        assert gate_arr.shape == (65,)
        h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
        out = dict(bundle)
        out["h0"] = jnp.concatenate(
            [h0, jnp.zeros((103,), dtype=jnp.float32), jnp.zeros((1,), dtype=jnp.float32)],
            axis=-1,
        )
        calls.append(
            {
                "fn": "augment",
                "h0_shape": tuple(int(d) for d in out["h0"].shape),
                "gate_shape": tuple(int(d) for d in gate_arr.shape),
            }
        )
        return out

    def step(bundle: dict[str, Any], obs: Any, state: Any, *, arm: str):
        assert arm in DUAL_MODELS
        assert state.shape[-1] == 175
        calls.append(
            {
                "fn": "step",
                "arm": arm,
                "state_shape": tuple(int(d) for d in state.shape),
            }
        )
        logits = jnp.zeros((6,), dtype=jnp.float32).at[5].set(1.0)
        next_state = state + 0.0
        return recurrent.StepOutput(
            state=next_state,
            logits=logits,
            action=jnp.asarray(5, dtype=jnp.int32),
            margin=jnp.asarray(1.0, dtype=jnp.float32),
            segment_latent=jax.lax.stop_gradient(next_state),
        )

    mod.augment = augment
    mod.step = step
    return mod


def _make_mock_visible_bridge_module(bundle: dict[str, Any]):
    mod = types.ModuleType("experiments.visible_bridge")

    def load_bundle(base, predictive, fit, compact, trained, name):
        return dict(bundle)

    mod.load_bundle = load_bundle
    return mod


def _write_gate(path: Path, shape: tuple[int, ...] = (65,)) -> Path:
    np.savez(path, gate=np.zeros(shape, dtype=np.float32))
    return path


def test_dual_model_constants():
    for model in DUAL_MODELS:
        assert model in cp.VALID_MODELS
        assert cp.EXPECTED_ACTIVE_PARAMS[model] == 36604
        assert cp.EXPECTED_STATE_WIDTH[model] == 175

    # Original entries preserved
    assert cp.EXPECTED_ACTIVE_PARAMS["flagship"] == 15727
    assert cp.EXPECTED_STATE_WIDTH["flagship"] == 32
    assert cp.EXPECTED_ACTIVE_PARAMS["compact"] == 36539
    assert cp.EXPECTED_STATE_WIDTH["compact"] == 71
    assert cp.EXPECTED_ACTIVE_PARAMS["shadow"] == 36539
    assert cp.EXPECTED_STATE_WIDTH["shadow"] == 174


@pytest.mark.parametrize("model", DUAL_MODELS)
def test_load_model_dual_family_lazy_import_with_gate(
    monkeypatch: pytest.MonkeyPatch, model: str, tmp_path: Path
):
    calls: list[dict[str, Any]] = []
    compact_bundle = _mock_compact_bundle()
    mock_vb = _make_mock_visible_bridge_module(compact_bundle)
    mock_dual = _make_mock_dual_module(calls)

    monkeypatch.setitem(sys.modules, "experiments.visible_bridge", mock_vb)
    monkeypatch.setitem(sys.modules, "experiments.dual_memory", mock_dual)
    monkeypatch.setattr(experiments, "visible_bridge", mock_vb, raising=False)
    monkeypatch.setattr(experiments, "dual_memory", mock_dual, raising=False)

    gate_path = _write_gate(tmp_path / "gate.npz")
    parser = cp._build_parser()
    args = parser.parse_args(
        [
            "--model",
            model,
            "--base",
            str(tmp_path / "base.npz"),
            "--predictive",
            str(tmp_path / "pred.npz"),
            "--fit",
            str(tmp_path / "fit.npz"),
            "--compact",
            str(tmp_path / "compact.npz"),
            "--trained",
            str(tmp_path / "trained.npz"),
            "--name",
            "mock_2902",
            "--register",
            str(gate_path),
            "--out",
            str(tmp_path / "out"),
        ]
    )

    loaded_bundle, step_fn, label = cp._load_model(args)
    assert label == "mock_2902"
    assert loaded_bundle["h0"].shape == (175,)
    assert calls[0] == {"fn": "augment", "h0_shape": (175,), "gate_shape": (65,)}

    obs = jnp.zeros((64,), dtype=jnp.float32)
    out = step_fn(loaded_bundle, obs, loaded_bundle["h0"])
    assert out.state.shape == (175,)
    assert out.segment_latent.shape == (175,)
    assert any(c.get("fn") == "step" and c.get("arm") == model for c in calls)


@pytest.mark.parametrize("model", DUAL_MODELS)
def test_load_model_dual_family_requires_register(
    monkeypatch: pytest.MonkeyPatch, model: str, tmp_path: Path
):
    mock_vb = _make_mock_visible_bridge_module(_mock_compact_bundle())
    monkeypatch.setitem(sys.modules, "experiments.visible_bridge", mock_vb)
    monkeypatch.setattr(experiments, "visible_bridge", mock_vb, raising=False)

    parser = cp._build_parser()
    args = parser.parse_args(
        [
            "--model",
            model,
            "--base",
            str(tmp_path / "base.npz"),
            "--predictive",
            str(tmp_path / "pred.npz"),
            "--fit",
            str(tmp_path / "fit.npz"),
            "--compact",
            str(tmp_path / "compact.npz"),
            "--trained",
            str(tmp_path / "trained.npz"),
            "--name",
            "mock_2902",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match=f"--register is required for --model {model}"):
        cp._load_model(args)


@pytest.mark.parametrize("model", DUAL_MODELS)
def test_load_model_dual_family_rejects_bad_gate(
    monkeypatch: pytest.MonkeyPatch, model: str, tmp_path: Path
):
    mock_vb = _make_mock_visible_bridge_module(_mock_compact_bundle())
    monkeypatch.setitem(sys.modules, "experiments.visible_bridge", mock_vb)
    monkeypatch.setattr(experiments, "visible_bridge", mock_vb, raising=False)

    bad_gate = _write_gate(tmp_path / "bad_gate.npz", shape=(10,))
    parser = cp._build_parser()
    args = parser.parse_args(
        [
            "--model",
            model,
            "--base",
            str(tmp_path / "base.npz"),
            "--predictive",
            str(tmp_path / "pred.npz"),
            "--fit",
            str(tmp_path / "fit.npz"),
            "--compact",
            str(tmp_path / "compact.npz"),
            "--trained",
            str(tmp_path / "trained.npz"),
            "--name",
            "mock_2902",
            "--register",
            str(bad_gate),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="Invalid goal register gate"):
        cp._load_model(args)


@pytest.mark.parametrize("model", DUAL_MODELS)
def test_load_model_dual_missing_required_args(model: str, tmp_path: Path):
    parser = cp._build_parser()
    args = parser.parse_args(["--model", model, "--out", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="Missing required arguments"):
        cp._load_model(args)


@pytest.mark.parametrize("model", DUAL_MODELS)
def test_run_panel_dual_family_reports_175_and_actual_stored(
    monkeypatch: pytest.MonkeyPatch, model: str, tmp_path: Path
):
    calls: list[dict[str, Any]] = []
    compact_bundle = _mock_compact_bundle()
    mock_dual = _make_mock_dual_module(calls)
    monkeypatch.setitem(sys.modules, "experiments.dual_memory", mock_dual)
    monkeypatch.setattr(experiments, "dual_memory", mock_dual, raising=False)

    def fake_run_replay(params, **kwargs):
        j695_dir = Path(kwargs["out_dir"])
        j695_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_size": int(np.asarray(params["h0"]).size),
            "active_params": kwargs["active_params"],
            "checkpoint_sha256": kwargs["checkpoint_sha256"],
        }
        (j695_dir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def fake_j691(params, step_fn, *, checkpoint_label, out_dir, **kwargs):
        j691_dir = Path(out_dir)
        j691_dir.mkdir(parents=True, exist_ok=True)
        scores_path = j691_dir / "scores.json"
        scores_path.write_text(json.dumps({"ok": True}), encoding="utf-8")
        return {
            "counts": {},
            "paths": {},
            "scores_path": str(scores_path),
            "scores": {"ok": True},
        }

    monkeypatch.setattr(cp.flagship_replay, "run_replay", fake_run_replay)
    monkeypatch.setattr(cp, "run_j691_panel", fake_j691)

    bundle = mock_dual.augment(compact_bundle, np.zeros((65,), dtype=np.float32))
    # 175 (h0) + 12 (w) + 2 (inert) + 12 (read_map) = 201
    assert cp.count_stored_entries(bundle) == 201

    step_fn = jax.jit(lambda b, obs, st: mock_dual.step(b, obs, st, arm=model))
    out_dir = tmp_path / f"panel_{model}"

    summary = cp.run_panel(
        bundle,
        step_fn,
        model=model,
        checkpoint_label=f"mock_{model}",
        out_dir=out_dir,
        seeds=(11,),
        base_encode=lambda obs, goal, mode: obs,
        render_fn=lambda latent: np.zeros((4, 4, 3), dtype=np.uint8),
        delays_j695=(1,),
        orders_j695=(0,),
        goals_j695=(0,),
        variants_j695=("early", "never"),
        modes_j695=("offline_complete",),
        delays_j691=(1,),
        orders_j691=(0,),
        goals_j691=(0, 1),
    )

    assert summary["model"] == model
    assert summary["state_width"] == 175
    assert summary["state_width_expected"] == 175
    assert summary["active_params_expected"] == 36604
    assert summary["stored_entries"] == 201
    assert summary["digest_stable"] is True
    assert summary["promotion"] is False

    j695_summary = json.loads(
        (out_dir / "j695_replay" / "summary.json").read_text(encoding="utf-8")
    )
    assert j695_summary["state_size"] == 175
    assert j695_summary["active_params"] == 36604
    assert j695_summary["checkpoint_sha256"] == summary["digest_sha256"]
    assert (out_dir / "j691_pulse" / "scores.json").is_file()
    assert (out_dir / "panel_summary.json").is_file()
