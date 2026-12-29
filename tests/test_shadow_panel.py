"""Tests for J717-shadow-panel model options in experiments/checkpoint_panel.py."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from experiments import checkpoint_panel as cp
from jepa_play import recurrent

SHADOW_MODELS = ("shadow", "reset", "hold")


def _mock_compact_bundle() -> dict[str, Any]:
    return {
        "h0": jnp.zeros((71,), dtype=jnp.float32),
        "nested": {
            "w": jnp.ones((4, 3), dtype=jnp.float32),
            "inert": jnp.zeros((2,), dtype=jnp.float32),
        },
        "read_map": jnp.zeros((6, 2), dtype=jnp.float32),
    }


def _make_mock_shadow_module(calls: list[dict[str, Any]]):
    mod = types.ModuleType("experiments.shadow_memory")

    def augment(bundle: dict[str, Any]) -> dict[str, Any]:
        h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
        out = dict(bundle)
        out["h0"] = jnp.concatenate(
            [h0, jnp.zeros((32,), dtype=jnp.float32), h0], axis=-1
        )
        calls.append({"fn": "augment", "h0_shape": tuple(int(d) for d in out["h0"].shape)})
        return out

    def step(bundle: dict[str, Any], obs: Any, state: Any, *, arm: str):
        assert arm in SHADOW_MODELS
        assert state.shape[-1] == 174
        calls.append({"fn": "step", "arm": arm, "state_shape": tuple(int(d) for d in state.shape)})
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


def test_shadow_model_constants():
    for model in SHADOW_MODELS:
        assert model in cp.VALID_MODELS
        assert cp.EXPECTED_ACTIVE_PARAMS[model] == 36539
        assert cp.EXPECTED_STATE_WIDTH[model] == 174


@pytest.mark.parametrize("model", SHADOW_MODELS)
def test_load_model_shadow_family_lazy_import_no_gate(
    monkeypatch: pytest.MonkeyPatch, model: str, tmp_path: Path
):
    calls: list[dict[str, Any]] = []
    compact_bundle = _mock_compact_bundle()
    monkeypatch.setitem(
        sys.modules, "experiments.visible_bridge", _make_mock_visible_bridge_module(compact_bundle)
    )
    monkeypatch.setitem(
        sys.modules, "experiments.shadow_memory", _make_mock_shadow_module(calls)
    )

    # Python also caches submodules on the package after earlier tests import them.
    import experiments
    for name in ("visible_bridge", "shadow_memory"):
        monkeypatch.setattr(experiments, name, sys.modules[f"experiments.{name}"], raising=False)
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
    assert args.register is None

    loaded_bundle, step_fn, label = cp._load_model(args)
    assert label == "mock_2902"
    assert loaded_bundle["h0"].shape == (174,)
    assert calls[0] == {"fn": "augment", "h0_shape": (174,)}

    obs = jnp.zeros((64,), dtype=jnp.float32)
    out = step_fn(loaded_bundle, obs, loaded_bundle["h0"])
    assert out.state.shape == (174,)
    assert out.segment_latent.shape == (174,)
    assert any(c.get("fn") == "step" and c.get("arm") == model for c in calls)


@pytest.mark.parametrize("model", SHADOW_MODELS)
def test_load_model_shadow_missing_required_args(model: str, tmp_path: Path):
    parser = cp._build_parser()
    args = parser.parse_args(["--model", model, "--out", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="Missing required arguments"):
        cp._load_model(args)


@pytest.mark.parametrize("model", SHADOW_MODELS)
def test_run_panel_shadow_family_reports_174_and_actual_stored(
    monkeypatch: pytest.MonkeyPatch, model: str, tmp_path: Path
):
    calls: list[dict[str, Any]] = []
    compact_bundle = _mock_compact_bundle()
    mock_shadow = _make_mock_shadow_module(calls)
    monkeypatch.setitem(sys.modules, "experiments.shadow_memory", mock_shadow)

    bundle = mock_shadow.augment(compact_bundle)
    # 174 (h0) + 12 (w) + 2 (inert) + 12 (read_map) = 200
    assert cp.count_stored_entries(bundle) == 200

    step_fn = jax.jit(lambda b, obs, st: mock_shadow.step(b, obs, st, arm=model))
    out_dir = tmp_path / f"panel_{model}"

    summary = cp.run_panel(
        bundle,
        step_fn,
        model=model,
        checkpoint_label=f"mock_{model}",
        out_dir=out_dir,
        seeds=(11,),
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
    assert summary["state_width"] == 174
    assert summary["state_width_expected"] == 174
    assert summary["active_params_expected"] == 36539
    assert summary["stored_entries"] == 200
    assert summary["digest_stable"] is True
    assert summary["promotion"] is False

    j695_summary = json.loads(
        (out_dir / "j695_replay" / "summary.json").read_text(encoding="utf-8")
    )
    assert j695_summary["state_size"] == 174
    assert j695_summary["active_params"] == 36539
    assert j695_summary["checkpoint_sha256"] == summary["digest_sha256"]
    assert (out_dir / "j691_pulse" / "scores.json").is_file()
    assert (out_dir / "panel_summary.json").is_file()
