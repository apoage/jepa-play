"""Mock unit tests for experiments.read_fit (J589-read-fit)."""

from __future__ import annotations

import json
import sys
import experiments
import types
from pathlib import Path
from typing import Any, Dict, Mapping

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import read_fit, vector_batch


def _make_fake_base_params(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "h0": jnp.zeros((64,), dtype=jnp.float32),
        "write_w": jnp.asarray(rng.normal(size=(32,)), dtype=jnp.float32),
        "write_b": jnp.zeros((1,), dtype=jnp.float32),
    }


class _FakeStepOut:
    def __init__(self, state: Any, logits: Any) -> None:
        self.state = state
        self.logits = logits


def _install_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fit_dir: Path,
    use_load_fit_policies: bool = False,
) -> Dict[str, Any]:
    calls: Dict[str, Any] = {
        "load_policy": [],
        "load_fit_policies": [],
        "validate": 0,
        "step_arms": [],
        "feature_arms": [],
    }

    fake_read_cell = types.ModuleType("experiments.read_cell")

    def _init(base: Mapping[str, Any]) -> Dict[str, Any]:
        out = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in base.items()}
        out["read_map"] = jnp.zeros((7, 33), dtype=jnp.float32)
        return out

    def _validate(params: Mapping[str, Any]) -> None:
        calls["validate"] += 1
        assert "read_map" in params
        assert tuple(params["read_map"].shape) == (7, 33)
        assert params["read_map"].dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(params["read_map"])))

    def _features(state: Any, obs: Any, *, arm: str = "normal") -> Any:
        calls["feature_arms"].append(arm)
        b = obs.shape[0]
        feat = jnp.zeros((b, 33), dtype=jnp.float32)
        sign = 1.0 if arm == "normal" else -1.0
        feat = feat.at[:, 0].set(sign * obs[:, 0])
        feat = feat.at[:, 1:].set(state[:, :32] * 0.1)
        return feat

    def _step(params: Mapping[str, Any], obs: Any, state: Any, *, arm: str = "normal") -> _FakeStepOut:
        calls["step_arms"].append(arm)
        next_state = state + obs[:, :1] * 0.01
        b = obs.shape[0]
        base_logits = jnp.zeros((b, 7), dtype=jnp.float32)
        feat = _features(next_state, obs, arm=arm)
        logits = base_logits + feat @ params["read_map"].T
        return _FakeStepOut(state=next_state, logits=logits)

    fake_read_cell.init = _init  # type: ignore[attr-defined]
    fake_read_cell.validate = _validate  # type: ignore[attr-defined]
    fake_read_cell.features = _features  # type: ignore[attr-defined]
    fake_read_cell.step = _step  # type: ignore[attr-defined]

    fake_write_live = types.ModuleType("experiments.write_live")

    def _load_policy(path: Path) -> Dict[str, Any]:
        calls["load_policy"].append(Path(path))
        idx = int(Path(path).stem.split("_")[-1])
        return _make_fake_base_params(idx - 2890)

    def _load_fit_policies(path: Path, *, kind: str, expected_names: Any) -> Dict[str, Dict[str, Any]]:
        calls["load_fit_policies"].append((Path(path), kind, list(expected_names)))
        return {name: _make_fake_base_params(int(name.split("_")[-1]) - 2890) for name in expected_names}

    fake_write_live.load_policy = _load_policy  # type: ignore[attr-defined]
    fake_write_live.load_fit_policies = _load_fit_policies  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "experiments.read_cell", fake_read_cell)
    monkeypatch.setattr(experiments, "read_cell", fake_read_cell, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.write_live", fake_write_live)
    monkeypatch.setattr(experiments, "write_live", fake_write_live, raising=False)

    if not use_load_fit_policies:
        fit_dir.mkdir(parents=True, exist_ok=True)
        for name in read_fit.EXPECTED_POLICIES:
            (fit_dir / f"{name}.npz").write_bytes(b"mock")

    return calls


def test_run_fit_writes_outputs_and_metrics_with_real_vector_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit_dir = tmp_path / "src" / "normal"
    out_dir = tmp_path / "out"
    calls = _install_mocks(monkeypatch, fit_dir=fit_dir)

    metrics = read_fit.run_fit(
        fit_dir,
        out_dir=out_dir,
        seeds=[11],
        steps=4,
        log_steps=(0, 2, 4),
    )

    assert metrics["experiment_id"] == "J589-read-fit"
    assert metrics["delays"] == list(vector_batch.DELAYS)
    assert metrics["steps"] == 4
    assert metrics["learning_rate"] == pytest.approx(0.05)
    assert len(calls["load_policy"]) == 3
    assert set(calls["feature_arms"]) == {"normal", "shuffled"}

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.is_file()
    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["batch_hash"] == metrics["batch_hash"]

    for arm in read_fit.TRAIN_ARMS:
        for name in read_fit.EXPECTED_POLICIES:
            ckpt = out_dir / arm / f"{name}.npz"
            assert ckpt.is_file()
            with np.load(ckpt, allow_pickle=False) as data:
                assert "read_map" in data.files
                assert data["read_map"].shape == (7, 33)
                assert data["read_map"].dtype == np.float32
                assert np.all(np.isfinite(data["read_map"]))
            hist = saved_metrics["arms"][arm][name]
            assert set(hist.keys()) == {"0", "2", "4"}
            assert np.isfinite(hist["4"]["loss"])


def test_run_fit_refuses_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fit_dir = tmp_path / "src" / "normal"
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)
    (out_dir / "existing.txt").write_text("keep", encoding="utf-8")
    _install_mocks(monkeypatch, fit_dir=fit_dir)

    with pytest.raises(FileExistsError):
        read_fit.run_fit(fit_dir, out_dir=out_dir, seeds=[11], steps=1)


def test_run_fit_falls_back_to_load_fit_policies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit_dir = tmp_path / "src_root"
    out_dir = tmp_path / "out"
    calls = _install_mocks(monkeypatch, fit_dir=fit_dir, use_load_fit_policies=True)

    read_fit.run_fit(
        fit_dir,
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        arms=("normal",),
        seeds=[11],
        steps=1,
        log_steps=(0, 1),
    )

    assert len(calls["load_fit_policies"]) == 1
    assert calls["load_fit_policies"][0][1] == "normal"
