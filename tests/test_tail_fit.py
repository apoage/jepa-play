"""Unit tests for experiments.tail_fit using mocked fit and loader dependencies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import tail_fit


def _fake_batch(curriculum: str, rows: int = tail_fit.EXPECTED_ROWS) -> dict:
    seed = 1402 if curriculum == "probe" else 1403
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.standard_normal((rows, 1, 2)).astype(np.float32),
        "actions": np.zeros((rows, 1), dtype=np.int32),
        "valid": np.ones((rows, 1), dtype=bool),
        "reset": np.zeros((rows, 1), dtype=bool),
        "keys": np.zeros((rows, 7), dtype=np.int32),
    }


def _fake_hash(batch: dict) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(batch["obs"]).tobytes())
    return h.hexdigest()


def _install_mocks(monkeypatch, *, rows: int = tail_fit.EXPECTED_ROWS):
    calls: dict = {"run_fit": [], "load_all": [], "training_batch": []}
    batches = {
        "probe": _fake_batch("probe", rows=rows),
        "stop": _fake_batch("stop", rows=rows),
    }

    def training_batch(curriculum: str):
        calls["training_batch"].append(curriculum)
        return batches[curriculum]

    def run_fit(out_dir: Path, arm: str, *, batch=None):
        calls["run_fit"].append((Path(out_dir), arm, batch))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "experiment": "J444-combination-fit",
            "arm": arm,
            "num_train_examples": int(batch["obs"].shape[0]),
            "batch_hash": _fake_hash(batch),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def load_all(root: Path, arm: str, manifest):
        calls["load_all"].append((Path(root), arm))
        return {"rotated_2901": {"w": 1}}

    monkeypatch.setattr(tail_fit, "_get_tail_batch", lambda: SimpleNamespace(training_batch=training_batch))
    monkeypatch.setattr(
        tail_fit,
        "_get_combination_fit",
        lambda: SimpleNamespace(run_fit=run_fit, _load_checkpoints=load_all),
    )
    monkeypatch.setattr(tail_fit, "_get_chain_fit", lambda: SimpleNamespace(batch_hash=_fake_hash))
    return calls, batches


@pytest.mark.parametrize("curriculum", ["probe", "stop"])
def test_run_fit_writes_sidecar_and_delegates_to_mixed(tmp_path: Path, monkeypatch, curriculum: str):
    calls, batches = _install_mocks(monkeypatch)
    out = tmp_path / curriculum

    manifest = tail_fit.run_fit(out, curriculum)

    assert calls["training_batch"] == [curriculum]
    assert len(calls["run_fit"]) == 1
    assert calls["run_fit"][0][0] == out
    assert calls["run_fit"][0][1] == "mixed"
    assert calls["run_fit"][0][2] is batches[curriculum]
    assert manifest["num_train_examples"] == tail_fit.EXPECTED_ROWS

    sidecar = json.loads((out / "curriculum.json").read_text(encoding="utf-8"))
    assert sidecar == {
        "experiment": "J457-tail-fit",
        "curriculum": curriculum,
        "base_arm": "mixed",
        "training_seed": 456000,
        "num_train_examples": 3968,
        "batch_hash": manifest["batch_hash"],
    }


def test_load_all_validates_sidecar_and_delegates(tmp_path: Path, monkeypatch):
    calls, _ = _install_mocks(monkeypatch)
    out = tmp_path / "probe"
    tail_fit.run_fit(out, "probe")

    loaded = tail_fit.load_all(out, "probe")
    assert loaded == {"rotated_2901": {"w": 1}}
    assert calls["load_all"] == [(out, "mixed")]


def test_load_all_rejects_mismatched_curriculum(tmp_path: Path, monkeypatch):
    calls, _ = _install_mocks(monkeypatch)
    out = tmp_path / "probe"
    tail_fit.run_fit(out, "probe")

    with pytest.raises(ValueError, match="Curriculum mismatch"):
        tail_fit.load_all(out, "stop")
    assert calls["load_all"] == []


def test_load_all_rejects_corrupted_sidecar_seed(tmp_path: Path, monkeypatch):
    calls, _ = _install_mocks(monkeypatch)
    out = tmp_path / "probe"
    tail_fit.run_fit(out, "probe")

    sidecar_path = out / "curriculum.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["training_seed"] = 999
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")

    with pytest.raises(ValueError, match="Training seed mismatch"):
        tail_fit.load_all(out, "probe")
    assert calls["load_all"] == []


def test_load_all_rejects_manifest_hash_mismatch(tmp_path: Path, monkeypatch):
    calls, _ = _install_mocks(monkeypatch)
    out = tmp_path / "probe"
    tail_fit.run_fit(out, "probe")

    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["batch_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="batch_hash does not match"):
        tail_fit.load_all(out, "probe")
    assert calls["load_all"] == []


def test_load_all_missing_sidecar(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    with pytest.raises(FileNotFoundError, match="curriculum.json"):
        tail_fit.load_all(tmp_path / "missing", "probe")


def test_run_fit_rejects_wrong_row_count(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch, rows=10)
    with pytest.raises(ValueError, match="Expected 3968 training rows"):
        tail_fit.run_fit(tmp_path / "bad", "probe")


def test_cli_invokes_run_fit(tmp_path: Path, monkeypatch):
    calls, _ = _install_mocks(monkeypatch)
    out = tmp_path / "cli_stop"
    rc = tail_fit.main(["--curriculum", "stop", "--out", str(out)])
    assert rc == 0
    assert calls["training_batch"] == ["stop"]
    assert (out / "curriculum.json").is_file()
