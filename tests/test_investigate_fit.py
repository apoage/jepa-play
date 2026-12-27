"""Unit tests for J480-investigate-fit using mocks (no training or real data)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from experiments import investigate_fit


def _fake_batch(rows: int = 3968, t_steps: int = 13) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "obs": rng.normal(size=(rows, t_steps, 4)).astype(np.float32),
        "keys": np.zeros((rows, 7), dtype=np.int32),
    }


def _hash_batch(batch: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(batch.keys()):
        h.update(k.encode("utf-8"))
        h.update(np.asarray(batch[k]).tobytes())
    return h.hexdigest()


def _wire_mocks(monkeypatch, batch: dict[str, np.ndarray], *, existing_dir: bool = False):
    b_hash = _hash_batch(batch)

    chain_fit = SimpleNamespace(
        _refuse_overwrite=MagicMock(
            side_effect=FileExistsError("exists") if existing_dir else None
        ),
        batch_hash=MagicMock(side_effect=_hash_batch),
    )
    chain_stability = SimpleNamespace(STABILITY_WEIGHT=1.0)
    investigate_batch = SimpleNamespace(
        training_batch=MagicMock(return_value=batch),
    )

    def _fake_run_fit(out_dir, arm, *, batch=None, fit_seeds, epochs, batch_size, lr, identity):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "experiment": "J444-combination-fit",
            "frozen": True,
            "arm": arm,
            "checkpoint_arm": "rotated",
            "loss_arm": "stable",
            "identity": identity,
            "fit_seeds": list(fit_seeds),
            "num_train_examples": int(batch["obs"].shape[0]),
            "batch_hash": _hash_batch(batch),
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "rng_offset": 10000,
            "h0_clip": [-1.0, 1.0],
            "matmul_precision": "highest",
            "stability_weight": 1.0,
            "total_params": 15727,
            "frozen_params": 7104,
            "trainable_params": 8623,
            "checkpoints": {},
            "fits": {},
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    combination_fit = SimpleNamespace(
        run_fit=MagicMock(side_effect=_fake_run_fit),
        _validate_manifest_header=MagicMock(),
        _load_checkpoints=MagicMock(return_value={"rotated_2901": {"w": np.zeros(1)}}),
    )

    monkeypatch.setattr(investigate_fit, "_get_chain_fit", lambda: chain_fit)
    monkeypatch.setattr(investigate_fit, "_get_chain_stability", lambda: chain_stability)
    monkeypatch.setattr(investigate_fit, "_get_investigate_batch", lambda: investigate_batch)
    monkeypatch.setattr(investigate_fit, "_get_combination_fit", lambda: combination_fit)
    return chain_fit, investigate_batch, combination_fit, b_hash


def test_run_fit_writes_sidecar_and_delegates(tmp_path: Path, monkeypatch):
    batch = _fake_batch()
    chain_fit, investigate_batch, combination_fit, b_hash = _wire_mocks(monkeypatch, batch)

    out_dir = tmp_path / "fit_out"
    sidecar = investigate_fit.run_fit(out_dir)

    chain_fit._refuse_overwrite.assert_called_once_with(out_dir)
    investigate_batch.training_batch.assert_called_once_with(seed=479000, n=48)
    combination_fit.run_fit.assert_called_once()
    args, kwargs = combination_fit.run_fit.call_args
    assert args == (out_dir, "mixed")
    assert kwargs["batch"] is batch
    assert tuple(kwargs["fit_seeds"]) == (2901, 2902, 2903)
    assert kwargs["epochs"] == 16
    assert kwargs["batch_size"] == 64
    assert kwargs["lr"] == 0.003
    assert kwargs["identity"] is False

    sidecar_path = out_dir / investigate_fit.SIDECAR_FILENAME
    assert sidecar_path.is_file()
    saved = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert saved == sidecar
    assert saved["experiment"] == "J480-investigate-fit"
    assert saved["curriculum"] == "investigate"
    assert saved["batch_hash"] == b_hash
    assert saved["manifest_batch_hash"] == b_hash
    assert saved["num_train_examples"] == 3968
    assert saved["time_steps"] == 13


def test_run_fit_refuses_overwrite(tmp_path: Path, monkeypatch):
    batch = _fake_batch()
    _wire_mocks(monkeypatch, batch, existing_dir=True)
    with pytest.raises(FileExistsError):
        investigate_fit.run_fit(tmp_path / "existing")


def test_load_all_validates_and_loads(tmp_path: Path, monkeypatch):
    batch = _fake_batch()
    _, _, combination_fit, _ = _wire_mocks(monkeypatch, batch)

    out_dir = tmp_path / "fit_ok"
    investigate_fit.run_fit(out_dir)

    loaded = investigate_fit.load_all(out_dir)
    assert "rotated_2901" in loaded
    combination_fit._validate_manifest_header.assert_called_once()
    combination_fit._load_checkpoints.assert_called_once()


def test_load_all_missing_sidecar(tmp_path: Path, monkeypatch):
    batch = _fake_batch()
    _wire_mocks(monkeypatch, batch)
    with pytest.raises(FileNotFoundError, match="Missing sidecar"):
        investigate_fit.load_all(tmp_path / "missing")


def test_load_all_rejects_bad_schedule(tmp_path: Path, monkeypatch):
    batch = _fake_batch()
    _wire_mocks(monkeypatch, batch)

    out_dir = tmp_path / "fit_bad_sched"
    investigate_fit.run_fit(out_dir)
    sidecar_path = out_dir / investigate_fit.SIDECAR_FILENAME
    data = json.loads(sidecar_path.read_text(encoding="utf-8"))
    data["epochs"] = 8
    sidecar_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="schedule mismatch"):
        investigate_fit.load_all(out_dir)


def test_load_all_rejects_hash_mismatch(tmp_path: Path, monkeypatch):
    batch = _fake_batch()
    _wire_mocks(monkeypatch, batch)

    out_dir = tmp_path / "fit_bad_hash"
    investigate_fit.run_fit(out_dir)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["batch_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Manifest batch_hash does not match sidecar"):
        investigate_fit.load_all(out_dir)


def test_cli_invokes_run_fit(tmp_path: Path, monkeypatch):
    called = {}
    monkeypatch.setattr(
        investigate_fit, "run_fit", lambda out: called.setdefault("out", out)
    )
    target = tmp_path / "cli_out"
    rc = investigate_fit.main(["--out", str(target)])
    assert rc == 0
    assert called["out"] == target
