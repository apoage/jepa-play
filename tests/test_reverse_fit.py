"""CPU-only mock tests for J501-reverse-fit (experiments/reverse_fit.py)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

from experiments import reverse_fit

FAKE_HASH = hashlib.sha256(b"reverse-batch-mock").hexdigest()


def _make_batch(rows: int = 3968, time_steps: int = 13) -> Dict[str, np.ndarray]:
    return {"obs": np.zeros((rows, time_steps, 4), dtype=np.float32)}


def _install_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    batch: Dict[str, np.ndarray] | None = None,
    batch_hash: str = FAKE_HASH,
    captured: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    fake_batch = _make_batch() if batch is None else batch
    state: Dict[str, Any] = {} if captured is None else captured

    def _refuse_overwrite(out_dir: Path) -> None:
        out_dir = Path(out_dir)
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite {out_dir}")

    def _fake_batch_hash(b: Any) -> str:
        return batch_hash

    def _fake_run_fit(out_dir: Path, arm: str, **kwargs: Any) -> Dict[str, Any]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        state["run_fit_call"] = {"out_dir": out_dir, "arm": arm, **kwargs}
        manifest = {
            "experiment": reverse_fit.BASE_EXPERIMENT_ID,
            "frozen": True,
            "arm": arm,
            "checkpoint_arm": reverse_fit.CHECKPOINT_ARM,
            "loss_arm": reverse_fit.LOSS_ARM,
            "identity": kwargs.get("identity", reverse_fit.DEFAULT_IDENTITY),
            "fit_seeds": [int(s) for s in kwargs.get("fit_seeds", reverse_fit.FIT_SEEDS)],
            "num_train_examples": int(kwargs["batch"]["obs"].shape[0]),
            "batch_hash": batch_hash,
            "epochs": int(kwargs.get("epochs", reverse_fit.DEFAULT_EPOCHS)),
            "batch_size": int(kwargs.get("batch_size", reverse_fit.DEFAULT_BATCH_SIZE)),
            "lr": float(kwargs.get("lr", reverse_fit.DEFAULT_LR)),
            "rng_offset": reverse_fit.DEFAULT_RNG_OFFSET,
            "h0_clip": list(reverse_fit.H0_CLIP),
            "matmul_precision": "highest",
            "stability_weight": 1.0,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest

    def _fake_validate_header(manifest: Dict[str, Any], arm: str) -> None:
        state["validated_header"] = {"arm": arm, "experiment": manifest.get("experiment")}
        if manifest.get("arm") != arm:
            raise ValueError("Arm mismatch")

    def _fake_load_checkpoints(root: Path, arm: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
        state["load_checkpoints_call"] = {"root": Path(root), "arm": arm}
        return {f"{reverse_fit.CHECKPOINT_ARM}_{s}": {"ok": True} for s in reverse_fit.FIT_SEEDS}

    monkeypatch.setattr(
        reverse_fit,
        "_get_reverse_batch",
        lambda: SimpleNamespace(training_batch=lambda: fake_batch),
    )
    monkeypatch.setattr(
        reverse_fit,
        "_get_chain_fit",
        lambda: SimpleNamespace(
            _refuse_overwrite=_refuse_overwrite,
            batch_hash=_fake_batch_hash,
        ),
    )
    monkeypatch.setattr(
        reverse_fit,
        "_get_chain_stability",
        lambda: SimpleNamespace(STABILITY_WEIGHT=1.0),
    )
    monkeypatch.setattr(
        reverse_fit,
        "_get_combination_fit",
        lambda: SimpleNamespace(
            run_fit=_fake_run_fit,
            _validate_manifest_header=_fake_validate_header,
            _load_checkpoints=_fake_load_checkpoints,
        ),
    )
    return state


def test_run_fit_writes_sidecar_and_delegates_mixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _install_mocks(monkeypatch)
    out_dir = tmp_path / "reverse_run"

    sidecar = reverse_fit.run_fit(out_dir)

    assert state["run_fit_call"]["arm"] == "mixed"
    assert state["run_fit_call"]["epochs"] == 16
    assert state["run_fit_call"]["batch_size"] == 64
    assert state["run_fit_call"]["lr"] == 0.003
    assert state["run_fit_call"]["identity"] is False
    assert list(state["run_fit_call"]["fit_seeds"]) == [2901, 2902, 2903]

    sidecar_path = out_dir / reverse_fit.SIDECAR_FILENAME
    assert sidecar_path.is_file()
    disk = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert disk == sidecar
    assert disk["experiment"] == "J501-reverse-fit"
    assert disk["curriculum"] == "reverse"
    assert disk["base_arm"] == "mixed"
    assert disk["batch_source"] == "experiments.reverse_batch.training_batch"
    assert disk["canonical_seeds"] == reverse_fit.CANONICAL_SEEDS
    assert disk["num_train_examples"] == 3968
    assert disk["time_steps"] == 13
    assert disk["batch_hash"] == FAKE_HASH
    assert disk["manifest_batch_hash"] == FAKE_HASH


def test_run_fit_refuses_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch)
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")

    with pytest.raises(FileExistsError):
        reverse_fit.run_fit(out_dir)


def test_load_all_validates_and_delegates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _install_mocks(monkeypatch)
    out_dir = tmp_path / "reverse_load"
    reverse_fit.run_fit(out_dir)

    loaded = reverse_fit.load_all(out_dir)

    assert set(loaded.keys()) == {"rotated_2901", "rotated_2902", "rotated_2903"}
    assert state["validated_header"] == {"arm": "mixed", "experiment": "J444-combination-fit"}
    assert state["load_checkpoints_call"] == {"root": out_dir, "arm": "mixed"}


def test_load_all_rejects_batch_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_mocks(monkeypatch, batch_hash=FAKE_HASH)
    out_dir = tmp_path / "reverse_bad_hash"
    reverse_fit.run_fit(out_dir)

    other_hash = hashlib.sha256(b"different").hexdigest()
    _install_mocks(monkeypatch, batch_hash=other_hash)
    with pytest.raises(ValueError, match="recomputed reverse_batch"):
        reverse_fit.load_all(out_dir)


@pytest.mark.parametrize("bad_curriculum", ["investigate", "unified"])
def test_load_all_rejects_j480_j492_curriculum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_curriculum: str
) -> None:
    _install_mocks(monkeypatch)
    out_dir = tmp_path / f"reverse_bad_{bad_curriculum}"
    reverse_fit.run_fit(out_dir)

    sidecar_path = out_dir / reverse_fit.SIDECAR_FILENAME
    data = json.loads(sidecar_path.read_text(encoding="utf-8"))
    data["curriculum"] = bad_curriculum
    sidecar_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Curriculum mismatch"):
        reverse_fit.load_all(out_dir)


def test_cli_invokes_run_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _install_mocks(monkeypatch)
    out_dir = tmp_path / "cli_out"
    rc = reverse_fit.main(["--out", str(out_dir)])
    assert rc == 0
    assert state["run_fit_call"]["out_dir"] == out_dir
    assert (out_dir / reverse_fit.SIDECAR_FILENAME).is_file()
