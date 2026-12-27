"""CPU unit tests for J401-evidence-fit using mocks (no optimizer steps)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import evidence_fit


def _fake_batch(marker: int = 0, n_rows: int = 1536):
    actions = np.zeros((n_rows, 9), dtype=np.int32)
    actions[:, 0] = marker
    return {
        "obs": np.zeros((n_rows, 9, 78), dtype=np.float32),
        "actions": actions,
        "valid": np.ones((n_rows, 9), dtype=bool),
        "reset": np.zeros((n_rows, 9), dtype=bool),
        "keys": np.zeros((n_rows, 7), dtype=np.int32),
    }


def _fake_params(seed: int):
    return {
        "w1": np.full((65, 2), float(seed), dtype=np.float32),
        "b1": np.full((65,), float(seed), dtype=np.float32),
        "h0": np.zeros((2,), dtype=np.float32),
    }


def _fake_fp(params) -> str:
    h = hashlib.sha256()
    for k in sorted(params):
        arr = np.asarray(params[k], dtype=np.float32)
        h.update(k.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _fake_batch_hash(batch) -> str:
    h = hashlib.sha256()
    for k in sorted(batch):
        h.update(k.encode("utf-8"))
        h.update(np.asarray(batch[k]).tobytes())
    return h.hexdigest()


def _install_mocks(monkeypatch):
    compose_batch = _fake_batch(marker=1)
    covered_batch = _fake_batch(marker=2)
    seen_arms = []
    seen_objective_arms = []
    validated_pairs = []

    def _refuse_overwrite(p: Path):
        if p.exists() and any(p.iterdir()):
            raise FileExistsError(f"Refusing to overwrite {p}")

    def _save_npz(path: Path, params):
        np.savez(path, **{k: np.asarray(v, dtype=np.float32) for k, v in params.items()})

    def _load_npz(path: Path):
        with np.load(path) as data:
            return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}

    def _fit_single(*, arm, fit_seed, batch, epochs, batch_size, lr):
        seen_objective_arms.append(arm)
        marker = int(batch["actions"][0, 0])
        init_p = _fake_params(fit_seed)
        final_p = {k: v.copy() for k, v in init_p.items()}
        final_p["h0"] = np.full((2,), 0.25 if marker == 1 else 0.5, dtype=np.float32)
        record = {
            "arm": arm,
            "fit_seed": int(fit_seed),
            "initial_fingerprint": _fake_fp(init_p),
            "final_fingerprint": _fake_fp(final_p),
            "frozen_rows_byte_equal": True,
            "history": [{"epoch": float(e), "loss": 1.0 / (e + 1)} for e in range(epochs)],
        }
        return final_p, record

    def _training_batch(arm: str, seed: int = 400000, n: int = 96):
        seen_arms.append((arm, seed, n))
        return compose_batch if arm == "compose" else covered_batch

    def _validate_pair(c, v):
        validated_pairs.append((c, v))

    fake_chain_fit = SimpleNamespace(
        _refuse_overwrite=_refuse_overwrite,
        batch_hash=_fake_batch_hash,
        _save_params_npz=_save_npz,
        _load_params_npz=_load_npz,
    )
    fake_chain_stability = SimpleNamespace(STABILITY_WEIGHT=1.0)
    fake_chain_stability_fit = SimpleNamespace(_fit_single=_fit_single)
    fake_evidence_batch = SimpleNamespace(
        training_batch=_training_batch,
        validate_pair=_validate_pair,
    )
    fake_read_action = SimpleNamespace(param_fingerprint=_fake_fp)
    fake_memory_fit = SimpleNamespace(
        init_memory_params=lambda seed: _fake_params(seed),
        verify_frozen_rows_byte_equal=lambda init_p, p: np.array_equal(
            init_p["w1"][:64], p["w1"][:64]
        )
        and np.array_equal(init_p["b1"][:64], p["b1"][:64]),
    )

    monkeypatch.setattr(evidence_fit, "_get_chain_fit", lambda: fake_chain_fit)
    monkeypatch.setattr(evidence_fit, "_get_chain_stability", lambda: fake_chain_stability)
    monkeypatch.setattr(evidence_fit, "_get_chain_stability_fit", lambda: fake_chain_stability_fit)
    monkeypatch.setattr(evidence_fit, "_get_evidence_batch", lambda: fake_evidence_batch)
    monkeypatch.setattr(evidence_fit, "_get_read_action", lambda: fake_read_action)
    monkeypatch.setattr(evidence_fit, "_get_memory_fit", lambda: fake_memory_fit)
    return SimpleNamespace(
        compose=compose_batch,
        covered=covered_batch,
        seen_arms=seen_arms,
        seen_objective_arms=seen_objective_arms,
        validated_pairs=validated_pairs,
    )


def test_run_fit_and_load_all_roundtrip(tmp_path: Path, monkeypatch):
    state = _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    manifest = evidence_fit.run_fit(out)

    assert manifest["experiment"] == "J401-evidence-fit"
    assert manifest["arms"] == ["compose", "covered"]
    assert manifest["objective_arm"] == "stable"
    assert manifest["fit_seeds"] == [2901, 2902, 2903]
    assert manifest["train_seed"] == 400000
    assert manifest["train_n"] == 96
    assert manifest["num_train_examples"] == 1536
    assert set(manifest["batch_hashes"].keys()) == {"compose", "covered"}
    assert manifest["batch_hashes"]["compose"] != manifest["batch_hashes"]["covered"]

    assert state.seen_objective_arms == ["stable"] * 6
    assert len(state.validated_pairs) == 1

    loaded = evidence_fit.load_all(out)
    assert sorted(loaded.keys()) == [
        "compose_2901",
        "compose_2902",
        "compose_2903",
        "covered_2901",
        "covered_2902",
        "covered_2903",
    ]
    assert np.allclose(loaded["compose_2901"]["h0"], 0.25)
    assert np.allclose(loaded["covered_2901"]["h0"], 0.5)
    assert len(state.validated_pairs) == 2

    for key, rec in manifest["fits"].items():
        arm = key.split("_", 1)[0]
        assert rec["arm"] == arm
        assert rec["objective_arm"] == "stable"


def test_refuses_overwrite(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    evidence_fit.run_fit(out)
    with pytest.raises(FileExistsError):
        evidence_fit.run_fit(out)


def test_load_all_rejects_tampered_schedule(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    evidence_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["epochs"] = 8
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Training schedule mismatch"):
        evidence_fit.load_all(out)


def test_load_all_rejects_tampered_objective(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    evidence_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["fits"]["compose_2901"]["objective_arm"] = "plain"
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Fit metadata mismatch"):
        evidence_fit.load_all(out)


def test_load_all_rejects_tampered_checkpoint(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    evidence_fit.run_fit(out)
    ckpt = out / "evidence_compose_s2901.npz"
    with np.load(ckpt) as d:
        arrays = {k: d[k].copy() for k in d.files}
    arrays["h0"][0] = 0.99
    np.savez(ckpt, **arrays)
    with pytest.raises(ValueError, match="Final fingerprint mismatch"):
        evidence_fit.load_all(out)


def test_load_all_rejects_missing_key(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    evidence_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    del data["checkpoints"]["compose_2903"]
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="keys mismatch"):
        evidence_fit.load_all(out)


def test_load_all_rejects_nonfinite_history(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    evidence_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["fits"]["covered_2902"]["history"][3]["loss"] = float("nan")
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid epoch history"):
        evidence_fit.load_all(out)


def test_load_all_rejects_mismatched_batch_hash(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    evidence_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["batch_hashes"]["covered"] = "0" * 64
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match recomputed evidence_batch"):
        evidence_fit.load_all(out)
