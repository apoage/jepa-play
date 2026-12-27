"""CPU unit tests for J421-feedback-fit using mocks (no optimizer steps)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import feedback_fit


def _fake_batch(n_rows: int = 12, marker: float = 0.0):
    obs = np.full((n_rows, 12, 78), marker, dtype=np.float32)
    return {
        "obs": obs,
        "actions": np.zeros((n_rows, 12), dtype=np.int32),
        "valid": np.ones((n_rows, 12), dtype=bool),
        "reset": np.zeros((n_rows, 12), dtype=bool),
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


def _install_mocks(monkeypatch):
    batches = {
        "hidden": _fake_batch(12, marker=0.0),
        "feedback": _fake_batch(12, marker=1.0),
    }
    b_hashes = {
        "hidden": "a" * 64,
        "feedback": "b" * 64,
    }
    seen_calls = []

    def _refuse_overwrite(p: Path):
        if p.exists() and any(p.iterdir()):
            raise FileExistsError(f"Refusing to overwrite {p}")

    def _save_npz(path: Path, params):
        np.savez(path, **{k: np.asarray(v, dtype=np.float32) for k, v in params.items()})

    def _load_npz(path: Path):
        with np.load(path) as data:
            return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}

    def _fake_loss(params, obs, actions, valid, reset, keys, *, arm):
        return arm

    def _fit_single(*, arm, fit_seed, batch, epochs, batch_size, lr, loss_fn=None):
        assert loss_fn is not None
        seen_calls.append(
            (arm, fit_seed, float(batch["obs"][0, 0, 0]), loss_fn(None, None, None, None, None, None))
        )
        init_p = _fake_params(fit_seed)
        final_p = {k: v.copy() for k, v in init_p.items()}
        final_p["h0"] = np.full((2,), 0.25 if arm == "hidden" else 0.5, dtype=np.float32)
        record = {
            "arm": arm,
            "fit_seed": int(fit_seed),
            "initial_fingerprint": _fake_fp(init_p),
            "final_fingerprint": _fake_fp(final_p),
            "frozen_rows_byte_equal": True,
            "history": [{"epoch": float(e), "loss": 1.0 / (e + 1)} for e in range(epochs)],
        }
        return final_p, record

    fake_chain_fit = SimpleNamespace(
        _refuse_overwrite=_refuse_overwrite,
        batch_hash=lambda b: b_hashes["hidden"] if float(b["obs"][0, 0, 0]) == 0.0 else b_hashes["feedback"],
        _save_params_npz=_save_npz,
        _load_params_npz=_load_npz,
    )
    fake_chain_stability = SimpleNamespace(STABILITY_WEIGHT=1.0)
    fake_chain_stability_fit = SimpleNamespace(_fit_single=_fit_single)
    fake_feedback_batch = SimpleNamespace(
        training_batch=lambda arm: batches[arm],
    )
    fake_joint_batch = SimpleNamespace(
        loss=_fake_loss,
    )
    fake_read_action = SimpleNamespace(param_fingerprint=_fake_fp)
    fake_memory_fit = SimpleNamespace(
        init_memory_params=lambda seed: _fake_params(seed),
        verify_frozen_rows_byte_equal=lambda init_p, p: np.array_equal(
            init_p["w1"][:64], p["w1"][:64]
        )
        and np.array_equal(init_p["b1"][:64], p["b1"][:64]),
    )

    monkeypatch.setattr(feedback_fit, "_get_chain_fit", lambda: fake_chain_fit)
    monkeypatch.setattr(feedback_fit, "_get_chain_stability", lambda: fake_chain_stability)
    monkeypatch.setattr(feedback_fit, "_get_chain_stability_fit", lambda: fake_chain_stability_fit)
    monkeypatch.setattr(feedback_fit, "_get_feedback_batch", lambda: fake_feedback_batch)
    monkeypatch.setattr(feedback_fit, "_get_joint_batch", lambda: fake_joint_batch)
    monkeypatch.setattr(feedback_fit, "_get_read_action", lambda: fake_read_action)
    monkeypatch.setattr(feedback_fit, "_get_memory_fit", lambda: fake_memory_fit)
    return batches, seen_calls


def test_run_fit_and_load_all_roundtrip(tmp_path: Path, monkeypatch):
    _, seen_calls = _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    manifest = feedback_fit.run_fit(out)

    assert manifest["experiment"] == "J421-feedback-fit"
    assert manifest["arms"] == ["hidden", "feedback"]
    assert manifest["loss_arm"] == "stable"
    assert manifest["fit_seeds"] == [2901, 2902, 2903]
    assert manifest["batch_hashes"] == {"hidden": "a" * 64, "feedback": "b" * 64}
    assert manifest["num_train_examples"] == {"hidden": 12, "feedback": 12}
    assert seen_calls == [
        ("hidden", 2901, 0.0, "stable"),
        ("hidden", 2902, 0.0, "stable"),
        ("hidden", 2903, 0.0, "stable"),
        ("feedback", 2901, 1.0, "stable"),
        ("feedback", 2902, 1.0, "stable"),
        ("feedback", 2903, 1.0, "stable"),
    ]

    loaded = feedback_fit.load_all(out)
    assert sorted(loaded.keys()) == [
        "feedback_2901",
        "feedback_2902",
        "feedback_2903",
        "hidden_2901",
        "hidden_2902",
        "hidden_2903",
    ]
    assert np.allclose(loaded["hidden_2901"]["h0"], 0.25)
    assert np.allclose(loaded["feedback_2901"]["h0"], 0.5)


def test_refuses_overwrite(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    feedback_fit.run_fit(out)
    with pytest.raises(FileExistsError):
        feedback_fit.run_fit(out)


def test_load_all_rejects_tampered_schedule(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    feedback_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["epochs"] = 8
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Training schedule mismatch"):
        feedback_fit.load_all(out)


def test_load_all_rejects_tampered_batch_hash(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    feedback_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["batch_hashes"]["feedback"] = "c" * 64
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match recomputed feedback_batch batch"):
        feedback_fit.load_all(out)


def test_load_all_rejects_tampered_checkpoint(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    feedback_fit.run_fit(out)
    ckpt = out / "feedback_hidden_s2901.npz"
    with np.load(ckpt) as d:
        arrays = {k: d[k].copy() for k in d.files}
    arrays["h0"][0] = 0.99
    np.savez(ckpt, **arrays)
    with pytest.raises(ValueError, match="Final fingerprint mismatch"):
        feedback_fit.load_all(out)


def test_load_all_rejects_missing_key(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    feedback_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    del data["checkpoints"]["hidden_2903"]
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="keys mismatch"):
        feedback_fit.load_all(out)


def test_load_all_rejects_nonfinite_history(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    feedback_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["fits"]["feedback_2902"]["history"][3]["loss"] = float("nan")
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid epoch history"):
        feedback_fit.load_all(out)
