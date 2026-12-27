"""CPU unit tests for J395-revise-fit using mocks (no optimizer steps)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import revise_fit


def _fake_batch(n_rows: int = 12):
    return {
        "obs": np.zeros((n_rows, 9, 78), dtype=np.float32),
        "actions": np.zeros((n_rows, 9), dtype=np.int32),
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


def _install_mocks(monkeypatch):
    batch = _fake_batch()
    b_hash = "a" * 64

    def _refuse_overwrite(p: Path):
        if p.exists() and any(p.iterdir()):
            raise FileExistsError(f"Refusing to overwrite {p}")

    def _save_npz(path: Path, params):
        np.savez(path, **{k: np.asarray(v, dtype=np.float32) for k, v in params.items()})

    def _load_npz(path: Path):
        with np.load(path) as data:
            return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}

    def _fit_single(*, arm, fit_seed, batch, epochs, batch_size, lr):
        init_p = _fake_params(fit_seed)
        final_p = {k: v.copy() for k, v in init_p.items()}
        final_p["h0"] = np.full((2,), 0.25 if arm == "plain" else 0.5, dtype=np.float32)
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
        batch_hash=lambda b: b_hash,
        _save_params_npz=_save_npz,
        _load_params_npz=_load_npz,
    )
    fake_chain_stability = SimpleNamespace(STABILITY_WEIGHT=1.0)
    fake_chain_stability_fit = SimpleNamespace(_fit_single=_fit_single)
    fake_revise_world = SimpleNamespace(training_batch=lambda seed, n: batch)
    fake_read_action = SimpleNamespace(param_fingerprint=_fake_fp)
    fake_memory_fit = SimpleNamespace(
        init_memory_params=lambda seed: _fake_params(seed),
        verify_frozen_rows_byte_equal=lambda init_p, p: np.array_equal(
            init_p["w1"][:64], p["w1"][:64]
        )
        and np.array_equal(init_p["b1"][:64], p["b1"][:64]),
    )

    monkeypatch.setattr(revise_fit, "_get_chain_fit", lambda: fake_chain_fit)
    monkeypatch.setattr(revise_fit, "_get_chain_stability", lambda: fake_chain_stability)
    monkeypatch.setattr(revise_fit, "_get_chain_stability_fit", lambda: fake_chain_stability_fit)
    monkeypatch.setattr(revise_fit, "_get_revise_world", lambda: fake_revise_world)
    monkeypatch.setattr(revise_fit, "_get_read_action", lambda: fake_read_action)
    monkeypatch.setattr(revise_fit, "_get_memory_fit", lambda: fake_memory_fit)
    return batch


def test_run_fit_and_load_all_roundtrip(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    manifest = revise_fit.run_fit(out)

    assert manifest["experiment"] == "J395-revise-fit"
    assert manifest["arms"] == ["plain", "stable"]
    assert manifest["fit_seeds"] == [2901, 2902, 2903]
    assert manifest["train_seed"] == 394000
    assert manifest["train_n"] == 128

    loaded = revise_fit.load_all(out)
    assert sorted(loaded.keys()) == [
        "plain_2901",
        "plain_2902",
        "plain_2903",
        "stable_2901",
        "stable_2902",
        "stable_2903",
    ]
    assert np.allclose(loaded["plain_2901"]["h0"], 0.25)
    assert np.allclose(loaded["stable_2901"]["h0"], 0.5)


def test_refuses_overwrite(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    revise_fit.run_fit(out)
    with pytest.raises(FileExistsError):
        revise_fit.run_fit(out)


def test_load_all_rejects_tampered_schedule(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    revise_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["epochs"] = 8
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Training schedule mismatch"):
        revise_fit.load_all(out)


def test_load_all_rejects_tampered_checkpoint(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    revise_fit.run_fit(out)
    ckpt = out / "revise_plain_s2901.npz"
    with np.load(ckpt) as d:
        arrays = {k: d[k].copy() for k in d.files}
    arrays["h0"][0] = 0.99
    np.savez(ckpt, **arrays)
    with pytest.raises(ValueError, match="Final fingerprint mismatch"):
        revise_fit.load_all(out)


def test_load_all_rejects_missing_key(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    revise_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    del data["checkpoints"]["plain_2903"]
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="keys mismatch"):
        revise_fit.load_all(out)


def test_load_all_rejects_nonfinite_history(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    revise_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["fits"]["stable_2902"]["history"][3]["loss"] = float("nan")
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid epoch history"):
        revise_fit.load_all(out)


def test_dev_revision_loss_alignment():
    from experiments import chain_fit, chain_stability, memory_fit, revise_world
    batch = revise_world.training_batch(seed=1402, n=2)
    chain_fit.validate_batch(batch)
    mask = np.asarray(chain_stability.selection_mask(batch["keys"], batch["valid"]))
    assert mask.sum() == 12
    np.testing.assert_array_equal(mask[:, 3], batch["keys"][:, 1] == 2)
    assert not batch["reset"].any()
    params = memory_fit.init_memory_params(2901)
    args = [batch[k] for k in ("obs", "actions", "valid", "reset", "keys")]
    plain, stable = [float(chain_stability.loss(params, *args, arm=a))
                     for a in ("plain", "stable")]
    assert np.isfinite(stable) and stable > plain > 0
