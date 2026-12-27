"""CPU unit tests for J425-coordinate-fit using mocks (no optimizer steps)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import coordinate_fit


def _fake_batch(n_rows: int = 12, marker: float = 1.0):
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


def _batch_hash(b) -> str:
    h = hashlib.sha256()
    for k in sorted(b):
        arr = np.asarray(b[k])
        h.update(k.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _install_mocks(monkeypatch):
    base_batch = _fake_batch(12, marker=1.0)
    seen_calls = []
    seen_transforms = []

    def _refuse_overwrite(p: Path):
        if p.exists() and any(p.iterdir()):
            raise FileExistsError(f"Refusing to overwrite {p}")

    def _save_npz(path: Path, params):
        np.savez(path, **{k: np.asarray(v, dtype=np.float32) for k, v in params.items()})

    def _load_npz(path: Path):
        with np.load(path) as data:
            return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}

    def _fake_transform(batch, epoch, *, identity=False):
        seen_transforms.append((int(epoch), bool(identity)))
        out = {k: np.array(v, copy=True) for k, v in batch.items()}
        if not identity:
            out["obs"] = out["obs"] + float(epoch + 1)
        return out

    def _fake_loss(params, obs, actions, valid, reset, keys, *, arm):
        return arm

    def _fit_single(*, fit_seed, batch, epochs, batch_size, lr, identity=False, loss_fn=None):
        assert loss_fn is not None
        seen_calls.append(
            (
                fit_seed,
                float(batch["obs"][0, 0, 0]),
                int(epochs),
                int(batch_size),
                float(lr),
                bool(identity),
                loss_fn(None, None, None, None, None, None),
            )
        )
        init_p = _fake_params(fit_seed)
        final_p = {k: v.copy() for k, v in init_p.items()}
        final_p["h0"] = np.full((2,), 0.5, dtype=np.float32)
        record = {
            "arm": "rotated",
            "fit_seed": int(fit_seed),
            "initial_fingerprint": _fake_fp(init_p),
            "final_fingerprint": _fake_fp(final_p),
            "frozen_rows_byte_equal": True,
            "history": [{"epoch": float(e), "loss": 1.0 / (e + 1)} for e in range(epochs)],
        }
        return final_p, record

    fake_chain_fit = SimpleNamespace(
        _refuse_overwrite=_refuse_overwrite,
        batch_hash=_batch_hash,
        _save_params_npz=_save_npz,
        _load_params_npz=_load_npz,
    )
    fake_chain_stability = SimpleNamespace(STABILITY_WEIGHT=1.0)
    fake_feedback_batch = SimpleNamespace(
        training_batch=lambda arm: base_batch if arm == "feedback" else None,
    )
    fake_coordinate_view = SimpleNamespace(transform=_fake_transform)
    fake_joint_batch = SimpleNamespace(loss=_fake_loss)
    fake_read_action = SimpleNamespace(param_fingerprint=_fake_fp)
    fake_memory_fit = SimpleNamespace(
        init_memory_params=lambda seed: _fake_params(seed),
        verify_frozen_rows_byte_equal=lambda init_p, p: np.array_equal(
            init_p["w1"][:64], p["w1"][:64]
        )
        and np.array_equal(init_p["b1"][:64], p["b1"][:64]),
    )

    monkeypatch.setattr(coordinate_fit, "_get_chain_fit", lambda: fake_chain_fit)
    monkeypatch.setattr(coordinate_fit, "_get_chain_stability", lambda: fake_chain_stability)
    monkeypatch.setattr(coordinate_fit, "_get_feedback_batch", lambda: fake_feedback_batch)
    monkeypatch.setattr(coordinate_fit, "_get_coordinate_view", lambda: fake_coordinate_view)
    monkeypatch.setattr(coordinate_fit, "_get_joint_batch", lambda: fake_joint_batch)
    monkeypatch.setattr(coordinate_fit, "_get_read_action", lambda: fake_read_action)
    monkeypatch.setattr(coordinate_fit, "_get_memory_fit", lambda: fake_memory_fit)
    monkeypatch.setattr(coordinate_fit, "_fit_single", _fit_single)
    return base_batch, seen_calls, seen_transforms


def test_run_fit_and_load_all_roundtrip(tmp_path: Path, monkeypatch):
    base_batch, seen_calls, seen_transforms = _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    manifest = coordinate_fit.run_fit(out)

    assert manifest["experiment"] == "J425-coordinate-fit"
    assert manifest["arm"] == "rotated"
    assert manifest["source_arm"] == "feedback"
    assert manifest["loss_arm"] == "stable"
    assert manifest["identity"] is False
    assert manifest["fit_seeds"] == [2901, 2902, 2903]
    assert manifest["num_train_examples"] == 12
    assert manifest["batch_hash"] == _batch_hash(base_batch)
    assert len(manifest["epoch_batch_hashes"]) == coordinate_fit.DEFAULT_EPOCHS
    assert seen_calls == [
        (2901, 1.0, 16, 64, 0.003, False, "stable"),
        (2902, 1.0, 16, 64, 0.003, False, "stable"),
        (2903, 1.0, 16, 64, 0.003, False, "stable"),
    ]
    assert len(seen_transforms) == 16
    assert seen_transforms[0] == (0, False)
    assert seen_transforms[-1] == (15, False)

    loaded = coordinate_fit.load_all(out)
    assert sorted(loaded.keys()) == [
        "rotated_2901",
        "rotated_2902",
        "rotated_2903",
    ]
    assert np.allclose(loaded["rotated_2901"]["h0"], 0.5)


def test_refuses_overwrite(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    coordinate_fit.run_fit(out)
    with pytest.raises(FileExistsError):
        coordinate_fit.run_fit(out)


def test_load_all_rejects_tampered_schedule(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    coordinate_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["epochs"] = 8
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Training schedule mismatch"):
        coordinate_fit.load_all(out)


def test_load_all_rejects_tampered_epoch_hash(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    coordinate_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["epoch_batch_hashes"][3] = "f" * 64
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Epoch 3 batch hash does not match"):
        coordinate_fit.load_all(out)


def test_load_all_rejects_tampered_checkpoint(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    coordinate_fit.run_fit(out)
    ckpt = out / "coordinate_rotated_s2901.npz"
    with np.load(ckpt) as d:
        arrays = {k: d[k].copy() for k in d.files}
    arrays["h0"][0] = 0.99
    np.savez(ckpt, **arrays)
    with pytest.raises(ValueError, match="Final fingerprint mismatch"):
        coordinate_fit.load_all(out)


def test_load_all_rejects_missing_key(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    coordinate_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    del data["checkpoints"]["rotated_2903"]
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="keys mismatch"):
        coordinate_fit.load_all(out)


def test_load_all_rejects_nonfinite_history(tmp_path: Path, monkeypatch):
    _install_mocks(monkeypatch)
    out = tmp_path / "fits"
    coordinate_fit.run_fit(out)
    mp = out / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    data["fits"]["rotated_2902"]["history"][3]["loss"] = float("nan")
    mp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid epoch history"):
        coordinate_fit.load_all(out)
