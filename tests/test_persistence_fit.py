"""Unit tests for J465-persistence-fit using mocked training and tiny fixtures."""

from __future__ import annotations

import json
import types
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import chain_fit, combination_fit, memory_fit, persistence_fit
from jepa_play import read_action


def _tiny_batch(tag: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1402 + tag)
    n, t = 4, 12
    obs = rng.normal(size=(n, t, 78)).astype(np.float32)
    actions = rng.integers(0, 7, size=(n, t), dtype=np.int32)
    valid = np.ones((n, t), dtype=bool)
    reset = np.zeros((n, t), dtype=bool)
    keys = np.zeros((n, 7), dtype=np.int32)
    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
        "reset": reset,
        "keys": keys,
    }


def _install_mock_deps(
    monkeypatch: pytest.MonkeyPatch, batch: dict[str, np.ndarray]
) -> tuple[list[dict], list[str]]:
    calls: list[dict] = []
    loss_calls: list[str] = []

    mock_tail_batch = types.SimpleNamespace(
        training_batch=lambda curriculum: batch if curriculum == "probe" else None,
    )
    monkeypatch.setattr(persistence_fit, "_get_tail_batch", lambda: mock_tail_batch)
    monkeypatch.setattr(persistence_fit, "EXPECTED_ROWS", int(batch["obs"].shape[0]))

    def _mock_loss(params, obs, actions, valid, reset, keys):
        loss_calls.append("called")
        return jnp.array(0.0, dtype=jnp.float32)

    mock_loss_mod = types.SimpleNamespace(loss=_mock_loss)
    monkeypatch.setattr(persistence_fit, "_get_persistence_loss", lambda: mock_loss_mod)

    def _mock_fit_single(
        *,
        fit_seed: int,
        batch,
        epochs: int,
        batch_size: int,
        lr: float,
        identity: bool = False,
        loss_fn=None,
    ):
        assert loss_fn is not None
        loss_fn({}, batch["obs"], batch["actions"], batch["valid"], batch["reset"], batch["keys"])
        calls.append(
            {
                "fit_seed": fit_seed,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "identity": identity,
            }
        )
        init_params = memory_fit.init_memory_params(fit_seed)
        params = {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in init_params.items()}
        w1 = np.array(params["w1"], dtype=np.float32, copy=True)
        w1[64, 0] += np.float32(0.01)
        params["w1"] = jnp.asarray(w1)
        record = {
            "arm": persistence_fit.CHECKPOINT_ARM,
            "fit_seed": int(fit_seed),
            "initial_fingerprint": read_action.param_fingerprint(init_params),
            "final_fingerprint": read_action.param_fingerprint(params),
            "frozen_rows_byte_equal": True,
            "history": [{"epoch": float(e), "loss": 1.0 / (e + 1)} for e in range(epochs)],
        }
        return params, record

    mock_coord_fit = types.SimpleNamespace(_fit_single=_mock_fit_single)
    monkeypatch.setattr(persistence_fit, "_get_coordinate_fit", lambda: mock_coord_fit)
    return calls, loss_calls


def test_run_fit_and_load_all_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _tiny_batch(0)
    calls, loss_calls = _install_mock_deps(monkeypatch, batch)

    out_dir = tmp_path / "persistence_probe"
    manifest = persistence_fit.run_fit(out_dir)

    assert manifest["experiment"] == persistence_fit.EXPERIMENT_ID
    assert manifest["curriculum"] == "probe"
    assert manifest["checkpoint_arm"] == "rotated"
    assert manifest["loss_name"] == "experiments.persistence_loss.loss"
    assert manifest["loss_arm"] == "stable"
    assert manifest["persistence_weight"] == 1.0
    assert manifest["fit_seeds"] == [2901, 2902, 2903]
    assert manifest["batch_hash"] == chain_fit.batch_hash(batch)
    assert len(calls) == 3
    assert len(loss_calls) == 3
    for call in calls:
        assert call["epochs"] == 16
        assert call["batch_size"] == 64
        assert call["lr"] == 0.003
        assert call["identity"] is False

    # Disk manifest is distinct and never mislabeled as J444
    on_disk = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["experiment"] == persistence_fit.EXPERIMENT_ID
    assert on_disk["experiment"] != combination_fit.EXPERIMENT_ID

    loaded = persistence_fit.load_all(out_dir)
    assert set(loaded.keys()) == {"rotated_2901", "rotated_2902", "rotated_2903"}

    # Combination loader refuses the distinct J465 manifest
    with pytest.raises(ValueError, match="Unexpected experiment"):
        combination_fit.load_all(out_dir, "mixed")


def test_cli_roundtrip_and_refuse_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _tiny_batch(1)
    _install_mock_deps(monkeypatch, batch)

    out_dir = tmp_path / "cli_persistence"
    rc = persistence_fit.main(["--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "manifest.json").is_file()

    with pytest.raises(FileExistsError):
        persistence_fit.main(["--out", str(out_dir)])


def test_load_all_detects_metadata_batch_and_checkpoint_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = _tiny_batch(2)
    _install_mock_deps(monkeypatch, batch)

    out_dir = tmp_path / "corrupt"
    persistence_fit.run_fit(out_dir)

    manifest_path = out_dir / "manifest.json"
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Wrong experiment id
    bad = json.loads(json.dumps(orig_manifest))
    bad["experiment"] = combination_fit.EXPERIMENT_ID
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected experiment"):
        persistence_fit.load_all(out_dir)

    # Bad loss_name
    bad = json.loads(json.dumps(orig_manifest))
    bad["loss_name"] = "experiments.joint_batch.loss"
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Loss name mismatch"):
        persistence_fit.load_all(out_dir)

    # Bad persistence_weight
    bad = json.loads(json.dumps(orig_manifest))
    bad["persistence_weight"] = 2.0
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Persistence weight mismatch"):
        persistence_fit.load_all(out_dir)

    # Bad batch hash
    bad = json.loads(json.dumps(orig_manifest))
    bad["batch_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="recomputed tail_batch"):
        persistence_fit.load_all(out_dir)

    # Restore manifest, corrupt NPZ checkpoint file
    manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")
    ckpt_path = out_dir / "combination_mixed_s2901.npz"
    with np.load(ckpt_path) as data:
        arrays = {k: np.array(data[k], copy=True) for k in data.files}
    arrays["w1"][64, 0] += np.float32(1.0)
    np.savez(ckpt_path, **arrays)
    with pytest.raises(ValueError, match="Final fingerprint mismatch"):
        persistence_fit.load_all(out_dir)
