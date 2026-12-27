"""Unit tests for J444-combination-fit using mocked training and tiny batches."""

from __future__ import annotations

import json
import types
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import chain_fit, combination_fit, memory_fit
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


def _install_mock_deps(monkeypatch: pytest.MonkeyPatch, batch_by_arm: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    calls: list[dict] = []

    mock_combo_batch = types.SimpleNamespace(
        training_batch=lambda arm: batch_by_arm[arm],
    )
    monkeypatch.setattr(combination_fit, "_get_combination_batch", lambda: mock_combo_batch)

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
        # Perturb only a trainable row (row 64) so frozen rows remain byte-equal
        w1 = np.array(params["w1"], dtype=np.float32, copy=True)
        w1[64, 0] += np.float32(0.01)
        params["w1"] = jnp.asarray(w1)
        record = {
            "arm": combination_fit.CHECKPOINT_ARM,
            "fit_seed": int(fit_seed),
            "initial_fingerprint": read_action.param_fingerprint(init_params),
            "final_fingerprint": read_action.param_fingerprint(params),
            "frozen_rows_byte_equal": True,
            "history": [{"epoch": float(e), "loss": 1.0 / (e + 1)} for e in range(epochs)],
        }
        return params, record

    mock_coord_fit = types.SimpleNamespace(_fit_single=_mock_fit_single)
    monkeypatch.setattr(combination_fit, "_get_coordinate_fit", lambda: mock_coord_fit)
    return calls


@pytest.mark.parametrize("arm", ["separate", "mixed"])
def test_run_fit_and_load_all_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str) -> None:
    batches = {"separate": _tiny_batch(0), "mixed": _tiny_batch(1)}
    calls = _install_mock_deps(monkeypatch, batches)

    out_dir = tmp_path / f"fit_{arm}"
    manifest = combination_fit.run_fit(out_dir, arm=arm)

    assert manifest["experiment"] == combination_fit.EXPERIMENT_ID
    assert manifest["arm"] == arm
    assert manifest["checkpoint_arm"] == "rotated"
    assert manifest["fit_seeds"] == [2901, 2902, 2903]
    assert manifest["batch_hash"] == chain_fit.batch_hash(batches[arm])
    assert len(calls) == 3
    for call in calls:
        assert call["epochs"] == 16
        assert call["batch_size"] == 64
        assert call["lr"] == 0.003
        assert call["identity"] is False

    loaded = combination_fit.load_all(out_dir, arm=arm)
    assert set(loaded.keys()) == {"rotated_2901", "rotated_2902", "rotated_2903"}


def test_cli_roundtrip_and_refuse_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    batches = {"separate": _tiny_batch(0), "mixed": _tiny_batch(1)}
    _install_mock_deps(monkeypatch, batches)

    out_dir = tmp_path / "cli_mixed"
    rc = combination_fit.main(["--arm", "mixed", "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "manifest.json").is_file()

    with pytest.raises(FileExistsError):
        combination_fit.main(["--arm", "mixed", "--out", str(out_dir)])


def test_load_all_detects_manifest_fingerprint_and_file_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batches = {"separate": _tiny_batch(0), "mixed": _tiny_batch(1)}
    _install_mock_deps(monkeypatch, batches)

    out_dir = tmp_path / "corrupt"
    combination_fit.run_fit(out_dir, arm="separate")

    # Wrong arm
    with pytest.raises(ValueError, match="Arm mismatch"):
        combination_fit.load_all(out_dir, arm="mixed")

    manifest_path = out_dir / "manifest.json"
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Bad batch hash
    bad = json.loads(json.dumps(orig_manifest))
    bad["batch_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="recomputed combination_batch"):
        combination_fit.load_all(out_dir, arm="separate")

    # Bad initial fingerprint
    bad = json.loads(json.dumps(orig_manifest))
    bad["checkpoints"]["rotated_2901"]["initial_fingerprint"] = "badfp"
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Initial fingerprint mismatch"):
        combination_fit.load_all(out_dir, arm="separate")

    # Restore manifest, corrupt NPZ checkpoint file
    manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")
    ckpt_path = out_dir / "combination_separate_s2901.npz"
    with np.load(ckpt_path) as data:
        arrays = {k: np.array(data[k], copy=True) for k in data.files}
    arrays["w1"][64, 0] += np.float32(1.0)
    np.savez(ckpt_path, **arrays)
    with pytest.raises(ValueError, match="Final fingerprint mismatch"):
        combination_fit.load_all(out_dir, arm="separate")


@pytest.mark.parametrize("curriculum", ["probe", "stop"])
def test_tail_loader_validates_its_own_batch_then_real_checkpoints(tmp_path, monkeypatch, curriculum):
    from experiments import tail_fit

    _install_mock_deps(monkeypatch, {"mixed": _tiny_batch(0)})
    batch = _tiny_batch(1)
    monkeypatch.setattr(tail_fit, "EXPECTED_ROWS", len(batch["obs"]))
    monkeypatch.setattr(tail_fit, "_get_tail_batch", lambda: types.SimpleNamespace(
        training_batch=lambda arm: batch
    ))
    root = tmp_path / curriculum
    manifest = tail_fit.run_fit(root, curriculum)
    assert set(tail_fit.load_all(root, curriculum)) == set(manifest["checkpoints"])
    with pytest.raises(ValueError, match="Training batch"):
        combination_fit.load_all(root, "mixed")

    manifest["checkpoints"]["rotated_2901"]["fingerprint"] = "0" * 64
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Final fingerprint"):
        tail_fit.load_all(root, curriculum)
