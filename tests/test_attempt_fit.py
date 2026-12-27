"""Tests for J404-attempt-fit (CPU, mocked/synthetic only; no real training worlds)."""

from __future__ import annotations

import json
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import attempt_fit, chain_fit, chain_stability_fit, memory_fit
from jepa_play import read_action


def _mock_batch(n: int = 2, seq_len: int = 4) -> dict[str, np.ndarray]:
    return {
        "obs": np.zeros((n, seq_len, 78), dtype=np.float32),
        "actions": np.zeros((n, seq_len), dtype=np.int32),
        "valid": np.ones((n, seq_len), dtype=bool),
        "reset": np.zeros((n, seq_len), dtype=bool),
        "keys": np.zeros((n, 7), dtype=np.int32),
    }


def _make_fake_fit_single(calls: list[dict]):
    def _fake_fit_single(*, arm, fit_seed, batch, epochs, batch_size, lr, loss_fn=None):
        init_params = memory_fit.init_memory_params(int(fit_seed))
        init_fp = read_action.param_fingerprint(init_params)
        params = {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in init_params.items()}
        final_fp = read_action.param_fingerprint(params)
        calls.append(
            {
                "arm": arm,
                "fit_seed": int(fit_seed),
                "batch": batch,
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "lr": float(lr),
                "loss_fn": loss_fn,
            }
        )
        history = [{"epoch": float(e), "loss": 1.0 / (e + 1)} for e in range(int(epochs))]
        return params, {
            "arm": arm,
            "fit_seed": int(fit_seed),
            "initial_fingerprint": init_fp,
            "final_fingerprint": final_fp,
            "frozen_rows_byte_equal": True,
            "history": history,
        }

    return _fake_fit_single


def _populate_valid_dir(tmp_path: Path, batch: dict[str, np.ndarray]) -> Path:
    out_dir = tmp_path / "fit_out"
    calls: list[dict] = []
    fake_ev = SimpleNamespace(training_batch=lambda arm, seed, n: batch)
    fake_targets = SimpleNamespace(loss=lambda *a, **kw: jnp.asarray(0.0, dtype=jnp.float32))
    with (
        patch.object(chain_stability_fit, "_fit_single", side_effect=_make_fake_fit_single(calls)),
        patch.object(attempt_fit, "_get_evidence_batch", return_value=fake_ev),
        patch.object(attempt_fit, "_get_attempt_targets", return_value=fake_targets),
    ):
        attempt_fit.run_fit(out_dir, batch=batch)
    return out_dir


def test_no_j403_405_imports_at_module_load() -> None:
    tree = ast.parse(Path(attempt_fit.__file__).read_text())
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "attempt_targets" not in ast.unparse(node)
            assert "attempt_eval" not in ast.unparse(node)


def test_run_fit_routes_loss_fn_callback_per_arm(tmp_path: Path) -> None:
    out_dir = tmp_path / "attempt_run"
    batch = _mock_batch(n=2)
    fit_calls: list[dict] = []
    loss_calls: list[str] = []

    def _fake_loss(params, obs, actions, valid, reset, keys, *, arm):
        loss_calls.append(arm)
        return jnp.asarray(0.0, dtype=jnp.float32)

    fake_targets = SimpleNamespace(loss=_fake_loss)
    with (
        patch.object(
            chain_stability_fit, "_fit_single", side_effect=_make_fake_fit_single(fit_calls)
        ),
        patch.object(attempt_fit, "_get_attempt_targets", return_value=fake_targets),
    ):
        manifest = attempt_fit.run_fit(out_dir, batch=batch)

    assert manifest["experiment"] == "J404-attempt-fit"
    assert manifest["frozen"] is True
    assert manifest["arms"] == ["identity", "count"]
    assert manifest["objective_arm"] == "stable"
    assert manifest["attempt_weight"] == 1.0
    assert len(fit_calls) == 6
    assert (out_dir / "manifest.json").is_file()

    for call in fit_calls:
        assert call["arm"] == "stable"
        assert call["loss_fn"] is not None
        call["loss_fn"](None, None, None, None, None, None)

    assert loss_calls == ["identity"] * 3 + ["count"] * 3


def test_run_fit_refuses_overwrite_and_unknown_arm(tmp_path: Path) -> None:
    out_dir = tmp_path / "nonempty"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        attempt_fit.run_fit(out_dir, batch=_mock_batch())

    with pytest.raises(ValueError, match="Unknown arm"):
        attempt_fit.run_fit(tmp_path / "bad_arm", batch=_mock_batch(), arms=("bogus",))


def test_load_all_valid_roundtrip(tmp_path: Path) -> None:
    batch = _mock_batch(n=2)
    out_dir = _populate_valid_dir(tmp_path, batch)
    fake_ev = SimpleNamespace(training_batch=lambda arm, seed, n: batch)
    with patch.object(attempt_fit, "_get_evidence_batch", return_value=fake_ev):
        loaded = attempt_fit.load_all(out_dir)

    expected = {f"{a}_{s}" for a in attempt_fit.ARMS for s in attempt_fit.FIT_SEEDS}
    assert set(loaded.keys()) == expected


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda m: m.update(experiment="WRONG"), "Unexpected experiment"),
        (lambda m: m.update(frozen=False), "not marked frozen"),
        (lambda m: m.update(arms=["count", "identity"]), "Arms mismatch"),
        (lambda m: m.update(objective_arm="weighted"), "Objective arm mismatch"),
        (lambda m: m.update(fit_seeds=[1, 2, 3]), "Fit seeds mismatch"),
        (lambda m: m.update(attempt_weight=2.0), "Training schedule mismatch"),
        (lambda m: m.update(lr=0.01), "Training schedule mismatch"),
        (lambda m: m.update(total_params=1), "Parameter count mismatch"),
        (lambda m: m.update(batch_hash="bad"), "Invalid or missing batch_hash"),
        (lambda m: m.update(batch_hash="0" * 64), "does not match recomputed"),
        (lambda m: m.update(num_train_examples=999), "num_train_examples mismatch"),
    ],
)
def test_load_all_rejects_bad_manifest(tmp_path: Path, mutator, match: str) -> None:
    batch = _mock_batch(n=2)
    out_dir = _populate_valid_dir(tmp_path, batch)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutator(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    fake_ev = SimpleNamespace(training_batch=lambda arm, seed, n: batch)
    with patch.object(attempt_fit, "_get_evidence_batch", return_value=fake_ev):
        with pytest.raises(ValueError, match=match):
            attempt_fit.load_all(out_dir)


def test_load_all_rejects_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        attempt_fit.load_all(tmp_path / "missing")


def test_load_all_rejects_frozen_drift_and_nonfinite(tmp_path: Path) -> None:
    batch = _mock_batch(n=2)
    out_dir = _populate_valid_dir(tmp_path, batch)
    ckpt_path = out_dir / "attempt_identity_s2901.npz"
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Drift a frozen row in w1[:64] and update fingerprint so we specifically hit frozen check
    params = chain_fit._load_params_npz(ckpt_path)
    drifted = dict(params)
    drifted["w1"] = drifted["w1"].at[0, 0].add(1.0)
    chain_fit._save_params_npz(ckpt_path, drifted)
    new_fp = read_action.param_fingerprint(drifted)
    manifest["checkpoints"]["identity_2901"]["fingerprint"] = new_fp
    manifest["fits"]["identity_2901"]["final_fingerprint"] = new_fp
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    fake_ev = SimpleNamespace(training_batch=lambda arm, seed, n: batch)
    with patch.object(attempt_fit, "_get_evidence_batch", return_value=fake_ev):
        with pytest.raises(ValueError, match="Frozen comparison rows corrupted"):
            attempt_fit.load_all(out_dir)

    # Now corrupt loss history with NaN (restore valid ckpt first)
    chain_fit._save_params_npz(ckpt_path, params)
    fp = read_action.param_fingerprint(params)
    manifest["checkpoints"]["identity_2901"]["fingerprint"] = fp
    manifest["fits"]["identity_2901"]["final_fingerprint"] = fp
    manifest["fits"]["identity_2901"]["history"][0]["loss"] = float("nan")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with patch.object(attempt_fit, "_get_evidence_batch", return_value=fake_ev):
        with pytest.raises(ValueError, match="Invalid epoch history"):
            attempt_fit.load_all(out_dir)


def test_fit_single_uses_optional_loss_fn_callback() -> None:
    batch = _mock_batch(n=2, seq_len=3)
    class CallbackReached(Exception):
        pass

    def stop_before_update(*args):
        raise CallbackReached

    with (
        patch.object(chain_stability_fit.optax, "adam") as adam,
        patch.object(chain_stability_fit.jax, "jit", lambda f: f),
        patch.object(chain_stability_fit.jax, "value_and_grad", lambda f: f),
        pytest.raises(CallbackReached),
    ):
        chain_stability_fit._fit_single(
            arm="stable", fit_seed=1402, batch=batch, epochs=1,
            batch_size=2, lr=0.001, loss_fn=stop_before_update,
        )
    adam.return_value.update.assert_not_called()


def test_cli_routes_out_arg(tmp_path: Path) -> None:
    target = tmp_path / "cli_out"
    with patch.object(attempt_fit, "run_fit") as mock_run:
        rc = attempt_fit.main(["--out", str(target)])
    assert rc == 0
    mock_run.assert_called_once_with(target)
