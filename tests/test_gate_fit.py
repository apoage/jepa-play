"""Mocked unit tests for J319-gate-fit (DEV seed 1402, no optimizer steps)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import control_traces as j264
from experiments import gate_fit
from experiments import gate_prior
from experiments import memory_fit
from experiments import revision_fit
from jepa_play import read_action

DEV_SEED = 1402


def _dummy_batch(n: int = 8) -> j264.TrainingBatch:
    return j264.TrainingBatch(
        observations=np.zeros((n, revision_fit.MAX_STEPS, read_action.OBS_DIM), dtype=np.float32),
        actions=np.zeros((n, revision_fit.MAX_STEPS), dtype=np.int32),
        valid=np.ones((n, revision_fit.MAX_STEPS), dtype=bool),
        next_observations=np.zeros(
            (n, revision_fit.MAX_STEPS, read_action.OBS_DIM), dtype=np.float32
        ),
        predict=np.zeros((n, revision_fit.MAX_STEPS), dtype=bool),
        groups=np.zeros((n,), dtype=np.int32),
    )


def _install_fake_trainer(monkeypatch: pytest.MonkeyPatch) -> Dict[int, str]:
    seen_initial_fps: Dict[int, str] = {}

    def _fake_fit_single_seed(*, fit_seed, batch, epochs, batch_size, lr, initial_params=None):
        init_params = (
            memory_fit.init_memory_params(fit_seed)
            if initial_params is None
            else {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in initial_params.items()}
        )
        init_fp = read_action.param_fingerprint(init_params)
        seen_initial_fps[int(fit_seed)] = init_fp
        params = dict(init_params)
        record = {
            "fit_seed": int(fit_seed),
            "initial_fingerprint": init_fp,
            "final_fingerprint": init_fp,
            "frozen_rows_byte_equal": True,
            "history": [{"epoch": float(e), "ce_loss": 1.0} for e in range(epochs)],
        }
        return params, record

    monkeypatch.setattr(memory_fit, "_fit_single_seed", _fake_fit_single_seed)
    return seen_initial_fps


def _patch_expected_hash(monkeypatch: pytest.MonkeyPatch, batch: j264.TrainingBatch) -> None:
    monkeypatch.setattr(gate_fit, "EXPECTED_BATCH_HASH", revision_fit.batch_hash(batch))


def _write_mock_gate_fit(
    out_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> j264.TrainingBatch:
    fake_batch = _dummy_batch()
    _patch_expected_hash(monkeypatch, fake_batch)
    _install_fake_trainer(monkeypatch)
    gate_fit.run_fit(out_dir, batch=fake_batch)
    # Match TOTAL_TRAIN_EPISODES constant for load_frozen checks without running full generation.
    for arm in gate_prior.ARMS:
        m_path = out_dir / arm / "manifest.json"
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        manifest["num_train_examples"] = revision_fit.TOTAL_TRAIN_EPISODES
        m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return fake_batch


def test_aligned_matches_default_initializer_dev_seed() -> None:
    default_fp = read_action.param_fingerprint(memory_fit.init_memory_params(DEV_SEED))
    aligned_fp = read_action.param_fingerprint(gate_prior.initialize(DEV_SEED, "aligned"))
    assert aligned_fp == default_fp


def test_arm_experiment_ids_unique() -> None:
    ids = [gate_fit.arm_experiment_id(arm) for arm in gate_prior.ARMS]
    assert len(set(ids)) == len(gate_prior.ARMS)
    with pytest.raises(ValueError, match="Unknown arm"):
        gate_fit.arm_experiment_id("bogus")


def test_run_fit_writes_summary_and_load_frozen_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "j319"
    _write_mock_gate_fit(out_dir, monkeypatch)

    summary = json.loads((out_dir / gate_fit.SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert summary["experiment"] == gate_fit.EXPERIMENT_ID
    assert summary["arms"] == list(gate_prior.ARMS)
    assert all(summary["aligned_matches_default"].values())
    for arm in gate_prior.ARMS:
        for seed in gate_fit.FIT_SEEDS:
            s_entry = summary["arm_summaries"][arm]["seeds"][str(seed)]
            assert len(s_entry["initial_bz_first4"]) == 4
            assert len(s_entry["final_bz_first4"]) == 4
            assert s_entry["bz_first4_drift_norm"] == 0.0
            assert s_entry["wz_first4_drift_norm"] == 0.0

    loaded = gate_fit.load_frozen(out_dir)
    assert list(loaded.keys()) == list(gate_prior.ARMS)
    for arm in gate_prior.ARMS:
        assert sorted(loaded[arm].keys()) == list(gate_fit.FIT_SEEDS)


def test_run_fit_refuses_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "j319"
    _write_mock_gate_fit(out_dir, monkeypatch)
    with pytest.raises(FileExistsError):
        gate_fit.run_fit(out_dir, batch=_dummy_batch())


def test_load_frozen_rejects_identity_mismatch_and_malformed_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "j319"
    _write_mock_gate_fit(out_dir, monkeypatch)

    # Wrong experiment ID for an arm.
    m_path = out_dir / "closed" / "manifest.json"
    orig_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    bad_exp = dict(orig_manifest, experiment=gate_fit.arm_experiment_id("open"))
    m_path.write_text(json.dumps(bad_exp), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected experiment"):
        gate_fit.load_frozen(out_dir)

    # Wrong initial fingerprint (identity mismatch: open checkpoint inside closed dir).
    m_path.write_text(json.dumps(orig_manifest), encoding="utf-8")
    open_ckpt = out_dir / "open" / "revision_s2501.npz"
    closed_ckpt = out_dir / "closed" / "revision_s2501.npz"
    closed_backup = closed_ckpt.read_bytes()
    closed_ckpt.write_bytes(open_ckpt.read_bytes())
    with pytest.raises(ValueError, match="Final fingerprint mismatch"):
        gate_fit.load_frozen(out_dir)
    closed_ckpt.write_bytes(closed_backup)

    # Bad batch hash.
    bad_hash = dict(orig_manifest, batch_hash="0" * 64)
    m_path.write_text(json.dumps(bad_hash), encoding="utf-8")
    with pytest.raises(ValueError, match="Training batch"):
        gate_fit.load_frozen(out_dir)
