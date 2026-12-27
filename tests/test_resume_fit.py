"""Unit tests for J381-resume-fit (DEV/mocks only; no optimization updates)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import branch_rearm, resume_fit
from jepa_play import read_action


def test_collect_experience_dev_small() -> None:
    ds = resume_fit.collect_experience(seed=1402, pairs_per_stratum=2)
    assert ds["n_trees"] == 8
    assert ds["n_solved"] == 8
    assert ds["n_invalid"] == 0
    assert ds["n_timeouts"] == 0
    assert ds["X"].dtype == np.float32
    assert ds["X"].shape[1] == resume_fit.STATE_DIM
    assert ds["y"].dtype == np.float32
    assert ds["y"].shape == (ds["X"].shape[0],)
    assert ds["n_events"] == 8
    assert set(np.unique(ds["y"]).tolist()) == {0.0, 1.0}


def test_init_and_shuffle_reproducibility() -> None:
    t1 = resume_fit.init_theta(2801)
    t2 = resume_fit.init_theta(2801)
    assert t1.shape == (resume_fit.THETA_DIM,)
    assert t1.dtype == np.float32
    assert np.array_equal(t1, t2)

    y = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    s1 = resume_fit.shuffle_targets(y, 2801)
    s2 = resume_fit.shuffle_targets(y, 2801)
    assert np.array_equal(s1, s2)
    assert sorted(s1.tolist()) == sorted(y.tolist())


def test_apply_theta_changes_only_row_77_state_and_bias() -> None:
    base = branch_rearm.build(True)
    theta = resume_fit.init_theta(2801)
    updated = resume_fit.apply_theta(base, theta)

    for key in base:
        if key not in ("w1", "b1"):
            assert np.array_equal(np.asarray(base[key]), np.asarray(updated[key]))

    dw1 = np.asarray(updated["w1"]) - np.asarray(base["w1"])
    db1 = np.asarray(updated["b1"]) - np.asarray(base["b1"])

    assert np.array_equal(
        np.asarray(updated["w1"])[resume_fit.U_REARM, resume_fit.STATE_SLICE],
        theta[: resume_fit.STATE_DIM],
    )
    assert float(np.asarray(updated["b1"])[resume_fit.U_REARM]) == float(theta[resume_fit.STATE_DIM])

    dw1[resume_fit.U_REARM, resume_fit.STATE_SLICE] = 0.0
    db1[resume_fit.U_REARM] = 0.0
    assert np.all(dw1 == 0.0)
    assert np.all(db1 == 0.0)


def _write_mock_frozen(root: Path, *, num_updates: int = resume_fit.NUM_UPDATES) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    X = np.zeros((4, resume_fit.STATE_DIM), dtype=np.float32)
    X[0, 0] = 1.0
    y = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    world_ids = ["w0", "w1"]
    fp = resume_fit.compute_training_fingerprint(
        seed=resume_fit.TRAIN_SEED,
        pairs_per_stratum=resume_fit.TRAIN_PAIRS_PER_STRATUM,
        strata=("direct", "deep"),
        max_ops=16,
        X=X,
        y=y,
        world_ids=world_ids,
    )
    ds_path = root / resume_fit.DATASET_FILENAME
    np.savez(ds_path, X=X, y=y, world_ids=np.asarray(world_ids, dtype=str))

    base = branch_rearm.build(True)
    theta0 = resume_fit.init_theta(2801)
    init_p = resume_fit.apply_theta(base, theta0)
    init_hash = read_action.param_fingerprint(init_p)

    npz_name = resume_fit._run_npz_name("true", 2801)
    npz_path = root / npz_name
    np.savez(npz_path, theta_init=theta0, theta_final=theta0, y_arm=y)

    manifest = {
        "experiment_id": resume_fit.EXPERIMENT_ID,
        "training_fingerprint": fp,
        "dataset_file": resume_fit.DATASET_FILENAME,
        "dataset_sha256": resume_fit._sha256_file(ds_path),
        "n_trees": 2,
        "n_solved": 2,
        "n_invalid": 0,
        "n_timeouts": 0,
        "n_examples": 4,
        "n_events": 1,
        "schedule": resume_fit._expected_schedule(
            seed=resume_fit.TRAIN_SEED,
            pairs_per_stratum=resume_fit.TRAIN_PAIRS_PER_STRATUM,
            strata=("direct", "deep"),
            max_ops=16,
            fit_seeds=resume_fit.FIT_SEEDS,
            learning_rate=resume_fit.LEARNING_RATE,
            num_updates=num_updates,
        ),
        "runs": {
            "true:2801": {
                "arm": "true",
                "seed": 2801,
                "npz_file": npz_name,
                "npz_sha256": resume_fit._sha256_file(npz_path),
                "initial_param_hash": init_hash,
                "final_param_hash": init_hash,
                "loss_init": 0.25,
                "loss_final": 0.25,
                "errors_init": 1,
                "errors_final": 1,
            }
        },
    }
    (root / resume_fit.MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_load_frozen_valid_and_rejections(tmp_path: Path, monkeypatch) -> None:
    frozen = tmp_path / "frozen"
    manifest = _write_mock_frozen(frozen)

    monkeypatch.setattr(resume_fit, "_canonical_fingerprint", lambda: manifest["training_fingerprint"])
    p_init = resume_fit.load_frozen(frozen, "true", 2801, initial=True)
    p_final = resume_fit.load_frozen(frozen, "true", 2801, initial=False)
    assert read_action.param_fingerprint(p_init) == manifest["runs"]["true:2801"]["initial_param_hash"]
    assert read_action.param_fingerprint(p_final) == manifest["runs"]["true:2801"]["final_param_hash"]

    with pytest.raises(ValueError, match="Unknown arm"):
        resume_fit.load_frozen(frozen, "bad", 2801)

    # Stale training fingerprint
    stale = tmp_path / "stale"
    m_stale = _write_mock_frozen(stale)
    m_stale["training_fingerprint"] = "0" * 64
    (stale / resume_fit.MANIFEST_FILENAME).write_text(json.dumps(m_stale), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale manifest"):
        resume_fit.load_frozen(stale, "true", 2801)

    # Refuse overwrite
    with pytest.raises(FileExistsError):
        resume_fit.run_fit(frozen, seed=1402, pairs_per_stratum=1, fit_seeds=resume_fit.FIT_SEEDS, num_updates=0)


def test_changed_update_budget_rejected(tmp_path):
    _write_mock_frozen(tmp_path / "short", num_updates=1)
    with pytest.raises(ValueError, match="schedule"):
        resume_fit.load_frozen(tmp_path / "short", "true", 2801)
