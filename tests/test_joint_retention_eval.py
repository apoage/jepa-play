"""Unit tests for experiments.joint_retention_eval (CPU tiny fixtures only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import corroborate_run as run
from experiments import joint_retention_eval as jre
from experiments import live_store
from experiments import verified_store


def test_missing_wrapper_rejects_verify():
    batch = live_store.build([11], (1,), mode="first")
    env = jre.MissingStoreWrapper(batch)
    env.reset()

    actions = np.full(env.n, run.VERIFY, dtype=np.int32)
    _, done, correct, premature = env.step(actions)

    assert done.all()
    assert not correct.any()
    assert not premature.any()
    assert env.invalid_verify.all()
    assert np.all(env.secondary_reads == 0)
    assert np.all(env.primary_reads == 0)


def test_threshold_refuses_zero_primary_on_missing_modes():
    for mode in jre.MISSING_MODES:
        batch = live_store.build([11], (1,), mode=mode)
        env = jre.MissingStoreWrapper(batch)
        actions, done, correct, premature = jre._threshold_rollout(batch, env)

        assert done.all()
        assert correct.all(), f"threshold failed on {mode}"
        assert not premature.any()
        assert not env.invalid_verify.any()
        assert np.all(env.secondary_reads == 0)

        stats = jre.score_mode(
            batch,
            actions,
            done,
            correct,
            premature,
            env.invalid_verify,
            env.primary_reads,
            env.secondary_reads,
        )
        assert stats["1"]["won"] == [11]
        assert stats["1"]["invalid_verifies"] == 0
        assert stats["1"]["false_refusals"] == 0


def test_score_mode_corroborate_and_silent():
    for mode in ("clean", "first_ok", "first_flip", "silent"):
        batch = verified_store.build([11], (1,), mode=mode)
        env = verified_store.Env(batch)
        actions, done, correct, premature = jre._threshold_rollout(batch, env)
        inv = np.zeros(env.n, dtype=bool)
        stats = jre.score_mode(
            batch,
            actions,
            done,
            correct,
            premature,
            inv,
            env.primary_reads,
            env.secondary_reads,
        )
        if mode == "silent":
            # Confident sign flip is a separate stress mode; threshold trusts magnitude 1.
            assert "1" in stats
        else:
            assert stats["1"]["won"] == [11]
            assert stats["1"]["premature"] == 0
            assert stats["1"]["false_refusals"] == 0
            assert stats["1"]["invalid_verifies"] == 0


def test_score_mode_detects_tampered_invalid_verify():
    batch = live_store.build([11], (1,), mode="first")
    env = jre.MissingStoreWrapper(batch)
    env.reset()
    actions = np.full((env.n, run.TICKS), -1, dtype=np.int32)
    actions[:, 0] = run.VERIFY
    _, done, correct, premature = env.step(actions[:, 0])

    bad_inv = np.zeros_like(env.invalid_verify)
    with pytest.raises(ValueError, match="invalid_verify mismatch"):
        jre.score_mode(
            batch,
            actions,
            done,
            correct,
            premature,
            bad_inv,
            env.primary_reads,
            env.secondary_reads,
        )


def test_evaluate_dev_threshold_only(tmp_path: Path):
    fits = tmp_path / "fits"
    fits.mkdir()
    ref = tmp_path / "ref"
    ref.mkdir()
    out = tmp_path / "out"

    report = jre.evaluate(fits, ref, out, dev=True)
    assert report["dev"] is True
    assert report["passed"] is None
    assert (out / "report.json").is_file()
    loaded = json.loads((out / "report.json").read_text())
    assert loaded["joint"]["threshold"] == {"1": 1, "2": 1, "4": 1}
    assert (out / "threshold-first.npz").is_file()
    assert (out / "threshold-clean.npz").is_file()
    assert (out / "threshold-silent.npz").is_file()
