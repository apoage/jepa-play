"""DEV tests for experiments.prefix_collision (J490)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from experiments import (
    branch_clock,
    branch_env,
    feedback_batch,
    prefix_collision,
    revise_world,
)


def _make_dev_training_batch(
    seed: int = prefix_collision.HISTORICAL_SEED,
    n: int = 1,
    delays: tuple[int, ...] = (1, 2),
) -> Dict[str, np.ndarray]:
    """Build a synthetic DEV mini-batch matching J480 task=0 kind=1 key layout."""
    max_len = 13
    pack_dim = prefix_collision.PACK_DIM
    rows_obs = []
    rows_act = []
    rows_val = []
    rows_rst = []
    rows_key = []

    for (i, d, s, kind), world in revise_world.cases(seed, n, delays):
        if kind != revise_world.KIND_SWITCH:
            continue
        run = prefix_collision._rollout_old_switch(
            (i, d, s, kind),
            world,
            branch_env,
            branch_clock,
            feedback_batch,
            revise_world,
        )
        t_len = run["obs"].shape[0]
        obs_pad = np.zeros((max_len, pack_dim), dtype=np.float32)
        act_pad = np.zeros((max_len,), dtype=np.int32)
        val_pad = np.zeros((max_len,), dtype=bool)
        rst_pad = np.zeros((max_len,), dtype=bool)

        obs_pad[:t_len] = run["obs"]
        act_pad[:t_len] = run["actions"]
        val_pad[:t_len] = True

        rows_obs.append(obs_pad)
        rows_act.append(act_pad)
        rows_val.append(val_pad)
        rows_rst.append(rst_pad)
        rows_key.append(
            (prefix_collision.TASK_REVISION, i, d, s, kind, 0, 0)
        )

    return {
        "obs": np.asarray(rows_obs, dtype=np.float32),
        "actions": np.asarray(rows_act, dtype=np.int32),
        "valid": np.asarray(rows_val, dtype=bool),
        "reset": np.asarray(rows_rst, dtype=bool),
        "keys": np.asarray(rows_key, dtype=np.int32),
    }


def test_run_audit_positive_dev() -> None:
    dev_batch = _make_dev_training_batch(n=1)
    report = prefix_collision.run_audit(seed=1402, n=1, training_batch=dev_batch)

    # Ensure JSON-safe
    encoded = json.dumps(report)
    assert isinstance(encoded, str)

    fresh = report["fresh"]
    assert fresh["total"] == 4
    assert fresh["all_collide"] is True
    assert fresh["byte_identical_prefix_count"] == 4
    assert fresh["identical_prefix_actions_count"] == 4
    assert fresh["expected_mismatch_count"] == 4
    assert fresh["both_terminal_valid_count"] == 4
    assert fresh["controls"]["budget_distinguishes_rate"] == 1.0
    assert fresh["controls"]["memory_flag_distinguishes_rate"] == 0.0
    assert fresh["controls"]["online_breaks_equality_rate"] == 1.0

    hist = report["historical"]
    assert hist["total"] == 4
    assert hist["all_old_match_batch"] is True
    assert hist["old_matches_batch_obs_count"] == 4
    assert hist["old_matches_batch_action_count"] == 4
    assert hist["all_collide"] is True


def test_run_audit_altered_obs_negative() -> None:
    dev_batch = _make_dev_training_batch(n=1)
    dev_batch["obs"][0, 0, 0] += np.float32(1e-3)

    report = prefix_collision.run_audit(seed=1402, n=1, training_batch=dev_batch)
    hist = report["historical"]
    assert hist["old_matches_batch_obs_count"] == 3
    assert hist["all_old_match_batch"] is False


def test_run_audit_altered_label_negative() -> None:
    dev_batch = _make_dev_training_batch(n=1)
    d = int(dev_batch["keys"][0, 2])
    dec = d + 4
    dev_batch["actions"][0, dec] = int(branch_env.INSPECT_0)

    report = prefix_collision.run_audit(seed=1402, n=1, training_batch=dev_batch)
    hist = report["historical"]
    assert hist["old_matches_batch_action_count"] == 3
    assert hist["all_old_match_batch"] is False


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    out_file = tmp_path / "existing.json"
    out_file.write_text("{}\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        prefix_collision.main(["--seed", "1402", "--n", "1", "--out", str(out_file)])


def test_wrong_prior_action_cannot_match_history():
    batch = _make_dev_training_batch(n=1)
    batch["actions"][0, 0] = branch_env.RETURN
    assert not prefix_collision.run_audit(
        seed=1402, n=1, training_batch=batch
    )["historical"]["all_old_match_batch"]
