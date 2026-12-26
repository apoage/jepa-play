"""Unit tests for J325-update-audit using mocked case providers and DEV seed 1402."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import pytest

from experiments import memory_fit
from experiments.branch_env import INSPECT_0, INSPECT_1
from experiments import update_audit
from jepa_play import read_action

DEV_SEED = 1402
READ = read_action.READ


def _mock_iter_cases(
    seed: int,
    d1: int,
    goal: int,
    condition: str,
) -> Iterator[Tuple[int, int, int, np.ndarray, np.ndarray]]:
    """Minimal synthetic J324-shaped stream for unit tests."""
    # single: T=4 (1 Q), length: T=6 (1 Q), double: T=6 (2 Qs)
    if condition == "single":
        length = 4
        q_positions = (1,)
        seconds = (0,)
    elif condition == "length":
        length = 6
        q_positions = (1,)
        seconds = (0,)
    elif condition == "double":
        length = 6
        q_positions = (1, 3)
        seconds = (0, 1)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    for order in (0, 1):
        for first in (0, 1):
            for second in seconds:
                obs = np.zeros((length, read_action.OBS_DIM), dtype=np.float32)
                # Encode identifiers only in harmless slots for mock policy checks
                obs[0, 0] = float(seed % 1000)
                obs[0, 1] = float(d1)
                obs[0, 2] = float(goal)
                obs[0, 3] = float(order)
                obs[0, 4] = float(first)
                obs[0, 5] = float(second)
                obs[0, 6] = float(length)
                obs[0, 7] = float(len(q_positions))

                actions = np.full((length,), INSPECT_0, dtype=np.int32)
                for q in q_positions:
                    actions[q] = READ
                side = order ^ goal ^ first ^ (second if condition == "double" else 0)
                actions[-1] = INSPECT_1 if side == 1 else INSPECT_0
                yield (order, first, second, obs, actions)


def _oracle_policy_fn(_params, obs_batch: np.ndarray) -> np.ndarray:
    bsz, length, _ = obs_batch.shape
    preds = np.full((bsz, length), INSPECT_0, dtype=np.int32)
    for i in range(bsz):
        goal = int(round(obs_batch[i, 0, 2]))
        order = int(round(obs_batch[i, 0, 3]))
        first = int(round(obs_batch[i, 0, 4]))
        second = int(round(obs_batch[i, 0, 5]))
        n_q = int(round(obs_batch[i, 0, 7]))
        preds[i, 1] = READ
        if n_q == 2:
            preds[i, 3] = READ
        side = order ^ goal ^ first ^ (second if n_q == 2 else 0)
        preds[i, -1] = INSPECT_1 if side == 1 else INSPECT_0
    return preds


def test_default_policy_scan_and_fingerprints(tmp_path: Path) -> None:
    fits = {2501: memory_fit.init_memory_params(DEV_SEED)}
    out_dir = tmp_path / "audit_default"
    summary = update_audit.run_audit(
        fits,
        out_dir,
        train_seeds=(DEV_SEED,),
        fresh_seeds=(DEV_SEED + 1,),
        delays=(1,),
        goals=(0,),
        iter_cases_fn=_mock_iter_cases,
    )
    assert summary["num_traces"] == 2 * (4 + 4 + 8)
    assert summary["fingerprints"]["2501"]["unchanged"] is True
    assert (out_dir / "traces.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()

    # Exclusive output directory check
    with pytest.raises(FileExistsError):
        update_audit.run_audit(
            fits,
            out_dir,
            train_seeds=(DEV_SEED,),
            fresh_seeds=(DEV_SEED,),
            delays=(1,),
            goals=(0,),
            iter_cases_fn=_mock_iter_cases,
        )


def test_early_mismatch_coexists_with_correct_fork(tmp_path: Path) -> None:
    fits = {2501: memory_fit.init_memory_params(DEV_SEED)}

    def _skip_first_read_but_correct_fork(params, obs_batch: np.ndarray) -> np.ndarray:
        preds = _oracle_policy_fn(params, obs_batch)
        # Break the first Q position (index 1), leave fork choice exact.
        preds[:, 1] = INSPECT_0
        return preds

    out_dir = tmp_path / "early_mismatch"
    summary = update_audit.run_audit(
        fits,
        out_dir,
        train_seeds=(DEV_SEED,),
        fresh_seeds=(DEV_SEED + 1,),
        delays=(1,),
        goals=(0,),
        iter_cases_fn=_mock_iter_cases,
        policy_fn=_skip_first_read_but_correct_fork,
    )
    fresh_double = summary["fits"]["2501"]["splits"]["FRESH"]["conditions"]["double"]
    assert fresh_double["groups_supplied_passed"] == 1
    assert fresh_double["groups_exact_passed"] == 0
    assert fresh_double["first_q_read_hits"] == 0
    assert fresh_double["second_q_read_hits"] == 8
    assert summary["fits"]["2501"]["gates"]["supplied_pass"] is True
    assert summary["fits"]["2501"]["gates"]["exact_pass"] is False

    traces = [
        json.loads(line)
        for line in (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(t["fork_correct"] and not t["exact"] for t in traces)


def test_threshold_boundaries_115_vs_116_on_128_and_subset_diagnostic() -> None:
    assert math.ceil(0.9 * 128) == 116
    assert update_audit._gate_threshold(128) == 116

    def _make_groups(n: int):
        return {(i, 1, 0) for i in range(n)}

    # Subset < 32 is inconclusive
    diag_inc = update_audit._subset_diagnostic(
        _make_groups(31), _make_groups(31), _make_groups(0), min_subset_groups=32
    )
    assert diag_inc["status"] == "inconclusive"
    assert diag_inc["double_rate"] is None

    # Subset == 32, double == 15 (< 50%) is composition_gap
    diag_gap = update_audit._subset_diagnostic(
        _make_groups(32), _make_groups(32), _make_groups(15), min_subset_groups=32
    )
    assert diag_gap["status"] == "composition_gap"
    assert diag_gap["double_rate"] == pytest.approx(15 / 32)

    # Subset == 32, double == 16 (== 50%) is no_gap
    diag_ok = update_audit._subset_diagnostic(
        _make_groups(32), _make_groups(32), _make_groups(16), min_subset_groups=32
    )
    assert diag_ok["status"] == "no_gap"
    assert diag_ok["double_rate"] == pytest.approx(0.5)


def test_dev_policy_and_replay_agree(tmp_path):
    from experiments import two_updates, update_replay

    # Synthetic split IDs route to a single DEV world, never a scored split.
    def cases(_seed, d1, goal, condition):
        return two_updates.iter_cases(DEV_SEED, d1, goal, condition)

    path = tmp_path / "dev"
    report = update_audit.run_audit(
        {DEV_SEED: memory_fit.init_memory_params(DEV_SEED)}, path,
        train_seeds=(0,), fresh_seeds=(1,), iter_cases_fn=cases,
    )
    replay = update_replay.replay_traces(
        update_replay.load_jsonl(path / "traces.jsonl"), fits=(DEV_SEED,),
        train_seeds=(0,), fresh_seeds=(1,),
    )
    assert report["num_traces"] == replay["total_rows"] == 128
    for cond, counts in replay["summary"][str(DEV_SEED)]["FRESH"].items():
        primary = report["fits"][str(DEV_SEED)]["splits"]["FRESH"]["conditions"][cond]
        assert primary["decisions_fork_correct"] == counts["individual_fork_correct"]
        assert primary["decisions_exact"] == counts["individual_exact"]


@pytest.mark.parametrize("order", [2, False, 0.1])
def test_replaced_subkey(order):
    def broken(*args):
        rows = list(_mock_iter_cases(*args))
        rows[0] = (order, *rows[0][1:])
        return rows

    with pytest.raises(ValueError, match="Invalid subkey"):
        update_audit._collect_cases(seeds=[1402], delays=[1], goals=[0],
                                    conditions=["double"], iter_cases_fn=broken)
