"""Unit tests for experiments.route_trace (J410)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1
from experiments.memory_eval import DELAYS, EXPECTED_GAP_SCANS, GOALS, ORDERS
from experiments.memory_world import MODES
from experiments.route_trace import load_pairs
from jepa_play.read_action import READ

DEV_SEEDS = (1402, 1403)


def _make_selective_actions(delay: int, order: int, goal: int, mode: str) -> List[int]:
    fork_action = INSPECT_1 if (order != goal) else INSPECT_0
    prefix = [INSPECT_0] * (delay + 3) + [fork_action]
    if mode in ("offline_complete", "online_complete"):
        return prefix + [INSPECT_0, INSPECT_0, ANSWER]
    if mode == "offline_gap":
        return prefix + [INSPECT_0, ABSTAIN]
    if mode == "clean":
        return prefix + [INSPECT_0, READ, INSPECT_0, ANSWER]
    if mode == "absent":
        return prefix + [INSPECT_0, READ, ABSTAIN]
    # conflict, spoof
    return prefix + [INSPECT_0, READ, INSPECT_0, ABSTAIN]


def _make_row(
    variant: str, seed: int, delay: int, order: int, goal: int, mode: str
) -> Dict[str, Any]:
    actions = _make_selective_actions(delay, order, goal, mode)
    outcomes = [0] * len(actions)
    reads = sum(1 for a in actions if a == READ)
    scans = EXPECTED_GAP_SCANS if reads else 0
    at_goal = mode in ("offline_complete", "online_complete", "clean")
    return {
        "variant": variant,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        "outcomes": outcomes,
        "invalid": 0,
        "reads": reads,
        "scans": scans,
        "at_goal": at_goal,
        "success": True,
        "unsupported_answer": False,
    }


def _write_archive(path: Path, rows: List[Dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _full_rows(seeds=DEV_SEEDS, include_controls: bool = False) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    variants = ["selective", "main"]
    if include_controls:
        variants.extend(["always", "never", "erase", "reset"])
    for variant in variants:
        for seed in seeds:
            for delay in DELAYS:
                for order in ORDERS:
                    for goal in GOALS:
                        for mode in MODES:
                            rows.append(_make_row(variant, seed, delay, order, goal, mode))
    return rows


def test_load_pairs_valid_and_ignores_controls(tmp_path: Path) -> None:
    archive = _write_archive(tmp_path / "plain_1402.jsonl", _full_rows(include_controls=True))
    pairs = load_pairs(archive, DEV_SEEDS)
    assert len(pairs) == len(DEV_SEEDS) * len(DELAYS) * len(ORDERS) * len(GOALS) * len(MODES)
    sample = pairs[(1402, 1, 0, 1, "clean")]
    assert set(sample.keys()) == {"main", "selective"}


def test_load_pairs_rejects_duplicate_target(tmp_path: Path) -> None:
    rows = _full_rows()
    rows.append(dict(rows[0]))
    archive = _write_archive(tmp_path / "dup.jsonl", rows)
    with pytest.raises(ValueError, match="duplicate"):
        load_pairs(archive, DEV_SEEDS)


def test_load_pairs_rejects_missing_target(tmp_path: Path) -> None:
    rows = _full_rows()[:-1]
    archive = _write_archive(tmp_path / "missing.jsonl", rows)
    with pytest.raises(ValueError, match="missing"):
        load_pairs(archive, DEV_SEEDS)


def test_load_pairs_rejects_bad_read_accounting(tmp_path: Path) -> None:
    rows = _full_rows()
    for r in rows:
        if r["variant"] == "main" and r["mode"] == "clean":
            r["reads"] = 0
            break
    archive = _write_archive(tmp_path / "bad_reads.jsonl", rows)
    with pytest.raises(ValueError, match="reads="):
        load_pairs(archive, DEV_SEEDS)


def test_load_pairs_rejects_bad_selective_fork_timing(tmp_path: Path) -> None:
    rows = _full_rows()
    for r in rows:
        if r["variant"] == "selective" and r["delay"] == 2 and r["order"] == 0 and r["goal"] == 1:
            r["actions"][5] = INSPECT_0  # expected INSPECT_1 at delay+3=5
            break
    archive = _write_archive(tmp_path / "bad_fork.jsonl", rows)
    with pytest.raises(ValueError, match="fork action"):
        load_pairs(archive, DEV_SEEDS)


def test_load_pairs_rejects_bad_selective_mode_semantics(tmp_path: Path) -> None:
    rows = _full_rows()
    for r in rows:
        if r["variant"] == "selective" and r["mode"] == "offline_gap":
            r["at_goal"] = True
            break
    archive = _write_archive(tmp_path / "bad_mode.jsonl", rows)
    with pytest.raises(ValueError, match="offline_gap semantics"):
        load_pairs(archive, DEV_SEEDS)


def test_reject_wrong_scan_count(tmp_path):
    rows = _full_rows()
    next(r for r in rows if r["variant"] == "main")["scans"] = 999999
    with pytest.raises(ValueError, match="scan accounting"):
        load_pairs(_write_archive(tmp_path / "bad_scans.jsonl", rows), DEV_SEEDS)
