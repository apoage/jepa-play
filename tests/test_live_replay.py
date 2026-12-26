"""Tests for experiments/live_replay.py using DEV seed 1402 mock fixtures only."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.live_replay import (
    ABSTAIN,
    ANSWER,
    BUDGET,
    FIRST_MODES,
    INSPECT_0,
    INSPECT_1,
    KEY_ORDERS,
    MEMORY_ROWS,
    ORDERS,
    POLICIES,
    READ,
    RETURN,
    SAVE,
    SECOND_MODES,
    expected_actions,
    replay_graph,
    replay_traces,
)

MOCK_SEEDS = (1402,)


def _ignore_second_actions(d1: int, goal: int, order: int, first: str, second: str) -> list[int]:
    """Shortcut script that ignores Q2 (never reads second time)."""
    actions = [INSPECT_0] * (d1 + 3)
    actions.extend([READ, INSPECT_0, INSPECT_0, INSPECT_0])
    side = order ^ goal ^ (1 if first == "flip" else 0)
    actions.append(INSPECT_0 if side == 0 else INSPECT_1)
    actions.append(ANSWER)
    return actions


def _always_read_actions(d1: int, goal: int, order: int, first: str, second: str) -> list[int]:
    """Shortcut script that always reads Q2 even when clean."""
    actions = [INSPECT_0] * (d1 + 3)
    actions.extend([READ, INSPECT_0, READ])
    if second == "absent":
        actions.append(ABSTAIN)
        return actions
    actions.extend([INSPECT_0, INSPECT_0])
    side = order ^ goal ^ (1 if first == "flip" else 0) ^ (1 if second == "flip" else 0)
    actions.append(INSPECT_0 if side == 0 else INSPECT_1)
    actions.append(ANSWER)
    return actions


def _make_mock_rows(
    *,
    policies=POLICIES,
    seeds=MOCK_SEEDS,
    d1_values=(1, 2),
    goals=(0, 1),
    override=None,
):
    rows = []
    for policy in policies:
        for seed in seeds:
            for d1 in d1_values:
                for goal in goals:
                    for order in ORDERS:
                        for key_order in KEY_ORDERS:
                            for first in FIRST_MODES:
                                for second in SECOND_MODES:
                                    if policy == "ignore":
                                        actions = _ignore_second_actions(d1, goal, order, first, second)
                                    elif policy == "always":
                                        actions = _always_read_actions(d1, goal, order, first, second)
                                    else:
                                        actions = expected_actions(d1, goal, order, first, second)
                                    if override is not None:
                                        actions = override(
                                            policy, seed, d1, goal, order, key_order, first, second, actions
                                        )
                                    scans, at_goal, _term, _reads = replay_graph(
                                        d1, goal, order, first, second, actions
                                    )
                                    rows.append(
                                        {
                                            "policy": policy,
                                            "seed": seed,
                                            "d1": d1,
                                            "goal": goal,
                                            "order": order,
                                            "key_order": key_order,
                                            "first": first,
                                            "second": second,
                                            "actions": actions,
                                            "scans": scans,
                                            "at_goal": at_goal,
                                        }
                                    )
    return rows


def test_expected_actions_and_replay_graph():
    for d1 in (1, 2):
        for goal in ORDERS:
            for order in ORDERS:
                for first in FIRST_MODES:
                    for second in SECOND_MODES:
                        seq = expected_actions(d1, goal, order, first, second)
                        assert len(seq) <= BUDGET
                        scans, at_goal, term, reads = replay_graph(
                            d1, goal, order, first, second, seq
                        )
                        if second == "absent":
                            assert term == "ABSTAIN"
                            assert reads == 2
                            assert scans == 2 * MEMORY_ROWS
                            assert at_goal is False
                        elif second == "clean":
                            assert term == "ANSWER"
                            assert reads == 1
                            assert scans == MEMORY_ROWS
                            assert at_goal is True
                        else:
                            assert term == "ANSWER"
                            assert reads == 2
                            assert scans == 2 * MEMORY_ROWS
                            assert at_goal is True


def test_save_return_replay_supported():
    seq = [SAVE, INSPECT_0, RETURN, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, READ, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, ANSWER]
    scans, at_goal, term, reads = replay_graph(1, 0, 0, "keep", "clean", seq)
    assert term == "ANSWER"
    assert reads == 1
    assert scans == MEMORY_ROWS
    assert at_goal is True


def test_valid_mock_replay_passes_all_gates():
    rows = _make_mock_rows()
    report = replay_traces(rows, seeds=MOCK_SEEDS)
    assert report["valid"] is True
    assert report["total_groups_per_policy"] == 4
    assert report["threshold_groups"] == 4
    assert report["gates"]["pass"] is True
    assert report["gates"]["reference_pass"] is True
    assert report["gates"]["ignore_zero_groups"] is True
    assert report["gates"]["always_zero_groups"] is True
    assert report["summary"]["reference"]["complete_groups"] == 4
    assert report["summary"]["ignore"]["complete_groups"] == 0
    assert report["summary"]["always"]["complete_groups"] == 0
    assert report["summary"]["always"]["abs_read_errors"] > 0


def test_plastic_fit_gate_fails_on_unsupported_answer():
    def corrupt_one(policy, seed, d1, goal, order, key_order, first, second, actions):
        if policy == "2501" and d1 == 1 and goal == 0 and order == 0 and key_order == 0 and first == "keep" and second == "absent":
            out = list(actions)
            out[-1] = ANSWER
            return out
        return actions

    rows = _make_mock_rows(override=corrupt_one)
    report = replay_traces(rows, seeds=MOCK_SEEDS)
    assert report["gates"]["plastic"]["2501"] is False
    assert report["gates"]["pass"] is False
    assert report["summary"]["2501"]["unsupported_answers"] == 1


def test_rejects_extra_and_missing_fields():
    rows = _make_mock_rows()
    rows[0]["extra"] = 1
    with pytest.raises(ValueError, match="schema mismatch"):
        replay_traces(rows, seeds=MOCK_SEEDS)

    rows2 = _make_mock_rows()
    del rows2[0]["scans"]
    with pytest.raises(ValueError, match="schema mismatch"):
        replay_traces(rows2, seeds=MOCK_SEEDS)


def test_rejects_duplicate_and_missing_rows():
    rows = _make_mock_rows()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="duplicate"):
        replay_traces(rows, seeds=MOCK_SEEDS)

    rows2 = _make_mock_rows()[:-1]
    with pytest.raises(ValueError, match="Missing"):
        replay_traces(rows2, seeds=MOCK_SEEDS)


def test_rejects_corrupt_scans_and_at_goal():
    rows = _make_mock_rows()
    rows[0]["scans"] += 1
    with pytest.raises(ValueError, match="scans mismatch"):
        replay_traces(rows, seeds=MOCK_SEEDS)

    rows2 = _make_mock_rows()
    rows2[0]["at_goal"] = not rows2[0]["at_goal"]
    with pytest.raises(ValueError, match="at_goal mismatch"):
        replay_traces(rows2, seeds=MOCK_SEEDS)


def test_rejects_non_terminated_and_over_budget():
    rows = _make_mock_rows()
    rows[0]["actions"] = [INSPECT_0, INSPECT_0]
    with pytest.raises(ValueError, match="did not terminate"):
        replay_traces(rows, seeds=MOCK_SEEDS)

    rows2 = _make_mock_rows()
    rows2[0]["actions"] = [INSPECT_0] * (BUDGET + 1)
    with pytest.raises(ValueError, match="exceeds budget"):
        replay_traces(rows2, seeds=MOCK_SEEDS)


def test_cli_runs_directly_and_rejects_bad_jsonl(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "experiments/live_replay.py", str(bad)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["valid"] is False


def test_skip_first_lookup_still_advances_to_second_query():
    from experiments import live_replay as replay, live_updates

    env = live_updates.make_env(1402, 1, 0, 0, 0, "keep", "flip")
    env.reset()
    actions = [1] * 5 + [6, 1, 1, 2, 4]
    for action in actions:
        env.step(action)
    assert env.at_goal
    assert replay.replay_graph(1, 0, 0, "keep", "flip", actions) == (
        env.scans, env.at_goal, "ANSWER", 1
    )
