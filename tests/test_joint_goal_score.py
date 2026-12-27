"""Tests for experiments/joint_goal_score.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments import joint_goal_score as jgs


def _fake_replay(delay: int, order: int, goal: int, mode: str, actions: List[int]) -> Dict[str, Any]:
    success = actions[-1] == 4
    at_goal = actions[-1] == 4
    return {
        "outcomes": [0 for _ in actions],
        "invalid": 0,
        "reads": 0,
        "scans": 0,
        "at_goal": at_goal,
        "success": success,
        "unsupported_answer": False,
    }


def _make_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    *,
    success: bool = True,
    actions: List[int] | None = None,
    at_goal: bool | None = None,
    variant: str = "feedback",
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    if actions is None:
        actions = [0, 1, 2, 3, 4] if success else [0, 1, 2, 3, 5]
    if at_goal is None:
        at_goal = success
    terminal = {4: "ANSWER", 5: "ABSTAIN"}.get(actions[-1], "TIMEOUT")
    row: Dict[str, Any] = {
        "variant": variant,
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        "outcomes": [0 for _ in actions],
        "invalid": 0,
        "reads": 0,
        "scans": 0,
        "at_goal": at_goal,
        "success": success,
        "unsupported_answer": False,
        "terminated_by": terminal,
    }
    if extra:
        row.update(extra)
    return row


def _build_grid(
    policies=("rotated_2901",),
    seeds=(625000, 625001),
    delays=(1, 3),
    orders=(0, 1),
    goals=(0, 1),
    modes=("clean",),
    fail_seeds=(),
    extra: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    rows = []
    for p in policies:
        for s in seeds:
            for d in delays:
                for o in orders:
                    for g in goals:
                        for m in modes:
                            ok = s not in fail_seeds
                            rows.append(
                                _make_row(p, s, d, o, g, m, success=ok, extra=extra)
                            )
    return rows


def test_score_joint_goal_passes_with_strong_margin() -> None:
    seeds = tuple(range(625000, 625016))
    early = _build_grid(seeds=seeds)
    normal = _build_grid(seeds=seeds)
    reverse = _build_grid(seeds=seeds, fail_seeds=seeds[:10])
    erased = _build_grid(seeds=seeds, fail_seeds=seeds[:10])

    report = jgs.score_joint_goal(
        early,
        normal,
        reverse,
        erased,
        expected_policies=("rotated_2901",),
        seeds=seeds,
        delays=(1, 3),
        orders=(0, 1),
        goals=(0, 1),
        modes=("clean",),
        replay_fn=_fake_replay,
    )

    assert report["overall_pass"] is True
    p = report["policies"]["rotated_2901"]
    assert p["pass"] is True
    assert p["strict_groups"]["total_per_mode"] == 32
    assert p["strict_groups"]["by_condition"]["normal"]["clean"] == 32
    assert p["strict_groups"]["margin_vs_reverse"]["clean"] == 20
    assert p["strict_groups"]["margin_vs_erased"]["clean"] == 20
    assert p["clean_abstentions_without_goal"] == 0
    assert p["action_coverage"]["normal"]["unique_actions_seen"] == [0, 1, 2, 3, 4]
    assert p["action_coverage"]["normal"]["all_actions_covered"] is False


def test_score_joint_goal_fails_insufficient_margin() -> None:
    seeds = tuple(range(625000, 625016))
    early = _build_grid(seeds=seeds)
    normal = _build_grid(seeds=seeds)
    reverse = _build_grid(seeds=seeds, fail_seeds=seeds[:2])
    erased = _build_grid(seeds=seeds, fail_seeds=seeds[:10])

    report = jgs.score_joint_goal(
        early,
        normal,
        reverse,
        erased,
        expected_policies=("rotated_2901",),
        seeds=seeds,
        delays=(1, 3),
        orders=(0, 1),
        goals=(0, 1),
        modes=("clean",),
        replay_fn=_fake_replay,
    )

    assert report["overall_pass"] is False
    p = report["policies"]["rotated_2901"]
    assert p["gates"]["margin_vs_reverse_ok"] is False
    assert p["gates"]["margin_vs_erased_ok"] is True
    assert p["pass"] is False


def test_score_joint_goal_rejects_inconsistent_metadata() -> None:
    early = _build_grid(extra={"family": "live"})
    normal = _build_grid(extra={"family": "visibility"})
    reverse = _build_grid(extra={"family": "live"})
    erased = _build_grid(extra={"family": "live"})

    with pytest.raises(ValueError, match="Inconsistent metadata"):
        jgs.score_joint_goal(
            early,
            normal,
            reverse,
            erased,
            expected_policies=("rotated_2901",),
            seeds=(625000, 625001),
            delays=(1, 3),
            orders=(0, 1),
            goals=(0, 1),
            modes=("clean",),
            replay_fn=_fake_replay,
        )


def test_score_joint_goal_rejects_incomplete_control_grid() -> None:
    early = _build_grid()
    normal = _build_grid()
    reverse = _build_grid()[:-1]
    erased = _build_grid()

    with pytest.raises(ValueError, match="memory grid mismatch"):
        jgs.score_joint_goal(
            early,
            normal,
            reverse,
            erased,
            expected_policies=("rotated_2901",),
            seeds=(625000, 625001),
            delays=(1, 3),
            orders=(0, 1),
            goals=(0, 1),
            modes=("clean",),
            replay_fn=_fake_replay,
        )


def test_cli_missing_file_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="early.jsonl"):
        jgs.main(["--root", str(tmp_path)])


def test_required_gap_abstentions_and_read_coverage():
    rows = [dict(policy="p", mode=m, actions=[5], at_goal=False)
            for m in ("offline_gap", "absent", "conflict", "spoof")]
    assert jgs._count_abstentions_without_goal(rows, policy="p") == 0
    rows.append(dict(policy="p", mode="clean", actions=list(range(6)), at_goal=False))
    assert jgs._count_abstentions_without_goal(rows, policy="p") == 1
    assert not jgs._action_coverage(rows, policy="p")["all_actions_covered"]
    rows[0]["actions"].insert(0, 6)
    assert jgs._action_coverage(rows, policy="p")["all_actions_covered"]


def test_real_replay_clean_only_control_margin():
    from experiments import memory_replay

    rows, controls = [], []
    for mode in memory_replay.MODES:
        for order in (0, 1):
            for goal in (0, 1):
                prefix = [1] * 4 + [1 + (order ^ goal), 1]
                suffix = {
                    "offline_complete": [1, 4], "online_complete": [1, 4],
                    "offline_gap": [5], "clean": [6, 1, 4], "absent": [6, 5],
                    "conflict": [6, 1, 5], "spoof": [6, 1, 5],
                }[mode]
                for batch in (rows, controls):
                    actions = [5] if batch is controls and mode == "clean" else prefix + suffix
                    outcome = memory_replay.replay_episode(1, order, goal, mode, actions)
                    batch.append(dict(policy="p", variant="feedback", seed=11, delay=1,
                                      order=order, goal=goal, mode=mode, actions=actions,
                                      terminated_by={4: "ANSWER", 5: "ABSTAIN"}[actions[-1]],
                                      **outcome))
    result = jgs.score_joint_goal(rows, rows, controls, controls,
                                  expected_policies=("p",), seeds=(11,), delays=(1,),
                                  min_normal_clean_groups=1, min_group_margin_vs_control=1)
    assert result["overall_pass"]
