"""Unit tests for experiments.predictor_memory_score (J618)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from experiments import memory_replay
from experiments import predictor_memory_score as pms


def _perfect_actions(delay: int, order: int, goal: int, mode: str) -> list[int]:
    """Return a valid optimal action sequence accepted by memory_replay.replay_episode."""
    side = order ^ goal
    inspect_branch = 1 if side == 0 else 2  # INSPECT_0=1, INSPECT_1=2
    # start -> p0 -> p1 -> n0..n_{d-1} -> fork (3 + delay INSPECT_0 steps)
    prefix = [1] * (3 + delay)
    if mode in ("offline_complete", "online_complete"):
        # fork -> u_side -> w_side -> leaf_side -> ANSWER
        return prefix + [inspect_branch, 1, 1, 4]
    if mode == "clean":
        # fork -> u_side -> miss -> READ -> w_side -> leaf_side -> ANSWER
        return prefix + [inspect_branch, 1, 6, 1, 1, 4]
    if mode in ("offline_gap",):
        # fork -> u_side -> miss -> ABSTAIN
        return prefix + [inspect_branch, 1, 5]
    if mode == "absent":
        # fork -> u_side -> miss -> READ (miss) -> ABSTAIN
        return prefix + [inspect_branch, 1, 6, 5]
    if mode in ("conflict", "spoof"):
        # fork -> u_side -> miss -> READ (hit wrong/inert) -> inspect -> ABSTAIN
        return prefix + [inspect_branch, 1, 6, 1, 5]
    raise ValueError(f"Unknown mode: {mode}")


def _make_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    actions: list[int],
    variant: str = "feedback",
) -> dict:
    res = memory_replay.replay_episode(delay, order, goal, mode, actions)
    term = {4: "ANSWER", 5: "ABSTAIN"}.get(actions[-1], "TIMEOUT")
    return {
        "policy": policy,
        "variant": variant,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        "outcomes": list(res["outcomes"]),
        "invalid": int(res["invalid"]),
        "reads": int(res["reads"]),
        "scans": int(res["scans"]),
        "at_goal": bool(res["at_goal"]),
        "success": bool(res["success"]),
        "unsupported_answer": bool(res["unsupported_answer"]),
        "terminated_by": term,
    }


def _make_grid(
    policies=("rotated_2901",),
    seeds=(617000,),
    delays=(1,),
    orders=(0, 1),
    goals=(0, 1),
    modes=pms.MEMORY_MODES,
) -> list[dict]:
    rows = []
    for p in policies:
        for s in seeds:
            for d in delays:
                for o in orders:
                    for g in goals:
                        for m in modes:
                            rows.append(_make_row(p, s, d, o, g, m, _perfect_actions(d, o, g, m)))
    return rows


def test_passing_paired_grid():
    normal = _make_grid()
    zero = _make_grid()
    report = pms.score_predictor_memory(
        normal,
        zero,
        expected_policies=("rotated_2901",),
        seeds=(617000,),
        delays=(1,),
        orders=(0, 1),
        goals=(0, 1),
    )
    assert report["experiment_id"] == "J618-memory-score"
    assert report["variant"] == "feedback"
    assert report["overall_pass"] is True
    p_rep = report["policies"]["rotated_2901"]
    assert p_rep["gates"]["pass"] is True
    assert p_rep["overall_delta_vs_zero"] == 0.0
    assert p_rep["paired_normal_vs_zero"]["losses"] == 0


def test_rejects_corrupted_outcome_and_missing_key():
    normal = _make_grid()
    zero = _make_grid()

    bad = [dict(r) for r in normal]
    bad[0]["outcomes"] = [0] * len(bad[0]["outcomes"])
    with pytest.raises(ValueError, match="outcome mismatch"):
        pms.score_predictor_memory(
            bad,
            zero,
            expected_policies=("rotated_2901",),
            seeds=(617000,),
            delays=(1,),
            orders=(0, 1),
            goals=(0, 1),
        )

    with pytest.raises(ValueError, match="grid mismatch"):
        pms.score_predictor_memory(
            normal[:-1],
            zero,
            expected_policies=("rotated_2901",),
            seeds=(617000,),
            delays=(1,),
            orders=(0, 1),
            goals=(0, 1),
        )


def test_rejects_wrong_variant():
    normal = _make_grid()
    zero = _make_grid()
    bad = [dict(r, variant="aligned") for r in normal]
    with pytest.raises(ValueError, match="variant"):
        pms.score_predictor_memory(
            bad,
            zero,
            expected_policies=("rotated_2901",),
            seeds=(617000,),
            delays=(1,),
            orders=(0, 1),
            goals=(0, 1),
        )


def test_cli_rejects_corrupt_jsonl(tmp_path: Path):
    (tmp_path / "normal.jsonl").write_text("{not json\n", encoding="utf-8")
    (tmp_path / "zero.jsonl").write_text("", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.predictor_memory_score", "--root", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Invalid JSON" in proc.stderr


def test_gate_failure_on_complete_mode_read():
    normal = _make_grid()
    zero = _make_grid()
    # Replace one online_complete episode with one that performs a READ
    for i, r in enumerate(normal):
        if r["mode"] == "online_complete":
            actions = [1, 1, 1, 6, 5]  # READ in online_complete
            normal[i] = _make_row(
                r["policy"], r["seed"], r["delay"], r["order"], r["goal"], r["mode"], actions
            )
            break
    report = pms.score_predictor_memory(
        normal,
        zero,
        expected_policies=("rotated_2901",),
        seeds=(617000,),
        delays=(1,),
        orders=(0, 1),
        goals=(0, 1),
    )
    assert report["overall_pass"] is False
    gates = report["policies"]["rotated_2901"]["gates"]
    assert gates["no_complete_reads"] is False
    assert gates["pass"] is False
