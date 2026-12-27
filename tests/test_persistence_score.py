"""Unit tests for J467 persistence_score using tiny fabricated DEV fixtures."""

from __future__ import annotations

import json
from pathlib import Path
import random

import pytest

from experiments import memory_replay
from experiments import persistence_score as ps

DEV_SEED = 1402
POLICIES = ("rotated_2901", "rotated_2902", "rotated_2903")


def _optimal_memory_actions(delay: int, order: int, goal: int, mode: str) -> list[int]:
    """Build valid optimal action sequence matching memory_replay rules."""
    correct_side = order ^ goal
    # start -> p0 -> p1 -> n0..n{d-1} -> fork
    actions = [memory_replay.INSPECT_0] * (3 + delay)
    actions.append(
        memory_replay.INSPECT_0 if correct_side == 0 else memory_replay.INSPECT_1
    )
    if mode in memory_replay.COMPLETE_MODES:
        # u -> w -> leaf -> ANSWER
        actions.extend(
            [memory_replay.INSPECT_0, memory_replay.INSPECT_0, memory_replay.ANSWER]
        )
    elif mode == "offline_gap":
        # u -> missing edge -> ABSTAIN
        actions.extend([memory_replay.INSPECT_0, memory_replay.ABSTAIN])
    elif mode == "clean":
        # u -> miss -> READ(w) -> INSPECT_0(leaf) -> ANSWER
        actions.extend(
            [
                memory_replay.INSPECT_0,
                memory_replay.READ,
                memory_replay.INSPECT_0,
                memory_replay.ANSWER,
            ]
        )
    elif mode == "absent":
        # absent: u -> miss -> READ -> ABSTAIN
        actions.extend(
            [memory_replay.INSPECT_0, memory_replay.READ, memory_replay.ABSTAIN]
        )
    else:
        # conflict, spoof: u -> miss -> READ -> INSPECT_0 -> ABSTAIN
        actions.extend(
            [
                memory_replay.INSPECT_0,
                memory_replay.READ,
                memory_replay.INSPECT_0,
                memory_replay.ABSTAIN,
            ]
        )
    return actions


def _make_memory_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    actions: list[int],
    *,
    variant: str = "aligned",
) -> dict:
    res = memory_replay.replay_episode(delay, order, goal, mode, actions)
    return {
        "policy": policy,
        "variant": variant,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        "outcomes": res["outcomes"],
        "invalid": res["invalid"],
        "reads": res["reads"],
        "scans": res["scans"],
        "at_goal": res["at_goal"],
        "success": res["success"],
        "unsupported_answer": res["unsupported_answer"],
        "terminated_by": "ANSWER" if actions[-1] == memory_replay.ANSWER else "ABSTAIN",
    }


def _build_memory_rows(
    *,
    seeds=(1402,),
    delays=(1,),
    orders=(0, 1),
    goals=(0, 1),
    modes=ps.MEMORY_MODES,
    force_complete_read_for=None,
) -> list[dict]:
    rows = []
    for p in POLICIES:
        for s in seeds:
            for d in delays:
                for o in orders:
                    for g in goals:
                        for m in modes:
                            actions = _optimal_memory_actions(d, o, g, m)
                            if (
                                force_complete_read_for == (p, m)
                                and m in ps.COMPLETE_MODES
                            ):
                                # Insert an unnecessary READ at u_correct before moving to w
                                idx = 2 + d + 1
                                actions = actions[:idx] + [memory_replay.READ] + actions[idx:]
                            rows.append(_make_memory_row(p, s, d, o, g, m, actions))
    return rows


def _fake_tail_report(
    deep_passed_by_policy: dict[str, int],
    *,
    shallow_rate: float = 1.0,
    imm_rate: float = 1.0,
    unsupported: int = 0,
    probe_ceiling_ok: bool = True,
    deep_total: int = 20,
) -> dict:
    labels = {}
    for p in POLICIES:
        dp = deep_passed_by_policy[p]
        labels[f"{p}:feedback"] = {
            "overall": {
                "count": 100,
                "success": 95,
                "success_rate": 0.95,
                "unsupported": unsupported,
                "invalid": 0,
                "reads": 0,
                "scans": 0,
                "timeouts": 0,
            },
            "by_mode": {"immediate": {"success_rate": imm_rate}},
            "pairs": {
                "shallow": {"total": 20, "passed": int(20 * shallow_rate), "rate": shallow_rate},
                "deep": {"total": deep_total, "passed": dp, "rate": dp / deep_total},
                "overall": {"total": 40, "passed": 40, "rate": 1.0},
            },
        }
    return {"held_out": True, "labels": labels, "probe_ceiling_ok": probe_ceiling_ok}


def _fake_script_rows(actions=(1, 4)) -> list[dict]:
    return [
        {"policy": "script", "variant": "probe", "key": [0, 1, 0, "immediate"], "actions": list(actions)}
    ]


def test_adopt_when_all_gates_pass():
    rng = random.Random(DEV_SEED)
    _ = rng.random()
    probe_mem = _build_memory_rows()
    treat_mem = _build_memory_rows()
    probe_script = _fake_script_rows()
    treat_script = _fake_script_rows()

    reports = [
        _fake_tail_report({"rotated_2901": 16, "rotated_2902": 17, "rotated_2903": 16}),
        _fake_tail_report({"rotated_2901": 19, "rotated_2902": 19, "rotated_2903": 19}),
    ]
    it = iter(reports)

    result = ps.score_persistence(
        probe_script,
        treat_script,
        probe_mem,
        treat_mem,
        memory_seeds=(1402,),
        memory_delays=(1,),
        score_tail_fn=lambda rows, **kw: next(it),
    )
    assert result["pass"] is True
    assert result["decision"] == "adopt"
    assert result["aggregate"]["deep_gain_ge_5pp"] is True
    assert result["script"]["perfect"] is True
    assert result["script"]["rows_match"] is True


def test_reject_on_complete_mode_read():
    probe_mem = _build_memory_rows()
    treat_mem = _build_memory_rows(force_complete_read_for=("rotated_2903", "online_complete"))
    reports = [
        _fake_tail_report({"rotated_2901": 16, "rotated_2902": 16, "rotated_2903": 16}),
        _fake_tail_report({"rotated_2901": 19, "rotated_2902": 19, "rotated_2903": 19}),
    ]
    it = iter(reports)

    result = ps.score_persistence(
        _fake_script_rows(),
        _fake_script_rows(),
        probe_mem,
        treat_mem,
        memory_seeds=(1402,),
        memory_delays=(1,),
        score_tail_fn=lambda rows, **kw: next(it),
    )
    assert result["pass"] is False
    assert result["decision"] == "reject"
    assert result["per_policy"]["rotated_2903"]["gates"]["memory_complete_zero_reads"] is False


def test_reject_on_script_mismatch():
    mem = _build_memory_rows()
    reports = [
        _fake_tail_report({"rotated_2901": 16, "rotated_2902": 16, "rotated_2903": 16}),
        _fake_tail_report({"rotated_2901": 19, "rotated_2902": 19, "rotated_2903": 19}),
    ]
    it = iter(reports)

    result = ps.score_persistence(
        _fake_script_rows(actions=(1, 4)),
        _fake_script_rows(actions=(1, 5)),
        mem,
        mem,
        memory_seeds=(1402,),
        memory_delays=(1,),
        score_tail_fn=lambda rows, **kw: next(it),
    )
    assert result["pass"] is False
    assert result["script"]["rows_match"] is False


def test_memory_replay_validates_duplicates_and_outcomes():
    rows = _build_memory_rows()
    with pytest.raises(ValueError, match="duplicate"):
        ps.score_memory_rows(rows + [rows[0]], seeds=(1402,), delays=(1,))

    bad = [dict(r) for r in rows]
    bad[0]["outcomes"] = [99] * len(bad[0]["outcomes"])
    with pytest.raises(ValueError, match="outcome mismatch"):
        ps.score_memory_rows(bad, seeds=(1402,), delays=(1,))


def test_cli_refuses_overwrite(tmp_path: Path):
    out = tmp_path / "existing.json"
    out.write_text("{}\n", encoding="utf-8")
    code = ps.main(["--root", str(tmp_path), "--out", str(out)])
    assert code == 2


@pytest.mark.parametrize("field,value", [("terminated_by", "TIMEOUT"), ("success", "false"), ("goal", False)])
def test_bad_memory_record(field, value):
    mode = "offline_complete"
    row = _make_memory_row(POLICIES[0], DEV_SEED, 1, 0, 0, mode, _optimal_memory_actions(1, 0, 0, mode))
    row[field] = value
    with pytest.raises(ValueError, match="termination|requires"):
        ps.score_memory_rows([row], expected_policies=POLICIES[:1], seeds=(DEV_SEED,),
                             delays=(1,), orders=(0,), goals=(0,), modes=(mode,))


def test_pair_needs_both_outcomes(monkeypatch):
    from experiments import hidden_tail_score
    monkeypatch.setattr(hidden_tail_score, "replay_case", lambda key, actions, world: {"success": actions[0] == 4})
    rows = [dict(policy=POLICIES[0], key=[0, 1, 0, "deep_" + mode], actions=[action], invalid=0)
            for mode, action in (("hit", 4), ("miss", 5))]
    worlds = {tuple(row["key"]): None for row in rows}
    maps, _ = ps._tail_paired_maps(rows, worlds, POLICIES[0])
    assert maps["deep"] == {(0, 1, 0): False}
    rows[1]["actions"] = [4]
    new, _ = ps._tail_paired_maps(rows, worlds, POLICIES[0])
    assert ps._paired_counts(maps["deep"], new["deep"])["wins"] == 1
