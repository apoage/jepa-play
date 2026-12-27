"""Tests for experiments/late_score.py using synthetic records only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments import late_score


def _make_record(
    *,
    policy: str = "feedback_2901",
    seed: int = 547000,
    delay: int = 1,
    order: int = 0,
    goal: int = 0,
    variant: str = "early",
    success: bool | None = None,
    unsupported_answer: bool = False,
    reads: int = 0,
    invalid: int = 0,
    actions: List[int] | None = None,
) -> Dict[str, Any]:
    if success is None:
        success = variant != "never"
    if actions is None:
        if variant == "never":
            actions = [0, 1, 2, 0]
        elif variant == "late":
            prefix = [0] * (delay + 3)
            actions = prefix + [goal + 1]
        else:
            actions = [goal + 1] * (delay + 4)
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": "offline_complete",
        "variant": variant,
        "actions": list(actions),
        "outcomes": [1] * len(actions),
        "invalid": invalid,
        "reads": reads,
        "scans": 0,
        "at_goal": success,
        "success": success,
        "unsupported_answer": unsupported_answer,
        "terminal_match": success,
        "terminated_by": "answer",
        "error_reason": None if success else "wrong_answer",
    }


def _make_dataset(
    policies: List[str] | None = None,
    *,
    late_fail: bool = False,
    early_fail: bool = False,
) -> List[Dict[str, Any]]:
    if policies is None:
        policies = ["feedback_2901"]
    rows: List[Dict[str, Any]] = []
    for policy in policies:
        for seed in late_score.SEEDS:
            for delay in late_score.DELAYS:
                for order in late_score.ORDERS:
                    for goal in late_score.GOALS:
                        for variant in late_score.VARIANTS:
                            if variant == "early" and early_fail and seed >= 547028:
                                rec = _make_record(
                                    policy=policy,
                                    seed=seed,
                                    delay=delay,
                                    order=order,
                                    goal=goal,
                                    variant=variant,
                                    success=False,
                                )
                            elif variant == "late" and late_fail and seed >= 547028:
                                rec = _make_record(
                                    policy=policy,
                                    seed=seed,
                                    delay=delay,
                                    order=order,
                                    goal=goal,
                                    variant=variant,
                                    success=False,
                                )
                            else:
                                rec = _make_record(
                                    policy=policy,
                                    seed=seed,
                                    delay=delay,
                                    order=order,
                                    goal=goal,
                                    variant=variant,
                                )
                            rows.append(rec)
    return rows


def test_pass_all_decision() -> None:
    rows = _make_dataset()
    report = late_score.score_records(rows)
    assert report["decision"] == "test_new_memory_conditions"
    assert report["results"]["feedback_2901"]["1"]["early"] == {
        "groups": 32,
        "successes": 32,
        "unsupported": 0,
        "reads": 0,
        "invalid": 0,
        "passed": True,
    }
    assert report["results"]["feedback_2901"]["3"]["never"]["successes"] == 0
    assert report["results"]["feedback_2901"]["3"]["never"]["passed"] is True


def test_early_pass_late_fail_decision() -> None:
    rows = _make_dataset(late_fail=True)
    report = late_score.score_records(rows)
    assert report["decision"] == "prioritize_delayed_goal_learning"
    assert report["results"]["feedback_2901"]["1"]["early"]["passed"] is True
    assert report["results"]["feedback_2901"]["1"]["late"]["successes"] == 28
    assert report["results"]["feedback_2901"]["1"]["late"]["passed"] is False


def test_early_fail_inconclusive() -> None:
    rows = _make_dataset(early_fail=True)
    report = late_score.score_records(rows)
    assert report["decision"] == "inconclusive"
    assert report["results"]["feedback_2901"]["1"]["early"]["passed"] is False


def test_exact_keys_and_types_validated() -> None:
    rows = _make_dataset()
    rows[0]["extra_key"] = 1
    with pytest.raises(ValueError, match="key mismatch"):
        late_score.score_records(rows)

    rows = _make_dataset()
    del rows[0]["error_reason"]
    with pytest.raises(ValueError, match="key mismatch"):
        late_score.score_records(rows)

    rows = _make_dataset()
    rows[0]["reads"] = False  # bool is not allowed for int field
    with pytest.raises(ValueError, match="must be int"):
        late_score.score_records(rows)


def test_missing_and_duplicate_records() -> None:
    rows = _make_dataset()
    with pytest.raises(ValueError, match="Missing 1 required records"):
        late_score.score_records(rows[:-1])

    rows = _make_dataset()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="Duplicate record"):
        late_score.score_records(rows)


def test_never_trace_mismatch_rejected() -> None:
    rows = _make_dataset()
    for rec in rows:
        if (
            rec["seed"] == 547000
            and rec["delay"] == 1
            and rec["order"] == 0
            and rec["variant"] == "never"
            and rec["goal"] == 1
        ):
            rec["actions"] = [0, 1, 2, 3]
            break
    with pytest.raises(ValueError, match="Never-goal trace mismatch"):
        late_score.score_records(rows)


def test_late_prereveal_mismatch_including_truncated_length() -> None:
    rows = _make_dataset()
    for rec in rows:
        if (
            rec["seed"] == 547000
            and rec["delay"] == 1
            and rec["order"] == 0
            and rec["variant"] == "late"
            and rec["goal"] == 1
        ):
            # Reveal index is delay+3 = 4; truncate to length 3
            rec["actions"] = [0, 0, 0]
            rec["outcomes"] = [1, 1, 1]
            break
    with pytest.raises(ValueError, match="Late pre-reveal trace mismatch"):
        late_score.score_records(rows)


def test_cli_prints_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ep_path = tmp_path / "episodes.jsonl"
    rows = _make_dataset([f"rotated_{seed}" for seed in range(2901, 2904)])
    with ep_path.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec) + "\n")
    rc = late_score.main(["--episodes", str(ep_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "test_new_memory_conditions"
    assert "rotated_2901" in out["results"]


def test_cli_rejects_missing_policy(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text("\n".join(map(json.dumps, _make_dataset(["rotated_2901"]))))
    with pytest.raises(ValueError, match="all three"):
        late_score.main(["--episodes", str(path)])
