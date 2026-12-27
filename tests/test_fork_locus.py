"""CPU unit tests for experiments.fork_locus using synthetic DEV mocks (11..13)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments import fork_locus, reveal_eval
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1

DEV_SEEDS = (11, 12, 13)


def _make_record(
    *,
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    variant: str,
    actions: List[int],
    success: bool = True,
    invalid: int = 0,
    reads: int = 0,
    unsupported_answer: bool = False,
) -> Dict[str, Any]:
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": "offline_complete",
        "variant": variant,
        "actions": list(actions),
        "outcomes": [0] * len(actions),
        "invalid": invalid,
        "reads": reads,
        "scans": 0,
        "at_goal": success,
        "success": success,
        "unsupported_answer": unsupported_answer,
        "terminal_match": success,
        "terminated_by": "answer" if actions and actions[-1] == ANSWER else "abstain",
        "error_reason": None if success else "mock_failure",
    }


def _build_arm_records(overrides: Dict[tuple, Dict[str, Any]] | None = None) -> List[Dict[str, Any]]:
    overrides = overrides or {}
    records: List[Dict[str, Any]] = []
    for policy in reveal_eval.POLICIES:
        for seed in DEV_SEEDS:
            for delay in reveal_eval.DELAYS:
                for order in reveal_eval.ORDERS:
                    for goal in reveal_eval.GOALS:
                        for variant in reveal_eval.VARIANTS:
                            if variant == "never":
                                actions = [INSPECT_0] * (delay + 3) + [ABSTAIN]
                                success = False
                            elif delay == 1 and variant == "late":
                                actions = fork_locus.expert_actions(order, goal)
                                success = True
                            else:
                                actions = [INSPECT_0] * (delay + 3) + [ANSWER]
                                success = True

                            rec = _make_record(
                                policy=policy,
                                seed=seed,
                                delay=delay,
                                order=order,
                                goal=goal,
                                variant=variant,
                                actions=actions,
                                success=success,
                            )
                            key = (policy, seed, delay, order, goal, variant)
                            if key in overrides:
                                rec.update(overrides[key])
                            records.append(rec)
    return records


def test_expert_actions_and_classify_deviation() -> None:
    assert fork_locus.expert_actions(0, 0) == [1, 1, 1, 1, 1, 1, 1, 4]
    assert fork_locus.expert_actions(1, 0) == [1, 1, 1, 1, 2, 1, 1, 4]
    assert fork_locus.expert_actions(0, 1) == [1, 1, 1, 1, 2, 1, 1, 4]
    assert fork_locus.expert_actions(1, 1) == [1, 1, 1, 1, 1, 1, 1, 4]

    assert fork_locus.classify_deviation([1, 1, 1, 1, 1, 1, 1, 4], 0, 0) == "exact_match"
    assert fork_locus.classify_deviation([1, 2, 1, 1, 1, 1, 1, 4], 0, 0) == "before_fork"
    assert fork_locus.classify_deviation([1, 1, 1, 1, 2, 1, 1, 4], 0, 0) == "at_fork"
    assert fork_locus.classify_deviation([1, 1, 1, 1, 1, 2, 1, 4], 0, 0) == "after_fork"
    assert fork_locus.classify_deviation([1, 1, 1, 1, 1, 1, 1], 0, 0) == "after_fork"


def test_analyze_eval_dir_counts_all_classes(tmp_path: Path) -> None:
    p1, p2, p3 = reveal_eval.POLICIES
    detached_overrides = {
        # before_fork (deviates at t2) - matched pre-reveal pair for (p1, 11, 1, 0, *, late)
        (p1, 11, 1, 0, 0, "late"): {
            "actions": [INSPECT_0, INSPECT_0, INSPECT_1, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, ANSWER],
            "success": False,
        },
        (p1, 11, 1, 0, 1, "late"): {
            "actions": [INSPECT_0, INSPECT_0, INSPECT_1, INSPECT_0, INSPECT_1, INSPECT_0, INSPECT_0, ANSWER],
            "success": False,
        },
        # at_fork (deviates at t4)
        (p2, 12, 1, 1, 0, "late"): {
            "actions": [INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, ANSWER],
            "success": False,
        },
        # after_fork (deviates at t6) via invalid > 0
        (p2, 12, 1, 1, 1, "late"): {
            "actions": [INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_1, ANSWER],
            "success": True,
            "invalid": 1,
        },
        # exact_match failed via reads > 0
        (p3, 13, 1, 0, 0, "late"): {
            "actions": fork_locus.expert_actions(0, 0),
            "success": True,
            "reads": 1,
        },
        # exact_match failed via unsupported_answer
        (p3, 13, 1, 0, 1, "late"): {
            "actions": fork_locus.expert_actions(0, 1),
            "success": True,
            "unsupported_answer": True,
        },
    }

    for arm, overrides in (("joint", {}), ("detached", detached_overrides)):
        arm_dir = tmp_path / arm
        arm_dir.mkdir(parents=True)
        recs = _build_arm_records(overrides)
        with (arm_dir / "episodes.jsonl").open("w", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(json.dumps(rec) + "\n")

    report = fork_locus.analyze_eval_dir(tmp_path, seeds=DEV_SEEDS)
    assert set(report["arms"].keys()) == set(reveal_eval.ARMS)
    for policy in reveal_eval.POLICIES:
        assert report["arms"]["joint"][policy]["total"] == len(DEV_SEEDS) * 4
        assert report["arms"]["joint"][policy]["failed"] == 0
        assert report["arms"]["joint"][policy]["at_fork_frac"] is None

    assert report["arms"]["detached"][p1]["failed"] == 2
    assert report["arms"]["detached"][p1]["before_fork"] == 2

    assert report["arms"]["detached"][p2]["failed"] == 2
    assert report["arms"]["detached"][p2]["at_fork"] == 1
    assert report["arms"]["detached"][p2]["after_fork"] == 1
    assert report["arms"]["detached"][p2]["at_fork_frac"] == pytest.approx(0.5)

    assert report["arms"]["detached"][p3]["failed"] == 2
    assert report["arms"]["detached"][p3]["exact_match"] == 2


def test_analyze_records_rejects_bad_policy() -> None:
    recs = _build_arm_records()
    recs[0]["policy"] = "unexpected_policy"
    with pytest.raises(ValueError, match="Policy mismatch"):
        fork_locus.analyze_records(recs, seeds=DEV_SEEDS)
