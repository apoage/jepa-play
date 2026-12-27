"""Unit and mock tests for experiments.contrast_score (J578)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

from experiments import contrast_score
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1


def _make_episode(
    *,
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    variant: str,
    actions: List[int],
    success: bool = True,
    unsupported_answer: bool = False,
    terminated_by: str = "ANSWER",
) -> Dict[str, Any]:
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": "offline_complete",
        "variant": variant,
        "actions": actions,
        "outcomes": [],
        "reads": 0,
        "scans": 0,
        "invalid": 0,
        "at_goal": success,
        "success": success,
        "unsupported_answer": unsupported_answer,
        "terminal_match": success,
        "terminated_by": terminated_by,
        "error_reason": "",
    }


def _build_arm_records(
    *,
    seeds: Sequence[int],
    policies: Sequence[str],
    fork_ok_by_delay: Dict[int, bool] = None,
    reverse_fork: bool = False,
) -> List[Dict[str, Any]]:
    fork_ok_by_delay = fork_ok_by_delay or {1: True, 3: True}
    records: List[Dict[str, Any]] = []
    for policy in policies:
        for seed in seeds:
            for delay in (1, 3):
                for order in (0, 1):
                    for goal in (0, 1):
                        want_flip = (order ^ goal) == 1
                        if reverse_fork:
                            want_flip = not want_flip
                        fork_action = INSPECT_1 if want_flip else INSPECT_0
                        if not fork_ok_by_delay.get(delay, True):
                            fork_action = INSPECT_0 if want_flip else INSPECT_1
                        good_actions = [INSPECT_0] * (delay + 3) + [fork_action, ANSWER]
                        for variant in ("early", "late", "never"):
                            if variant == "never":
                                actions = [ABSTAIN]
                                term = "ABSTAIN"
                            else:
                                actions = list(good_actions)
                                term = "ANSWER"
                            records.append(
                                _make_episode(
                                    policy=policy,
                                    seed=seed,
                                    delay=delay,
                                    order=order,
                                    goal=goal,
                                    variant=variant,
                                    actions=actions,
                                    terminated_by=term,
                                )
                            )
    return records


def _write_root(
    tmp_path: Path,
    arm_data: Dict[str, List[Dict[str, Any]]],
) -> Path:
    for arm, records in arm_data.items():
        arm_dir = tmp_path / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        with (arm_dir / "episodes.jsonl").open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
    return tmp_path


class _FakeLiveContract:
    """Configurable stand-in for ``experiments.live_contract``."""

    def __init__(self, overrides: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] | None = None):
        self.overrides = overrides or {}
        self.calls: List[int] = []

    def score(self, records, *, seeds, policies, threshold=29):
        self.calls.append(threshold)
        results: Dict[str, Any] = {}
        passed_by_delay: Dict[str, bool] = {}
        # Identify arm from a sentinel on the first record if present.
        arm = records[0].get("_arm", "normal")
        arm_ov = self.overrides.get(arm, {})
        for p in policies:
            results[p] = {}
            for d in (1, 3):
                d_key = str(d)
                results[p][d_key] = {}
                for v in ("early", "late", "never"):
                    ov = arm_ov.get(d_key, {}).get(v, {})
                    if v == "never":
                        bucket = {
                            "successes": ov.get("successes", 0),
                            "unsupported": ov.get("unsupported", 0),
                            "reads": ov.get("reads", 0),
                            "invalid": ov.get("invalid", 0),
                            "answers": ov.get("answers", 0),
                            "timeouts": ov.get("timeouts", 0),
                            "abstentions": ov.get("abstentions", len(seeds) * 4),
                            "passed": ov.get("passed", True),
                        }
                    else:
                        succ = ov.get("successes", 30 if arm == "normal" else 5)
                        unsupp = ov.get("unsupported", 0)
                        timeouts = ov.get("timeouts", 0)
                        bucket = {
                            "successes": succ,
                            "unsupported": unsupp,
                            "reads": ov.get("reads", 0),
                            "invalid": ov.get("invalid", 0),
                            "answers": ov.get("answers", len(seeds) * 4),
                            "timeouts": timeouts,
                            "abstentions": ov.get("abstentions", 0),
                            "passed": ov.get(
                                "passed",
                                succ >= threshold and unsupp == 0 and timeouts == 0,
                            ),
                        }
                    results[p][d_key][v] = bucket
        for d in (1, 3):
            d_key = str(d)
            passed_by_delay[d_key] = all(
                results[p][d_key][v]["passed"]
                for p in policies
                for v in ("early", "late", "never")
            )
        return {"results": results, "passed_by_delay": passed_by_delay}


def _tag_arm(records: List[Dict[str, Any]], arm: str) -> List[Dict[str, Any]]:
    for r in records:
        r["_arm"] = arm
    return records


def test_late_fork_correct_prefix_and_action():
    # d1 -> fork at step 4 (delay+3)
    good = _make_episode(
        policy="p0", seed=0, delay=1, order=0, goal=1, variant="late",
        actions=[INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_1, ANSWER],
    )
    wrong_action = _make_episode(
        policy="p0", seed=1, delay=1, order=0, goal=1, variant="late",
        actions=[INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, ANSWER],
    )
    wrong_prefix = _make_episode(
        policy="p0", seed=2, delay=1, order=0, goal=1, variant="late",
        actions=[INSPECT_1, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_1, ANSWER],
    )
    truncated = _make_episode(
        policy="p0", seed=3, delay=1, order=0, goal=1, variant="late",
        actions=[INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0],
    )
    early_ignored = _make_episode(
        policy="p0", seed=4, delay=1, order=0, goal=1, variant="early",
        actions=[INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_1, ANSWER],
    )
    assert contrast_score.late_fork_correct(
        [good, wrong_action, wrong_prefix, truncated, early_ignored], delay=1
    ) == 1


def test_score_root_passes_and_calls_live_contract_twice_per_arm(tmp_path, monkeypatch):
    seeds = list(range(11, 43))  # 32 seeds -> 128 late episodes
    policies = ["rotated_2901"]
    arm_data = {
        "normal": _tag_arm(_build_arm_records(seeds=seeds, policies=policies), "normal"),
        "reverse": _tag_arm(_build_arm_records(seeds=seeds, policies=policies, reverse_fork=True), "reverse"),
        "erased": _tag_arm(_build_arm_records(seeds=seeds, policies=policies), "erased"),
    }
    root = _write_root(tmp_path, arm_data)
    fake = _FakeLiveContract()
    monkeypatch.setattr(contrast_score, "_get_live_contract", lambda: fake)

    report = contrast_score.score_root(root, seeds=seeds, policies=policies)
    assert report["passed"] is True
    assert report["downstream_failures"] == []
    assert report["fork_correct"]["normal"]["rotated_2901"]["1"] == 128
    assert report["fork_correct"]["normal"]["rotated_2901"]["3"] == 128
    assert report["fork_correct"]["reverse"]["rotated_2901"]["1"] == 0
    assert report["fork_correct"]["reverse"]["rotated_2901"]["3"] == 0
    assert report["gains"]["rotated_2901"]["1"]["vs_erased"] == 25
    assert report["gains"]["rotated_2901"]["1"]["vs_reverse"] == 25
    assert fake.calls == [29, 26, 29, 26, 29, 26]


def test_score_root_flags_good_fork_but_failed_downstream(tmp_path, monkeypatch):
    seeds = list(range(11, 43))
    policies = ["rotated_2901"]
    arm_data = {
        "normal": _tag_arm(_build_arm_records(seeds=seeds, policies=policies), "normal"),
        "reverse": _tag_arm(_build_arm_records(seeds=seeds, policies=policies, reverse_fork=True), "reverse"),
        "erased": _tag_arm(_build_arm_records(seeds=seeds, policies=policies), "erased"),
    }
    root = _write_root(tmp_path, arm_data)
    fake = _FakeLiveContract(
        overrides={
            "normal": {
                "3": {"late": {"successes": 20, "timeouts": 0}},
            }
        }
    )
    monkeypatch.setattr(contrast_score, "_get_live_contract", lambda: fake)

    report = contrast_score.score_root(root, seeds=seeds, policies=policies)
    assert report["passed"] is False
    assert report["checks"]["rotated_2901"]["3"]["normal_fork_ok"] is True
    assert report["checks"]["rotated_2901"]["3"]["reverse_fork_ok"] is True
    assert report["checks"]["rotated_2901"]["3"]["normal_late_ok"] is False
    assert len(report["downstream_failures"]) == 1
    assert report["downstream_failures"][0]["delay"] == 3
    assert report["downstream_failures"][0]["late_successes"] == 20


def test_score_root_timeout_veto_and_gain_and_never(tmp_path, monkeypatch):
    seeds = list(range(11, 43))
    policies = ["rotated_2901"]
    arm_data = {
        "normal": _tag_arm(_build_arm_records(seeds=seeds, policies=policies), "normal"),
        "reverse": _tag_arm(_build_arm_records(seeds=seeds, policies=policies, reverse_fork=True), "reverse"),
        "erased": _tag_arm(_build_arm_records(seeds=seeds, policies=policies), "erased"),
    }
    root = _write_root(tmp_path, arm_data)
    fake = _FakeLiveContract(
        overrides={
            "normal": {
                "1": {
                    "late": {"successes": 30, "timeouts": 1},
                    "never": {"passed": False},
                }
            },
            "erased": {"3": {"late": {"successes": 20}}},
        }
    )
    monkeypatch.setattr(contrast_score, "_get_live_contract", lambda: fake)

    report = contrast_score.score_root(root, seeds=seeds, policies=policies)
    assert report["passed"] is False
    assert report["checks"]["rotated_2901"]["1"]["normal_late_ok"] is False
    assert report["checks"]["rotated_2901"]["1"]["normal_never_ok"] is False
    assert report["checks"]["rotated_2901"]["3"]["gain_erased_ok"] is False


def test_cli_prints_json(tmp_path, monkeypatch, capsys):
    seeds = list(range(11, 43))
    policies = ["rotated_2901", "rotated_2902", "rotated_2903"]
    arm_data = {
        "normal": _tag_arm(_build_arm_records(seeds=seeds, policies=policies), "normal"),
        "reverse": _tag_arm(_build_arm_records(seeds=seeds, policies=policies, reverse_fork=True), "reverse"),
        "erased": _tag_arm(_build_arm_records(seeds=seeds, policies=policies), "erased"),
    }
    root = _write_root(tmp_path, arm_data)
    monkeypatch.setattr(contrast_score, "_get_live_contract", lambda: _FakeLiveContract())

    rc = contrast_score.main(["--root", str(root)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["experiment_id"] == "J578-contrast-score"
    assert out["passed"] is True


@pytest.mark.parametrize("names", [
    ["rotated_2901"],
    ["rotated_2901", "rotated_2902", "rotated_2903", "extra"],
])
def test_cli_rejects_consistently_wrong_arms(tmp_path, names):
    root = _write_root(tmp_path, {
        arm: _build_arm_records(seeds=[11], policies=names)
        for arm in contrast_score.ARMS
    })
    with pytest.raises(ValueError, match="Policy set mismatch"):
        contrast_score.main(["--root", str(root)])
