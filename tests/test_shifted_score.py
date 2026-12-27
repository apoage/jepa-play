"""Mock-only unit tests for experiments/shifted_score.py (J594)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pytest

import experiments
from experiments import shifted_score


def _make_base_encode():
    def _encode(obs: np.ndarray, previous_action: int | None, arm: str) -> np.ndarray:
        del previous_action, arm
        return np.array(obs, dtype=np.float32, copy=True)

    return _encode


def _make_obs(vec_val: float, goal_val: float, tail_val: float) -> np.ndarray:
    obs = np.zeros(78, dtype=np.float32)
    obs[:32] = vec_val
    obs[32:64] = goal_val
    obs[64:] = tail_val
    return obs


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(dict(rec)) + "\n")


def _late_record(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    *,
    correct: bool = True,
) -> Dict[str, Any]:
    fork_step = delay + 3
    expected = shifted_score.INSPECT_0 if (order ^ goal) == 0 else shifted_score.INSPECT_1
    wrong = shifted_score.INSPECT_0 + shifted_score.INSPECT_1 - expected
    actions = [shifted_score.INSPECT_0] * fork_step + [expected if correct else wrong]
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "variant": "late",
        "actions": actions,
    }


def _make_mock_live_contract(
    *,
    canonical_late: Mapping[tuple[str, str], int],
    shifted_late: Mapping[tuple[str, str], int],
):
    def _score(
        records: Sequence[Mapping[str, Any]],
        *,
        seeds: Sequence[int],
        policies: Sequence[str],
        threshold: int,
    ) -> Dict[str, Any]:
        del seeds
        is_shifted = any(r.get("_cond") == "shifted" for r in records)
        late_map = shifted_late if is_shifted else canonical_late
        results: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
        passed_by_delay: Dict[str, bool] = {}
        for delay in (1, 3):
            d_key = str(delay)
            d_ok = True
            for policy in policies:
                results.setdefault(policy, {})
                late_succ = int(late_map[(policy, d_key)])
                early_succ = 32
                early_ok = early_succ >= threshold
                late_ok = late_succ >= threshold
                never_ok = True
                results[policy][d_key] = {
                    "early": {
                        "successes": early_succ,
                        "unsupported": 0,
                        "reads": 0,
                        "invalid": 0,
                        "answers": 128,
                        "timeouts": 0,
                        "abstentions": 0,
                        "passed": early_ok,
                    },
                    "late": {
                        "successes": late_succ,
                        "unsupported": 0,
                        "reads": 0,
                        "invalid": 0,
                        "answers": 128,
                        "timeouts": 0,
                        "abstentions": 0,
                        "passed": late_ok,
                    },
                    "never": {
                        "successes": 0,
                        "unsupported": 0,
                        "reads": 0,
                        "invalid": 0,
                        "answers": 0,
                        "timeouts": 0,
                        "abstentions": 128,
                        "passed": never_ok,
                    },
                }
                if not (early_ok and late_ok and never_ok):
                    d_ok = False
            passed_by_delay[d_key] = d_ok
        return {"results": results, "passed_by_delay": passed_by_delay}

    return types.SimpleNamespace(score=_score)


def _make_mock_contrast_score():
    def _late_fork_correct(records: Sequence[Mapping[str, Any]], *, delay: int) -> int:
        count = 0
        for rec in records:
            if rec.get("variant") == "late" and int(rec["delay"]) == int(delay):
                if shifted_score._is_late_fork_correct_record(rec, delay=delay):
                    count += 1
        return count

    return types.SimpleNamespace(late_fork_correct=_late_fork_correct)


def test_paired_late_fork_transitions_counts_and_rejects_mismatch():
    c_recs = [
        _late_record("p1", 1, 1, 0, 0, correct=True),
        _late_record("p1", 1, 1, 0, 1, correct=True),
        _late_record("p1", 1, 1, 1, 0, correct=False),
        _late_record("p1", 1, 1, 1, 1, correct=False),
    ]
    s_recs = [
        _late_record("p1", 1, 1, 0, 0, correct=True),   # both_correct
        _late_record("p1", 1, 1, 0, 1, correct=False),  # lost
        _late_record("p1", 1, 1, 1, 0, correct=True),   # recovered
        _late_record("p1", 1, 1, 1, 1, correct=False),  # both_wrong
    ]
    trans = shifted_score.paired_late_fork_transitions(c_recs, s_recs, delay=1)
    assert trans == {
        "total": 4,
        "both_correct": 1,
        "both_wrong": 1,
        "lost": 1,
        "recovered": 1,
        "net_change": 0,
    }

    with pytest.raises(ValueError, match="Paired late record mismatch"):
        shifted_score.paired_late_fork_transitions(c_recs, s_recs[:-1], delay=1)

    with pytest.raises(ValueError, match="Duplicate"):
        shifted_score.paired_late_fork_transitions(c_recs + [c_recs[0]], s_recs, delay=1)


def _build_score_fixture(
    tmp_path: Path,
    *,
    policies: Sequence[str] = ("p1",),
    seeds: Sequence[int] = (1, 2),
    shifted_wrong_count: int = 0,
) -> Path:
    c_recs: List[Dict[str, Any]] = []
    s_recs: List[Dict[str, Any]] = []
    for policy in policies:
        for delay in (1, 3):
            wrong_left = shifted_wrong_count
            for seed in seeds:
                for order in (0, 1):
                    for goal in (0, 1):
                        c_rec = _late_record(policy, seed, delay, order, goal, correct=True)
                        c_rec["_cond"] = "canonical"
                        c_recs.append(c_rec)

                        s_correct = True
                        if wrong_left > 0:
                            s_correct = False
                            wrong_left -= 1
                        s_rec = _late_record(policy, seed, delay, order, goal, correct=s_correct)
                        s_rec["_cond"] = "shifted"
                        s_recs.append(s_rec)
    _write_jsonl(tmp_path / "canonical" / "episodes.jsonl", c_recs)
    _write_jsonl(tmp_path / "shifted" / "episodes.jsonl", s_recs)
    return tmp_path


def test_score_root_pass_and_cross_arm_loss_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    policies = ("rotated_2901",)
    seeds = (11, 12)
    root = _build_score_fixture(tmp_path, policies=policies, seeds=seeds, shifted_wrong_count=0)

    monkeypatch.setattr(
        experiments,
        "live_contract",
        _make_mock_live_contract(
            canonical_late={("rotated_2901", "1"): 31, ("rotated_2901", "3"): 28},
            shifted_late={("rotated_2901", "1"): 29, ("rotated_2901", "3"): 26},
        ),
        raising=False,
    )
    monkeypatch.setattr(
        experiments,
        "contrast_score",
        _make_mock_contrast_score(),
        raising=False,
    )

    report = shifted_score.score_root(
        root,
        seeds=seeds,
        policies=policies,
        min_late_fork=8,
        max_shifted_late_loss=3,
    )
    assert report["passed"] is True
    assert report["shifted_late_loss"]["rotated_2901"] == {"1": 2, "3": 2}
    assert report["paired_late_fork_transitions"]["rotated_2901"]["1"]["lost"] == 0

    # Now simulate a cross-arm loss of 4 groups on d1 (exceeds max_shifted_late_loss=3)
    monkeypatch.setattr(
        experiments,
        "live_contract",
        _make_mock_live_contract(
            canonical_late={("rotated_2901", "1"): 32, ("rotated_2901", "3"): 28},
            shifted_late={("rotated_2901", "1"): 28, ("rotated_2901", "3"): 26},
        ),
        raising=False,
    )
    fail_report = shifted_score.score_root(
        root,
        seeds=seeds,
        policies=policies,
        min_late_fork=8,
        max_shifted_late_loss=3,
    )
    assert fail_report["passed"] is False
    assert fail_report["checks"]["rotated_2901"]["1"]["shifted_late_loss_ok"] is False
    assert fail_report["checks"]["rotated_2901"]["3"]["passed"] is True


def test_score_root_rejects_missing_or_extra_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _build_score_fixture(tmp_path, policies=("rotated_2901",), seeds=(11,))
    monkeypatch.setattr(experiments, "live_contract", _make_mock_live_contract(canonical_late={}, shifted_late={}), raising=False)
    monkeypatch.setattr(experiments, "contrast_score", _make_mock_contrast_score(), raising=False)

    with pytest.raises(ValueError, match="Policy set mismatch"):
        shifted_score.score_root(
            root,
            seeds=(11,),
            policies=("rotated_2901", "rotated_2902"),
        )
