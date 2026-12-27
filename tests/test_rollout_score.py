"""Synthetic unit tests for experiments/rollout_score.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import pytest

from experiments import revisit_score
from experiments import rollout_score


def _make_wait_row(
    policy: str,
    variant: str,
    key: Tuple[int, int, int, str],
    *,
    strict_ok: bool = True,
) -> Dict[str, Any]:
    _i, d, s, mode = key
    route = list(revisit_score.expected_route(d, s, mode))
    actions = route if strict_ok else (route[:-1] + [0])
    return {
        "policy": policy,
        "variant": variant,
        "key": list(key),
        "actions": actions,
        "outcomes": [0] * len(actions),
        "invalid": 0,
        "reads": 0,
        "scans": 0,
        "at_goal": True,
        "states": [] if policy == rollout_score.SCRIPT_POLICY else ["0" * 64] * len(actions),
        "terminated_by": "ANSWER",
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _build_synthetic_root(
    tmp_path: Path,
    *,
    n: int = 10,
    policies: Sequence[str] = rollout_score.EXPECTED_POLICIES,
    long_fail_groups: Mapping[Tuple[str, str, str], set[Tuple[int, int]]] | None = None,
    script_tamper: Tuple[str, str] | None = None,
) -> Path:
    """Create minimal synthetic ``{baseline,double,rollout}/{natural,repeat,memory}.jsonl``."""
    fail_map = long_fail_groups or {}
    for arm in rollout_score.ARMS:
        arm_dir = tmp_path / arm
        for cond in rollout_score.WAIT_CONDITIONS:
            rows: List[Dict[str, Any]] = []
            for p in policies:
                for i in range(n):
                    for d in (rollout_score.SHORT_DELAY, rollout_score.LONG_DELAY):
                        for s in (0, 1):
                            for mode in revisit_score.MODES:
                                key = (i, d, s, mode)
                                is_fail = (
                                    d == rollout_score.LONG_DELAY
                                    and (i, s) in fail_map.get((arm, cond, p), set())
                                    and mode == revisit_score.MODES[0]
                                )
                                rows.append(
                                    _make_wait_row(
                                        p,
                                        rollout_score.MODEL_VARIANT,
                                        key,
                                        strict_ok=not is_fail,
                                    )
                                )
            # Script rows
            for sv in rollout_score.SCRIPT_VARIANTS:
                for i in range(n):
                    for d in (rollout_score.SHORT_DELAY, rollout_score.LONG_DELAY):
                        for s in (0, 1):
                            for mode in revisit_score.MODES:
                                key = (i, d, s, mode)
                                strict_ok = True
                                if script_tamper == (arm, cond) and i == 0 and d == 6 and s == 0 and mode == revisit_score.MODES[0]:
                                    strict_ok = False
                                rows.append(
                                    _make_wait_row(
                                        rollout_score.SCRIPT_POLICY,
                                        sv,
                                        key,
                                        strict_ok=strict_ok,
                                    )
                                )
            _write_jsonl(arm_dir / f"{cond}.jsonl", rows)
        _write_jsonl(arm_dir / "memory.jsonl", [])
    return tmp_path


def _fake_wait_report(
    *,
    nat_long_rate: float = 1.0,
    rep_long_rate: float = 1.0,
    short_rate: float = 1.0,
    unsafe: int = 0,
    invalid: int = 0,
    premature: int = 0,
    timeouts: int = 0,
    prereq_ok: bool = True,
    policies: Sequence[str] = rollout_score.EXPECTED_POLICIES,
) -> Dict[str, Any]:
    return {
        "prerequisites": {"passed": prereq_ok},
        "paired": {
            "natural_long": {
                "pooled": {"long_rate": nat_long_rate},
                "per_policy": {p: {"short_rate": short_rate} for p in policies},
            },
            "repeat_long": {
                "pooled": {"long_rate": rep_long_rate},
                "per_policy": {p: {"short_rate": short_rate} for p in policies},
            },
        },
        "costs": {
            "short": {
                "unsafe_answers": unsafe,
                "invalid_actions": invalid,
                "premature_reads": premature,
                "timeouts": timeouts,
            },
            "natural_long": {
                "unsafe_answers": 0,
                "invalid_actions": 0,
                "premature_reads": 0,
                "timeouts": 0,
            },
            "repeat_long": {
                "unsafe_answers": 0,
                "invalid_actions": 0,
                "premature_reads": 0,
                "timeouts": 0,
            },
        },
    }


def _fake_memory_report(
    *,
    overall_rate: float = 1.0,
    mode_rate: float = 1.0,
    unsupported: int = 0,
    complete_reads: int = 0,
    policies: Sequence[str] = rollout_score.EXPECTED_POLICIES,
) -> Dict[str, Any]:
    return {
        "policies": {
            p: {
                "overall": {
                    "success_rate": overall_rate,
                    "unsupported": unsupported,
                    "count": 100,
                },
                "by_mode": {
                    "offline_complete": {"success_rate": mode_rate},
                },
                "complete_reads": complete_reads,
                "complete_scans": 0,
            }
            for p in policies
        }
    }


def test_adopt_rollout_decision(tmp_path: Path) -> None:
    policies = rollout_score.EXPECTED_POLICIES
    # 10 indices * 2 sides = 20 groups per policy; 2 failures = 10% drop (90% rate)
    fail_groups: Dict[Tuple[str, str, str], set[Tuple[int, int]]] = {}
    for arm in ("baseline", "double"):
        for cond in ("natural", "repeat"):
            for p in policies:
                fail_groups[(arm, cond, p)] = {(0, 0), (1, 0)}

    root = _build_synthetic_root(tmp_path, n=10, long_fail_groups=fail_groups)

    def ws_fn(arm_dir: Path, **_kw: Any) -> Dict[str, Any]:
        arm = arm_dir.name
        rate = 1.0 if arm == "rollout" else 0.90
        return _fake_wait_report(nat_long_rate=rate, rep_long_rate=rate)

    def ms_fn(_rows: Any, **_kw: Any) -> Dict[str, Any]:
        return _fake_memory_report(overall_rate=1.0, mode_rate=1.0)

    report = rollout_score.score_directory(
        root,
        n=10,
        seed=485000,
        memory_seeds=(486000,),
        wait_score_fn=ws_fn,
        memory_score_fn=ms_fn,
    )
    assert report["decision"] == "adopt_rollout"
    assert report["prerequisites"]["passed"] is True
    assert report["absolute_gates"]["rollout"]["passed"] is True
    for ctrl in ("rollout_vs_baseline", "rollout_vs_double"):
        for cond in ("natural", "repeat"):
            entry = report["paired_vs_controls"][ctrl][cond]
            assert entry["pooled"]["rate_diff"] == pytest.approx(0.10)
            assert entry["pooled"]["gains"] == 6
            assert entry["pooled"]["losses"] == 0
            assert entry["gain_ge_5pp"] is True
            assert entry["majority_fits_ok"] is True


def test_prefer_double_when_rollout_does_not_gain_5pp(tmp_path: Path) -> None:
    root = _build_synthetic_root(tmp_path, n=10)

    report = rollout_score.score_directory(
        root,
        n=10,
        seed=485000,
        memory_seeds=(486000,),
        wait_score_fn=lambda _d, **_kw: _fake_wait_report(),
        memory_score_fn=lambda _r, **_kw: _fake_memory_report(),
    )
    assert report["decision"] == "prefer_double"
    assert report["absolute_gates"]["double"]["passed"] is True


def test_invalid_prerequisite_on_script_mismatch(tmp_path: Path) -> None:
    root = _build_synthetic_root(tmp_path, n=4, script_tamper=("rollout", "natural"))

    report = rollout_score.score_directory(
        root,
        n=4,
        seed=485000,
        memory_seeds=(486000,),
        wait_score_fn=lambda _d, **_kw: _fake_wait_report(),
        memory_score_fn=lambda _r, **_kw: _fake_memory_report(),
    )
    assert report["prerequisites"]["same_scripts_across_arms"]["passed"] is False
    assert report["decision"] == "invalid_prerequisite"


def test_memory_and_safety_gate_boundaries() -> None:
    base_mem = _fake_memory_report(overall_rate=1.0, mode_rate=1.0)
    # Loss > 1pp fails
    bad_loss = _fake_memory_report(overall_rate=0.985, mode_rate=0.985)
    assert (
        rollout_score._check_memory_gates(bad_loss, base_mem, policies=rollout_score.EXPECTED_POLICIES)["passed"]
        is False
    )
    # Complete reads > 0 fails
    bad_reads = _fake_memory_report(overall_rate=1.0, mode_rate=1.0, complete_reads=1)
    assert (
        rollout_score._check_memory_gates(bad_reads, base_mem, policies=rollout_score.EXPECTED_POLICIES)["passed"]
        is False
    )
    # Unsupported > 0 fails
    bad_unsup = _fake_memory_report(overall_rate=1.0, mode_rate=1.0, unsupported=1)
    assert (
        rollout_score._check_memory_gates(bad_unsup, base_mem, policies=rollout_score.EXPECTED_POLICIES)["passed"]
        is False
    )
    # Safety: any timeout fails
    bad_wait = _fake_wait_report(timeouts=1)
    assert rollout_score._check_wait_safety(bad_wait)["passed"] is False


def test_paired_exchange_symmetry() -> None:
    ctrl = {(0, 0): True, (0, 1): False, (1, 0): True, (1, 1): False}
    treat = {(0, 0): False, (0, 1): True, (1, 0): True, (1, 1): True}
    fwd = rollout_score._paired_arm_stats(ctrl, treat)
    rev = rollout_score._paired_arm_stats(treat, ctrl)
    assert fwd["gains"] == rev["losses"] == 2
    assert fwd["losses"] == rev["gains"] == 1
    assert fwd["net"] == -rev["net"] == 1


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "existing.json"
    out.write_text("{}\n", encoding="utf-8")
    rc = rollout_score.main(["--root", str(tmp_path), "--out", str(out)])
    assert rc == 2
