"""Focused unit tests for J305 edit_rollout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from experiments import branch_env
from experiments import edit_rollout
from experiments import memory_eval


def _make_base_params() -> Dict[str, np.ndarray]:
    return {
        "wa": np.zeros((6, 32), dtype=np.float32),
        "ba": np.zeros((6,), dtype=np.float32),
        "w_other": np.ones((4, 4), dtype=np.float32),
    }


def _make_valid_arms(base: Dict[str, np.ndarray]) -> Dict[str, Dict[str, np.ndarray]]:
    arms = {}
    for arm in edit_rollout.ARMS:
        copy = {k: v.copy() for k, v in base.items()}
        if arm == "linear":
            copy["wa"][branch_env.INSPECT_0, :] += 0.25
            copy["wa"][branch_env.INSPECT_1, :] -= 0.25
            copy["ba"][branch_env.INSPECT_0] += 0.1
            copy["ba"][branch_env.INSPECT_1] -= 0.1
        elif arm == "constant":
            copy["ba"][branch_env.INSPECT_0] += 0.05
            copy["ba"][branch_env.INSPECT_1] -= 0.05
        elif arm == "reverse":
            copy["wa"][branch_env.INSPECT_0, :] -= 0.25
            copy["wa"][branch_env.INSPECT_1, :] += 0.25
            copy["ba"][branch_env.INSPECT_0] -= 0.1
            copy["ba"][branch_env.INSPECT_1] += 0.1
        arms[arm] = copy
    return arms


def _make_fit_entry(
    orig_d: tuple[int, int, int],
    lin_d: tuple[int, int, int],
    const_d3: int,
    rev_d3: int,
    *,
    orig_legacy: int = 30,
    lin_legacy: int = 30,
    lin_unsup: int = 0,
) -> Dict[str, Any]:
    def _totals(d1: int, d2: int, d3: int, unsup: int = 0) -> Dict[str, Dict[str, int]]:
        return {
            "1": {"groups_passed": d1, "groups_total": 32, "episodes_passed": d1 * 28, "episodes_total": 32 * 28, "unsupported_answer": 0, "reads": 0},
            "2": {"groups_passed": d2, "groups_total": 32, "episodes_passed": d2 * 28, "episodes_total": 32 * 28, "unsupported_answer": 0, "reads": 0},
            "3": {"groups_passed": d3, "groups_total": 32, "episodes_passed": d3 * 28, "episodes_total": 32 * 28, "unsupported_answer": unsup, "reads": 0},
        }

    return {
        "totals": {
            "original": _totals(*orig_d),
            "linear": _totals(*lin_d, unsup=lin_unsup),
            "constant": _totals(orig_d[0], orig_d[1], const_d3),
            "reverse": _totals(orig_d[0], orig_d[1], rev_d3),
        },
        "legacy": {
            "original": {"all_eight": orig_legacy, "rows": []},
            "linear": {"all_eight": lin_legacy, "rows": []},
            "constant": {"all_eight": orig_legacy, "rows": []},
            "reverse": {"all_eight": orig_legacy, "rows": []},
        },
    }


def test_verify_arm_edits_accepts_declared_rows_only():
    base = _make_base_params()
    arms = _make_valid_arms(base)
    info = edit_rollout.verify_arm_edits(base, arms)
    assert info["pre_fingerprint"] == info["arm_fingerprints"]["original"]
    assert info["changed_info"]["original"]["changed_keys"] == []
    assert info["changed_info"]["linear"]["changed_keys"] == ["ba", "wa"]


def test_verify_arm_edits_rejects_original_mutation():
    base = _make_base_params()
    arms = _make_valid_arms(base)
    arms["original"]["ba"][branch_env.INSPECT_0] = 0.01
    with pytest.raises(ValueError, match="Original arm fingerprint mismatch"):
        edit_rollout.verify_arm_edits(base, arms)


def test_verify_arm_edits_rejects_undeclared_key():
    base = _make_base_params()
    arms = _make_valid_arms(base)
    arms["linear"]["w_other"][0, 0] = 2.0
    with pytest.raises(ValueError, match="undeclared parameter"):
        edit_rollout.verify_arm_edits(base, arms)


def test_verify_arm_edits_rejects_undeclared_row():
    base = _make_base_params()
    arms = _make_valid_arms(base)
    undeclared_row = next(r for r in range(6) if r not in edit_rollout.DECLARED_ROWS)
    arms["linear"]["wa"][undeclared_row, 0] = 0.5
    with pytest.raises(ValueError, match="undeclared entries"):
        edit_rollout.verify_arm_edits(base, arms)


def test_verify_arm_edits_rejects_nonfinite():
    base = _make_base_params()
    arms = _make_valid_arms(base)
    arms["linear"]["ba"][branch_env.INSPECT_0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        edit_rollout.verify_arm_edits(base, arms)


def test_gate_arithmetic_9_vs_10_group_boundary():
    # Pooled across 3 fits (denom = 96):
    # original d3 = 26 + 26 + 26 = 78
    # linear d3   = 29 + 29 + 29 = 87 -> diff = 9/96 = 9.375pp < 10.0pp -> FAIL
    per_fit_9 = {
        "2501": _make_fit_entry((30, 30, 26), (30, 30, 29), 26, 26),
        "2502": _make_fit_entry((30, 30, 26), (30, 30, 29), 26, 26),
        "2503": _make_fit_entry((30, 30, 26), (30, 30, 29), 26, 26),
    }
    res_9 = edit_rollout.evaluate_gates(per_fit_9, num_seeds=32)
    assert not res_9["passed"]
    assert any("linear - original" in c for c in res_9["failed_conditions"])

    # original d3 = 26 + 26 + 25 = 77
    # linear d3   = 29 + 29 + 29 = 87 -> diff = 10/96 = 10.4167pp >= 10.0pp -> PASS
    per_fit_10 = {
        "2501": _make_fit_entry((30, 30, 26), (30, 30, 29), 27, 27),
        "2502": _make_fit_entry((30, 30, 26), (30, 30, 29), 27, 27),
        "2503": _make_fit_entry((30, 30, 25), (30, 30, 29), 28, 28),
    }
    res_10 = edit_rollout.evaluate_gates(per_fit_10, num_seeds=32)
    assert res_10["passed"]
    assert res_10["failed_conditions"] == []


def test_gate_arithmetic_control_4_vs_5_boundary():
    # linear d3 = 90, orig d3 = 75 (diff +15), constant d3 = 86 (diff 4/96 < 5pp) -> FAIL
    per_fit_fail = {
        "2501": _make_fit_entry((30, 30, 25), (30, 30, 30), 29, 28),
        "2502": _make_fit_entry((30, 30, 25), (30, 30, 30), 29, 28),
        "2503": _make_fit_entry((30, 30, 25), (30, 30, 30), 28, 28),
    }
    res_fail = edit_rollout.evaluate_gates(per_fit_fail, num_seeds=32)
    assert not res_fail["passed"]
    assert any("linear - constant" in c for c in res_fail["failed_conditions"])

    # constant d3 = 85 (diff 5/96 = 5.2083pp >= 5pp) -> PASS
    per_fit_pass = {
        "2501": _make_fit_entry((30, 30, 25), (30, 30, 30), 29, 28),
        "2502": _make_fit_entry((30, 30, 25), (30, 30, 30), 28, 28),
        "2503": _make_fit_entry((30, 30, 25), (30, 30, 30), 28, 28),
    }
    res_pass = edit_rollout.evaluate_gates(per_fit_pass, num_seeds=32)
    assert res_pass["passed"]


def test_gate_rejects_unsupported_and_familiar_loss():
    per_fit = {
        "2501": _make_fit_entry((31, 30, 25), (30, 30, 30), 25, 25, orig_legacy=30, lin_legacy=29, lin_unsup=1),
        "2502": _make_fit_entry((30, 30, 25), (30, 30, 30), 25, 25),
        "2503": _make_fit_entry((30, 30, 25), (30, 30, 30), 25, 25),
    }
    res = edit_rollout.evaluate_gates(per_fit, num_seeds=32)
    assert not res["passed"]
    joined = "\n".join(res["failed_conditions"])
    assert "unsupported_answer" in joined
    assert "delay1 loss vs original" in joined
    assert "legacy loss vs original" in joined


def test_grouping_requires_all_28_cases():
    eps = [
        {"seed": 305000, "delay": 1, "success": True}
        for _ in range(memory_eval.CASES_PER_GROUP)
    ]
    assert edit_rollout._summarize_group_results(eps) == {(305000, 1): True}
    eps[-1]["success"] = False
    assert edit_rollout._summarize_group_results(eps) == {(305000, 1): False}
    with pytest.raises(ValueError, match="expected 28"):
        edit_rollout._summarize_group_results(eps[:-1])


def test_run_evaluation_smoke_mocked(tmp_path: Path):
    base = _make_base_params()
    calls = {"calibrate": 0, "episodes": 0}

    def mock_cal(params):
        calls["calibrate"] += 1
        return _make_valid_arms(params)

    def mock_ep(*, variant, seed, delay, order, goal, mode, params, jitted_step):
        assert variant == "main"
        calls["episodes"] += 1
        is_linear = float(params["ba"][branch_env.INSPECT_0]) > 0.08
        return {
            "seed": seed,
            "delay": delay,
            "order": order,
            "goal": goal,
            "mode": mode,
            "actions": [0],
            "outcomes": [0],
            "success": is_linear or (delay in (1, 2)),
            "unsupported_answer": False,
            "invalid": 0,
            "reads": 1 if mode in ("clean", "absent", "conflict", "spoof") else 0,
            "scans": 0,
            "at_goal": True,
        }

    def mock_legacy(params, seed, n):
        return {"all_eight": 32, "rows": []}

    out_dir = tmp_path / "run_out"
    summary = edit_rollout.run_evaluation(
        {2501: base},
        out_dir,
        calibrate_fn=mock_cal,
        seeds=(305000,),
        delays=(1, 2, 3),
        jitted_step=object(),
        legacy_fn=mock_legacy,
        run_episode_fn=mock_ep,
    )
    assert calls["calibrate"] == 1
    assert calls["episodes"] == 4 * 3 * 1 * memory_eval.CASES_PER_GROUP

    traces_path = out_dir / "traces.jsonl"
    summary_path = out_dir / "summary.json"
    assert traces_path.exists()
    assert summary_path.exists()

    lines = traces_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == calls["episodes"]
    sample = json.loads(lines[0])
    assert set(sample.keys()) == {
        "fit", "arm", "seed", "delay", "order", "goal", "mode",
        "actions", "outcomes", "success", "unsupported_answer",
        "invalid", "reads", "scans", "at_goal",
    }

    assert summary["per_fit"]["2501"]["paired_vs_original"]["linear"]["3"]["gained"] == 1
    assert "params" not in summary

    # Exclusive output dir check
    with pytest.raises(FileExistsError):
        edit_rollout.run_evaluation(
            {2501: base},
            out_dir,
            calibrate_fn=mock_cal,
            seeds=(305000,),
            delays=(1,),
            jitted_step=object(),
            legacy_fn=mock_legacy,
            run_episode_fn=mock_ep,
        )
