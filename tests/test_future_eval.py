"""DEV 1402 tests for experiments/future_eval.py (mock fits, injected functions)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import pytest

from experiments import future_eval
from experiments import memory_eval
from experiments import memory_world


def _make_mock_fits() -> Dict[int, Dict[str, Dict[str, np.ndarray]]]:
    rng = np.random.default_rng(1402)
    fits: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}
    for fit_seed in (2501, 2502, 2503):
        fits[fit_seed] = {
            arm: {"w": rng.normal(size=(4, 4)).astype(np.float32)}
            for arm in future_eval.ARMS
        }
    return fits


def _make_per_fit_entry(
    joint_d: tuple[int, int, int],
    direct_d: tuple[int, int, int],
    detached_d: tuple[int, int, int],
    *,
    joint_legacy: int = 30,
    detached_legacy: int = 29,
    joint_unsup: int = 0,
) -> Dict[str, Any]:
    def totals(d_vals: tuple[int, int, int], unsup: int = 0) -> Dict[str, Dict[str, int]]:
        return {
            str(d): {
                "groups_passed": val,
                "groups_total": 32,
                "episodes_passed": val * 28,
                "episodes_total": 32 * 28,
                "unsupported_answer": unsup if d == 3 else 0,
                "reads": 0,
            }
            for d, val in zip((1, 2, 3), d_vals)
        }

    def legacy(n):
        return {"all_eight": n, "rows": [[{"correct": i < n}] * 8 for i in range(32)]}

    return {
        "paired_vs_detached": {"joint": {
            str(d): {"lost": max(0, b - a)}
            for d, (a, b) in enumerate(zip(joint_d, detached_d), 1)
        }},
        "totals": {
            "joint": totals(joint_d, joint_unsup),
            "direct": totals(direct_d),
            "detached": totals(detached_d),
        },
        "legacy": {
            "joint": legacy(joint_legacy),
            "direct": legacy(detached_legacy),
            "detached": legacy(detached_legacy),
        },
    }


def test_constants_match_spec() -> None:
    assert future_eval.ARMS == ("joint", "direct", "detached")
    assert future_eval.EVAL_SEEDS == tuple(range(309000, 309032))
    assert len(future_eval.EVAL_SEEDS) == 32
    assert future_eval.EVAL_DELAYS == (1, 2, 3)
    assert future_eval.LEGACY_SEED == 309100
    assert future_eval.LEGACY_COUNT == 32
    assert future_eval.POOLED_DELAY3_DENOM == 96


def test_gate_boundary_9_vs_10_groups_over_detached() -> None:
    # 3 fits * 32 = 96.
    # Joint: 30+30+30 = 90/96.
    # Detached: 27+27+27 = 81/96 -> diff = 9/96 = 9.375pp < 10.0pp (FAIL).
    per_fit_9 = {
        "2501": _make_per_fit_entry((30, 30, 30), (28, 28, 28), (27, 27, 27)),
        "2502": _make_per_fit_entry((30, 30, 30), (28, 28, 28), (27, 27, 27)),
        "2503": _make_per_fit_entry((30, 30, 30), (28, 28, 28), (27, 27, 27)),
    }
    res_9 = future_eval.evaluate_gates(per_fit_9, num_seeds=32)
    assert not res_9["passed"]
    assert any("joint - detached" in c for c in res_9["failed_conditions"])

    # Detached: 27+27+26 = 80/96 -> diff = 10/96 = 10.4167pp >= 10.0pp (PASS).
    per_fit_10 = {
        "2501": _make_per_fit_entry((30, 30, 30), (28, 28, 28), (27, 27, 27)),
        "2502": _make_per_fit_entry((30, 30, 30), (28, 28, 28), (27, 27, 27)),
        "2503": _make_per_fit_entry((30, 30, 30), (28, 28, 28), (27, 27, 26)),
    }
    res_10 = future_eval.evaluate_gates(per_fit_10, num_seeds=32)
    assert res_10["passed"]
    assert res_10["failed_conditions"] == []


def test_gate_failures_retention_unsupported_and_direct() -> None:
    per_fit = {
        "2501": _make_per_fit_entry(
            (28, 29, 30), (29, 29, 29), (29, 29, 20),
            joint_legacy=28, detached_legacy=29, joint_unsup=1,
        ),
        "2502": _make_per_fit_entry((30, 30, 30), (29, 29, 29), (29, 29, 20)),
        "2503": _make_per_fit_entry((30, 30, 30), (29, 29, 29), (29, 29, 20)),
    }
    res = future_eval.evaluate_gates(per_fit, num_seeds=32)
    assert not res["passed"]
    joined = "\n".join(res["failed_conditions"])
    assert "delay1 groups 28/32 < 29/32" in joined
    assert "delay1 loss vs detached" in joined
    assert "unsupported_answer 1 != 0" in joined
    assert "legacy 28/32 < 29/32" in joined
    assert "legacy loss vs detached" in joined
    assert "joint - direct" in joined


def test_run_evaluation_schema_and_uniqueness(tmp_path: Path) -> None:
    fits = _make_mock_fits()
    out_dir = tmp_path / "eval_out"
    seeds = (309000, 309001)

    def fake_ep(**kwargs: Any) -> Dict[str, Any]:
        return {
            "seed": kwargs["seed"],
            "delay": kwargs["delay"],
            "order": kwargs["order"],
            "goal": kwargs["goal"],
            "mode": kwargs["mode"],
            "actions": [0, 1],
            "outcomes": [0, 1],
            "success": True,
            "unsupported_answer": False,
            "invalid": 0,
            "reads": 1,
            "scans": 0,
            "at_goal": True,
        }

    def fake_legacy(params: Mapping[str, Any], seed: int, count: int) -> Dict[str, Any]:
        return {"all_eight": count, "rows": [[{"correct": True}] * 8 for _ in range(count)]}

    summary = future_eval.run_evaluation(
        fits,
        out_dir,
        seeds=seeds,
        delays=(1, 2, 3),
        jitted_step=object(),
        legacy_fn=fake_legacy,
        run_episode_fn=fake_ep,
    )
    assert summary["experiment"] == "J309-future-eval"
    assert summary["arms"] == list(future_eval.ARMS)
    assert set(summary["per_fit"].keys()) == {"2501", "2502", "2503"}

    expected_traces = (
        len(fits)
        * len(future_eval.ARMS)
        * 3
        * len(seeds)
        * memory_eval.CASES_PER_GROUP
    )
    traces = [json.loads(line) for line in (out_dir / "traces.jsonl").read_text().splitlines()]
    assert len(traces) == expected_traces
    required_keys = {
        "fit", "arm", "seed", "delay", "order", "goal", "mode",
        "actions", "outcomes", "success", "unsupported_answer",
        "invalid", "reads", "scans", "at_goal",
    }
    assert set(traces[0].keys()) == required_keys

    # Exclusive output dir
    with pytest.raises(FileExistsError):
        future_eval.run_evaluation(
            fits, out_dir, seeds=seeds, jitted_step=object(),
            legacy_fn=fake_legacy, run_episode_fn=fake_ep,
        )


def test_run_evaluation_detects_mutation_and_duplicates(tmp_path: Path) -> None:
    fits = _make_mock_fits()

    def mutating_ep(**kwargs: Any) -> Dict[str, Any]:
        kwargs["params"]["w"][0, 0] += 1.0
        return {
            "seed": kwargs["seed"],
            "delay": kwargs["delay"],
            "order": kwargs["order"],
            "goal": kwargs["goal"],
            "mode": kwargs["mode"],
            "actions": [],
            "outcomes": [],
            "success": True,
            "unsupported_answer": False,
            "invalid": 0,
            "reads": 0,
            "scans": 0,
            "at_goal": True,
        }

    def fake_legacy(params: Mapping[str, Any], seed: int, count: int) -> Dict[str, Any]:
        return {"all_eight": count, "rows": [[{"correct": True}] * 8 for _ in range(count)]}

    with pytest.raises(ValueError, match="Parameters changed during scoring"):
        future_eval.run_evaluation(
            fits,
            tmp_path / "mut",
            seeds=(309000,),
            delays=(1,),
            jitted_step=object(),
            legacy_fn=fake_legacy,
            run_episode_fn=mutating_ep,
        )

    fits_dup = _make_mock_fits()

    def dup_ep(**kwargs: Any) -> Dict[str, Any]:
        return {
            "seed": 309000,
            "delay": 1,
            "order": 0,
            "goal": 0,
            "mode": memory_world.MODES[0],
            "actions": [],
            "outcomes": [],
            "success": True,
            "unsupported_answer": False,
            "invalid": 0,
            "reads": 0,
            "scans": 0,
            "at_goal": True,
        }

    with pytest.raises(ValueError, match="Duplicate trace key"):
        future_eval.run_evaluation(
            fits_dup,
            tmp_path / "dup",
            seeds=(309000,),
            delays=(1,),
            jitted_step=object(),
            legacy_fn=fake_legacy,
            run_episode_fn=dup_ep,
        )


def test_equal_totals_cannot_hide_paired_regressions():
    data = {str(i): _make_per_fit_entry(
        (30, 30, 32), (30, 30, 25), (30, 30, 25), detached_legacy=30
    ) for i in range(3)}
    assert future_eval.evaluate_gates(data, num_seeds=32)["passed"]
    data["0"]["paired_vs_detached"]["joint"]["1"]["lost"] = 1
    rows = data["0"]["legacy"]["joint"]["rows"]
    rows[0], rows[-1] = rows[-1], rows[0]
    failed = future_eval.evaluate_gates(data, num_seeds=32)["failed_conditions"]
    assert any("delay1 paired loss" in reason for reason in failed)
    assert any("legacy paired loss" in reason for reason in failed)
