"""Unit tests for experiments.evidence_eval (J402-evidence-eval) using mocks and untrained parameters."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from experiments import evidence_eval as ev


def _mock_fits() -> Dict[str, Dict[str, Any]]:
    return {
        f"{arm}_{seed}": {"tag": f"{arm}_{seed}"}
        for arm in ("compose", "covered")
        for seed in (2901, 2902, 2903)
    }


def _make_per_policy_entry(
    *,
    complete_groups: int = 29,
    witness_rate: float = 0.95,
    success_rate: float = 0.95,
    invalid: int = 0,
    read: int = 0,
    rejected_answer: int = 0,
    premature_abstain: int = 0,
    total: int = 192,
    success: int = 182,
    delays: List[int] = [1, 2, 3],
) -> Dict[str, Any]:
    return {
        "overall": {
            "total": total,
            "success": success,
            "success_rate": success_rate,
            "invalid": invalid,
            "read": read,
            "rejected_answer": rejected_answer,
            "premature_abstain": premature_abstain,
        },
        "per_delay": {
            str(d): {
                "total": total // len(delays),
                "success": success // len(delays),
                "success_rate": success_rate,
                "complete_groups": complete_groups,
                "complete_groups_total": 32,
                "witness_rate": witness_rate,
            }
            for d in delays
        },
    }


def test_no_top_level_experiments_imports() -> None:
    src = Path(ev.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("experiments"), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("experiments"), mod


def test_to_aliased_fits_and_validation() -> None:
    fits = _mock_fits()
    aliased = ev._to_aliased_fits(fits)
    assert set(aliased.keys()) == {
        "plain_2901",
        "plain_2902",
        "plain_2903",
        "stable_2901",
        "stable_2902",
        "stable_2903",
    }
    for seed in (2901, 2902, 2903):
        assert aliased[f"plain_{seed}"] is fits[f"compose_{seed}"]
        assert aliased[f"stable_{seed}"] is fits[f"covered_{seed}"]

    bad = dict(fits)
    del bad["compose_2901"]
    with pytest.raises(ValueError, match="Expected real fit keys"):
        ev._to_aliased_fits(bad)


def test_check_switch_overlap_pass_and_fail() -> None:
    rev_traces = [
        {"policy": "plain_2901", "key": [0, 1, 0, 1], "actions": [1, 0, 2, 4], "outcomes": [1, 4, 1, 1]},
        {"policy": "stable_2901", "key": [0, 1, 0, 1], "actions": [1, 0, 2, 4], "outcomes": [1, 4, 1, 1]},
    ]
    abs_traces = [
        {"policy": "plain_2901", "key": [0, 1, 0, 0], "actions": [1, 0, 2, 4], "outcomes": [1, 4, 1, 1]},
        {"policy": "stable_2901", "key": [0, 1, 0, 0], "actions": [1, 0, 2, 4], "outcomes": [1, 4, 1, 1]},
    ]
    with pytest.raises(ValueError):
        ev._check_switch_overlap([], [])
    for rows in (rev_traces, abs_traces):
        rows.extend([dict(r, key=[0, 1, 1, r["key"][3]]) for r in rows])
    with pytest.raises(ValueError, match="Duplicate"):
        ev._check_switch_overlap(rev_traces * 2, abs_traces)
    # Single seed
    res = ev._check_switch_overlap(rev_traces, abs_traces, n=1, delays=(1,), fit_seeds=(2901,))
    assert res == {"ok": True, "checked_fits": 2, "checked_cases": 4}

    # Mismatch in actions raises
    abs_bad = [dict(abs_traces[0], actions=[1, 0, 2, 5]), *abs_traces[1:]]
    with pytest.raises(ValueError, match="Shared switch trajectory mismatch"):
        ev._check_switch_overlap(rev_traces, abs_bad, n=1, delays=(1,), fit_seeds=(2901,))


def test_gate_absence_arm_independent_of_j399_alias() -> None:
    per_policy = {
        "script": _make_per_policy_entry(complete_groups=32, witness_rate=1.0, success_rate=1.0, total=192, success=192),
        "fixed_left": _make_per_policy_entry(complete_groups=32, witness_rate=1.0, success_rate=1.0, total=192, success=192),
        "shortcut": _make_per_policy_entry(complete_groups=0, witness_rate=0.0, success_rate=0.5, total=192, success=96),
    }
    for s in (2901, 2902, 2903):
        # compose (plain) passes
        per_policy[f"plain_{s}"] = _make_per_policy_entry(complete_groups=30, witness_rate=0.95, success_rate=0.95)
        # covered (stable) fails premature_abstain
        per_policy[f"stable_{s}"] = _make_per_policy_entry(
            complete_groups=30, witness_rate=0.95, success_rate=0.95, premature_abstain=1
        )
    score_summary = {
        "decision": {
            "all_outcomes_match": True,
            "all_replays_ok": True,
            "script_perfect": True,
        },
        "per_policy": per_policy,
    }
    compose_gate = ev._gate_absence_arm(score_summary, "compose", delays=(1, 2, 3), n=32)
    covered_gate = ev._gate_absence_arm(score_summary, "covered", delays=(1, 2, 3), n=32)
    assert compose_gate["passed"] is True
    assert covered_gate["passed"] is False
    assert "premature_abstain" in covered_gate["fits"]["covered_2901"]["reasons"]


def test_decision_recommendation() -> None:
    assert ev._decision_recommendation(True, True) == "compose_passed_test_transfer_to_new_operation"
    assert ev._decision_recommendation(True, False) == "compose_passed_test_transfer_to_new_operation"
    assert ev._decision_recommendation(False, True) == "covered_only_direct_coverage_sufficient_no_compositional_claim"
    assert ev._decision_recommendation(False, False) == "neither_passed_evaluate_explicit_evidence_representation"


def test_evaluate_integration_mocked_and_no_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fits = _mock_fits()
    fit_seeds = (2901,)
    mock_fits = {k: v for k, v in fits.items() if k.endswith("_2901")}
    hashes = {k: f"hash_{k}" for k in mock_fits}

    def fake_rev_eval(*, fits, seed, n, delays, fit_seeds):
        assert set(fits.keys()) == {"plain_2901", "stable_2901"}
        traces = [
            {"policy": "plain_2901", "key": [0, 1, 0, 1], "actions": [1, 4], "outcomes": [1, 1]},
            {"policy": "stable_2901", "key": [0, 1, 0, 1], "actions": [1, 4], "outcomes": [1, 1]},
        ]
        traces = [dict(r, key=[i, 1, side, r["key"][3]]) for r in traces for i in range(n) for side in (0, 1)]
        summary = {
            "fingerprints": {"inputs_sha256": "rev_sha"},
            "gate": {
                "plain": {"passed": True, "script_ok": True, "fixed_left_ok": True, "fits": {"plain_2901": {"passed": True}}},
                "stable": {"passed": True, "script_ok": True, "fixed_left_ok": True, "fits": {"stable_2901": {"passed": True}}},
            },
        }
        return {"summary": summary, "traces": traces, "inputs": []}

    def fake_rev_write(out_dir: Path, result: Dict[str, Any]) -> None:
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "summary.json").write_text(json.dumps(result["summary"]), encoding="utf-8")
        (out_dir / "traces.jsonl.gz").write_bytes(b"")
        (out_dir / "inputs.jsonl.gz").write_bytes(b"")

    def fake_abs_rollout(*, fits, seed, n, delays, fit_seeds):
        traces = [
            {"policy": "plain_2901", "key": [0, 1, 0, 0], "actions": [1, 4], "outcomes": [1, 1]},
            {"policy": "stable_2901", "key": [0, 1, 0, 0], "actions": [1, 4], "outcomes": [1, 1]},
        ]
        traces = [dict(r, key=[i, 1, side, r["key"][3]]) for r in traces for i in range(n) for side in (0, 1)]
        manifest = {"fingerprints": {"inputs_sha256": "abs_sha"}}
        return {"manifest": manifest, "traces": traces, "inputs": []}

    def fake_abs_write(out_dir: Path, result: Dict[str, Any]) -> None:
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "manifest.json").write_text(json.dumps(result["manifest"]), encoding="utf-8")
        (out_dir / "traces.jsonl.gz").write_bytes(b"")
        (out_dir / "inputs.jsonl.gz").write_bytes(b"")

    def fake_score(*, traces_path: Path, out_dir: Path, seed: int, n: int, delays):
        out_dir.mkdir(parents=True, exist_ok=False)
        per_policy = {
            "script": _make_per_policy_entry(complete_groups=32, witness_rate=1.0, success_rate=1.0, total=192, success=192, delays=[1]),
            "fixed_left": _make_per_policy_entry(complete_groups=32, witness_rate=1.0, success_rate=1.0, total=192, success=192, delays=[1]),
            "shortcut": _make_per_policy_entry(complete_groups=0, witness_rate=0.0, success_rate=0.5, delays=[1]),
            "plain_2901": _make_per_policy_entry(complete_groups=30, witness_rate=0.95, success_rate=0.95, delays=[1]),
            "stable_2901": _make_per_policy_entry(complete_groups=30, witness_rate=0.95, success_rate=0.95, delays=[1]),
        }
        summary = {
            "decision": {"all_outcomes_match": True, "all_replays_ok": True, "script_perfect": True},
            "per_policy": per_policy,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (out_dir / "rows.jsonl.gz").write_bytes(b"")
        return summary

    monkeypatch.setattr(ev, "_load_revise_eval", lambda: SimpleNamespace(evaluate=fake_rev_eval, _write_outputs=fake_rev_write))
    monkeypatch.setattr(ev, "_load_absence_rollout", lambda: SimpleNamespace(rollout=fake_abs_rollout, _write_outputs=fake_abs_write))
    monkeypatch.setattr(ev, "_load_absence_score", lambda: SimpleNamespace(score_traces=fake_score))

    out_dir = tmp_path / "eval_out"
    summary = ev.evaluate(
        fits=mock_fits,
        out_dir=out_dir,
        seed=ev.DEV_SEED,
        n=ev.DEV_N,
        delays=(1,),
        fit_seeds=fit_seeds,
        param_hashes=hashes,
    )
    assert summary["switch_overlap"]["ok"] is True
    assert summary["arm_passed"] == {"compose": True, "covered": True}
    assert summary["alias_map"] == {"plain": "compose", "stable": "covered"}
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "revision" / "summary.json").exists()
    assert (out_dir / "absence" / "manifest.json").exists()
    assert (out_dir / "score" / "summary.json").exists()

    with pytest.raises(FileExistsError):
        ev.evaluate(
            fits=mock_fits,
            out_dir=out_dir,
            seed=ev.DEV_SEED,
            n=ev.DEV_N,
            delays=(1,),
            fit_seeds=fit_seeds,
            param_hashes=hashes,
        )


def test_untrained_end_to_end(tmp_path):
    from experiments.memory_fit import init_memory_params

    fits = {key: init_memory_params(int(key.split("_")[1])) for key in _mock_fits()}
    result = ev.evaluate(fits=fits, out_dir=tmp_path / "dev", seed=1402, n=2)
    for arm in ("compose", "covered"):
        assert not result["absence_gate"][arm]["passed"]
        assert not result["revision_gate"][arm]["passed"]
