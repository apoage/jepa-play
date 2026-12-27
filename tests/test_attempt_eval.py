"""Unit tests for experiments.attempt_eval (J405-attempt-eval) using mocks."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments import attempt_eval as ae


def _mock_attempt_fits() -> Dict[str, Dict[str, Any]]:
    return {
        f"{arm}_{seed}": {"tag": f"{arm}_{seed}"}
        for arm in ("identity", "count")
        for seed in (2901, 2902, 2903)
    }


def _mock_baseline_fits() -> Dict[str, Dict[str, Any]]:
    return {
        f"{arm}_{seed}": {"tag": f"bl_{arm}_{seed}"}
        for arm in ("compose", "covered")
        for seed in (2901, 2902, 2903)
    }


def _make_gate_summary(compose_passed: bool, covered_passed: bool) -> Dict[str, Any]:
    def _arm_gate(arm: str, passed: bool) -> Dict[str, Any]:
        return {
            "passed": passed,
            "script_ok": True,
            "fixed_left_ok": True,
            "fits": {
                f"{arm}_{seed}": {"passed": passed}
                for seed in (2901, 2902, 2903)
            },
        }

    return {
        "compose": _arm_gate("compose", compose_passed),
        "covered": _arm_gate("covered", covered_passed),
    }


def _write_mock_archives(
    out_dir: Path,
    plain_w: int,
    stable_w: int,
    w_total: int,
    plain_eff: int,
    stable_eff: int,
) -> None:
    score_dir = out_dir / "score"
    rev_dir = out_dir / "revision"
    score_dir.mkdir(parents=True, exist_ok=True)
    rev_dir.mkdir(parents=True, exist_ok=True)

    per_policy_score: Dict[str, Any] = {}
    per_policy_rev: Dict[str, Any] = {}
    for seed in (2901, 2902, 2903):
        per_policy_score[f"plain_{seed}"] = {
            "per_delay": {"1": {"witness_count": plain_w, "witness_total": w_total}}
        }
        per_policy_score[f"stable_{seed}"] = {
            "per_delay": {"1": {"witness_count": stable_w, "witness_total": w_total}}
        }
        per_policy_rev[f"plain_{seed}"] = {"by_delay": {"1": {"efficient_success": plain_eff}}}
        per_policy_rev[f"stable_{seed}"] = {"by_delay": {"1": {"efficient_success": stable_eff}}}

    (score_dir / "summary.json").write_text(
        json.dumps({"per_policy": per_policy_score}), encoding="utf-8"
    )
    (rev_dir / "summary.json").write_text(
        json.dumps({"policies": per_policy_rev}), encoding="utf-8"
    )


def test_no_top_level_experiments_imports() -> None:
    src = Path(ae.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("experiments"), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("experiments"), mod


def test_alias_mapping_and_validation() -> None:
    fits = _mock_attempt_fits()
    aliased = ae._to_evidence_aliased_fits(fits)
    assert set(aliased.keys()) == {
        "compose_2901",
        "compose_2902",
        "compose_2903",
        "covered_2901",
        "covered_2902",
        "covered_2903",
    }
    for seed in (2901, 2902, 2903):
        assert aliased[f"compose_{seed}"] is fits[f"identity_{seed}"]
        assert aliased[f"covered_{seed}"] is fits[f"count_{seed}"]

    bad = dict(fits)
    del bad["identity_2901"]
    with pytest.raises(ValueError, match="Expected attempt fit keys"):
        ae._to_evidence_aliased_fits(bad)

    bl = _mock_baseline_fits()
    assert ae._validate_baseline_fits(bl) == bl
    bad_bl = dict(bl)
    del bad_bl["compose_2902"]
    with pytest.raises(ValueError, match="Expected baseline fit keys"):
        ae._validate_baseline_fits(bad_bl)


def test_evaluate_no_overwrite(tmp_path: Path) -> None:
    existing = tmp_path / "out"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="no overwrites"):
        ae.evaluate(
            fits=_mock_attempt_fits(),
            baseline_fits=_mock_baseline_fits(),
            out_dir=existing,
            param_hashes={k: "h" for k in _mock_attempt_fits()},
            baseline_param_hashes={k: "b" for k in _mock_baseline_fits()},
        )


def test_evaluate_with_mock_adapters(tmp_path: Path) -> None:
    calls: List[Dict[str, Any]] = []

    def mock_ev_eval(
        *,
        fits: Dict[str, Any],
        out_dir: Path,
        seed: int,
        n: int,
        delays: Any,
        fit_seeds: Any,
        param_hashes: Dict[str, str],
    ) -> Dict[str, Any]:
        calls.append(
            {
                "keys": set(fits.keys()),
                "out_name": out_dir.name,
                "seed": seed,
                "n": n,
                "delays": tuple(delays),
                "param_hashes": dict(param_hashes),
            }
        )
        if out_dir.name == "attempt":
            _write_mock_archives(out_dir, plain_w=95, stable_w=85, w_total=100, plain_eff=180, stable_eff=175)
            gates = _make_gate_summary(True, True)
            return {"revision_gate": gates, "absence_gate": gates, "arm_passed": {"compose": True, "covered": True}}
        _write_mock_archives(out_dir, plain_w=80, stable_w=70, w_total=100, plain_eff=170, stable_eff=160)
        gates = _make_gate_summary(False, False)
        return {"revision_gate": gates, "absence_gate": gates, "arm_passed": {"compose": False, "covered": False}}

    out_dir = tmp_path / "eval_out"
    summary = ae.evaluate(
        fits=_mock_attempt_fits(),
        baseline_fits=_mock_baseline_fits(),
        out_dir=out_dir,
        seed=1402,
        n=2,
        delays=(1, 2, 3),
        param_hashes={k: f"hash_{k}" for k in _mock_attempt_fits()},
        baseline_param_hashes={k: f"bl_{k}" for k in _mock_baseline_fits()},
        evidence_eval_fn=mock_ev_eval,
    )

    assert len(calls) == 2
    assert calls[0]["out_name"] == "attempt"
    assert calls[0]["seed"] == 1402
    assert calls[0]["param_hashes"]["compose_2901"] == "hash_identity_2901"
    assert calls[0]["param_hashes"]["covered_2901"] == "hash_count_2901"
    assert calls[1]["out_name"] == "baseline"
    assert calls[1]["param_hashes"]["compose_2901"] == "bl_compose_2901"

    assert summary["arm_passed"] == {"identity": True, "count": True}
    assert summary["alias_map"]["attempt"] == {"compose": "identity", "covered": "count"}
    assert summary["decision"]["identity_specific_benefit"] is True
    assert summary["decision"]["recommendation"] == "identity_passed_with_specific_benefit"
    assert (out_dir / "summary.json").is_file()


def test_compute_decision_boundaries() -> None:
    def _mk(id_r: float, ct_r: float, bl_r: float, id_e: int, ct_e: int, bl_e: int, override_seed: int | None = None, override_vals: dict | None = None):
        w: Dict[str, Dict[str, Any]] = {}
        e: Dict[str, int] = {}
        for s in (2901, 2902, 2903):
            w[f"identity_{s}"] = {"witness_rate": id_r}
            w[f"count_{s}"] = {"witness_rate": ct_r}
            w[f"baseline_compose_{s}"] = {"witness_rate": bl_r}
            e[f"identity_{s}"] = id_e
            e[f"count_{s}"] = ct_e
            e[f"baseline_compose_{s}"] = bl_e
        if override_seed is not None and override_vals is not None:
            for k, v in override_vals.items():
                if k.startswith("eff_"):
                    e[f"{k[4:]}_{override_seed}"] = v
                else:
                    w[f"{k}_{override_seed}"] = {"witness_rate": v}
        return w, e

    # Exact 10pp boundary and equal efficient revision -> pass
    w, e = _mk(0.95, 0.85, 0.85, 100, 100, 100)
    d = ae.compute_decision(identity_passed=True, count_passed=True, witnesses=w, efficient_revision_totals=e)
    assert d["identity_specific_benefit"] is True
    assert d["recommendation"] == "identity_passed_with_specific_benefit"

    # Just below 10pp on one seed -> prefer simpler count
    w, e = _mk(0.95, 0.85, 0.85, 100, 100, 100, override_seed=2902, override_vals={"count": 0.851})
    d = ae.compute_decision(identity_passed=True, count_passed=True, witnesses=w, efficient_revision_totals=e)
    assert d["identity_specific_benefit"] is False
    assert d["recommendation"] == "both_passed_prefer_simpler_count"

    # Drop in efficient revision on one seed -> fail benefit
    w, e = _mk(0.95, 0.80, 0.80, 100, 100, 100, override_seed=2903, override_vals={"eff_identity": 99})
    d = ae.compute_decision(identity_passed=True, count_passed=True, witnesses=w, efficient_revision_totals=e)
    assert d["identity_specific_benefit"] is False
    assert d["recommendation"] == "both_passed_prefer_simpler_count"

    # Count only passed
    d = ae.compute_decision(identity_passed=False, count_passed=True, witnesses=w, efficient_revision_totals=e)
    assert d["recommendation"] == "count_only_passed_prefer_simpler"

    # Identity passed without benefit
    d = ae.compute_decision(identity_passed=True, count_passed=False, witnesses=w, efficient_revision_totals=e)
    assert d["recommendation"] == "identity_passed_without_specific_benefit"

    # Both failed
    d = ae.compute_decision(identity_passed=False, count_passed=False, witnesses=w, efficient_revision_totals=e)
    assert d["recommendation"] == "both_failed_park_narrow_benchmark"


def test_real_archive_adapters(tmp_path):
    from experiments.memory_fit import init_memory_params

    params = init_memory_params(1402)
    result = ae.evaluate(
        fits={k: params for k in _mock_attempt_fits()},
        baseline_fits={k: params for k in _mock_baseline_fits()},
        out_dir=tmp_path / "dev", seed=1402, n=2,
    )
    assert len(result["witnesses"]) == 12
    assert {row["witness_total"] for row in result["witnesses"].values()} == {12}
    assert all(isinstance(v, int) for v in result["efficient_revision_totals"].values())
    assert result["decision"]["recommendation"] == "both_failed_park_narrow_benchmark"
