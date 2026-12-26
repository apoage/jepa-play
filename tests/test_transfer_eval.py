"""Pure unit tests for J287-transfer-eval (mocks only, no real checkpoints)."""

from __future__ import annotations

import gzip
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict

import jax.numpy as jnp
import pytest

from experiments import transfer_eval as te


def _make_fake_j285_arm_report(
    *,
    all_eight: float = 0.95,
    side_0_paired: float = 0.95,
    side_1_paired: float = 0.95,
    complete_rate: float = 0.95,
    script_ok: bool = True,
    blind_ok: bool = True,
    twin_prefix_ok: bool = True,
    fit_keys: tuple[str, ...] = te.FIT_KEYS,
    delays: tuple[int, ...] = te.DELAYS,
) -> Dict[str, Any]:
    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for fk in fit_keys:
        results[fk] = {}
        for d in delays:
            results[fk][str(d)] = {
                "all_eight_rate": all_eight,
                "complete_rate": complete_rate,
                "by_side": {
                    "side_0": {"paired_rate": side_0_paired},
                    "side_1": {"paired_rate": side_1_paired},
                },
            }
    return {
        "gates": {
            "script_ok": script_ok,
            "blind_ok": blind_ok,
            "twin_prefix_ok": twin_prefix_ok,
        },
        "results": results,
    }


def _make_fake_j276_arm_results(
    all_eight: float = 0.95,
    fit_keys: tuple[str, ...] = te.FIT_KEYS,
) -> Dict[str, Dict[str, Any]]:
    return {fk: {"all_eight_rate": all_eight} for fk in fit_keys}


def _make_passing_inputs() -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    j285_reports = {
        "baseline": _make_fake_j285_arm_report(
            all_eight=0.0, side_0_paired=0.0, side_1_paired=0.0, complete_rate=0.95
        ),
        "train0": _make_fake_j285_arm_report(
            all_eight=0.92, side_0_paired=0.95, side_1_paired=0.90, complete_rate=0.94
        ),
        "train1": _make_fake_j285_arm_report(
            all_eight=0.92, side_0_paired=0.90, side_1_paired=0.95, complete_rate=0.94
        ),
    }
    j276_results = {
        "baseline": _make_fake_j276_arm_results(0.95),
        "train0": _make_fake_j276_arm_results(0.94),
        "train1": _make_fake_j276_arm_results(0.94),
    }
    j276_script = {"all_eight_rate": 1.0}
    return j285_reports, j276_results, j276_script


def test_validate_loaded_arms_incomplete_schedule() -> None:
    complete = {
        arm: {fk: {"w": jnp.zeros((1,))} for fk in te.FIT_KEYS}
        for arm in te.ARMS
    }
    te.validate_loaded_arms(complete)

    missing_arm = dict(complete)
    del missing_arm["train1"]
    with pytest.raises(ValueError, match="Missing required arms"):
        te.validate_loaded_arms(missing_arm)

    missing_key = {arm: dict(v) for arm, v in complete.items()}
    del missing_key["train0"]["aligned_s2502"]
    with pytest.raises(ValueError, match="missing required fit keys"):
        te.validate_loaded_arms(missing_key)


def test_pass_with_negative_baseline() -> None:
    j285_reports, j276_results, j276_script = _make_passing_inputs()
    gates = te.evaluate_transfer_gates(
        j285_reports=j285_reports,
        j276_results=j276_results,
        j276_script=j276_script,
    )
    assert gates["status"] == "pass"
    assert gates["controls"]["ok"] is True
    assert gates["learned"]["ok"] is True
    assert gates["learned"]["arms"]["train0"]["unseen_side"] == "side_1"
    assert gates["learned"]["arms"]["train1"]["unseen_side"] == "side_0"


def test_opposite_side_and_fit_matching() -> None:
    j285_reports, j276_results, j276_script = _make_passing_inputs()
    # Make baseline high on train0's unseen side (side_1) for aligned_s2502 d=2 only.
    j285_reports["baseline"]["results"]["aligned_s2502"]["2"]["by_side"]["side_1"]["paired_rate"] = 0.75
    j285_reports["train0"]["results"]["aligned_s2502"]["2"]["by_side"]["side_1"]["paired_rate"] = 0.94
    gates = te.evaluate_transfer_gates(
        j285_reports=j285_reports,
        j276_results=j276_results,
        j276_script=j276_script,
    )
    assert gates["status"] == "fail"
    assert gates["controls"]["ok"] is True
    t0 = gates["learned"]["arms"]["train0"]["fits"]
    assert t0["aligned_s2501"]["ok"] is True
    assert t0["aligned_s2502"]["ok"] is False
    assert t0["aligned_s2502"]["delays"]["1"]["ok"] is True
    assert t0["aligned_s2502"]["delays"]["2"]["checks"]["unseen_gain_ok"] is False
    assert gates["learned"]["arms"]["train1"]["ok"] is True


def test_boundary_gates() -> None:
    j285_reports, j276_results, j276_script = _make_passing_inputs()
    # Exact boundaries should pass.
    j285_reports["baseline"]["results"]["aligned_s2501"]["1"]["by_side"]["side_1"]["paired_rate"] = 0.70
    j285_reports["baseline"]["results"]["aligned_s2501"]["1"]["complete_rate"] = 0.92
    j285_reports["train0"]["results"]["aligned_s2501"]["1"] = {
        "all_eight_rate": 0.90,
        "complete_rate": 0.90,
        "by_side": {"side_0": {"paired_rate": 0.90}, "side_1": {"paired_rate": 0.90}},
    }
    j276_results["baseline"]["aligned_s2501"]["all_eight_rate"] = 0.92
    j276_results["train0"]["aligned_s2501"]["all_eight_rate"] = 0.90
    gates = te.evaluate_transfer_gates(
        j285_reports=j285_reports,
        j276_results=j276_results,
        j276_script=j276_script,
    )
    assert gates["status"] == "pass"

    # Slightly past complete drop boundary should fail.
    j285_reports["train0"]["results"]["aligned_s2501"]["1"]["complete_rate"] = 0.899
    gates_drop = te.evaluate_transfer_gates(
        j285_reports=j285_reports,
        j276_results=j276_results,
        j276_script=j276_script,
    )
    assert gates_drop["status"] == "fail"
    assert gates_drop["learned"]["arms"]["train0"]["fits"]["aligned_s2501"]["delays"]["1"]["checks"]["complete_drop_ok"] is False

    # Slightly past legacy drop boundary should fail.
    j285_reports["train0"]["results"]["aligned_s2501"]["1"]["complete_rate"] = 0.90
    j276_results["train0"]["aligned_s2501"]["all_eight_rate"] = 0.899
    gates_leg = te.evaluate_transfer_gates(
        j285_reports=j285_reports,
        j276_results=j276_results,
        j276_script=j276_script,
    )
    assert gates_leg["status"] == "fail"
    assert gates_leg["learned"]["arms"]["train0"]["fits"]["aligned_s2501"]["legacy"]["ok"] is False


@pytest.mark.parametrize(
    "bad_flag",
    ["script_ok", "blind_ok", "twin_prefix_ok", "j276_script"],
)
def test_control_failures_are_inconclusive(bad_flag: str) -> None:
    j285_reports, j276_results, j276_script = _make_passing_inputs()
    if bad_flag == "j276_script":
        j276_script = {"all_eight_rate": 0.99}
    else:
        j285_reports["train1"]["gates"][bad_flag] = False
    gates = te.evaluate_transfer_gates(
        j285_reports=j285_reports,
        j276_results=j276_results,
        j276_script=j276_script,
    )
    assert gates["status"] == "inconclusive"
    assert gates["controls"]["ok"] is False
    # Learned gates remain tracked independently.
    assert gates["learned"]["ok"] is True


def test_extract_unseen_next_ops(tmp_path: Path) -> None:
    traces_path = tmp_path / "traces.jsonl.gz"
    rows = [
        {"policy": "aligned_s2501", "delay": 1, "winning_side": 1, "missing": {"next_op_after_missing": "ABSTAIN"}},
        {"policy": "aligned_s2501", "delay": 1, "winning_side": 1, "missing": {"next_op_after_missing": "RETURN"}},
        {"policy": "aligned_s2501", "delay": 1, "winning_side": 0, "missing": {"next_op_after_missing": "ABSTAIN"}},
        {"policy": "script", "delay": 1, "winning_side": 1, "missing": {"next_op_after_missing": "ABSTAIN"}},
    ]
    with gzip.open(traces_path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    hist = te.extract_unseen_next_ops(traces_path, unseen_side=1)
    assert hist["aligned_s2501"]["1"] == {"ABSTAIN": 1, "RETURN": 1}
    assert hist["aligned_s2501"]["2"] == {}


def test_score_with_mocks_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_params = {
        arm: {
            fk: {
                k: jnp.full(shape, float(i + j) * 0.01, dtype=jnp.float32)
                for k, shape in te.j272.PARAM_SHAPES.items()
            }
            for j, fk in enumerate(te.FIT_KEYS)
        }
        for i, arm in enumerate(te.ARMS)
    }
    fake_mod = types.ModuleType("experiments.gap_transfer")
    fake_mod.load_verified = lambda data_dir, baseline_dir: fake_params
    monkeypatch.setitem(sys.modules, "experiments.gap_transfer", fake_mod)

    j285_reports, j276_results, j276_script = _make_passing_inputs()

    def fake_j285_eval(frozen_params, *, output_dir, **kwargs):
        output_dir.mkdir(parents=True, exist_ok=False)
        arm_name = output_dir.name
        traces = output_dir / "traces.jsonl.gz"
        with gzip.open(traces, "wt", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "policy": "aligned_s2501",
                        "delay": 1,
                        "winning_side": te.UNSEEN_SIDE.get(arm_name, 1),
                        "missing": {"next_op_after_missing": "ABSTAIN"},
                    }
                )
                + "\n"
            )
        return j285_reports[arm_name]

    def fake_j276_eval(*, policy_id, policy_kind, groups, params=None, trace_path=None, **kwargs):
        if policy_kind == "scripted":
            return j276_script
        arm, fk = policy_id.split("_", 1)
        return j276_results[arm][fk]

    monkeypatch.setattr(te.j285, "run_evaluation", fake_j285_eval)
    monkeypatch.setattr(te.j276, "build_interior_stop_groups", lambda seed, n: [])
    monkeypatch.setattr(te.j276, "evaluate_policy_on_groups", fake_j276_eval)

    out_dir = tmp_path / "out"
    report = te.score(
        data_dir=tmp_path / "j286",
        baseline_dir=tmp_path / "j280",
        output_dir=out_dir,
    )
    assert report["gates"]["status"] == "pass"
    assert (out_dir / "report.json").exists()
    assert set(report["param_fingerprints"].keys()) == set(te.ARMS)
    assert report["unseen_next_op_after_missing"]["train0"]["aligned_s2501"]["1"] == {"ABSTAIN": 1}

    with pytest.raises(FileExistsError):
        te.score(
            data_dir=tmp_path / "j286",
            baseline_dir=tmp_path / "j280",
            output_dir=out_dir,
        )


def test_real_evaluators_on_dev(tmp_path, monkeypatch):
    from experiments import gap_transfer
    from jepa_play import recurrent

    params = recurrent.init_params(seed=0)
    arms = {arm: {k: params for k in te.FIT_KEYS} for arm in te.ARMS}
    monkeypatch.setattr(gap_transfer, "load_verified", lambda *_: arms)
    report = te.score(data_dir=tmp_path, baseline_dir=tmp_path, output_dir=tmp_path/"dev",
                      j285_seed=1402, j285_order_seed=1402, j285_n_per_delay=1,
                      j276_seed=1402, j276_n_groups=2)
    assert report["j276"]["script"]["all_eight_rate"] == 1
    assert report["gates"]["status"].lower() == "fail"
