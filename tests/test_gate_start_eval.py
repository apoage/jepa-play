"""DEV unit tests for J371-gate-start-eval using mocks only."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_circuit_eval as j361
from experiments import gate_start_eval as j371
from jepa_play import read_action


def _make_mock_env() -> Tuple[Any, Any]:
    """Minimal deterministic echo_world + branch_env mock."""

    def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
        v = rng.normal(size=(dim,)).astype(np.float32)
        return v / np.linalg.norm(v)

    def _frames(seed: int, d: int, order: int, goal: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed) + 17 * int(order) + 31 * int(goal))
        a = _unit_vec(rng, 32)
        b = _unit_vec(rng, 32)
        req = a if (int(order) ^ int(goal)) == 0 else b
        frames = np.zeros((int(d) + 2, read_action.OBS_DIM), dtype=np.float32)
        frames[0, :32] = a
        frames[0, 32:64] = req
        for i in range(1, int(d) + 1):
            frames[i, :32] = _unit_vec(rng, 32)
            frames[i, 32:64] = req
        frames[int(d) + 1] = frames[int(d)].copy()
        return frames

    echo_world = SimpleNamespace(frames=_frames)
    branch_env = SimpleNamespace(_unit_vec=_unit_vec)
    return echo_world, branch_env


def _make_zero_params(bias_action: int = 0) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        name: jnp.zeros(shape, dtype=jnp.float32)
        for name, shape in read_action.PARAM_SHAPES.items()
    }
    ba = np.zeros(read_action.PARAM_SHAPES["ba"], dtype=np.float32)
    ba[int(bias_action)] = 1.0
    params["ba"] = jnp.asarray(ba, dtype=jnp.float32)
    return params


def _fake_summary(
    joint: int,
    *,
    by_delay_override: Mapping[str, int] | None = None,
    stress_passed: int = 1,
) -> Dict[str, Any]:
    by_delay = {}
    for d in j371.DELAYS:
        dk = str(d)
        pg = by_delay_override[dk] if by_delay_override and dk in by_delay_override else joint
        by_delay[dk] = {
            "passed_groups": pg,
            "total_groups": 128,
            "successes": pg * 4,
            "total_cases": 512,
            "early_stops": 0,
            "echo_errors": 0,
            "calls": 1,
            "invalid_actions": 0,
            "min_top2_gap": 1.0,
        }
    return {
        "by_delay": by_delay,
        "joint_groups": joint,
        "total_seeds": 128,
        "calls": 4,
        "invalid_actions": 0,
        "min_top2_gap": 1.0,
        "stress": {
            "passed_groups": stress_passed,
            "total_groups": 128,
            "successes": stress_passed * 4,
            "total_cases": 512,
            "early_stops": 0,
            "echo_errors": 0,
            "calls": 1,
            "invalid_actions": 0,
            "min_top2_gap": 1.0,
        },
    }


def test_import_has_no_sibling_lane_dependency() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, experiments.gate_start_eval\n"
            "assert 'experiments.gate_start' not in sys.modules\n"
            "assert 'experiments.echo_latch' not in sys.modules\n"
            "assert 'experiments.echo_latch_fit' not in sys.modules",
        ],
        check=True,
    )


def test_fresh_seeds_and_constants() -> None:
    assert len(j371.FRESH_SEEDS) == 128
    assert j371.FRESH_SEEDS[0] == 370000
    assert j371.FRESH_SEEDS[-1] == 370127
    assert j371.FIT_SEEDS == (2501, 2502, 2503)
    assert j371.GATE_MIN_GROUPS == 116
    assert j371.GATE_MIN_GAIN == 26


def test_evaluate_validation_errors(tmp_path: Path) -> None:
    ew, be = _make_mock_env()
    with pytest.raises(ValueError, match="nonempty and unique"):
        j371.evaluate(
            tmp_path / "root",
            tmp_path / "baseline",
            tmp_path / "out",
            seeds=[],
            fit_seeds=(2501,),
            structured_load_frozen=lambda _r: {},
            structured_initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
            random_load_frozen=lambda _r: {},
            random_initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )

    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        j371.evaluate(
            tmp_path / "root",
            tmp_path / "baseline",
            existing,
            seeds=(1402,),
            fit_seeds=(2501,),
            structured_load_frozen=lambda _r: {},
            structured_initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
            random_load_frozen=lambda _r: {},
            random_initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )


def test_evaluate_mock_outputs_and_stripped_subdirs(tmp_path: Path) -> None:
    ew, be = _make_mock_env()
    seeds = (1402,)
    fit_seeds = (2501, 2502)
    out_dir = tmp_path / "eval_out"
    frozen = {
        (arm, fs): _make_zero_params(0)
        for fs in fit_seeds
        for arm in ("connected", "disconnected")
    }

    summary = j371.evaluate(
        tmp_path / "root",
        tmp_path / "baseline",
        out_dir,
        seeds=seeds,
        fit_seeds=fit_seeds,
        structured_load_frozen=lambda _r: frozen,
        structured_initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
        random_load_frozen=lambda _r: frozen,
        random_initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
        assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
        build=lambda disconnected=False: _make_zero_params(0),
        echo_world=ew,
        branch_env=be,
    )

    assert (out_dir / "summary.json").is_file()
    for role in ("structured", "random"):
        sub = out_dir / role
        assert (sub / "meta.json").is_file()
        assert (sub / "traces.jsonl").is_file()
        assert (sub / "summary.json").is_file()
        sub_sum = json.loads((sub / "summary.json").read_text(encoding="utf-8"))
        for key in j371.SUBDIR_REMOVED_GATE_KEYS:
            assert key not in sub_sum
        assert sub_sum["parent_experiment_id"] == j371.EXPERIMENT_ID
        assert sub_sum["subeval_role"] == role
        assert sub_sum["gate_scope"] == "removed_see_top_level_summary_json"

    assert summary["experiment_id"] == j371.EXPERIMENT_ID
    assert summary["fingerprints_unchanged"] is True
    assert set(summary["fit_results"].keys()) == {"2501", "2502"}
    assert summary["primary_gate"]["passed"] is False
    assert summary["secondary_gate"]["passed"] is False
    assert "stress_diagnostic" in summary
    assert "controls" in summary


def test_combined_gate_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test primary and secondary gate thresholds on boundary values."""
    ew, be = _make_mock_env()
    seeds = (1402,)
    fit_seeds = (2501,)
    frozen = {
        ("connected", 2501): _make_zero_params(0),
        ("disconnected", 2501): _make_zero_params(0),
    }

    # Distinguish structured vs random calls via call counter on _summarize_policy
    # or by returning different values depending on whether the policy dict is active.
    state: Dict[str, Any] = {"role": "structured", "structured": {}, "random": {}}

    orig_eval = j371.j367.evaluate

    def _wrapped_eval(root, out, *args, **kwargs):
        state["role"] = Path(out).name
        return orig_eval(root, out, *args, **kwargs)

    monkeypatch.setattr(j371.j367, "evaluate", _wrapped_eval)
    monkeypatch.setattr(
        j361,
        "_summarize_policy",
        lambda traces, delays, *, is_neural: state[state["role"]][traces[0]["policy"]],
    )

    def _base_maps() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        s = {
            "connected-2501": _fake_summary(116),
            "disconnected-2501": _fake_summary(90),
            "initial-connected-2501": _fake_summary(90),
            "initial-disconnected-2501": _fake_summary(0),
            "authored": _fake_summary(116),
            "script": _fake_summary(1, stress_passed=1),
            "fixed": _fake_summary(0, stress_passed=0),
        }
        r = {
            "connected-2501": _fake_summary(90),
            "disconnected-2501": _fake_summary(80),
            "initial-connected-2501": _fake_summary(80),
            "initial-disconnected-2501": _fake_summary(0),
            "authored": _fake_summary(116),
            "script": _fake_summary(1, stress_passed=1),
            "fixed": _fake_summary(0, stress_passed=0),
        }
        return s, r

    def _run(tag: str) -> Dict[str, Any]:
        return j371.evaluate(
            tmp_path / "root",
            tmp_path / "baseline",
            tmp_path / tag,
            seeds=seeds,
            fit_seeds=fit_seeds,
            structured_load_frozen=lambda _r: frozen,
            structured_initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
            random_load_frozen=lambda _r: frozen,
            random_initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )

    # 1. Exact boundary: both pass.
    state["structured"], state["random"] = _base_maps()
    res = _run("both_pass")
    assert res["primary_gate"]["passed"] is True
    assert res["secondary_gate"]["passed"] is True
    assert res["fit_results"]["2501"]["gain_vs_structured_initial_connected"] == 26
    assert res["fit_results"]["2501"]["gain_vs_random_connected"] == 26
    assert res["fit_results"]["2501"]["gain_vs_structured_disconnected"] == 26

    # 2. Gain vs random = 25 -> primary fails, secondary passes.
    state["structured"], state["random"] = _base_maps()
    state["random"]["connected-2501"] = _fake_summary(91)
    res = _run("fail_vs_random")
    assert res["primary_gate"]["passed"] is False
    assert res["secondary_gate"]["passed"] is True

    # 3. Single delay = 115 -> primary fails, secondary passes.
    state["structured"], state["random"] = _base_maps()
    state["structured"]["connected-2501"] = _fake_summary(
        116, by_delay_override={"3": 115}
    )
    res = _run("fail_delay")
    assert res["primary_gate"]["passed"] is False
    assert res["secondary_gate"]["passed"] is True

    # 4. Gain vs disconnected = 25 -> primary passes, secondary fails.
    state["structured"], state["random"] = _base_maps()
    state["structured"]["disconnected-2501"] = _fake_summary(91)
    res = _run("fail_secondary")
    assert res["primary_gate"]["passed"] is True
    assert res["secondary_gate"]["passed"] is False

    # 5. Control failure (fixed = 1) -> primary fails, secondary passes.
    state["structured"], state["random"] = _base_maps()
    state["structured"]["fixed"] = _fake_summary(1, stress_passed=0)
    res = _run("fail_fixed")
    assert res["primary_gate"]["passed"] is False
    assert res["secondary_gate"]["passed"] is True
