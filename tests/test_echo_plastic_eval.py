"""DEV unit tests for J364-plastic-eval using mocks only."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_circuit_eval as j361
from experiments import echo_plastic_eval as j364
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


def test_import_has_no_j362_j363_dependency() -> None:
    import subprocess
    subprocess.run([sys.executable, "-c",
                    "import sys, experiments.echo_plastic_eval\n"
                    "assert \"experiments.echo_plastic\" not in sys.modules\n"
                    "assert \"experiments.echo_plastic_fit\" not in sys.modules"], check=True)


def test_evaluate_validation_errors(tmp_path: Path) -> None:
    ew, be = _make_mock_env()
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="nonempty and unique"):
        j364.evaluate(
            tmp_path / "root",
            out_dir,
            seeds=[],
            fit_seeds=(2501,),
            load_frozen=lambda _r: {},
            initial_fn=lambda _s: np.zeros((260,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )

    with pytest.raises(ValueError, match="nonempty and unique"):
        j364.evaluate(
            tmp_path / "root",
            out_dir,
            seeds=(1402, 1402),
            fit_seeds=(2501,),
            load_frozen=lambda _r: {},
            initial_fn=lambda _s: np.zeros((260,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )

    with pytest.raises(ValueError, match="nonempty and unique"):
        j364.evaluate(
            tmp_path / "root",
            out_dir,
            seeds=(1402,),
            fit_seeds=(),
            load_frozen=lambda _r: {},
            initial_fn=lambda _s: np.zeros((260,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )

    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        j364.evaluate(
            tmp_path / "root",
            existing,
            seeds=(1402,),
            fit_seeds=(2501,),
            load_frozen=lambda _r: {},
            initial_fn=lambda _s: np.zeros((260,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )

    with pytest.raises(KeyError, match="Missing frozen parameters"):
        j364.evaluate(
            tmp_path / "root",
            out_dir,
            seeds=(1402,),
            fit_seeds=(2501,),
            load_frozen=lambda _r: {("connected", 2501): _make_zero_params(0)},
            initial_fn=lambda _s: np.zeros((260,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )


def test_evaluate_mock_outputs_and_gate_failures(tmp_path: Path) -> None:
    ew, be = _make_mock_env()
    seeds = (1402,)
    fit_seeds = (2501, 2502)
    out_dir = tmp_path / "eval_out"

    frozen: Dict[Tuple[str, int], Mapping[str, Any]] = {}
    for fs in fit_seeds:
        frozen[("connected", fs)] = _make_zero_params(0)
        frozen[("disconnected", fs)] = _make_zero_params(0)

    summary = j364.evaluate(
        tmp_path / "root",
        out_dir,
        seeds=seeds,
        fit_seeds=fit_seeds,
        load_frozen=lambda _r: frozen,
        initial_fn=lambda _s: np.zeros((260,), dtype=np.float32),
        assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
        build=lambda disconnected=False: _make_zero_params(0),
        echo_world=ew,
        branch_env=be,
    )

    assert (out_dir / "meta.json").is_file()
    assert (out_dir / "traces.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()

    expected_policies = [
        "connected-2501",
        "disconnected-2501",
        "connected-2502",
        "disconnected-2502",
        "initial-connected-2501",
        "initial-disconnected-2501",
        "initial-connected-2502",
        "initial-disconnected-2502",
        "authored",
        "script",
        "fixed",
    ]
    assert summary["policy_names"] == expected_policies
    assert summary["fingerprints_unchanged"] is True
    assert summary["shared_prefix_check"]["passed"] is True
    assert summary["policies"]["script"]["joint_groups"] == len(seeds)
    assert summary["policies"]["script"]["stress"]["passed_groups"] == len(seeds)
    assert summary["policies"]["fixed"]["joint_groups"] == 0

    # Zero-bias mock policies cannot pass the 116-group or 26-gain gates.
    assert summary["gate_passed"] is False
    assert len(summary["gate_failures"]) > 0
    for fs in fit_seeds:
        fg = summary["fit_gates"][str(fs)]
        assert fg["connected_joint_groups"] == 0
        assert fg["disconnected_joint_groups"] == 0
        assert fg["initial_connected_joint_groups"] == 0
        assert fg["initial_disconnected_joint_groups"] == 0
        assert fg["gain_vs_disconnected"] == 0
        assert fg["gain_vs_initial_connected"] == 0
        assert fg["passed"] is False

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["experiment_id"] == j364.EXPERIMENT_ID
    assert meta["fingerprints_before"] == meta["fingerprints_after"]

    lines = (out_dir / "traces.jsonl").read_text(encoding="utf-8").strip().splitlines()
    expected_cases_per_policy = len(seeds) * (len(j364.DELAYS) + 1) * 4
    assert len(lines) == len(expected_policies) * expected_cases_per_policy
    first_trace = json.loads(lines[0])
    assert set(first_trace.keys()) == set(j361.TRACE_KEYS)


def test_evaluate_gate_pass_with_mocked_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify gate logic passes when thresholds are met and fails on a single shortfall."""
    ew, be = _make_mock_env()
    seeds = (1402,)
    fit_seeds = (2501,)
    frozen = {
        ("connected", 2501): _make_zero_params(0),
        ("disconnected", 2501): _make_zero_params(0),
    }

    def _fake_summary(joint: int, *, stress_passed: int = 1) -> Dict[str, Any]:
        return {
            "by_delay": {
                str(d): {
                    "passed_groups": joint,
                    "total_groups": 128,
                    "successes": joint * 4,
                    "total_cases": 512,
                    "early_stops": 0,
                    "echo_errors": 0,
                    "calls": 1,
                    "invalid_actions": 0,
                    "min_top2_gap": 1.0,
                }
                for d in j364.DELAYS
            },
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

    # Case 1: All gates pass.
    mapping_pass = {
        "connected-2501": _fake_summary(116),
        "disconnected-2501": _fake_summary(90),
        "initial-connected-2501": _fake_summary(90),
        "initial-disconnected-2501": _fake_summary(0),
        "authored": _fake_summary(116),
        "script": _fake_summary(1, stress_passed=1),
        "fixed": _fake_summary(0, stress_passed=0),
    }

    def _fake_summarize(traces: Any, delays: Any, *, is_neural: bool) -> Dict[str, Any]:
        return mapping_pass[traces[0]["policy"]]

    monkeypatch.setattr(j361, "_summarize_policy", _fake_summarize)
    summary_pass = j364.evaluate(
        tmp_path / "root",
        tmp_path / "pass_out",
        seeds=seeds,
        fit_seeds=fit_seeds,
        load_frozen=lambda _r: frozen,
        initial_fn=lambda _s: np.zeros((260,), dtype=np.float32),
        assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
        build=lambda disconnected=False: _make_zero_params(0),
        echo_world=ew,
        branch_env=be,
    )
    assert summary_pass["gate_passed"] is True
    assert summary_pass["gate_failures"] == []
    assert summary_pass["fit_gates"]["2501"]["gain_vs_disconnected"] == 26
    assert summary_pass["fit_gates"]["2501"]["gain_vs_initial_connected"] == 26

    # Case 2: Gain vs initial_connected is 25 (< 26) -> fails.
    mapping_pass["initial-connected-2501"] = _fake_summary(91)
    summary_fail = j364.evaluate(
        tmp_path / "root",
        tmp_path / "fail_out",
        seeds=seeds,
        fit_seeds=fit_seeds,
        load_frozen=lambda _r: frozen,
        initial_fn=lambda _s: np.zeros((260,), dtype=np.float32),
        assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
        build=lambda disconnected=False: _make_zero_params(0),
        echo_world=ew,
        branch_env=be,
    )
    assert summary_fail["gate_passed"] is False
    assert any("initial-connected-2501" in f for f in summary_fail["gate_failures"])
