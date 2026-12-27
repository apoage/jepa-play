"""DEV unit tests for J367-latch-eval using mocks only."""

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
from experiments import echo_latch_eval as j367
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


def test_import_has_no_j365_j366_dependency() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, experiments.echo_latch_eval\n"
            "assert 'experiments.echo_latch' not in sys.modules\n"
            "assert 'experiments.echo_latch_fit' not in sys.modules",
        ],
        check=True,
    )


def test_fresh_seeds_and_constants() -> None:
    assert len(j367.FRESH_SEEDS) == 128
    assert j367.FRESH_SEEDS[0] == 365000
    assert j367.FRESH_SEEDS[-1] == 365127
    assert j367.FIT_SEEDS == (2501, 2502, 2503)
    assert j367.GATE_MIN_GROUPS == 116
    assert j367.GATE_MIN_GAIN == 26
    assert "w1[30, 78+14]" in j367.DISCONNECTION_MEANING


def test_evaluate_validation_errors(tmp_path: Path) -> None:
    ew, be = _make_mock_env()
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="nonempty and unique"):
        j367.evaluate(
            tmp_path / "root",
            out_dir,
            seeds=[],
            fit_seeds=(2501,),
            load_frozen=lambda _r: {},
            initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )

    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        j367.evaluate(
            tmp_path / "root",
            existing,
            seeds=(1402,),
            fit_seeds=(2501,),
            load_frozen=lambda _r: {},
            initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )

    with pytest.raises(KeyError, match="Missing frozen parameters"):
        j367.evaluate(
            tmp_path / "root",
            out_dir,
            seeds=(1402,),
            fit_seeds=(2501,),
            load_frozen=lambda _r: {("connected", 2501): _make_zero_params(0)},
            initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
            assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
            build=lambda disconnected=False: _make_zero_params(0),
            echo_world=ew,
            branch_env=be,
        )


def test_evaluate_mock_outputs_and_no_stale_fields(tmp_path: Path) -> None:
    ew, be = _make_mock_env()
    seeds = (1402,)
    fit_seeds = (2501, 2502)
    out_dir = tmp_path / "eval_out"

    frozen: Dict[Tuple[str, int], Mapping[str, Any]] = {}
    for fs in fit_seeds:
        frozen[("connected", fs)] = _make_zero_params(0)
        frozen[("disconnected", fs)] = _make_zero_params(0)

    summary = j367.evaluate(
        tmp_path / "root",
        out_dir,
        seeds=seeds,
        fit_seeds=fit_seeds,
        load_frozen=lambda _r: frozen,
        initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
        assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
        build=lambda disconnected=False: _make_zero_params(0),
        echo_world=ew,
        branch_env=be,
    )

    assert (out_dir / "meta.json").is_file()
    assert (out_dir / "traces.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()

    # No stale J364 gate fields.
    for stale in j367.STALE_SUMMARY_KEYS:
        assert stale not in summary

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
    assert summary["experiment_id"] == j367.EXPERIMENT_ID
    assert summary["policy_names"] == expected_policies
    assert summary["disconnection_meaning"] == j367.DISCONNECTION_MEANING
    assert summary["fingerprints_unchanged"] is True
    assert summary["shared_prefix_check"]["passed"] is True
    assert summary["policies"]["script"]["joint_groups"] == len(seeds)
    assert summary["policies"]["script"]["stress"]["passed_groups"] == len(seeds)
    assert summary["policies"]["fixed"]["joint_groups"] == 0

    assert summary["absolute_gate"]["passed"] is False
    assert summary["relative_gate"]["passed"] is False

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["experiment_id"] == j367.EXPERIMENT_ID
    assert meta["disconnection_meaning"] == j367.DISCONNECTION_MEANING
    assert meta["trainable_slots"] == 293
    assert meta["fingerprints_before"] == meta["fingerprints_after"]

    lines = (out_dir / "traces.jsonl").read_text(encoding="utf-8").strip().splitlines()
    expected_cases_per_policy = len(seeds) * (len(j367.DELAYS) + 1) * 4
    assert len(lines) == len(expected_policies) * expected_cases_per_policy
    first_trace = json.loads(lines[0])
    assert set(first_trace.keys()) == set(j361.TRACE_KEYS)


def test_evaluate_separate_absolute_and_relative_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absolute and relative gates are evaluated independently."""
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
                for d in j367.DELAYS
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

    # Case 1: Absolute passes (116 >= 116, gain vs init 26 >= 26), relative fails (gain vs disc 0 < 26).
    mapping = {
        "connected-2501": _fake_summary(116),
        "disconnected-2501": _fake_summary(116),
        "initial-connected-2501": _fake_summary(90),
        "initial-disconnected-2501": _fake_summary(0),
        "authored": _fake_summary(116),
        "script": _fake_summary(1, stress_passed=1),
        "fixed": _fake_summary(0, stress_passed=0),
    }
    monkeypatch.setattr(j361, "_summarize_policy", lambda traces, delays, *, is_neural: mapping[traces[0]["policy"]])

    s1 = j367.evaluate(
        tmp_path / "root",
        tmp_path / "abs_only",
        seeds=seeds,
        fit_seeds=fit_seeds,
        load_frozen=lambda _r: frozen,
        initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
        assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
        build=lambda disconnected=False: _make_zero_params(0),
        echo_world=ew,
        branch_env=be,
    )
    assert s1["absolute_gate"]["passed"] is True
    assert s1["relative_gate"]["passed"] is False
    assert s1["fit_results"]["2501"]["absolute_passed"] is True
    assert s1["fit_results"]["2501"]["relative_passed"] is False

    # Case 2: Both pass (gain vs disc = 26).
    mapping["disconnected-2501"] = _fake_summary(90)
    s2 = j367.evaluate(
        tmp_path / "root",
        tmp_path / "both_pass",
        seeds=seeds,
        fit_seeds=fit_seeds,
        load_frozen=lambda _r: frozen,
        initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
        assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
        build=lambda disconnected=False: _make_zero_params(0),
        echo_world=ew,
        branch_env=be,
    )
    assert s2["absolute_gate"]["passed"] is True
    assert s2["relative_gate"]["passed"] is True

    # Case 3: Control failure (fixed != 0) fails absolute gate only.
    mapping["fixed"] = _fake_summary(1, stress_passed=0)
    s3 = j367.evaluate(
        tmp_path / "root",
        tmp_path / "ctrl_fail",
        seeds=seeds,
        fit_seeds=fit_seeds,
        load_frozen=lambda _r: frozen,
        initial_fn=lambda _s: np.zeros((293,), dtype=np.float32),
        assemble_fn=lambda _t, disconnected=False: _make_zero_params(0),
        build=lambda disconnected=False: _make_zero_params(0),
        echo_world=ew,
        branch_env=be,
    )
    assert s3["absolute_gate"]["passed"] is False
    assert s3["relative_gate"]["passed"] is True
    assert any("fixed:" in f for f in s3["absolute_gate"]["failures"])
