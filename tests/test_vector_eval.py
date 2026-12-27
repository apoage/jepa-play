"""Unit tests for experiments.vector_eval (mocked sibling modules, CPU only)."""

from __future__ import annotations

import json
import sys
import experiments
import types
from pathlib import Path
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import vector_eval


def _write_fake_fits(fit_dir: Path, arms=vector_eval.ARMS, policies=vector_eval.POLICIES) -> None:
    for arm in arms:
        arm_dir = fit_dir / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        for name in policies:
            np.savez(arm_dir / f"{name}.npz", w=np.zeros((2, 2), dtype=np.float32))


def _install_mock_siblings(monkeypatch: pytest.MonkeyPatch):
    validate_calls: List[tuple[str, Dict[str, Any]]] = []
    step_calls: List[str] = []
    run_eval_calls: List[Dict[str, Any]] = []
    score_calls: List[Dict[str, Any]] = []

    fake_vector_cell = types.ModuleType("experiments.vector_cell")

    def validate(params, arm):
        validate_calls.append((arm, dict(params)))

    def step(params, obs, state, *, arm):
        step_calls.append(arm)
        return state + obs

    fake_vector_cell.validate = validate
    fake_vector_cell.step = step

    fake_late_live = types.ModuleType("experiments.late_live")

    def run_eval(
        policies,
        *,
        out_dir,
        seeds,
        delays,
        orders,
        goals,
        variants,
        step_fn,
    ):
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        arm = out_path.name
        # Exercise the JIT-compiled step_fn to confirm static arm binding works.
        x = jnp.ones((2,), dtype=jnp.float32)
        out = step_fn({"w": jnp.zeros((2, 2), dtype=jnp.float32)}, x, x)
        assert out.shape == (2,)
        run_eval_calls.append(
            {
                "arm": arm,
                "policies": sorted(policies.keys()),
                "seeds": list(seeds),
                "delays": list(delays),
                "orders": list(orders),
                "goals": list(goals),
                "variants": list(variants),
            }
        )
        ep_path = out_path / "episodes.jsonl"
        rec = {"arm": arm, "policy": "rotated_2901", "seed": seeds[0]}
        ep_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        return 1

    fake_late_live.run_eval = run_eval

    fake_live_contract = types.ModuleType("experiments.live_contract")

    def score(records, *, seeds, policies):
        recs = list(records)
        score_calls.append(
            {
                "records": recs,
                "seeds": list(seeds),
                "policies": list(policies),
            }
        )
        return {
            "results": {recs[0]["arm"]: {"ok": True}},
            "passed_by_delay": {"1": True, "3": True},
        }

    fake_live_contract.score = score

    monkeypatch.setitem(sys.modules, "experiments.vector_cell", fake_vector_cell)
    monkeypatch.setattr(experiments, "vector_cell", fake_vector_cell, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.late_live", fake_late_live)
    monkeypatch.setattr(experiments, "late_live", fake_late_live, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.live_contract", fake_live_contract)
    monkeypatch.setattr(experiments, "live_contract", fake_live_contract, raising=False)

    return validate_calls, step_calls, run_eval_calls, score_calls


def test_constants_match_protocol() -> None:
    assert vector_eval.ARMS == ("dense", "vector", "scramble")
    assert vector_eval.POLICIES == ("rotated_2901", "rotated_2902", "rotated_2903")
    assert vector_eval.TEST_SEEDS == tuple(range(571000, 571032))
    assert vector_eval.DELAYS == (1, 3)
    assert vector_eval.ORDERS == (0, 1)
    assert vector_eval.GOALS == (0, 1)
    assert vector_eval.VARIANTS == ("early", "late", "never")


def test_load_policy_npz_validates_and_propagates_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_vector_cell = types.ModuleType("experiments.vector_cell")

    def reject(params, arm):
        raise ValueError(f"bad fit for {arm}")

    fake_vector_cell.validate = reject
    monkeypatch.setitem(sys.modules, "experiments.vector_cell", fake_vector_cell)
    monkeypatch.setattr(experiments, "vector_cell", fake_vector_cell, raising=False)

    npz = tmp_path / "rotated_2901.npz"
    np.savez(npz, w=np.zeros((2, 2), dtype=np.float32))

    with pytest.raises(ValueError, match="bad fit for vector"):
        vector_eval.load_policy_npz(npz, "vector")


def test_load_policy_npz_missing_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mock_siblings(monkeypatch)
    with pytest.raises(FileNotFoundError):
        vector_eval.load_policy_npz(tmp_path / "missing.npz", "dense")


def test_load_arm_policies_missing_dir_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mock_siblings(monkeypatch)
    with pytest.raises(FileNotFoundError):
        vector_eval.load_arm_policies(tmp_path, "vector")


def test_run_vector_eval_writes_outputs_and_scores_by_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    validate_calls, step_calls, run_eval_calls, score_calls = _install_mock_siblings(monkeypatch)

    fit_dir = tmp_path / "fit"
    out_dir = tmp_path / "out"
    _write_fake_fits(fit_dir)

    dev_seeds = (11, 12, 13)
    scores = vector_eval.run_vector_eval(fit_dir, out_dir, seeds=dev_seeds)

    assert list(scores.keys()) == list(vector_eval.ARMS)
    assert len(validate_calls) == 9
    assert sorted(step_calls) == sorted(vector_eval.ARMS)
    assert len(run_eval_calls) == 3
    assert len(score_calls) == 3

    for arm, call in zip(vector_eval.ARMS, score_calls):
        assert call["seeds"] == list(dev_seeds)
        assert call["policies"] == list(vector_eval.POLICIES)
        assert call["records"][0]["arm"] == arm
        assert (out_dir / arm / "episodes.jsonl").is_file()

    scores_path = out_dir / "scores.json"
    assert scores_path.is_file()
    saved = json.loads(scores_path.read_text(encoding="utf-8"))
    assert saved == scores


def test_run_vector_eval_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_mock_siblings(monkeypatch)
    fit_dir = tmp_path / "fit"
    out_dir = tmp_path / "out"
    _write_fake_fits(fit_dir)
    out_dir.mkdir()
    (out_dir / "existing.txt").write_text("hi", encoding="utf-8")

    with pytest.raises(FileExistsError):
        vector_eval.run_vector_eval(fit_dir, out_dir, seeds=(11, 12, 13))


def test_main_cli_invokes_run_vector_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_mock_siblings(monkeypatch)
    fit_dir = tmp_path / "fit"
    out_dir = tmp_path / "out"
    _write_fake_fits(fit_dir)

    rc = vector_eval.main(["--fit", str(fit_dir), "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "scores.json").is_file()
