"""Focused CPU tests for J320-gate-audit (DEV 1402 and mocked policies only)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import jax.numpy as jnp
import pytest

from experiments import gate_audit, gate_prior
from experiments.branch_env import INSPECT_0, INSPECT_1
from jepa_play import read_action


def _mock_params(seed: int) -> Dict[str, jnp.ndarray]:
    return {"h0": jnp.zeros((4,), dtype=jnp.float32), "w": jnp.array([float(seed)], dtype=jnp.float32)}


def _make_fits_by_arm(seeds=(2501, 2502, 2503)) -> Dict[str, Dict[int, Dict[str, jnp.ndarray]]]:
    return {
        arm: {s: _mock_params(s + 10 * i) for s in seeds}
        for i, arm in enumerate(gate_prior.ARMS)
    }


def _evaluate_gate_for_counts(closed_fits, aligned_total, neutral_total, open_total, total_per_fit=256):
    per_arm = {
        "closed": {
            "fits": {f"fit_{2501 + i}": {"correct_quartets": c} for i, c in enumerate(closed_fits)},
            "total_correct_quartets": sum(closed_fits),
        },
        "aligned": {"total_correct_quartets": aligned_total},
        "neutral": {"total_correct_quartets": neutral_total},
        "open": {"total_correct_quartets": open_total},
    }
    return gate_audit._evaluate_gate(per_arm, total_per_fit, len(closed_fits))


def test_gate_thresholds_76_vs_77() -> None:
    # closed = 231 * 3 = 693; control = 693 - 77 = 616 -> PASS
    pass_gate = _evaluate_gate_for_counts([231, 231, 231], 616, 616, 616)
    assert pass_gate["passed"] is True
    assert pass_gate["min_per_fit_quartets"] == 231
    assert pass_gate["min_net_gain_quartets"] == 77
    assert pass_gate["net_vs_controls"] == {"aligned": 77, "neutral": 77, "open": 77}

    # net = 76 against one control -> FAIL
    fail_gate = _evaluate_gate_for_counts([231, 231, 231], 616, 617, 616)
    assert fail_gate["passed"] is False
    assert fail_gate["control_pass"]["neutral"] is False
    assert any("neutral" in f for f in fail_gate["failures"])


def test_gate_one_weak_fit_fails() -> None:
    # Pooled closed = 230 + 256 + 256 = 742, huge net gain over controls, but fit_2501 < 231
    gate = _evaluate_gate_for_counts([230, 256, 256], 0, 0, 0)
    assert gate["passed"] is False
    assert gate["per_fit_pass"]["fit_2501"] is False
    assert gate["per_fit_pass"]["fit_2502"] is True
    assert any("fit_2501" in f for f in gate["failures"])


def test_run_audit_dev_1402_real_simulator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fits_by_arm = _make_fits_by_arm(seeds=(2501,))
    monkeypatch.setattr(read_action, "param_fingerprint", lambda p: f"{float(p['w'][0]):.1f}")

    def _mock_step(params: Dict[str, Any], obs: jnp.ndarray, state: jnp.ndarray) -> Any:
        # Always produce unmasked 7-way logits with clear margin between INSPECT_0 and INSPECT_1.
        logits = jnp.full((7,), -10.0, dtype=jnp.float32)
        choice = INSPECT_0 if int(jnp.round(params["w"][0])) % 2 == 0 else INSPECT_1
        logits = logits.at[choice].set(2.0).at[0].set(-1.0)
        return SimpleNamespace(logits=logits, state=state + 1.0)

    out_dir = tmp_path / "audit"
    summary = gate_audit.run_audit(
        fits_by_arm,
        out_dir,
        train_seeds=(1402,),
        jitted_step_fn=_mock_step,
    )

    assert summary["experiment_id"] == gate_audit.EXPERIMENT_ID
    assert summary["invariance_quartets_checked"] == 8  # 1 seed * 2 d1 * 2 d2 * 2 goal
    assert summary["fingerprints"]["unchanged"] is True

    traces = [
        json.loads(line)
        for line in (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(traces) == len(gate_prior.ARMS) * 1 * 8 * 4
    keys = {
        (t["arm"], t["fit"], t["seed"], t["d1"], t["d2"], t["goal"], t["order"], t["mode"])
        for t in traces
    }
    assert len(keys) == len(traces)
    assert all(t["margin"] == pytest.approx(3.0) for t in traces)


def test_duplicate_trace_check_raises(tmp_path: Path) -> None:
    traces_path = tmp_path / "traces.jsonl"
    row = {
        "arm": "closed",
        "fit": 2501,
        "seed": 1402,
        "d1": 1,
        "d2": 1,
        "goal": 0,
        "order": 0,
        "mode": "flip",
        "choice": 1,
        "correct": True,
        "margin": 1.0,
    }
    traces_path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Duplicate trace key"):
        gate_audit._check_traces_integrity(traces_path, 2)


def test_mutation_check_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fits_by_arm = _make_fits_by_arm(seeds=(2501,))

    def _mock_step(params: Dict[str, Any], obs: jnp.ndarray, state: jnp.ndarray) -> Any:
        # Mutate params dict in-place on first call.
        params["w"] = params["w"] + 1.0
        logits = jnp.array([-1.0, 2.0, 0.0, -2.0, -2.0, -2.0, -2.0], dtype=jnp.float32)
        return SimpleNamespace(logits=logits, state=state)

    monkeypatch.setattr(read_action, "param_fingerprint", lambda p: f"{float(p['w'][0]):.1f}")

    with pytest.raises(RuntimeError, match="mutated"):
        gate_audit.run_audit(
            fits_by_arm,
            tmp_path / "mutated",
            train_seeds=(1402,),
            jitted_step_fn=_mock_step,
        )


def test_exclusive_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    (out_dir / "file.txt").write_text("hi", encoding="utf-8")

    with pytest.raises(FileExistsError):
        gate_audit.run_audit(_make_fits_by_arm(seeds=(2501,)), out_dir, train_seeds=(1402,))


def test_dev_untrained_policy_trace_matches_independent_schema(tmp_path, monkeypatch):
    from experiments import gate_fit, gate_replay

    fits = {arm: {1402: gate_fit.arm_initializer(arm)(1402)} for arm in gate_fit.ARMS}
    report = gate_audit.run_audit(fits, tmp_path, train_seeds=(1402,))
    assert report["fingerprints"]["unchanged"]
    monkeypatch.setattr(gate_replay, "FITS", (1402,))
    monkeypatch.setattr(gate_replay, "SEEDS", (1402,))
    rows = (tmp_path / "traces.jsonl").read_text().splitlines()
    assert len(rows) == 128
    for i, line in enumerate(rows, 1):
        gate_replay._validate_record(json.loads(line), i)
