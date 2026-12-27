"""Mock unit tests for experiments.read_live (J590-read-live)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import experiments
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import read_live

DEV_SEEDS = (11, 12, 13)
POLICIES = ("rotated_2901", "rotated_2902", "rotated_2903")


def _make_fake_params(base_val: float = 1.0, read_val: float = 0.1) -> Dict[str, np.ndarray]:
    return {
        "h0": np.full((64,), base_val, dtype=np.float32),
        "write_w": np.full((32,), base_val, dtype=np.float32),
        "write_b": np.full((1,), base_val, dtype=np.float32),
        "read_map": np.full((7, 33), read_val, dtype=np.float32),
    }


def _write_fit_dir(
    fit_dir: Path,
    *,
    normal_base: float = 1.0,
    shuffled_base: float = 1.0,
    normal_read: float = 0.2,
    shuffled_read: float = -0.3,
) -> Path:
    for kind, base_val, read_val in (
        ("normal", normal_base, normal_read),
        ("shuffled", shuffled_base, shuffled_read),
    ):
        kind_dir = fit_dir / kind
        kind_dir.mkdir(parents=True, exist_ok=True)
        for idx, name in enumerate(POLICIES):
            params = _make_fake_params(base_val + idx, read_val + idx * 0.01)
            np.savez(kind_dir / f"{name}.npz", **params)
    return fit_dir


def _install_fake_siblings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    normal_late_successes: int = 30,
    shuffled_late_successes: int = 10,
    contrast_passed: bool = True,
    fail_validate: bool = False,
) -> Dict[str, Any]:
    calls: Dict[str, Any] = {
        "validated": 0,
        "arms_seen": [],
        "arm_policies": {},
        "step_arms": [],
        "contrast_kwargs": None,
        "live_contract_calls": [],
    }

    fake_rc = types.ModuleType("experiments.read_cell")

    def validate(params: Mapping[str, Any]) -> None:
        calls["validated"] += 1
        if fail_validate:
            raise ValueError("bad schema")
        if "read_map" not in params:
            raise ValueError("missing read_map")

    def step(params: Mapping[str, Any], observation: Any, state: Any, *, arm: str) -> Any:
        calls["step_arms"].append(arm)
        return observation + state

    fake_rc.validate = validate
    fake_rc.step = step

    fake_ll = types.ModuleType("experiments.late_live")

    def run_eval(
        policies: Mapping[str, Mapping[str, Any]],
        *,
        out_dir: Path,
        seeds: Sequence[int],
        delays: Sequence[int],
        orders: Sequence[int],
        goals: Sequence[int],
        variants: Sequence[str],
        step_fn: Any,
    ) -> int:
        arm = Path(out_dir).name
        calls["arms_seen"].append(arm)
        calls["arm_policies"][arm] = {
            name: float(np.asarray(p["read_map"])[0, 0]) for name, p in policies.items()
        }
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ep_path = out_dir / "episodes.jsonl"
        lines: List[str] = []
        for p_name in sorted(policies.keys()):
            for seed in seeds:
                lines.append(json.dumps({"policy": p_name, "seed": int(seed), "arm": arm}))
        ep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return len(lines)

    fake_ll.run_eval = run_eval

    fake_cs = types.ModuleType("experiments.contrast_score")

    def score_root(
        root: Path | str,
        *,
        seeds: Sequence[int],
        policies: Sequence[str],
        arms: Sequence[str],
        threshold_by_delay: Mapping[int, int],
    ) -> Dict[str, Any]:
        calls["contrast_kwargs"] = {
            "root": str(root),
            "seeds": list(seeds),
            "policies": list(policies),
            "arms": list(arms),
            "threshold_by_delay": dict(threshold_by_delay),
        }
        results: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {"normal": {}}
        for p in policies:
            results["normal"][p] = {
                "1": {"late": {"successes": normal_late_successes}},
                "3": {"late": {"successes": normal_late_successes}},
            }
        return {"results": results, "passed": contrast_passed}

    fake_cs.score_root = score_root

    fake_lc = types.ModuleType("experiments.live_contract")

    def score(
        records: Sequence[Mapping[str, Any]],
        *,
        seeds: Sequence[int],
        policies: Sequence[str],
        threshold: int,
    ) -> Dict[str, Any]:
        calls["live_contract_calls"].append(
            {"n_records": len(records), "seeds": list(seeds), "threshold": int(threshold)}
        )
        results: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for p in policies:
            results[p] = {
                "1": {"late": {"successes": shuffled_late_successes}},
                "3": {"late": {"successes": shuffled_late_successes}},
            }
        return {"results": results, "passed_by_delay": {"1": True, "3": True}}

    fake_lc.score = score

    monkeypatch.setitem(sys.modules, "experiments.read_cell", fake_rc)
    monkeypatch.setattr(experiments, "read_cell", fake_rc, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.late_live", fake_ll)
    monkeypatch.setattr(experiments, "late_live", fake_ll, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.contrast_score", fake_cs)
    monkeypatch.setattr(experiments, "contrast_score", fake_cs, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.live_contract", fake_lc)
    monkeypatch.setattr(experiments, "live_contract", fake_lc, raising=False)
    return calls


def test_run_live_success_and_scores_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fit_dir = _write_fit_dir(tmp_path / "fit")
    out_dir = tmp_path / "out"
    calls = _install_fake_siblings(
        monkeypatch, normal_late_successes=30, shuffled_late_successes=10, contrast_passed=True
    )

    result = read_live.run_live(fit_dir, out_dir=out_dir, seeds=DEV_SEEDS)
    assert calls["validated"] == 6
    assert calls["arms_seen"] == ["normal", "reverse", "erased", "shuffled"]

    # Normal/reverse/erased use normal fit; shuffled uses shuffled fit.
    assert calls["arm_policies"]["normal"] == calls["arm_policies"]["reverse"]
    assert calls["arm_policies"]["normal"] == calls["arm_policies"]["erased"]
    assert calls["arm_policies"]["normal"] != calls["arm_policies"]["shuffled"]

    for arm in read_live.ARMS:
        assert (out_dir / arm / "episodes.jsonl").is_file()

    scores = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
    assert set(scores.keys()) == {"contrast", "shuffled", "passed"}
    assert scores["passed"] is True
    assert result["scores"]["passed"] is True
    assert scores["shuffled"]["gain_passed"] is True
    assert scores["shuffled"]["gains_vs_normal_late"]["rotated_2901"]["1"] == 20
    assert calls["contrast_kwargs"]["seeds"] == list(DEV_SEEDS)
    assert calls["contrast_kwargs"]["arms"] == ["normal", "reverse", "erased"]
    assert len(calls["live_contract_calls"]) == 2


def test_run_live_fails_when_shuffled_gain_too_low(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit_dir = _write_fit_dir(tmp_path / "fit")
    out_dir = tmp_path / "out"
    _install_fake_siblings(
        monkeypatch, normal_late_successes=29, shuffled_late_successes=20, contrast_passed=True
    )

    read_live.run_live(fit_dir, out_dir=out_dir, seeds=DEV_SEEDS)
    scores = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
    assert scores["contrast"]["passed"] is True
    assert scores["shuffled"]["gain_passed"] is False
    assert scores["passed"] is False


def test_refuses_mismatched_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fit_dir = _write_fit_dir(tmp_path / "fit", normal_base=1.0, shuffled_base=2.0)
    out_dir = tmp_path / "out"
    _install_fake_siblings(monkeypatch)

    with pytest.raises(ValueError, match="Base parameter mismatch"):
        read_live.run_live(fit_dir, out_dir=out_dir, seeds=DEV_SEEDS)


def test_refuses_invalid_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fit_dir = _write_fit_dir(tmp_path / "fit")
    out_dir = tmp_path / "out"
    _install_fake_siblings(monkeypatch, fail_validate=True)

    with pytest.raises(ValueError, match="bad schema"):
        read_live.run_live(fit_dir, out_dir=out_dir, seeds=DEV_SEEDS)


def test_refuses_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fit_dir = _write_fit_dir(tmp_path / "fit")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "existing.txt").write_text("keep", encoding="utf-8")
    _install_fake_siblings(monkeypatch)

    with pytest.raises(FileExistsError):
        read_live.run_live(fit_dir, out_dir=out_dir, seeds=DEV_SEEDS)


def test_make_arm_step_jit_and_unknown_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_siblings(monkeypatch)
    with pytest.raises(ValueError, match="Unknown arm"):
        read_live.make_arm_step("bogus")

    fn = read_live.make_arm_step("shuffled")
    out = fn({"read_map": jnp.zeros((7, 33))}, jnp.array(1.0), jnp.array(2.0))
    assert float(out) == 3.0
    assert calls["step_arms"] == ["shuffled"]
