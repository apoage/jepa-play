"""Mock unit tests for experiments.live_prediction_eval (J613-live-eval)."""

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

from experiments import live_prediction_eval as lpe

DEV_SEEDS = (11, 12, 13)
POLICIES = ("rotated_2901", "rotated_2902", "rotated_2903")


def _write_fit_dir(
    fit_dir: Path,
    *,
    normal_val: float = 0.2,
    shuffled_val: float = -0.3,
) -> Path:
    for kind, val in (("normal", normal_val), ("shuffled", shuffled_val)):
        kind_dir = fit_dir / kind
        kind_dir.mkdir(parents=True, exist_ok=True)
        for idx, name in enumerate(POLICIES):
            arr = np.full((7, 33), val + idx * 0.01, dtype=np.float32)
            np.savez(kind_dir / f"{name}.npz", read_map=arr)
    return fit_dir


def _install_fake_siblings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    passed: bool = True,
    state_size: int = 144,
) -> Dict[str, Any]:
    calls: Dict[str, Any] = {
        "load_sources": [],
        "arms_seen": [],
        "arm_read_maps": {},
        "step_arms": [],
        "score_live_kwargs": None,
        "grid_counts": {},
    }

    fake_fit = types.ModuleType("experiments.live_prediction_fit")

    def load_sources(base: Path, predictive: Path, name: str) -> Any:
        calls["load_sources"].append((str(base), str(predictive), name))
        return ({"name": name}, {"p": jnp.array(1.0)}, {"t": jnp.array(2.0)})

    fake_fit.load_sources = load_sources

    fake_pred = types.ModuleType("experiments.live_predictor")

    def initial_state(base: Any, params: Any) -> Any:
        return jnp.zeros((state_size,), dtype=jnp.float32)

    def step(
        base: Any,
        params: Any,
        target: Any,
        read_map: Any,
        observation: Any,
        state: Any,
        *,
        arm: str = "normal",
    ) -> Any:
        calls["step_arms"].append(arm)
        return observation + state + jnp.sum(read_map)

    fake_pred.initial_state = initial_state
    fake_pred.step = step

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
        calls["arm_read_maps"][arm] = {
            name: float(np.asarray(p["read_map"])[0, 0]) for name, p in policies.items()
        }
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        lines: List[str] = []
        for p_name in sorted(policies.keys()):
            for seed in seeds:
                for delay in delays:
                    for order in orders:
                        for goal in goals:
                            for variant in variants:
                                lines.append(
                                    json.dumps(
                                        {
                                            "policy": p_name,
                                            "seed": int(seed),
                                            "delay": int(delay),
                                            "order": int(order),
                                            "goal": int(goal),
                                            "variant": variant,
                                            "arm": arm,
                                        }
                                    )
                                )
        (out_dir / "episodes.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        calls["grid_counts"][arm] = len(lines)
        return len(lines)

    fake_ll.run_eval = run_eval

    fake_rl = types.ModuleType("experiments.read_live")

    def score_live(
        out_dir: Path | str,
        *,
        seeds: Sequence[int],
        policies: Sequence[str],
        threshold_by_delay: Mapping[int, int],
        min_shuffled_gain: int,
    ) -> Dict[str, Any]:
        calls["score_live_kwargs"] = {
            "out_dir": str(out_dir),
            "seeds": list(seeds),
            "policies": list(policies),
            "threshold_by_delay": dict(threshold_by_delay),
            "min_shuffled_gain": int(min_shuffled_gain),
        }
        return {"contrast": {"passed": passed}, "shuffled": {"gain_passed": passed}, "passed": passed}

    fake_rl.score_live = score_live

    monkeypatch.setitem(sys.modules, "experiments.live_prediction_fit", fake_fit)
    monkeypatch.setattr(experiments, "live_prediction_fit", fake_fit, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.live_predictor", fake_pred)
    monkeypatch.setattr(experiments, "live_predictor", fake_pred, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.late_live", fake_ll)
    monkeypatch.setattr(experiments, "late_live", fake_ll, raising=False)
    monkeypatch.setitem(sys.modules, "experiments.read_live", fake_rl)
    monkeypatch.setattr(experiments, "read_live", fake_rl, raising=False)
    return calls


def test_run_eval_grid_and_shuffled_fit_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fit_dir = _write_fit_dir(tmp_path / "fit")
    out_dir = tmp_path / "out"
    calls = _install_fake_siblings(monkeypatch, passed=True)

    result = lpe.run_eval(tmp_path / "base", tmp_path / "pred", fit_dir, out_dir=out_dir, seeds=DEV_SEEDS)

    assert len(calls["load_sources"]) == 3
    assert [c[2] for c in calls["load_sources"]] == list(POLICIES)
    assert calls["arms_seen"] == ["normal", "reverse", "erased", "shuffled"]

    # Normal/reverse/erased share normal read_map; shuffled uses independently fitted shuffled read_map.
    assert calls["arm_read_maps"]["normal"] == calls["arm_read_maps"]["reverse"]
    assert calls["arm_read_maps"]["normal"] == calls["arm_read_maps"]["erased"]
    assert calls["arm_read_maps"]["normal"] != calls["arm_read_maps"]["shuffled"]

    expected_per_arm = len(POLICIES) * len(DEV_SEEDS) * 2 * 2 * 2 * 3
    for arm in lpe.ARMS:
        assert calls["grid_counts"][arm] == expected_per_arm
        assert (out_dir / arm / "episodes.jsonl").is_file()

    scores = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
    assert scores["passed"] is True
    assert result["scores"]["passed"] is True
    assert calls["score_live_kwargs"]["seeds"] == list(DEV_SEEDS)
    assert calls["score_live_kwargs"]["threshold_by_delay"] == {1: 29, 3: 26}
    assert calls["score_live_kwargs"]["min_shuffled_gain"] == 15


def test_load_read_map_validates_key_dtype_shape_finite(tmp_path: Path) -> None:
    bad_key = tmp_path / "bad_key.npz"
    np.savez(bad_key, read_map=np.zeros((7, 33), dtype=np.float32), extra=np.zeros((1,), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected only key"):
        lpe.load_read_map(bad_key)

    bad_dtype = tmp_path / "bad_dtype.npz"
    np.savez(bad_dtype, read_map=np.zeros((7, 33), dtype=np.float64))
    with pytest.raises(ValueError, match="float32"):
        lpe.load_read_map(bad_dtype)

    bad_shape = tmp_path / "bad_shape.npz"
    np.savez(bad_shape, read_map=np.zeros((7, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        lpe.load_read_map(bad_shape)

    bad_nan = tmp_path / "bad_nan.npz"
    arr = np.zeros((7, 33), dtype=np.float32)
    arr[0, 0] = np.nan
    np.savez(bad_nan, read_map=arr)
    with pytest.raises(ValueError, match="Non-finite"):
        lpe.load_read_map(bad_nan)


def test_refuses_overwrite_and_bad_state_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fit_dir = _write_fit_dir(tmp_path / "fit")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    _install_fake_siblings(monkeypatch)

    with pytest.raises(FileExistsError):
        lpe.run_eval(tmp_path / "base", tmp_path / "pred", fit_dir, out_dir=out_dir, seeds=DEV_SEEDS)

    _install_fake_siblings(monkeypatch, state_size=64)
    with pytest.raises(ValueError, match="initial state shape"):
        lpe.run_eval(tmp_path / "base", tmp_path / "pred", fit_dir, out_dir=tmp_path / "out2", seeds=DEV_SEEDS)


def test_make_arm_step_jit_and_unknown_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_siblings(monkeypatch)
    with pytest.raises(ValueError, match="Unknown arm"):
        lpe.make_arm_step("bogus")

    fn = lpe.make_arm_step("reverse")
    bundle = {
        "base": {},
        "params": {},
        "target": {},
        "read_map": jnp.ones((7, 33), dtype=jnp.float32),
    }
    out = fn(bundle, jnp.array(1.0, dtype=jnp.float32), jnp.array(2.0, dtype=jnp.float32))
    assert float(out) == 1.0 + 2.0 + float(7 * 33)
    assert calls["step_arms"] == ["reverse"]
