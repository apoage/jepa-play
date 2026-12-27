"""Unit tests for J623-visibility-eval using mocks (no real weights or fits)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import visibility_eval as ve


def _write_fit_dir(fit_dir: Path, names: tuple[str, ...] = ve.EXPECTED_POLICIES) -> None:
    for kind, fill in (("normal", 1.0), ("shuffled", -2.0)):
        kind_dir = fit_dir / kind
        kind_dir.mkdir(parents=True, exist_ok=True)
        for idx, name in enumerate(names):
            arr = np.full(ve.READ_MAP_SHAPE, fill + 0.1 * idx, dtype=np.float32)
            np.savez(kind_dir / f"{name}.npz", read_map=arr)


def test_constants_and_grid_integrity() -> None:
    assert ve.FULL_STATE_SIZE == 145
    assert ve.READ_MAP_SHAPE == (7, 66)
    assert ve.EXPECTED_POLICIES == ("rotated_2901", "rotated_2902", "rotated_2903")
    assert ve.ARMS == ("normal", "reverse", "erased", "shuffled")
    assert ve.DELAYED_SEEDS == tuple(range(623000, 623032))
    assert len(ve.DELAYED_SEEDS) == 32
    assert ve.DELAYED_DELAYS == (1, 3)
    assert ve.ORDERS == (0, 1)
    assert ve.GOALS == (0, 1)
    assert ve.VARIANTS == ("early", "late", "never")
    assert ve.THRESHOLD_BY_DELAY == {1: 29, 3: 26}
    assert ve.MIN_SHUFFLED_GAIN == 15
    assert ve.MEMORY_SEEDS == tuple(range(624000, 624016))
    assert len(ve.MEMORY_SEEDS) == 16
    assert ve.MEMORY_DELAYS == (1, 2, 3)


def test_load_read_map_validation(tmp_path: Path) -> None:
    good = tmp_path / "good.npz"
    arr = np.ones((7, 66), dtype=np.float32)
    np.savez(good, read_map=arr)
    loaded = ve.load_read_map(good)
    assert loaded.shape == (7, 66)
    assert loaded.dtype == jnp.float32

    wrong_key = tmp_path / "wrong_key.npz"
    np.savez(wrong_key, read_map=arr, extra=np.zeros((1,), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected only key"):
        ve.load_read_map(wrong_key)

    wrong_shape = tmp_path / "wrong_shape.npz"
    np.savez(wrong_shape, read_map=np.ones((7, 33), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected shape"):
        ve.load_read_map(wrong_shape)

    wrong_dtype = tmp_path / "wrong_dtype.npz"
    np.savez(wrong_dtype, read_map=np.ones((7, 66), dtype=np.float64))
    with pytest.raises(ValueError, match="Expected float32"):
        ve.load_read_map(wrong_dtype)

    non_finite = tmp_path / "non_finite.npz"
    bad_arr = arr.copy()
    bad_arr[0, 0] = np.nan
    np.savez(non_finite, read_map=bad_arr)
    with pytest.raises(ValueError, match="Non-finite"):
        ve.load_read_map(non_finite)


def test_refuse_overwrite(tmp_path: Path) -> None:
    existing_file = tmp_path / "file.txt"
    existing_file.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ve._refuse_overwrite(existing_file)

    non_empty_dir = tmp_path / "non_empty"
    non_empty_dir.mkdir()
    (non_empty_dir / "a.txt").write_text("a", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ve._refuse_overwrite(non_empty_dir)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    ve._refuse_overwrite(empty_dir)


def test_make_zero_control_preserves_bundle_and_zeros_map() -> None:
    bundle = {
        "h0": jnp.arange(145, dtype=jnp.float32),
        "base": {"w": jnp.ones((2, 2), dtype=jnp.float32)},
        "params": {"p": jnp.ones((2,), dtype=jnp.float32)},
        "target": {"t": jnp.ones((2,), dtype=jnp.float32)},
        "read_map": jnp.full((7, 66), 3.0, dtype=jnp.float32),
    }
    zero_bundle = ve.make_zero_control(bundle)
    assert np.allclose(np.asarray(zero_bundle["read_map"]), 0.0)
    assert np.allclose(np.asarray(bundle["read_map"]), 3.0)
    assert np.array_equal(np.asarray(zero_bundle["h0"]), np.asarray(bundle["h0"]))
    assert zero_bundle["base"] is bundle["base"]


def test_run_eval_uses_shuffled_maps_and_matching_zero_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = tmp_path / "base"
    pred_dir = tmp_path / "pred"
    fit_dir = tmp_path / "fit"
    out_dir = tmp_path / "out"
    base_dir.mkdir()
    pred_dir.mkdir()
    _write_fit_dir(fit_dir)

    recorded_late: List[Dict[str, Any]] = []
    recorded_mem: List[Dict[str, Any]] = []
    recorded_score: Dict[str, Any] = {}

    fake_fit = types.SimpleNamespace(
        load_sources=lambda b, p, name: (
            {"h0": jnp.zeros((32,), dtype=jnp.float32)},
            {"gru_w_hh": jnp.zeros((112, 112), dtype=jnp.float32)},
            {"enc": jnp.zeros((1,), dtype=jnp.float32)},
        )
    )

    def _fake_initial_state(base: Any, params: Any) -> jnp.ndarray:
        return jnp.concatenate(
            [jnp.zeros((144,), dtype=jnp.float32), jnp.ones((1,), dtype=jnp.float32)]
        )

    def _fake_step(
        base: Any,
        params: Any,
        target: Any,
        read_map: jnp.ndarray,
        obs: jnp.ndarray,
        state: jnp.ndarray,
        *,
        arm: str = "normal",
    ) -> Any:
        return state

    fake_cell = types.SimpleNamespace(
        initial_state=_fake_initial_state,
        step=_fake_step,
    )

    def _fake_late_run_eval(
        policies: Mapping[str, Mapping[str, Any]],
        *,
        out_dir: Path,
        seeds: List[int],
        delays: Any,
        orders: Any,
        goals: Any,
        variants: Any,
        step_fn: Any,
    ) -> int:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "episodes.jsonl").write_text("", encoding="utf-8")
        map_means = {
            k: float(np.mean(np.asarray(v["read_map"]))) for k, v in policies.items()
        }
        recorded_late.append(
            {
                "arm": out_dir.name,
                "seeds": list(seeds),
                "delays": tuple(delays),
                "orders": tuple(orders),
                "goals": tuple(goals),
                "variants": tuple(variants),
                "map_means": map_means,
            }
        )
        return len(policies) * len(seeds)

    def _fake_score_live(
        root: Path,
        *,
        seeds: List[int],
        policies: List[str],
        threshold_by_delay: Mapping[int, int],
        min_shuffled_gain: int,
    ) -> Dict[str, Any]:
        recorded_score["root"] = root
        recorded_score["seeds"] = list(seeds)
        recorded_score["policies"] = list(policies)
        recorded_score["threshold_by_delay"] = dict(threshold_by_delay)
        recorded_score["min_shuffled_gain"] = min_shuffled_gain
        return {"passed": True, "seeds": len(seeds)}

    def _fake_run_memory_episode(
        *,
        policy_name: str,
        arm: str,
        seed: int,
        delay: int,
        order: int,
        goal: int,
        mode: str,
        params: Mapping[str, Any],
        step_fn: Any,
        encode_fn: Any,
    ) -> Dict[str, Any]:
        rm_mean = float(np.mean(np.asarray(params["read_map"])))
        recorded_mem.append(
            {
                "policy": policy_name,
                "arm": arm,
                "seed": seed,
                "delay": delay,
                "order": order,
                "goal": goal,
                "mode": mode,
                "rm_mean": rm_mean,
            }
        )
        return {
            "policy": policy_name,
            "variant": arm,
            "seed": seed,
            "delay": delay,
            "order": order,
            "goal": goal,
            "mode": mode,
            "rm_mean": rm_mean,
        }

    siblings = dict(
        visibility_fit=fake_fit,
        visibility_cell=fake_cell,
        late_live=types.SimpleNamespace(run_eval=_fake_late_run_eval),
        read_live=types.SimpleNamespace(score_live=_fake_score_live),
        feedback_batch=types.SimpleNamespace(encode=lambda obs, prev, arm: obs),
        feedback_eval=types.SimpleNamespace(run_memory_episode=_fake_run_memory_episode),
        memory_world=types.SimpleNamespace(MODES=("m0", "m1")),
    )
    for name, sibling in siblings.items():
        monkeypatch.setattr(ve, "_get_" + name, lambda obj=sibling: obj)

    result = ve.run_eval(
        base_dir,
        pred_dir,
        fit_dir,
        out_dir=out_dir,
        delayed_seeds=(623000, 623001),
        memory_seeds=(624000,),
        memory_delays=(1, 2),
    )

    assert set(result["counts"].keys()) == set(ve.ARMS)
    by_arm = {entry["arm"]: entry for entry in recorded_late}
    # Normal, reverse, erased use normal read_maps (> 0); shuffled uses shuffled read_maps (< 0).
    for arm in ("normal", "reverse", "erased"):
        assert by_arm[arm]["map_means"]["rotated_2901"] == pytest.approx(1.0)
    assert by_arm["shuffled"]["map_means"]["rotated_2901"] == pytest.approx(-2.0)

    assert recorded_score["seeds"] == [623000, 623001]
    assert recorded_score["threshold_by_delay"] == {1: 29, 3: 26}
    assert recorded_score["min_shuffled_gain"] == 15
    assert (out_dir / "scores.json").is_file()
    saved_scores = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
    assert saved_scores["passed"] is True

    # Memory normal/zero counts: 3 policies * 1 seed * 2 delays * 2 orders * 2 goals * 2 modes = 48 each.
    assert result["memory"]["normal_rows"] == 48
    assert result["memory"]["zero_rows"] == 48
    normal_lines = (out_dir / "memory" / "normal.jsonl").read_text(encoding="utf-8").splitlines()
    zero_lines = (out_dir / "memory" / "zero.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(normal_lines) == 48
    assert len(zero_lines) == 48
    assert all(json.loads(line)["variant"] == "feedback" for line in normal_lines)
    assert all(json.loads(line)["rm_mean"] > 0.0 for line in normal_lines)
    assert all(json.loads(line)["rm_mean"] == 0.0 for line in zero_lines)
