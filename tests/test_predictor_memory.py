"""Tests for experiments.predictor_memory (J617-memory-run)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import predictor_memory as pm


def _make_fake_bundle(
    name: str,
    *,
    read_map: jax.Array | None = None,
    h0: jax.Array | None = None,
) -> Dict[str, Any]:
    if h0 is None:
        h0 = jnp.zeros((pm.FULL_STATE_SIZE,), dtype=jnp.float32)
    if read_map is None:
        read_map = jnp.ones(pm.READ_MAP_SHAPE, dtype=jnp.float32) * (
            float(hash(name) % 7) + 1.0
        )
    return {
        "h0": h0,
        "base": {"marker": jnp.asarray([1.0], dtype=jnp.float32)},
        "params": {"marker": jnp.asarray([2.0], dtype=jnp.float32)},
        "target": {"marker": jnp.asarray([3.0], dtype=jnp.float32)},
        "read_map": read_map,
    }


def _patch_lpe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    read_map: jax.Array | None = None,
    h0: jax.Array | None = None,
    recorded_arms: list[str] | None = None,
) -> None:
    def fake_load_fit_read_maps(
        fit_dir: Path | str,
        *,
        kind: str,
        expected_names: tuple[str, ...] = pm.EXPECTED_POLICIES,
    ) -> Dict[str, jax.Array]:
        assert kind == "normal"
        rm = (
            read_map
            if read_map is not None
            else jnp.ones(pm.READ_MAP_SHAPE, dtype=jnp.float32) * 0.5
        )
        return {str(n): rm for n in expected_names}

    def fake_load_policy_bundle(
        base_dir: Path | str,
        predictive_dir: Path | str,
        name: str,
        rm: jax.Array,
        *,
        full_state_size: int = pm.FULL_STATE_SIZE,
    ) -> Dict[str, Any]:
        return _make_fake_bundle(name, read_map=rm, h0=h0)

    def fake_make_arm_step(arm: str):
        if recorded_arms is not None:
            recorded_arms.append(arm)

        def _step(params: Mapping[str, Any], obs: jax.Array, state: jax.Array):
            return SimpleNamespace(state=state, action=jnp.asarray(0, dtype=jnp.int32))

        return _step

    fake_lpe = SimpleNamespace(
        load_fit_read_maps=fake_load_fit_read_maps,
        load_policy_bundle=fake_load_policy_bundle,
        make_arm_step=fake_make_arm_step,
    )
    monkeypatch.setattr(pm, "_get_live_prediction_eval", lambda: fake_lpe)


def test_load_bundle_returns_validated_normal_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_lpe(monkeypatch)
    bundle = pm.load_bundle("base", "pred", "fit", "rotated_2901")
    assert bundle["h0"].shape == (pm.FULL_STATE_SIZE,)
    assert bundle["read_map"].shape == pm.READ_MAP_SHAPE
    assert bundle["h0"].dtype == jnp.float32
    assert bundle["read_map"].dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(bundle["read_map"])))


def test_load_bundle_rejects_bad_shape_and_nonfinite(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_rm = jnp.zeros((7, 10), dtype=jnp.float32)
    _patch_lpe(monkeypatch, read_map=bad_rm)
    with pytest.raises(ValueError, match="read_map shape"):
        pm.load_bundle("base", "pred", "fit", "rotated_2901")

    nan_rm = jnp.full(pm.READ_MAP_SHAPE, jnp.nan, dtype=jnp.float32)
    _patch_lpe(monkeypatch, read_map=nan_rm)
    with pytest.raises(ValueError, match="Non-finite values in read_map"):
        pm.load_bundle("base", "pred", "fit", "rotated_2901")

    bad_h0 = jnp.zeros((32,), dtype=jnp.float32)
    _patch_lpe(monkeypatch, h0=bad_h0)
    with pytest.raises(ValueError, match="h0 shape"):
        pm.load_bundle("base", "pred", "fit", "rotated_2901")


def test_make_zero_control_only_zeroes_read_map() -> None:
    bundle = _make_fake_bundle("rotated_2901", h0=jnp.ones((pm.FULL_STATE_SIZE,)))
    zero = pm.make_zero_control(bundle)
    assert jnp.all(zero["read_map"] == 0.0)
    assert zero["read_map"].shape == bundle["read_map"].shape
    assert zero["base"] is bundle["base"]
    assert zero["params"] is bundle["params"]
    assert zero["target"] is bundle["target"]
    assert jnp.array_equal(zero["h0"], bundle["h0"])
    # Original bundle is untouched.
    assert jnp.any(bundle["read_map"] != 0.0)


def test_run_memory_eval_writes_both_jsonl_and_refuses_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorded_arms: list[str] = []
    _patch_lpe(monkeypatch, recorded_arms=recorded_arms)

    calls: list[Dict[str, Any]] = []

    def fake_run_memory_episode(**kwargs: Any) -> Dict[str, Any]:
        rm_sum = float(jnp.sum(kwargs["params"]["read_map"]))
        row = {
            "policy": kwargs["policy_name"],
            "seed": kwargs["seed"],
            "delay": kwargs["delay"],
            "order": kwargs["order"],
            "goal": kwargs["goal"],
            "mode": kwargs["mode"],
            "variant": kwargs["arm"],
            "read_map_sum": rm_sum,
            "success": True,
        }
        calls.append(row)
        return row

    fake_fe = SimpleNamespace(run_memory_episode=fake_run_memory_episode)
    fake_fb = SimpleNamespace(encode=lambda obs, prev, arm: obs)
    monkeypatch.setattr(pm, "_get_feedback_eval", lambda: fake_fe)
    monkeypatch.setattr(pm, "_get_feedback_batch", lambda: fake_fb)

    out_dir = tmp_path / "out"
    res = pm.run_memory_eval(
        "base",
        "pred",
        "fit",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(11,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean", "absent"),
    )

    assert recorded_arms == ["normal"]
    assert res["normal_rows"] == 2
    assert res["zero_rows"] == 2

    normal_lines = (out_dir / "normal.jsonl").read_text(encoding="utf-8").splitlines()
    zero_lines = (out_dir / "zero.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(normal_lines) == 2
    assert len(zero_lines) == 2

    for line in normal_lines:
        row = json.loads(line)
        assert row["variant"] == "feedback"
        assert row["read_map_sum"] > 0.0
    for line in zero_lines:
        row = json.loads(line)
        assert row["variant"] == "feedback"
        assert row["read_map_sum"] == 0.0

    with pytest.raises(FileExistsError):
        pm.run_memory_eval(
            "base",
            "pred",
            "fit",
            out_dir=out_dir,
            expected_names=("rotated_2901",),
            seeds=(11,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
        )


def test_cli_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _patch_lpe(monkeypatch)
    fake_fe = SimpleNamespace(
        run_memory_episode=lambda **kw: {
            "policy": kw["policy_name"],
            "seed": kw["seed"],
            "delay": kw["delay"],
            "order": kw["order"],
            "goal": kw["goal"],
            "mode": kw["mode"],
            "variant": kw["arm"],
            "success": True,
        }
    )
    fake_fb = SimpleNamespace(encode=lambda obs, prev, arm: obs)
    fake_mw = SimpleNamespace(MODES=("clean",))
    monkeypatch.setattr(pm, "_get_feedback_eval", lambda: fake_fe)
    monkeypatch.setattr(pm, "_get_feedback_batch", lambda: fake_fb)
    monkeypatch.setattr(pm, "_get_memory_world", lambda: fake_mw)
    monkeypatch.setattr(pm, "EXPECTED_POLICIES", ("rotated_2901",))
    monkeypatch.setattr(pm, "TEST_SEEDS", (11,))
    monkeypatch.setattr(pm, "DELAYS", (1,))
    monkeypatch.setattr(pm, "ORDERS", (0,))
    monkeypatch.setattr(pm, "GOALS", (0,))

    out_dir = tmp_path / "cli_out"
    rc = pm.main(
        ["--base", "b", "--predictive", "p", "--fit", "f", "--out", str(out_dir)]
    )
    assert rc == 0
    assert (out_dir / "normal.jsonl").is_file()
    assert (out_dir / "zero.jsonl").is_file()
