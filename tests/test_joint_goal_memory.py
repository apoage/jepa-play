"""Unit tests for experiments.joint_goal_memory (J625-joint-live)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import jax.numpy as jnp
import pytest

from experiments import joint_goal_memory as jgm


def _make_mock_eval_mod(full_state_size: int, read_map_shape: tuple[int, int]):
    calls: Dict[str, List[Any]] = {"maps": [], "bundle": [], "step": []}

    def load_fit_read_maps(fit, *, kind, expected_names):
        calls["maps"].append((fit, kind, tuple(expected_names)))
        return {name: jnp.ones(read_map_shape, dtype=jnp.float32) for name in expected_names}

    def load_policy_bundle(base, predictive, name, read_map, *, full_state_size=full_state_size):
        calls["bundle"].append((base, predictive, name, read_map.shape, full_state_size))
        return {
            "h0": jnp.zeros((full_state_size,), dtype=jnp.float32),
            "read_map": read_map,
            "tag": f"{name}:{full_state_size}",
        }

    def make_arm_step(arm: str):
        calls["step"].append(arm)
        return lambda bundle, obs, state: (arm, obs, state)

    return SimpleNamespace(
        load_fit_read_maps=load_fit_read_maps,
        load_policy_bundle=load_policy_bundle,
        make_arm_step=make_arm_step,
        calls=calls,
    )


def test_load_policy_and_make_step_live(monkeypatch):
    mock_mod = _make_mock_eval_mod(144, (7, 33))
    monkeypatch.setattr(jgm, "_get_eval_module", lambda family: mock_mod)

    bundle = jgm.load_policy("base", "pred", "fit", "live", "rotated_2901")
    assert bundle["h0"].shape == (144,)
    assert bundle["read_map"].shape == (7, 33)
    assert mock_mod.calls["maps"] == [("fit", "normal", ("rotated_2901",))]

    step_fn = jgm.make_step("live", "reverse")
    assert step_fn(bundle, None, None)[0] == "reverse"


def test_load_policy_and_make_step_visibility(monkeypatch):
    mock_mod = _make_mock_eval_mod(145, (7, 66))
    monkeypatch.setattr(jgm, "_get_eval_module", lambda family: mock_mod)

    bundle = jgm.load_policy("base", "pred", "fit", "visibility", "rotated_2902")
    assert bundle["h0"].shape == (145,)
    assert bundle["read_map"].shape == (7, 66)

    with pytest.raises(ValueError, match="Unknown family"):
        jgm.load_policy("base", "pred", "fit", "other", "rotated_2902")
    with pytest.raises(ValueError, match="Unknown arm"):
        jgm.make_step("visibility", "shuffled")


def test_run_joint_eval_writes_four_files_with_fresh_encoders(monkeypatch, tmp_path: Path):
    mock_mod = _make_mock_eval_mod(144, (7, 33))
    monkeypatch.setattr(jgm, "_get_eval_module", lambda family: mock_mod)

    encoder_calls: List[tuple[str, int]] = []

    def make_episode_encoder(variant: str, delay: int):
        token = (variant, delay)
        encoder_calls.append(token)
        return lambda obs, prev, arm: token

    monkeypatch.setattr(
        jgm,
        "_get_late_live",
        lambda: SimpleNamespace(make_episode_encoder=make_episode_encoder),
    )

    episode_calls: List[Dict[str, Any]] = []

    def run_memory_episode(
        *, policy_name, arm, seed, delay, order, goal, mode, params, step_fn, encode_fn
    ):
        step_arm = step_fn(params, None, None)[0]
        enc_tok = encode_fn(None, None, arm)
        rec = {
            "policy": policy_name,
            "variant": arm,
            "seed": seed,
            "delay": delay,
            "order": order,
            "goal": goal,
            "mode": mode,
            "step_arm": step_arm,
            "goal_schedule": enc_tok[0],
        }
        episode_calls.append(rec)
        return rec

    monkeypatch.setattr(
        jgm,
        "_get_feedback_eval",
        lambda: SimpleNamespace(run_memory_episode=run_memory_episode),
    )
    monkeypatch.setattr(
        jgm,
        "_get_memory_world",
        lambda: SimpleNamespace(MODES=("m0",)),
    )

    out_dir = tmp_path / "out"
    res = jgm.run_joint_eval(
        "base",
        "pred",
        "fit",
        family="live",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(625000,),
        delays=(1, 3),
        orders=(0, 1),
        goals=(0, 1),
        modes=("m0",),
    )

    assert res["counts"] == {"early": 8, "normal": 8, "reverse": 8, "erased": 8}
    assert len(encoder_calls) == 32  # fresh encoder per episode

    for key, expected_sched, expected_arm in (
        ("early", "early", "normal"),
        ("normal", "late", "normal"),
        ("reverse", "late", "reverse"),
        ("erased", "late", "erased"),
    ):
        rows = [
            json.loads(line)
            for line in (out_dir / f"{key}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 8
        assert all(r["variant"] == "feedback" for r in rows)
        assert all(r["goal_schedule"] == expected_sched for r in rows)
        assert all(r["step_arm"] == expected_arm for r in rows)

    with pytest.raises(FileExistsError):
        jgm.run_joint_eval(
            "base",
            "pred",
            "fit",
            family="live",
            out_dir=out_dir,
            expected_names=("rotated_2901",),
            seeds=(625000,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("m0",),
        )
