"""Mocked CPU tests for experiments.goal_pulse (J691-goal-pulse)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import goal_pulse as gp


def _make_obs(tag: float, final_goal_val: float) -> np.ndarray:
    obs = np.arange(78, dtype=np.float32) + tag
    obs[32:64] = final_goal_val
    return obs


def _fake_base_encode(obs: np.ndarray, previous_action: int | None, arm: str) -> np.ndarray:
    out = np.array(obs, dtype=np.float32, copy=True)
    out[66] = 1.0 if previous_action == 2 else 0.0
    out[67] = 1.0 if previous_action == 3 else 0.0
    return out


def test_initial_goal_for_retain_and_revise() -> None:
    assert gp.initial_goal_for("retain", 0) == 0
    assert gp.initial_goal_for("retain", 1) == 1
    assert gp.initial_goal_for("revise", 0) == 1
    assert gp.initial_goal_for("revise", 1) == 0
    with pytest.raises(ValueError):
        gp.initial_goal_for("unknown", 0)
    with pytest.raises(ValueError):
        gp.initial_goal_for("retain", 2)


def test_schedules_and_no_feature_leakage() -> None:
    init_vec = np.full((32,), 7.0, dtype=np.float32)
    final_val = 3.0
    zero_vec = np.zeros((32,), dtype=np.float32)
    final_vec = np.full((32,), final_val, dtype=np.float32)

    expected_by_schedule = {
        "pulse": [init_vec, init_vec, final_vec, zero_vec, zero_vec],
        "sustained": [init_vec, init_vec, final_vec, final_vec, final_vec],
        "erased": [init_vec, init_vec, zero_vec, zero_vec, zero_vec],
    }

    for sched, expected in expected_by_schedule.items():
        enc_fn = gp.make_episode_encoder(sched, init_vec, base_encode=_fake_base_encode)
        for t, exp_goal in enumerate(expected):
            raw = _make_obs(tag=float(t) * 0.25, final_goal_val=final_val)
            prev = None if t == 0 else (2 if t % 2 == 1 else 3)
            base = _fake_base_encode(raw, prev, "feedback")
            got = enc_fn(raw, prev, "feedback")
            assert got.dtype == np.float32
            np.testing.assert_array_equal(got[32:64], exp_goal)
            np.testing.assert_array_equal(got[:32], base[:32])
            np.testing.assert_array_equal(got[64:], base[64:])


def test_fresh_encoder_does_not_leak_state_between_episodes() -> None:
    init_vec = np.ones((32,), dtype=np.float32)
    raw = _make_obs(tag=1.0, final_goal_val=5.0)
    e1 = gp.make_episode_encoder("pulse", init_vec, base_encode=_fake_base_encode)
    for _ in range(4):
        e1(raw, None, "feedback")
    # Fresh encoder must start again at t=0 (initial goal).
    e2 = gp.make_episode_encoder("pulse", init_vec, base_encode=_fake_base_encode)
    out0 = e2(raw, None, "feedback")
    np.testing.assert_array_equal(out0[32:64], init_vec)


def test_run_eval_writes_six_jsonls_and_calls_pulse_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_calls: List[Dict[str, Any]] = []
    twin_calls: List[tuple] = []
    score_calls: List[Dict[str, Any]] = []
    step_arms: List[str] = []

    class FakeVB:
        @staticmethod
        def load_bundle(base_dir, predictive_dir, fit_dir, compact_dir, trained_dir, name):
            return {"h0": jnp.zeros((4,), dtype=jnp.float32)}

        @staticmethod
        def step(bundle, obs, state, *, arm="prediction"):
            step_arms.append(arm)
            return {"state": state, "action": jnp.int32(0)}

    class FakeMW:
        @staticmethod
        def make_world(*, seed, delay, order, goal, mode):
            twin_calls.append((seed, delay, order, goal, mode))
            return SimpleNamespace(goal_vec=np.full((32,), float(goal + 1), dtype=np.float32))

    class FakeFB:
        @staticmethod
        def encode(obs, previous_action, arm):
            return _fake_base_encode(obs, previous_action, arm)

    class FakeFE:
        @staticmethod
        def run_memory_episode(
            *, policy_name, arm, seed, delay, order, goal, mode, params, step_fn, encode_fn
        ):
            assert arm == "feedback"
            assert mode == "offline_complete"
            ticks = []
            for t in range(4):
                obs = _make_obs(tag=0.0, final_goal_val=float(goal + 1))
                enc = encode_fn(obs, None if t == 0 else 2, arm)
                ticks.append(float(enc[32]))
            # Trigger step_fn once to verify arm="zero"
            step_fn(params, jnp.zeros((78,), dtype=jnp.float32), params["h0"])
            recorded_calls.append(
                {
                    "policy": policy_name,
                    "seed": seed,
                    "delay": delay,
                    "order": order,
                    "goal": goal,
                    "mode": mode,
                    "ticks": ticks,
                }
            )
            return {
                "policy": policy_name,
                "seed": seed,
                "delay": delay,
                "order": order,
                "goal": goal,
                "mode": mode,
                "variant": arm,
                "actions": [0],
                "outcomes": [0],
                "invalid": 0,
                "reads": 0,
                "scans": 0,
                "at_goal": False,
                "success": True,
                "unsupported_answer": False,
                "terminal_match": True,
                "terminated_by": "answer",
                "error_reason": None,
                "ticks": ticks,
            }

    class FakePS:
        @staticmethod
        def score(root, *, seeds):
            score_calls.append({"root": Path(root), "seeds": tuple(seeds)})
            return {"overall_pass": True, "seeds": list(seeds)}

    monkeypatch.setattr(gp, "_get_visible_bridge", lambda: FakeVB)
    monkeypatch.setattr(gp, "_get_memory_world", lambda: FakeMW)
    monkeypatch.setattr(gp, "_get_feedback_batch", lambda: FakeFB)
    monkeypatch.setattr(gp, "_get_feedback_eval", lambda: FakeFE)
    monkeypatch.setattr(gp, "_get_pulse_score", lambda: FakePS)

    out_dir = tmp_path / "eval_out"
    res = gp.run_eval(
        "base",
        "pred",
        "fit",
        "compact",
        "trained",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(691000,),
        delays=(1,),
        orders=(0,),
        goals=(0, 1),
    )

    expected_files = {
        "pulse_retain.jsonl",
        "pulse_revise.jsonl",
        "sustained_retain.jsonl",
        "sustained_revise.jsonl",
        "erased_retain.jsonl",
        "erased_revise.jsonl",
        "scores.json",
    }
    assert expected_files.issubset({p.name for p in out_dir.iterdir()})
    assert all(arm == "zero" for arm in step_arms)
    assert score_calls == [{"root": out_dir, "seeds": (691000,)}]
    assert res["scores"]["overall_pass"] is True

    scores_disk = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
    assert scores_disk["overall_pass"] is True

    # Verify pairing: revise(final=1) and retain(final=0) share initial goal 0 (vec value 1.0).
    def _load(name: str) -> List[Dict[str, Any]]:
        return [
            json.loads(line)
            for line in (out_dir / name).read_text(encoding="utf-8").splitlines()
        ]

    pr_ret = {r["goal"]: r for r in _load("pulse_retain.jsonl")}
    pr_rev = {r["goal"]: r for r in _load("pulse_revise.jsonl")}
    assert pr_ret[0]["ticks"] == [1.0, 1.0, 1.0, 0.0]
    assert pr_rev[1]["ticks"] == [1.0, 1.0, 2.0, 0.0]

    su_ret = {r["goal"]: r for r in _load("sustained_retain.jsonl")}
    su_rev = {r["goal"]: r for r in _load("sustained_revise.jsonl")}
    assert su_ret[0]["ticks"] == [1.0, 1.0, 1.0, 1.0]
    assert su_rev[1]["ticks"] == [1.0, 1.0, 2.0, 2.0]

    er_ret = {r["goal"]: r for r in _load("erased_retain.jsonl")}
    er_rev = {r["goal"]: r for r in _load("erased_revise.jsonl")}
    assert er_ret[0]["ticks"] == [1.0, 1.0, 0.0, 0.0]
    assert er_rev[1]["ticks"] == [1.0, 1.0, 0.0, 0.0]
    assert twin_calls
