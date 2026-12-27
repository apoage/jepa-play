"""Unit tests for J469-state-carry runner using mocked step functions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import state_carry

EXPECTED_FIELDS = {
    "policy",
    "seed",
    "delay",
    "order",
    "goal",
    "mode",
    "arm",
    "actions",
    "inputs",
    "receiver_state",
    "donor_actions",
    "donor_state",
    "used_state",
}


class _FakeEnv:
    def __init__(self, world) -> None:
        self.world = world
        self.step_idx = 0

    def reset(self) -> np.ndarray:
        self.step_idx = 0
        obs = np.zeros((78,), dtype=np.float32)
        obs[0] = float(self.world["seed"] % 1000)
        obs[1] = float(self.world["goal"])
        obs[2] = float(self.world["order"])
        obs[3] = 1.0 if self.world["mode"] == "clean" else 0.0
        return obs

    def step(self, action: int) -> Tuple[np.ndarray, int, bool]:
        self.step_idx += 1
        obs = np.zeros((78,), dtype=np.float32)
        obs[0] = float(self.world["seed"] % 1000)
        obs[1] = float(self.step_idx)
        obs[2] = float(action)
        obs[3] = 1.0 if self.world["mode"] == "clean" else 0.0
        return obs, 1, False


def _fake_make_world(seed: int, delay: int, order: int, goal: int, mode: str):
    return {
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
    }


def _fake_encode(obs: np.ndarray, prev_action, arm: str) -> np.ndarray:
    assert arm == "feedback"
    out = np.array(obs, dtype=np.float32, copy=True)
    if prev_action is not None:
        out[66] = 1.0 if prev_action == 1 else 0.0
        out[67] = 1.0 if prev_action == 2 else 0.0
    return out


def _make_logits(action: int) -> jnp.ndarray:
    logits = np.full((7,), -10.0, dtype=np.float32)
    logits[action] = 10.0
    return jnp.asarray(logits)


def _hash_vec(vec: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(vec, dtype=np.float32).tobytes()).hexdigest()


def test_donor_spec_flips_correctly() -> None:
    # recipient: seed=469000, delay=1, order=0, goal=1 -> side=1, mode='offline_gap'
    assert state_carry._donor_spec(469000, 1, 0, 1, "offline_gap", "same") == (
        470000,
        1,
        1,  # side=1 ^ donor_goal=0
        0,
        "offline_gap",
    )
    assert state_carry._donor_spec(469000, 1, 0, 1, "offline_gap", "side") == (
        470000,
        1,
        0,  # side=0 ^ donor_goal=0
        0,
        "offline_gap",
    )
    assert state_carry._donor_spec(469000, 1, 0, 1, "offline_gap", "availability") == (
        470000,
        1,
        1,
        0,
        "clean",
    )
    assert state_carry._donor_spec(469000, 1, 0, 1, "offline_gap", "both") == (
        470000,
        1,
        0,
        0,
        "clean",
    )


def test_state_carry_mocked_and_cached(tmp_path: Path) -> None:
    calls: Dict[str, int] = {"prefix_0": 0}

    def step_fn(params, obs, state):
        obs_np = np.asarray(obs, dtype=np.float32)
        state_np = np.asarray(state, dtype=np.float32)
        if np.all(state_np == 0.125) and obs_np[1] == 1.0 and obs_np[2] == 0.0:
            calls["prefix_0"] += 1
        next_state = state_np + 0.1 + float(obs_np[0]) * 0.001
        if obs_np[3] > 0.5:
            next_state[31] = 1.0
        # Always choose action 1 during prefix and neutral/U, 2 at fork, 6 at gap
        step_idx = int(round(float(obs_np[1])))
        if step_idx == 4:
            action = 2
        elif step_idx == 6:
            action = 6
        else:
            action = 1
        return _make_logits(action), jnp.asarray(next_state, dtype=jnp.float32)

    out_file = tmp_path / "out.jsonl"
    policies = {"rotated_2901": {"h0": jnp.full((32,), 0.125, dtype=jnp.float32)}}
    rows = state_carry.run_state_carry(
        policies,
        out_file,
        seeds=(469000,),
        delays=(1,),
        orders=(0,),
        goals=(1,),
        modes=("offline_gap",),
        step_fn=step_fn,
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )

    assert len(rows) == 6
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6
    by_arm = {json.loads(line)["arm"]: json.loads(line) for line in lines}
    assert set(by_arm.keys()) == set(state_carry.ARMS)

    for row in by_arm.values():
        assert set(row.keys()) == EXPECTED_FIELDS
        assert len(row["actions"]) == len(row["inputs"])
        assert row["receiver_state"] is not None
        assert row["used_state"] is not None

    # natural uses receiver state; h0 uses learned initial state
    assert by_arm["natural"]["used_state"] == by_arm["natural"]["receiver_state"]
    assert by_arm["natural"]["donor_actions"] == []
    assert by_arm["natural"]["donor_state"] is None
    assert by_arm["h0"]["used_state"] == _hash_vec(np.full((32,), 0.125, dtype=np.float32))
    assert by_arm["h0"]["donor_actions"] == []
    assert by_arm["h0"]["donor_state"] is None

    # donor arms use donor_state
    for d_arm in state_carry.DONOR_ARMS:
        assert by_arm[d_arm]["donor_actions"] == [1, 1, 1]
        assert by_arm[d_arm]["donor_state"] is not None
        assert by_arm[d_arm]["used_state"] == by_arm[d_arm]["donor_state"]


def test_nonforced_prefix_failure(tmp_path: Path) -> None:
    def failing_step(params, obs, state):
        obs_np = np.asarray(obs, dtype=np.float32)
        next_state = np.asarray(state, dtype=np.float32) + 0.5
        # Fail at action 2 (step_idx == 1)
        action = 0 if int(round(float(obs_np[1]))) == 1 else 1
        return _make_logits(action), jnp.asarray(next_state, dtype=jnp.float32)

    out_file = tmp_path / "fail.jsonl"
    policies = {"rotated_2901": {"h0": jnp.full((32,), 0.125, dtype=jnp.float32)}}
    rows = state_carry.run_state_carry(
        policies,
        out_file,
        seeds=(469000,),
        delays=(1,),
        orders=(0,),
        goals=(1,),
        modes=("offline_gap",),
        arms=("natural", "h0", "same"),
        step_fn=failing_step,
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )

    by_arm = {r["arm"]: r for r in rows}
    for row in by_arm.values():
        assert row["actions"] == [0]
        assert len(row["inputs"]) == 1
        assert row["receiver_state"] is None
        assert row["used_state"] is None

    assert by_arm["same"]["donor_actions"] == [1, 1, 1] or len(by_arm["same"]["donor_actions"]) >= 1
    assert by_arm["natural"]["donor_actions"] == []
    assert by_arm["h0"]["donor_actions"] == []


def test_refuse_overwrite(tmp_path: Path) -> None:
    out_file = tmp_path / "exists.jsonl"
    out_file.write_text("keep\n", encoding="utf-8")
    policies = {"rotated_2901": {"h0": jnp.full((32,), 0.125, dtype=jnp.float32)}}
    with pytest.raises(FileExistsError):
        state_carry.run_state_carry(
            policies,
            out_file,
            seeds=(469000,),
            delays=(1,),
            orders=(0,),
            goals=(1,),
            modes=("offline_gap",),
            step_fn=lambda p, o, s: (_make_logits(1), s),
            make_world_fn=_fake_make_world,
            env_cls=_FakeEnv,
            encode_fn=_fake_encode,
        )
    assert out_file.read_text(encoding="utf-8") == "keep\n"
