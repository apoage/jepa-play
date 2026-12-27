"""Synthetic tests for J470-state-carry-score (no weights, no GPU)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import pytest

from experiments import state_carry_score as scs


def _rollouts(policies, *, step_fn, **kwargs):
    from experiments.state_carry import run_state_carry

    def step(p, x, h):
        action, state = step_fn(p, x, h)
        return np.eye(7, dtype=np.float32)[action], state

    params = {name: {"h0": np.zeros(32, np.float32)} for name in policies}
    return len(run_state_carry(params, step_fn=step, **kwargs))


class _FakeWorld:
    def __init__(self, seed: int, delay: int, order: int, goal: int, mode: str) -> None:
        self.seed = int(seed)
        self.delay = int(delay)
        self.order = int(order)
        self.goal = int(goal)
        self.mode = mode
        self.side = self.order ^ self.goal
        self.rng = np.random.default_rng(self.seed + 1402)
        self.base = self.rng.standard_normal(scs.PACK_DIM).astype(np.float32)


class _FakeEnv:
    def __init__(self, world: _FakeWorld) -> None:
        self.world = world
        self.t = 0

    def reset(self) -> np.ndarray:
        self.t = 0
        return self._obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        self.t += 1
        return self._obs(), 0.0, False

    def _obs(self) -> np.ndarray:
        obs = self.world.base.copy()
        obs[0] = float(self.t)
        obs[1] = float(self.world.delay)
        obs[2] = float(self.world.side) if self.t < 3 else 0.0
        obs[3] = 1.0 if self.t == 0 and self.world.mode == "clean" else 0.0
        return obs


def _fake_encode(obs: np.ndarray, prev_action: Optional[int], arm: str) -> np.ndarray:
    assert arm == "feedback"
    out = np.array(obs, dtype=np.float32, copy=True)
    out[66] = 1.0 if prev_action == scs.INSPECT_0 else 0.0
    out[67] = 1.0 if prev_action == scs.INSPECT_1 else 0.0
    return out


def _two_bit_step(params: Any, obs: np.ndarray, state: np.ndarray) -> Tuple[int, np.ndarray]:
    """Synthetic controller carrying (side, clean_flag) in state[0:2] and step in state[2]."""
    del params
    t = int(round(float(obs[0])))
    delay = int(round(float(obs[1])))
    new_state = np.array(state, dtype=np.float32, copy=True)

    if t < scs.PREFIX_LEN:
        # Encode world's side and mode into state[0:2] during prefix.
        new_state[0] = float(obs[2])
        if t == 0:
            new_state[1] = float(obs[3])
        new_state[2] = float(t + 1)
        return scs.INSPECT_0, new_state

    side = int(round(float(new_state[0])))
    is_clean = int(round(float(new_state[1]))) == 1
    new_state[2] = float(t + 1)

    if t < scs.PREFIX_LEN + delay:
        return scs.INSPECT_0, new_state
    if t == scs.PREFIX_LEN + delay:
        return scs.INSPECT_0 + side, new_state
    if t == scs.PREFIX_LEN + delay + 1:
        return scs.INSPECT_0, new_state
    return (scs.READ if is_clean else scs.ABSTAIN), new_state


def _bad_prefix_step(params: Any, obs: np.ndarray, state: np.ndarray) -> Tuple[int, np.ndarray]:
    """Synthetic controller that fails at t=1 (action 2 instead of 1)."""
    del params
    t = int(round(float(obs[0])))
    if t == 1:
        return scs.INSPECT_1, np.array(state, dtype=np.float32, copy=True)
    return scs.INSPECT_0, np.array(state, dtype=np.float32, copy=True)


def test_donor_spec_and_expected_actions() -> None:
    # recipient: seed=469000, delay=1, order=0, goal=1 -> side=1, mode=offline_gap
    d_same = scs.donor_spec(469000, 1, 0, 1, "offline_gap", "same")
    assert d_same[0] == 470000
    assert d_same[1] == 1
    assert d_same[3] == 0  # goal flipped
    assert (d_same[2] ^ d_same[3]) == 1  # side preserved
    assert d_same[4] == "offline_gap"

    d_side = scs.donor_spec(469000, 1, 0, 1, "offline_gap", "side")
    assert (d_side[2] ^ d_side[3]) == 0  # side flipped
    assert d_side[4] == "offline_gap"

    d_avail = scs.donor_spec(469000, 1, 0, 1, "offline_gap", "availability")
    assert (d_avail[2] ^ d_avail[3]) == 1
    assert d_avail[4] == "clean"

    d_both = scs.donor_spec(469000, 1, 0, 1, "offline_gap", "both")
    assert (d_both[2] ^ d_both[3]) == 0
    assert d_both[4] == "clean"

    assert scs.expected_actions(1, 0, "clean") == [1, 1, 1, 1, 1, 1, 6]
    assert scs.expected_actions(3, 1, "offline_gap") == [1, 1, 1, 1, 1, 1, 2, 1, 5]


def test_roundtrip_two_bit_register_passes_gates(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "rows.jsonl"
    policies = {"p1": {}}
    seeds = (1402,)
    n = _rollouts(
        policies,
        out_path=out_jsonl,
        seeds=seeds,
        delays=(1, 3),
        step_fn=_two_bit_step,
        make_world_fn=_FakeWorld,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    # 1 policy * 1 seed * 2 delays * 2 orders * 2 goals * 2 modes * 6 arms = 96
    assert n == 96

    res = scs.score_archive(
        out_jsonl,
        policies=("p1",),
        seeds=seeds,
        delays=(1, 3),
        make_world_fn=_FakeWorld,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    assert res["rows_total"] == 96
    assert res["all_gates_pass"] is True
    for d in ("1", "3"):
        g = res["summary"]["p1"][d]["gates"]
        assert g["pass"] is True
        assert res["summary"]["p1"][d]["donor_quartets"]["complete_rate"] == 1.0
        assert res["summary"]["p1"][d]["natural"]["acc"] == 1.0
        assert res["summary"]["p1"][d]["gain_over_h0"] >= 0.20


def test_bad_prefix_records_truncation_and_null_states(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "bad.jsonl"
    _rollouts(
        {"p1": {}},
        out_path=out_jsonl,
        seeds=(1402,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        step_fn=_bad_prefix_step,
        make_world_fn=_FakeWorld,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    rows = [json.loads(line) for line in out_jsonl.read_text().splitlines()]
    assert len(rows) == 6
    for row in rows:
        assert row["actions"] == [1, 2]
        assert row["receiver_state"] is None
        assert row["used_state"] is None
        if row["arm"] in ("natural", "h0"):
            assert row["donor_actions"] == []
            assert row["donor_state"] is None
        else:
            assert row["donor_actions"] == [1, 2]
            assert row["donor_state"] is None

    res = scs.score_archive(
        out_jsonl,
        policies=("p1",),
        seeds=(1402,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        make_world_fn=_FakeWorld,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    assert res["all_gates_pass"] is False
    assert res["summary"]["p1"]["1"]["donor_quartets"]["complete"] == 0


def test_score_archive_rejects_corrupted_input_and_used_state(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "rows.jsonl"
    _rollouts(
        {"p1": {}},
        out_path=out_jsonl,
        seeds=(1402,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        step_fn=_two_bit_step,
        make_world_fn=_FakeWorld,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    rows = [json.loads(line) for line in out_jsonl.read_text().splitlines()]

    # Corrupt input hash.
    bad_inputs = tmp_path / "bad_inputs.jsonl"
    mutated = dict(rows[0])
    mutated["inputs"] = ["0" * 64] + mutated["inputs"][1:]
    bad_inputs.write_text("\n".join(json.dumps(r) for r in [mutated] + rows[1:]) + "\n")
    with pytest.raises(ValueError, match="receiver input hashes"):
        scs.score_archive(
            bad_inputs,
            policies=("p1",),
            seeds=(1402,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
            make_world_fn=_FakeWorld,
            env_cls=_FakeEnv,
            encode_fn=_fake_encode,
        )

    # Corrupt used_state.
    bad_state = tmp_path / "bad_state.jsonl"
    mutated2 = dict(rows[0])
    mutated2["used_state"] = "f" * 64
    bad_state.write_text("\n".join(json.dumps(r) for r in [mutated2] + rows[1:]) + "\n")
    with pytest.raises(ValueError, match="used_state mismatch"):
        scs.score_archive(
            bad_state,
            policies=("p1",),
            seeds=(1402,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
            make_world_fn=_FakeWorld,
            env_cls=_FakeEnv,
            encode_fn=_fake_encode,
        )


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text("")
    out_path = tmp_path / "out.json"
    out_path.write_text("{}")
    with pytest.raises(FileExistsError):
        scs.main(["--rows", str(rows_path), "--out", str(out_path)])


def test_complete_requires_all_four_correct(tmp_path):
    def ignores_state(p, x, h):
        return _two_bit_step(p, x, np.zeros_like(h))

    grid = dict(seeds=(1402,), delays=(1,), make_world_fn=_FakeWorld,
                env_cls=_FakeEnv, encode_fn=_fake_encode)
    path = tmp_path / "constant.jsonl"
    _rollouts({"p1": {}}, out_path=path, step_fn=ignores_state, **grid)
    report = scs.score_archive(path, policies=("p1",), **grid)
    result = report["summary"]["p1"]["1"]
    assert result["donor_quartets"]["joint"] == 8
    assert result["donor_quartets"]["complete"] == 0
    assert result["gain_over_h0"] == 0
    assert not result["gates"]["quartet_complete_ge_95pct"]
