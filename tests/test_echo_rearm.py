"""Unit tests for experiments.echo_rearm (J372-rearm)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_rearm


def test_rearm_exact_weight_delta() -> None:
    base = echo_rearm.build_baseline_params()
    rearm = echo_rearm.build_rearm_params()

    assert set(base.keys()) == set(rearm.keys())
    for key in base:
        b = np.asarray(base[key])
        r = np.asarray(rearm[key])
        assert b.dtype == np.float32
        assert r.dtype == np.float32
        assert b.shape == r.shape
        if key != "w1":
            assert b.tobytes() == r.tobytes(), f"Unexpected change in {key}"
        else:
            diff = np.argwhere(b != r)
            expected_coords = np.array(
                [
                    [echo_rearm.HIDDEN_FLAG_ROW, echo_rearm.STATE_FLAG_COL],
                    [echo_rearm.HIDDEN_FLAG_ROW, echo_rearm.STATE_TIMING_COL],
                ]
            )
            assert np.array_equal(diff, expected_coords)
            assert float(b[30, 78 + 14]) == 1.0
            assert float(r[30, 78 + 14]) == 0.0
            assert float(b[30, 78 + 16]) == 0.0
            assert float(r[30, 78 + 16]) == 1.0


def test_state_carry_and_reset() -> None:
    f1 = np.zeros((3, 78), dtype=np.float32)  # d1=1 -> target 1 for o1=0, g1=0
    f2 = np.zeros((3, 78), dtype=np.float32)  # d2=1 -> target 1 for o2=0, g2=0
    params = {"h0": jnp.zeros((32,), dtype=jnp.float32)}

    seen_carry: list[float] = []

    def mock_step_carry(p, obs, state):
        val = float(np.asarray(state)[0])
        seen_carry.append(val)
        t = len(seen_carry) - 1
        act = 1 if t in (2, 5) else 0
        next_state = jnp.full((32,), val + 1.0, dtype=jnp.float32)
        return SimpleNamespace(state=next_state, action=jnp.asarray(act, dtype=jnp.int32))

    acts_carry = echo_rearm.run_neural_pair_single(
        params, f1, f2, 0, 0, 0, 0, reset_between=False, step_fn=mock_step_carry
    )
    assert acts_carry == [0, 0, 1, 0, 0, 1]
    assert seen_carry == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]

    seen_reset: list[float] = []

    def mock_step_reset(p, obs, state):
        val = float(np.asarray(state)[0])
        seen_reset.append(val)
        t = len(seen_reset) - 1
        act = 1 if t in (2, 5) else 0
        next_state = jnp.full((32,), val + 1.0, dtype=jnp.float32)
        return SimpleNamespace(state=next_state, action=jnp.asarray(act, dtype=jnp.int32))

    acts_reset = echo_rearm.run_neural_pair_single(
        params, f1, f2, 0, 0, 0, 0, reset_between=True, step_fn=mock_step_reset
    )
    assert acts_reset == [0, 0, 1, 0, 0, 1]
    assert seen_reset == [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]


def test_no_extra_calls_on_failure() -> None:
    f1 = np.zeros((4, 78), dtype=np.float32)
    f2 = np.zeros((4, 78), dtype=np.float32)
    params = {"h0": jnp.zeros((32,), dtype=jnp.float32)}
    calls = 0

    def mock_step_fail(p, obs, state):
        nonlocal calls
        calls += 1
        act = 2 if calls == 2 else 0  # Wrong action on step index 1
        return SimpleNamespace(state=state, action=jnp.asarray(act, dtype=jnp.int32))

    acts = echo_rearm.run_neural_pair_single(
        params, f1, f2, 0, 0, 0, 0, reset_between=False, step_fn=mock_step_fail
    )
    assert acts == [0, 2]
    assert calls == 2


def test_script_equality_and_repeat_timing() -> None:
    # Request 1: cue matches left (side=1, o1=0, g1=0), echo at t=2.
    f1 = np.zeros((3, 78), dtype=np.float32)
    f1[0, 0] = 1.0
    f1[0, 32] = 1.0
    f1[1, 1] = 1.0
    f1[2, 1] = 1.0  # duplicate of t=1

    # Request 2: cue does NOT match left (side=2, o2=1, g2=0), echo at t=3.
    f2 = np.zeros((4, 78), dtype=np.float32)
    f2[0, 0] = 1.0
    f2[0, 33] = 1.0
    f2[1, 2] = 1.0
    f2[2, 3] = 1.0
    f2[3, 3] = 1.0  # duplicate of t=2

    eq_acts = echo_rearm._run_script_arm("equality", f1, f2, 0, 0, 1, 0)
    assert eq_acts == [0, 0, 1, 0, 0, 0, 2]

    rep_acts = echo_rearm._run_script_arm("repeat", f1, f2, 0, 0, 1, 0)
    assert rep_acts == [0, 0, 1, 0, 0, 0, 1]


def test_dev_rollout_contract_and_controls(tmp_path) -> None:
    out_dir = tmp_path / "dev_out"
    traces_path = echo_rearm.run_rollout(out_dir, seeds=(1402,))
    assert traces_path == out_dir / "traces.jsonl"
    assert traces_path.exists()

    with pytest.raises(FileExistsError):
        echo_rearm.run_rollout(out_dir, seeds=(1402,))

    rows = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 5 * 1 * 4 * 16

    expected_keys = set(echo_rearm.TRACE_KEYS)
    by_arm = {arm: [] for arm in echo_rearm.ARMS}
    for row in rows:
        assert set(row.keys()) == expected_keys
        assert isinstance(row["arm"], str)
        for k in ("s", "d1", "d2", "o1", "g1", "o2", "g2"):
            assert type(row[k]) is int
        assert isinstance(row["actions"], list)
        assert all(type(a) is int for a in row["actions"])
        by_arm[row["arm"]].append(row)

    for arm in echo_rearm.ARMS:
        assert len(by_arm[arm]) == 64

    def _is_full_success(row: dict) -> bool:
        t1 = echo_rearm._target_action(row["o1"], row["g1"])
        t2 = echo_rearm._target_action(row["o2"], row["g2"])
        expected = [0] * (row["d1"] + 1) + [t1] + [0] * (row["d2"] + 1) + [t2]
        return row["actions"] == expected

    assert all(_is_full_success(r) for r in by_arm["equality"])
    assert all(_is_full_success(r) for r in by_arm["reset"])
    assert not any(_is_full_success(r) for r in by_arm["repeat"] if (r["o1"] ^ r["g1"]) != (r["o2"] ^ r["g2"]))
    assert all(_is_full_success(r) for r in by_arm["repeat"] if (r["o1"] ^ r["g1"]) == (r["o2"] ^ r["g2"]))


def test_mixed_batch_drops_failed_rows(monkeypatch):
    sizes = []

    def step(obs, state):
        sizes.append(len(obs))
        return state, np.array([3, 0] if len(obs) == 2 else [0])

    monkeypatch.setattr(echo_rearm, "_make_batched_step", lambda params: step)
    frames = np.zeros((3, 78), dtype=np.float32)
    cases = [(1402, 1, 1, o, 0, 0, 0, frames, frames) for o in (0, 1)]
    rows = echo_rearm._run_neural_schedule_batch(
        "baseline", echo_rearm.build_baseline_params(), cases, reset_between=False
    )
    assert sizes == [2, 1, 1]
    assert [r["actions"] for r in rows] == [[3], [0, 0, 0]]
