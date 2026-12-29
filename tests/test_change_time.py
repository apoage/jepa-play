"""Mocked CPU tests for change_tick in goal_pulse and checkpoint_panel (J724-change-time)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import checkpoint_panel as cp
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


@pytest.mark.parametrize("change_tick", [1, 2, 3])
def test_make_episode_encoder_schedules_for_change_ticks(change_tick: int) -> None:
    init_vec = np.full((32,), 7.0, dtype=np.float32)
    final_val = 3.0
    final_vec = np.full((32,), final_val, dtype=np.float32)
    zero_vec = np.zeros((32,), dtype=np.float32)

    num_steps = 5
    for sched in ("pulse", "sustained", "erased"):
        enc_fn = gp.make_episode_encoder(
            sched, init_vec, base_encode=_fake_base_encode, change_tick=change_tick
        )
        for t in range(num_steps):
            raw = _make_obs(tag=float(t) * 0.25, final_goal_val=final_val)
            prev = None if t == 0 else 2
            base = _fake_base_encode(raw, prev, "feedback")
            got = enc_fn(raw, prev, "feedback")
            assert got.dtype == np.float32
            np.testing.assert_array_equal(got[:32], base[:32])
            np.testing.assert_array_equal(got[64:], base[64:])
            if t < change_tick:
                exp = init_vec
            elif t == change_tick:
                exp = zero_vec if sched == "erased" else final_vec
            else:
                exp = final_vec if sched == "sustained" else zero_vec
            np.testing.assert_array_equal(got[32:64], exp)


@pytest.mark.parametrize("bad_tick", [0, 4, -1, 2.0, True, False, "2", None])
def test_make_episode_encoder_rejects_invalid_change_tick(bad_tick: Any) -> None:
    init_vec = np.zeros((32,), dtype=np.float32)
    with pytest.raises(ValueError, match="change_tick"):
        gp.make_episode_encoder(
            "pulse", init_vec, base_encode=_fake_base_encode, change_tick=bad_tick
        )


@pytest.mark.parametrize("bad_tick", [0, 4, -1, 2.0, True, False, "2", None])
def test_run_j691_panel_rejects_invalid_change_tick(tmp_path: Path, bad_tick: Any) -> None:
    out_dir = tmp_path / "bad_out"
    with pytest.raises(ValueError, match="change_tick"):
        cp.run_j691_panel(
            {"h0": jnp.zeros((4,), dtype=jnp.float32)},
            lambda p, o, s: None,
            checkpoint_label="mock",
            out_dir=out_dir,
            change_tick=bad_tick,
        )
    assert not out_dir.exists()


@pytest.mark.parametrize("change_tick", [1, 2, 3])
def test_run_j691_panel_forwards_change_tick_only_when_nondefault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change_tick: int
) -> None:
    score_kwargs_seen: List[Dict[str, Any]] = []
    enc_kwargs_seen: List[Dict[str, Any]] = []
    orig_make_enc = gp.make_episode_encoder

    def spy_make_enc(schedule, initial_goal_vec, **kwargs):
        enc_kwargs_seen.append(dict(kwargs))
        return orig_make_enc(schedule, initial_goal_vec, **kwargs)

    def fake_score(root, **kwargs):
        score_kwargs_seen.append(dict(kwargs))
        return {"overall_pass": True}

    def fake_run_episode(*, policy_name, arm, seed, delay, order, goal, mode, params, step_fn, encode_fn):
        ticks = []
        for t in range(4):
            obs = _make_obs(tag=0.0, final_goal_val=float(goal + 1))
            enc = encode_fn(obs, None if t == 0 else 2, arm)
            ticks.append(float(enc[32]))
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

    from experiments import feedback_eval

    monkeypatch.setattr(gp, "make_episode_encoder", spy_make_enc)
    monkeypatch.setattr(cp.pulse_score, "score", fake_score)
    monkeypatch.setattr(feedback_eval, "run_memory_episode", fake_run_episode)

    out_dir = tmp_path / f"panel_t{change_tick}"
    res = cp.run_j691_panel(
        {"h0": jnp.zeros((4,), dtype=jnp.float32)},
        lambda p, o, s: None,
        checkpoint_label="mock_dual",
        out_dir=out_dir,
        seeds=(724000,),
        delays=(1,),
        orders=(0,),
        goals=(0, 1),
        base_encode=_fake_base_encode,
        change_tick=change_tick,
    )
    assert res["scores"]["overall_pass"] is True
    assert len(score_kwargs_seen) == 1
    assert len(enc_kwargs_seen) == 12
    if change_tick == 2:
        assert "change_tick" not in score_kwargs_seen[0]
        assert all("change_tick" not in kw for kw in enc_kwargs_seen)
    else:
        assert score_kwargs_seen[0]["change_tick"] == change_tick
        assert all(kw["change_tick"] == change_tick for kw in enc_kwargs_seen)
