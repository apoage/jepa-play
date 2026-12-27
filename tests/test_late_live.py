"""Tests for experiments.late_live (J547-late-live)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_env, feedback_batch, late_live


def _make_dummy_params() -> dict[str, jnp.ndarray]:
    return {"h0": jnp.zeros((32,), dtype=jnp.float32)}


def _make_obs(goal_val: float = 1.0) -> np.ndarray:
    obs = np.zeros((feedback_batch.PACK_DIM,), dtype=np.float32)
    obs[:32] = 0.25
    obs[32:64] = goal_val
    obs[64:66] = 0.5
    return obs


def test_mask_timing_early_late_never() -> None:
    obs = _make_obs(goal_val=2.5)
    for delay in (1, 3):
        reveal_t = delay + 3

        enc_early = late_live.make_episode_encoder("early", delay)
        enc_late = late_live.make_episode_encoder("late", delay)
        enc_never = late_live.make_episode_encoder("never", delay)

        for t in range(reveal_t + 3):
            out_early = enc_early(obs, None, "feedback")
            out_late = enc_late(obs, None, "feedback")
            out_never = enc_never(obs, None, "feedback")

            assert np.all(out_early[32:64] == 2.5)
            assert np.all(out_never[32:64] == 0.0)
            if t < reveal_t:
                assert np.all(out_late[32:64] == 0.0)
            else:
                assert np.all(out_late[32:64] == 2.5)

            # Non-goal slices remain intact
            assert np.all(out_late[:32] == 0.25)
            assert np.all(out_never[:32] == 0.25)


def test_encoder_feedback_slots_and_reset_between_episodes() -> None:
    obs = _make_obs(goal_val=1.0)
    enc1 = late_live.make_episode_encoder("late", delay=1)

    # Advance enc1 past reveal step (t=0..4)
    for t in range(5):
        out = enc1(obs, branch_env.INSPECT_0 if t > 0 else None, "feedback")
        if t == 0:
            assert out[feedback_batch.FEEDBACK_SLOT_0] == 0.0
            assert out[feedback_batch.FEEDBACK_SLOT_1] == 0.0
        else:
            assert out[feedback_batch.FEEDBACK_SLOT_0] == 1.0
            assert out[feedback_batch.FEEDBACK_SLOT_1] == 0.0

    # Last step of enc1 should have revealed goal (t=4 >= 1+3)
    assert np.all(out[32:64] == 1.0)

    # Fresh encoder for next episode must reset step counter to 0
    enc2 = late_live.make_episode_encoder("late", delay=1)
    out2_t0 = enc2(obs, None, "feedback")
    assert np.all(out2_t0[32:64] == 0.0)


def test_run_eval_writes_exact_schema_and_overwrites_variant(tmp_path: Path) -> None:
    recorded_variants: list[tuple[int, int, str, int]] = []

    def mock_step(params, obs, state):
        # Always ABSTAIN (index 5) or INSPECT_0 then ANSWER to terminate quickly
        del params, obs
        return SimpleNamespace(state=state, action=jnp.asarray(5, dtype=jnp.int32))

    out_dir = tmp_path / "out_eval"
    policies = {"rotated_2901": _make_dummy_params()}
    count = late_live.run_eval(
        policies,
        out_dir=out_dir,
        seeds=(11, 12, 13),
        delays=(1, 3),
        orders=(0, 1),
        goals=(0, 1),
        variants=("early", "late", "never"),
        step_fn=mock_step,
    )
    assert count == 3 * 2 * 2 * 2 * 3

    ep_file = out_dir / "episodes.jsonl"
    assert ep_file.is_file()
    rows = [json.loads(line) for line in ep_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == count

    expected_keys = {
        "policy",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "variant",
        "actions",
        "outcomes",
        "invalid",
        "reads",
        "scans",
        "at_goal",
        "success",
        "unsupported_answer",
        "terminal_match",
        "terminated_by",
        "error_reason",
    }
    for row in rows:
        assert set(row.keys()) == expected_keys
        assert row["mode"] == "offline_complete"
        assert row["variant"] in ("early", "late", "never")
        assert row["policy"] == "rotated_2901"
        recorded_variants.append((row["seed"], row["delay"], row["variant"], row["goal"]))

    assert len(recorded_variants) == count

    # Refuse overwrite of non-empty directory
    with pytest.raises(FileExistsError):
        late_live.run_eval(
            policies,
            out_dir=out_dir,
            seeds=(11,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            variants=("early",),
            step_fn=mock_step,
        )
