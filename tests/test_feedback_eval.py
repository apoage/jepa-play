"""Tests for J422-feedback-eval using DEV seeds 1402/1403 and mocks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import feedback_eval, history_run
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1
from jepa_play.read_action import NUM_ACTIONS

DEV_SEEDS = (1402, 1403)

J415_KEYS = {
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

J418_KEYS = {
    "policy",
    "seed",
    "delay",
    "order",
    "goal",
    "mode",
    "actions",
    "outcomes",
    "witness",
    "logits",
    "reset_logits",
    "suffix_hash",
}


def _mock_params() -> dict[str, jnp.ndarray]:
    return {"h0": jnp.zeros((4,), dtype=jnp.float32)}


def _recording_encode(
    log: List[Tuple[Optional[int], str]],
    *,
    width: int = 78,
):
    def _encode(obs: np.ndarray, previous_action: Optional[int], arm: str) -> np.ndarray:
        log.append((previous_action, arm))
        out = np.zeros((width,), dtype=np.float32)
        arr = np.asarray(obs, dtype=np.float32)
        n = min(arr.shape[0], 66)
        out[:n] = arr[:n]
        if arm == "feedback" and previous_action == INSPECT_0:
            out[66] = 1.0
        elif arm == "feedback" and previous_action == INSPECT_1:
            out[67] = 1.0
        return out

    return _encode


def _scripted_step(action_seq: List[int]):
    """Return a mock step_fn that emits actions from action_seq and accumulates state."""

    def _step(params: Any, obs: jnp.ndarray, state: jnp.ndarray) -> Any:
        step_idx = int(np.asarray(state[0]))
        act = action_seq[step_idx] if step_idx < len(action_seq) else ABSTAIN
        # Record prev-action feedback bit from obs[66]/obs[67] into state[1] for timing checks.
        fb_bit = float(np.asarray(obs[66])) + 2.0 * float(np.asarray(obs[67]))
        new_state = state.at[0].set(float(step_idx + 1)).at[1].set(state[1] + fb_bit)
        logits = jnp.zeros((NUM_ACTIONS,), dtype=jnp.float32).at[act].set(10.0)
        return SimpleNamespace(action=jnp.int32(act), logits=logits, state=new_state)

    return _step


def test_seed_constants_and_arm_parsing() -> None:
    assert feedback_eval.MEMORY_HELD_OUT_SEEDS == tuple(range(422000, 422032))
    assert feedback_eval.PAIRS_HELD_OUT_SEEDS == tuple(range(422100, 422132))
    assert feedback_eval.arm_from_policy_key("hidden_2901") == "hidden"
    assert feedback_eval.arm_from_policy_key("feedback_2903") == "feedback"
    with pytest.raises(ValueError):
        feedback_eval.arm_from_policy_key("plain_2901")


def test_encode_episode_obs_timing_and_validation() -> None:
    log: List[Tuple[Optional[int], str]] = []
    obs = np.zeros((4, 78), dtype=np.float32)
    actions = [INSPECT_0, INSPECT_1, ANSWER]
    enc = feedback_eval.encode_episode_obs(
        obs, actions, "feedback", encode_fn=_recording_encode(log)
    )
    assert enc.shape == (4, 78)
    assert enc.dtype == np.float32
    assert log == [
        (None, "feedback"),
        (INSPECT_0, "feedback"),
        (INSPECT_1, "feedback"),
        (ANSWER, "feedback"),
    ]
    assert np.allclose(enc[0, 66:68], [0.0, 0.0])
    assert np.allclose(enc[1, 66:68], [1.0, 0.0])
    assert np.allclose(enc[2, 66:68], [0.0, 1.0])
    assert np.allclose(enc[3, 66:68], [0.0, 0.0])

    with pytest.raises(ValueError):
        feedback_eval.encode_episode_obs(
            obs, actions[:-1], "hidden", encode_fn=_recording_encode([])
        )


def test_memory_episode_previous_action_timing_and_schema() -> None:
    log: List[Tuple[Optional[int], str]] = []
    # Immediate ABSTAIN finishes in 1 step, preceded by INSPECT_0 and INSPECT_1.
    script = [INSPECT_0, INSPECT_1, ABSTAIN]
    row = feedback_eval.run_memory_episode(
        policy_name="feedback_2901",
        arm="feedback",
        seed=DEV_SEEDS[0],
        delay=1,
        order=0,
        goal=0,
        mode="clean",
        params=_mock_params(),
        step_fn=_scripted_step(script),
        encode_fn=_recording_encode(log),
    )
    assert set(row.keys()) == J415_KEYS
    assert row["policy"] == "feedback_2901"
    assert row["variant"] == "feedback"
    assert row["actions"] == script
    assert log == [
        (None, "feedback"),
        (INSPECT_0, "feedback"),
        (INSPECT_1, "feedback"),
    ]


def test_run_eval_writes_schemas_and_refuses_overwrite(tmp_path: Path) -> None:
    log: List[Tuple[Optional[int], str]] = []
    policies = {
        "hidden_2901": _mock_params(),
        "feedback_2901": _mock_params(),
    }

    def _fake_make_pair(seed: int, delay: int, order: int, goal: int):
        obs_clean = np.zeros((5, 78), dtype=np.float32)
        obs_conflict = np.zeros((5, 78), dtype=np.float32)
        obs_conflict[1, 0] = 1.0
        clean = {
            "actions": [INSPECT_0, INSPECT_1, INSPECT_0, INSPECT_0],
            "outcomes": [0, 0, 0, 0],
            "obs": obs_clean,
            "witness": ANSWER,
        }
        conflict = {
            "actions": [INSPECT_1, INSPECT_1, INSPECT_0, INSPECT_0],
            "outcomes": [0, 0, 0, 0],
            "obs": obs_conflict,
            "witness": ABSTAIN,
        }
        return clean, conflict

    out_dir = tmp_path / "eval_out"
    counts = feedback_eval.run_eval(
        policies,
        out_dir=out_dir,
        memory_seeds=(DEV_SEEDS[0],),
        pairs_seeds=(DEV_SEEDS[1],),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        step_fn=_scripted_step([ABSTAIN]),
        encode_fn=_recording_encode(log),
        make_pair_fn=_fake_make_pair,
    )
    assert counts == {"memory_rows": 2, "pairs_rows": 4}

    mem_rows = [
        json.loads(line)
        for line in (out_dir / "memory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    pair_rows = [
        json.loads(line)
        for line in (out_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(mem_rows) == 2
    assert len(pair_rows) == 4
    for r in mem_rows:
        assert set(r.keys()) == J415_KEYS
    for r in pair_rows:
        assert set(r.keys()) == J418_KEYS
        assert len(r["logits"]) == NUM_ACTIONS
        assert len(r["reset_logits"]) == NUM_ACTIONS
        assert isinstance(r["suffix_hash"], str) and len(r["suffix_hash"]) == 64

    # Verify reset_logits uses reset before the final two observations.
    enc_clean = feedback_eval.encode_episode_obs(
        _fake_make_pair(DEV_SEEDS[1], 1, 0, 0)[0]["obs"],
        [INSPECT_0, INSPECT_1, INSPECT_0, INSPECT_0],
        "feedback",
        encode_fn=_recording_encode([]),
    )
    expected_full, expected_reset = history_run.eval_episode(
        _mock_params(), enc_clean, step_fn=_scripted_step([ABSTAIN])
    )
    fb_clean = next(
        r for r in pair_rows if r["policy"] == "feedback_2901" and r["mode"] == "clean"
    )
    assert fb_clean["logits"] == expected_full
    assert fb_clean["reset_logits"] == expected_reset
    assert fb_clean["suffix_hash"] == history_run.suffix_hash(enc_clean)

    # Refuse overwrite on non-empty directory.
    with pytest.raises(FileExistsError):
        feedback_eval.run_eval(
            policies,
            out_dir=out_dir,
            memory_seeds=(DEV_SEEDS[0],),
            pairs_seeds=(DEV_SEEDS[1],),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
            step_fn=_scripted_step([ABSTAIN]),
            encode_fn=_recording_encode([]),
            make_pair_fn=_fake_make_pair,
        )
