"""Unit tests for J441-feedback-transfer runner (mocked, CPU only)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import composed_run, feedback_batch, feedback_transfer
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1, RETURN, SAVE
from jepa_play.read_action import MEM_AVAILABLE_SLOT, MEM_REPLY_SLOT, READ

EXPECTED_KEYS = {
    "policy",
    "variant",
    "key",
    "actions",
    "outcomes",
    "invalid",
    "reads",
    "scans",
    "at_goal",
    "terminated_by",
}


class _FakeEnv:
    def __init__(self, world) -> None:
        self.world = world
        self.step_idx = 0
        self.invalid = 0
        self.reads = 0
        self.scans = 0
        self.at_goal = False
        self._terminated_by = ""
        self._obs_seq = list(world["obs_seq"])

    def reset(self) -> np.ndarray:
        self.step_idx = 0
        return self._obs_seq[0].copy()

    def step(self, action: int):
        if action == READ:
            self.reads += 1
        elif action in (INSPECT_0, INSPECT_1):
            self.scans += 1
        self.step_idx += 1
        done = self.step_idx >= len(self._obs_seq)
        if done:
            self._terminated_by = "answer" if action == ANSWER else "abstain"
            self.at_goal = bool(action == ANSWER)
            next_obs = self._obs_seq[-1].copy()
        else:
            next_obs = self._obs_seq[self.step_idx].copy()
        return next_obs, 0, done


def _make_obs(*, avail: float = 0.0, reply: float = 0.0, s66: float = 0.0, s67: float = 0.0) -> np.ndarray:
    obs = np.zeros(feedback_batch.PACK_DIM, dtype=np.float32)
    obs[MEM_AVAILABLE_SLOT] = avail
    obs[MEM_REPLY_SLOT] = reply
    obs[feedback_batch.FEEDBACK_SLOT_0] = s66
    obs[feedback_batch.FEEDBACK_SLOT_1] = s67
    return obs


def test_encode_feedback_arms_and_availability_reply_preserved() -> None:
    base = _make_obs(avail=1.0, reply=1.0, s66=1.0, s67=1.0)

    # hidden always zeroes 66/67 and preserves avail/reply
    for prev in (None, INSPECT_0, INSPECT_1, SAVE, RETURN, READ, ANSWER, ABSTAIN):
        out = feedback_transfer.encode_feedback(base, prev, "hidden")
        assert out[66] == 0.0 and out[67] == 0.0
        assert out[MEM_AVAILABLE_SLOT] == 1.0
        assert out[MEM_REPLY_SLOT] == 1.0

    # feedback encodes INSPECT_0 -> 66, INSPECT_1 -> 67, others -> 0
    assert tuple(feedback_transfer.encode_feedback(base, None, "feedback")[66:68]) == (0.0, 0.0)
    assert tuple(feedback_transfer.encode_feedback(base, INSPECT_0, "feedback")[66:68]) == (1.0, 0.0)
    assert tuple(feedback_transfer.encode_feedback(base, INSPECT_1, "feedback")[66:68]) == (0.0, 1.0)
    for other in (SAVE, RETURN, READ, ANSWER, ABSTAIN):
        assert tuple(feedback_transfer.encode_feedback(base, other, "feedback")[66:68]) == (0.0, 0.0)

    # flipped swaps INSPECT_0 <-> INSPECT_1 only
    assert tuple(feedback_transfer.encode_feedback(base, None, "flipped")[66:68]) == (0.0, 0.0)
    assert tuple(feedback_transfer.encode_feedback(base, INSPECT_0, "flipped")[66:68]) == (0.0, 1.0)
    assert tuple(feedback_transfer.encode_feedback(base, INSPECT_1, "flipped")[66:68]) == (1.0, 0.0)
    for other in (SAVE, RETURN, READ, ANSWER, ABSTAIN):
        assert tuple(feedback_transfer.encode_feedback(base, other, "flipped")[66:68]) == (0.0, 0.0)

    with pytest.raises(ValueError):
        feedback_transfer.encode_feedback(base, INSPECT_0, "bogus")


def test_run_model_episode_passes_feedback_without_mutating_env_obs() -> None:
    raw0 = _make_obs(avail=1.0, reply=0.0, s66=1.0, s67=1.0)
    raw1 = _make_obs(avail=1.0, reply=0.0)
    raw2 = _make_obs(avail=1.0, reply=1.0)
    raw3 = _make_obs(avail=1.0, reply=1.0)
    world = {"obs_seq": [raw0, raw1, raw2, raw3]}
    scripted_actions = [INSPECT_0, INSPECT_1, READ, ABSTAIN]

    def _run_arm(arm: str):
        seen_slots = []
        idx = {"t": 0}

        def step_fn(params, obs, state):
            seen_slots.append(tuple(float(x) for x in np.asarray(obs)[66:68]))
            a = scripted_actions[idx["t"]]
            idx["t"] += 1
            return SimpleNamespace(action=jnp.int32(a), state=state)

        row = feedback_transfer.run_model_episode(
            policy_name="rotated_1402",
            arm=arm,
            key=(0, 1, 0, "clean"),
            world=world,
            params={"h0": jnp.zeros((4,), dtype=jnp.float32)},
            step_fn=step_fn,
            memory_env_cls=_FakeEnv,
        )
        return row, seen_slots

    row_h, slots_h = _run_arm("hidden")
    row_f, slots_f = _run_arm("feedback")
    row_x, slots_x = _run_arm("flipped")

    assert slots_h == [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    assert slots_f == [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]
    assert slots_x == [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0)]

    assert set(row_h.keys()) == EXPECTED_KEYS
    assert row_h["variant"] == "hidden"
    assert row_f["variant"] == "feedback"
    assert row_x["variant"] == "flipped"
    # raw env obs untouched
    assert raw0[66] == 1.0 and raw0[67] == 1.0


def test_run_eval_schema_aligned_only_scripts_once_and_no_overwrite(tmp_path) -> None:
    policies = {
        "rotated_1402": {"h0": jnp.zeros((2,), dtype=jnp.float32)},
        "rotated_1403": {"h0": jnp.zeros((2,), dtype=jnp.float32)},
    }
    cases = [
        ((0, 1, 0, "offline_direct"), {"obs_seq": [_make_obs(), _make_obs()]}),
        ((0, 1, 0, "clean"), {"obs_seq": [_make_obs(avail=1.0), _make_obs(avail=1.0, reply=1.0)]}),
    ]
    seen_variants = []

    def step_fn_factory(variant: str):
        seen_variants.append(variant)

        def step_fn(params, obs, state):
            return SimpleNamespace(action=jnp.int32(ABSTAIN), state=state)

        return step_fn

    out_path = tmp_path / "out.jsonl"
    count = feedback_transfer.run_eval(
        policies,
        out_path=out_path,
        seed=1402,
        n=1,
        delays=(1,),
        expected_policies=("rotated_1402", "rotated_1403"),
        cases_fn=lambda s, n, d: cases,
        step_fn_factory=step_fn_factory,
        validate_alignment_fn=lambda p: None,
        memory_env_cls=_FakeEnv,
    )

    assert seen_variants == ["aligned"]
    # 2 policies * 3 arms * 2 cases + 3 scripts * 2 cases = 18
    assert count == 18

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 18
    for row in rows:
        assert set(row.keys()) == EXPECTED_KEYS

    script_rows = [r for r in rows if r["policy"] == composed_run.SCRIPT_POLICY]
    assert len(script_rows) == 6
    assert {r["variant"] for r in script_rows} == set(composed_run.SCRIPT_VARIANTS)

    model_rows = [r for r in rows if r["policy"] != composed_run.SCRIPT_POLICY]
    assert {r["variant"] for r in model_rows} == set(feedback_transfer.ARMS)

    with pytest.raises(FileExistsError):
        feedback_transfer.run_eval(
            policies,
            out_path=out_path,
            seed=1402,
            n=1,
            delays=(1,),
            expected_policies=("rotated_1402", "rotated_1403"),
            cases_fn=lambda s, n, d: cases,
            step_fn_factory=step_fn_factory,
            validate_alignment_fn=lambda p: None,
            memory_env_cls=_FakeEnv,
        )
