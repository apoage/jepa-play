"""DEV tests for experiments.alias_run with injected untrained step (no archived params)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import alias_run, branch_env, feedback_batch, memory_world


def _mock_world(projected, seed, delay, order, goal, mode, condition):
    """Lightweight mock matching memory_world.make_world without alias_inputs."""
    del projected, condition
    return memory_world.make_world(
        seed=seed, delay=delay, order=order, goal=goal, mode=mode
    )


def _mock_policies():
    return {
        name: {"h0": jnp.zeros((4,), dtype=jnp.float32)}
        for name in alias_run.EXPECTED_POLICIES
    }


def test_run_eval_writes_schema_and_feedback_unmasked(tmp_path: Path):
    """Injected step receives feedback slot encoding and can emit any unmasked action."""
    seen_arms: list[str] = []
    seen_feedback: list[tuple[float, float]] = []
    scripted_actions = [
        branch_env.INSPECT_0,
        branch_env.INSPECT_1,
        branch_env.ANSWER,
    ]

    def encode_spy(obs, prev_action, arm):
        seen_arms.append(arm)
        enc = feedback_batch.encode(obs, prev_action, arm)
        seen_feedback.append(
            (float(enc[feedback_batch.FEEDBACK_SLOT_0]), float(enc[feedback_batch.FEEDBACK_SLOT_1]))
        )
        return enc

    def step_fn_factory(variant):
        assert variant in alias_run.VARIANTS

        def step_fn(params, enc, state):
            del params, enc
            idx = int(np.asarray(state[0]))
            action = scripted_actions[min(idx, len(scripted_actions) - 1)]
            next_state = state.at[0].set(float(idx + 1))
            return SimpleNamespace(action=jnp.asarray(action, dtype=jnp.int32), state=next_state)

        return step_fn

    out_path = tmp_path / "alias.jsonl"
    projected = np.zeros((16, 2, 2, branch_env.VEC_DIM), dtype=np.float32)

    count = alias_run.run_eval(
        _mock_policies(),
        projected,
        out_path=out_path,
        seeds=(439000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        step_fn_factory=step_fn_factory,
        encode_fn=encode_spy,
        make_world_fn=_mock_world,
        validate_alignment_fn=lambda _p: None,
    )

    expected = len(alias_run.EXPECTED_POLICIES) * len(alias_run.VARIANTS) * len(alias_run.CONDITIONS)
    assert count == expected
    assert all(arm == "feedback" for arm in seen_arms)
    # First step has no prior action; subsequent steps see one-hot INSPECT_0 / INSPECT_1.
    assert seen_feedback[0] == (0.0, 0.0)
    assert (1.0, 0.0) in seen_feedback

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == expected
    required_keys = {
        "policy",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "variant",
        "condition",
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
        assert set(row.keys()) == required_keys
        assert row["variant"] in alias_run.VARIANTS
        assert row["condition"] in alias_run.CONDITIONS
        assert row["policy"] in alias_run.EXPECTED_POLICIES


def test_run_eval_refuses_overwrite(tmp_path: Path):
    out_path = tmp_path / "existing.jsonl"
    out_path.write_text("", encoding="utf-8")
    projected = np.zeros((16, 2, 2, branch_env.VEC_DIM), dtype=np.float32)

    with pytest.raises(FileExistsError):
        alias_run.run_eval(
            _mock_policies(),
            projected,
            out_path=out_path,
            seeds=(439000,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
            step_fn_factory=lambda _v: lambda p, e, s: SimpleNamespace(
                action=jnp.asarray(0, dtype=jnp.int32), state=s
            ),
            make_world_fn=_mock_world,
            validate_alignment_fn=lambda _p: None,
        )
