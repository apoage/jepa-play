"""DEV tests for experiments.word_run with mocked inputs, params, and step."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_env, feedback_batch, memory_world, word_run


def _mock_world(projected, seed, delay, order, goal, mode, condition):
    del projected, condition
    return memory_world.make_world(
        seed=seed, delay=delay, order=order, goal=goal, mode=mode
    )


def _mock_policies():
    return {
        name: {"h0": jnp.zeros((4,), dtype=jnp.float32)}
        for name in word_run.EXPECTED_POLICIES
    }


def _mock_match_params():
    return {
        "learned": jnp.asarray([4.0, -2.0], dtype=jnp.float32),
        "reversed": jnp.asarray([-4.0, 2.0], dtype=jnp.float32),
    }


def _fake_adapt(obs, params, arm):
    """Pure mock adapter matching the width-78 contract (raw/hard/learned/reversed)."""
    obs = jnp.asarray(obs, dtype=jnp.float32)
    vec_dim = branch_env.VEC_DIM
    cur = obs[:vec_dim]
    goal = obs[vec_dim : 2 * vec_dim]
    denom = jnp.maximum(jnp.linalg.norm(cur) * jnp.linalg.norm(goal), 1e-8)
    cos = jnp.sum(cur * goal) / denom
    if arm == "raw":
        weight = jnp.asarray(0.0, dtype=jnp.float32)
    elif arm == "hard":
        weight = (cos >= 0.5).astype(jnp.float32)
    elif arm in ("learned", "reversed"):
        weight = 1.0 / (1.0 + jnp.exp(-(params[0] * cos + params[1])))
    else:
        raise ValueError(f"Unexpected arm: {arm}")
    new_cur = cur + weight * (goal - cur)
    return obs.at[:vec_dim].set(new_cur)


def test_feedback_before_adaptation_and_schema(tmp_path: Path):
    """Verify encode runs BEFORE adapt, adapt runs BEFORE step, and schema matches J439 + arm."""
    call_order: list[str] = []
    seen_arms: list[str] = []
    seen_variants: list[str] = []
    seen_conditions: list[str] = []
    scripted_actions = [branch_env.INSPECT_0, branch_env.INSPECT_1, branch_env.ANSWER]

    def encode_spy(obs, prev_action, arm):
        call_order.append("encode")
        assert arm == "feedback"
        return feedback_batch.encode(obs, prev_action, arm)

    def adapt_spy(obs, params, arm):
        call_order.append("adapt")
        seen_arms.append(arm)
        # Ensure feedback slots are already present and untouched by adapt.
        adapted = _fake_adapt(obs, params, arm)
        assert np.array_equal(
            np.asarray(obs[branch_env.VEC_DIM :]),
            np.asarray(adapted[branch_env.VEC_DIM :]),
        )
        return adapted

    def step_fn_factory(variant):
        seen_variants.append(variant)
        assert variant == "aligned"

        def step_fn(params, enc, state):
            del params
            call_order.append("step")
            assert enc.shape == (78,)
            idx = int(np.asarray(state[0]))
            action = scripted_actions[min(idx, len(scripted_actions) - 1)]
            next_state = state.at[0].set(float(idx + 1))
            return SimpleNamespace(action=jnp.asarray(action, dtype=jnp.int32), state=next_state)

        return step_fn

    def world_spy(projected, seed, delay, order, goal, mode, condition):
        seen_conditions.append(condition)
        return _mock_world(projected, seed, delay, order, goal, mode, condition)

    out_path = tmp_path / "word.jsonl"
    projected = np.zeros((16, 2, 2, branch_env.VEC_DIM), dtype=np.float32)

    count = word_run.run_eval(
        _mock_policies(),
        _mock_match_params(),
        projected,
        out_path=out_path,
        seeds=(439000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        step_fn_factory=step_fn_factory,
        adapt_fn=adapt_spy,
        encode_fn=encode_spy,
        make_world_fn=world_spy,
        validate_alignment_fn=lambda _p: None,
    )

    expected = (
        len(word_run.EXPECTED_POLICIES)
        * len(word_run.ARMS)
        * len(word_run.CONDITIONS)
    )
    assert count == expected
    assert seen_variants == ["aligned"]
    assert set(seen_arms) == {"raw", "hard", "learned", "reversed"}
    assert set(seen_conditions) == {"exact", "alias", "swapped"}
    # Every step strictly executes encode -> adapt -> step.
    assert len(call_order) % 3 == 0
    for i in range(0, len(call_order), 3):
        assert call_order[i : i + 3] == ["encode", "adapt", "step"]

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
        "arm",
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
        assert row["variant"] == "aligned"
        assert row["arm"] in word_run.ARMS
        assert row["condition"] in word_run.CONDITIONS
        assert row["policy"] in word_run.EXPECTED_POLICIES


def test_load_match_params_and_refuse_overwrite(tmp_path: Path):
    params_path = tmp_path / "params.npz"
    np.savez(
        params_path,
        learned=np.array([1.5, -0.5], dtype=np.float32),
        reversed=np.array([-1.5, 0.5], dtype=np.float32),
        train_sha256="deadbeef",
    )
    loaded = word_run.load_match_params(params_path)
    assert set(loaded.keys()) == {"learned", "reversed"}
    assert loaded["learned"].shape == (2,)
    assert loaded["learned"].dtype == jnp.float32
    assert np.allclose(np.asarray(loaded["reversed"]), [-1.5, 0.5])

    out_path = tmp_path / "existing.jsonl"
    out_path.write_text("", encoding="utf-8")
    projected = np.zeros((16, 2, 2, branch_env.VEC_DIM), dtype=np.float32)
    with pytest.raises(FileExistsError):
        word_run.run_eval(
            _mock_policies(),
            loaded,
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
            adapt_fn=_fake_adapt,
            make_world_fn=_mock_world,
            validate_alignment_fn=lambda _p: None,
        )
