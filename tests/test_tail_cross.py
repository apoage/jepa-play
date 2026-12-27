"""CPU unit tests for experiments.tail_cross (J459-tail-cross).

Uses synthetic DEV seed 1402 and scripted mock policies/loaders only.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import composed_score
from experiments import hidden_tail
from experiments import tail_cross
from experiments.branch_env import ABSTAIN, INSPECT_0
from jepa_play.read_action import NUM_ACTIONS


def _deep_hit_case(seed: int = 1402, delay: int = 1, side: int = 0):
    for key, world in hidden_tail.cases(seed, 1, (delay,)):
        if key[2] == side and key[3] == "deep_hit":
            return key, world
    raise AssertionError("No deep_hit case found")


def _make_scripted_step_fn(expected_prefix: List[int], *, second_action: int = ABSTAIN):
    """Step function that follows expected_prefix, emits second_action at t+1, then ABSTAIN.

    Tracks state[0] as the step index so tests can verify pre-step indexing and h0 resets.
    Also encodes logits deterministically as a function of (state[0], obs[0]).
    """

    def step_fn(params, obs, state):
        step_idx = int(jnp.round(state[0]))
        logits = jnp.zeros((NUM_ACTIONS,), dtype=jnp.float32)
        if step_idx < len(expected_prefix):
            action = expected_prefix[step_idx]
            logits = logits.at[action].set(jnp.float32(10.0 + step_idx))
        elif step_idx == len(expected_prefix):
            action = second_action
            logits = logits.at[action].set(jnp.float32(10.0 + step_idx))
        else:
            action = ABSTAIN
            logits = logits.at[action].set(jnp.float32(5.0))
        # Distinguish vector contribution via obs[0] on non-winning slot 0.
        logits = logits.at[0].add(jnp.asarray(obs[0], dtype=jnp.float32))
        next_state = jnp.array([jnp.float32(step_idx + 1), jnp.float32(obs[0])], dtype=jnp.float32)
        return SimpleNamespace(action=jnp.int32(action), logits=logits, state=next_state)

    return step_fn


def test_eligible_episode_prestep_indexing_and_cells():
    key, world = _deep_hit_case(seed=1402, delay=2, side=1)
    _, d, s, _ = key
    prefix = composed_score.expected_sequence(d, s, "clean")[:-1] + [INSPECT_0]
    assert len(prefix) == d + 9

    params = {"h0": jnp.array([0.0, 0.0], dtype=jnp.float32)}
    step_fn = _make_scripted_step_fn(prefix, second_action=ABSTAIN)

    row = tail_cross.run_episode(
        policy_name="rotated_2901",
        key=key,
        world=world,
        params=params,
        step_fn=step_fn,
    )

    assert row["policy"] == "rotated_2901"
    assert row["key"] == [key[0], d, s, "deep_hit"]
    assert row["actions"] == prefix + [ABSTAIN]
    assert len(row["outcomes"]) == len(row["actions"])
    assert set(row["cells"].keys()) == set(tail_cross.CELL_NAMES)

    t = d + 8
    for name, logits in row["cells"].items():
        assert isinstance(logits, list), name
        assert len(logits) == NUM_ACTIONS, name
        assert all(np.isfinite(v) for v in logits), name

    # Pre-step state at t has step_idx = t; at t+1 has step_idx = t+1; h0 has step_idx = 0.
    assert int(np.argmax(row["cells"]["h1x1"])) == INSPECT_0
    assert int(np.argmax(row["cells"]["h2x2"])) == ABSTAIN
    assert int(np.argmax(row["cells"]["h1x2"])) == INSPECT_0
    assert int(np.argmax(row["cells"]["h2x1"])) == ABSTAIN
    assert int(np.argmax(row["cells"]["h0x2"])) == prefix[0]

    # Verify h1x2 shares h1's step_idx margin on INSPECT_0, and h0x2 resets to step_idx=0.
    assert row["cells"]["h1x1"][INSPECT_0] == pytest.approx(10.0 + t)
    assert row["cells"]["h1x2"][INSPECT_0] == pytest.approx(10.0 + t)
    assert row["cells"]["h2x2"][ABSTAIN] == pytest.approx(10.0 + t + 1)
    assert row["cells"]["h2x1"][ABSTAIN] == pytest.approx(10.0 + t + 1)
    assert row["cells"]["h0x2"][prefix[0]] == pytest.approx(10.0)


def test_ineligible_episode_has_null_cells():
    key, world = _deep_hit_case(seed=1402, delay=1, side=0)
    params = {"h0": jnp.array([0.0, 0.0], dtype=jnp.float32)}
    step_fn = _make_scripted_step_fn([], second_action=ABSTAIN)

    row = tail_cross.run_episode(
        policy_name="rotated_2901",
        key=key,
        world=world,
        params=params,
        step_fn=step_fn,
    )

    assert row["actions"] == [ABSTAIN]
    assert row["cells"] is None


def test_run_eval_filters_deep_hit_and_refuses_overwrite(tmp_path: Path):
    out = tmp_path / "tail_cross.jsonl"
    params = {"h0": jnp.array([0.0, 0.0], dtype=jnp.float32)}
    policies = {
        "rotated_2901": params,
        "rotated_2902": params,
        "rotated_2903": params,
    }
    count = tail_cross.run_eval(
        policies,
        out_path=out,
        seed=1402,
        n=1,
        delays=(1,),
        step_fn_factory=lambda _variant: _make_scripted_step_fn([], second_action=ABSTAIN),
    )
    # 3 policies * 1 draw * 1 delay * 2 sides = 6 deep_hit rows
    assert count == 6
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 6
    assert all(r["key"][3] == "deep_hit" for r in lines)
    assert all(set(r.keys()) == {"policy", "key", "actions", "outcomes", "cells"} for r in lines)

    with pytest.raises(FileExistsError):
        tail_cross.run_eval(
            policies,
            out_path=out,
            seed=1402,
            n=1,
            delays=(1,),
            step_fn_factory=lambda _variant: _make_scripted_step_fn([], second_action=ABSTAIN),
        )
