"""DEV tests for J494-legacy-cost (seed 1402, n=1, injected mock step_fn)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from pathlib import Path

import jax.numpy as jnp
import pytest

from experiments import branch_env, legacy_cost, revise_world


def _make_expert_step_fn():
    """Mock step_fn that follows revise_world.expert_actions from state index."""

    def step_fn(params, obs, state):
        idx = int(state[0])
        seq = params["seq"]
        action = int(seq[idx]) if idx < len(seq) else branch_env.ABSTAIN
        next_state = jnp.array([idx + 1], dtype=jnp.float32)
        return SimpleNamespace(action=jnp.int32(action), state=next_state)

    return step_fn


def _make_read_step_fn():
    """Mock step_fn that immediately emits READ (action 6)."""

    def step_fn(params, obs, state):
        return SimpleNamespace(action=jnp.int32(legacy_cost.READ_ACTION), state=state)

    return step_fn


def _make_wrong_step_fn():
    """Mock step_fn that immediately emits ANSWER (premature wrong answer)."""

    def step_fn(params, obs, state):
        return SimpleNamespace(action=jnp.int32(branch_env.ANSWER), state=state)

    return step_fn


def test_run_and_score_read_and_wrong(tmp_path: Path):
    seed = 1402
    n = 1
    delays = (1, 2)
    out = tmp_path / "legacy.jsonl"

    policies = {
        "reader": {"h0": jnp.array([0.0], dtype=jnp.float32)},
    }
    rows_written = legacy_cost.run(
        policies,
        out,
        seed=seed,
        n=n,
        delays=delays,
        step_fn=_make_read_step_fn(),
    )
    # 1 case * 2 delays * 2 sides * 2 kinds = 8 episodes
    assert rows_written == 8

    # Refuse overwrite
    with pytest.raises(FileExistsError):
        legacy_cost.run(
            policies,
            out,
            seed=seed,
            n=n,
            delays=delays,
            step_fn=_make_read_step_fn(),
        )

    summary = legacy_cost.score(out, seed=seed, n=n, delays=delays, policies=("reader",))
    assert summary["total_episodes"] == 8
    agg = summary["by_policy"]["reader"]
    assert agg["read_count"] == 8
    assert agg["invalid_count"] == 8
    assert agg["exact_route_count"] == 0
    assert agg["terminal_valid_count"] == 0
    assert agg["mean_steps"] == 1.0
    assert agg["first_mismatch_action"] == {"1->6": 8}

    # Tamper outcomes -> must raise ValueError
    tampered = tmp_path / "tampered.jsonl"
    lines = out.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["outcomes"] = [branch_env.OUTCOME_MOVED]
    lines[0] = json.dumps(first)
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Outcome tampering"):
        legacy_cost.score(tampered, seed=seed, n=n, delays=delays, policies=("reader",))

    for field in ("outcomes", "key", "seed", "kind", "steps", "invalid"):
        record = json.loads(out.read_text().splitlines()[0])
        if isinstance(record[field], list):
            record[field][0] += 0.5
        else:
            record[field] = float(record[field])
        lines[0] = json.dumps(record)
        tampered.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError):
            legacy_cost.score(tampered, seed=seed, n=n, delays=delays, policies=("reader",))

    # Tamper derived flag -> must raise ValueError
    tampered_flag = tmp_path / "tampered_flag.jsonl"
    lines2 = out.read_text(encoding="utf-8").splitlines()
    first2 = json.loads(lines2[0])
    first2["exact_route"] = True
    lines2[0] = json.dumps(first2)
    tampered_flag.write_text("\n".join(lines2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="tampered field 'exact_route'"):
        legacy_cost.score(tampered_flag, seed=seed, n=n, delays=delays, policies=("reader",))


def test_premature_answer_and_missing_row(tmp_path: Path):
    seed = 1402
    n = 1
    delays = (1,)
    out = tmp_path / "wrong.jsonl"

    policies = {
        "premature": {"h0": jnp.array([0.0], dtype=jnp.float32)},
    }
    rows_written = legacy_cost.run(
        policies,
        out,
        seed=seed,
        n=n,
        delays=delays,
        step_fn=_make_wrong_step_fn(),
    )
    assert rows_written == 4

    summary = legacy_cost.score(out, seed=seed, n=n, delays=delays, policies=("premature",))
    agg = summary["by_policy"]["premature"]
    assert agg["premature_count"] == 4
    assert agg["wrong_answer_count"] == 4
    assert agg["read_count"] == 0
    assert agg["invalid_count"] == 0

    # Missing row -> must raise ValueError
    short = tmp_path / "short.jsonl"
    lines = out.read_text(encoding="utf-8").splitlines()
    short.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing episode"):
        legacy_cost.score(short, seed=seed, n=n, delays=delays, policies=("premature",))


def test_deadline_alone_does_not_make_abstention_valid():
    from experiments import branch_env as be, revise_world as rw
    key, world = next((k, w) for k, w in rw.cases(1402, 1, (1,)) if k[3] == rw.KIND_GAP)
    record = legacy_cost._evaluate_trace(
        key=key, world=world, actions=[be.SAVE] * 7 + [be.ABSTAIN])
    assert record["premature"] and not record["terminal_valid"]
    with pytest.raises(ValueError, match="Incomplete"):
        legacy_cost._evaluate_trace(key=key, world=world, actions=[be.SAVE])
