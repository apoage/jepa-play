"""DEV tests for experiments.integrated_stream (J432)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import answer_skip, branch_env, feedback_batch, integrated_stream, memory_world
from jepa_play import read_action, recurrent


def _make_aligned_params(seed: int = 1402) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    params: dict[str, jax.Array] = {}
    for name, shape in read_action.PARAM_SHAPES.items():
        arr = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        params[name] = jnp.asarray(arr, dtype=jnp.float32)
    w1 = np.array(params["w1"], dtype=np.float32, copy=True)
    b1 = np.array(params["b1"], dtype=np.float32, copy=True)
    canon_w1, canon_b1 = answer_skip.canonical_alignment_rows()
    w1[: answer_skip.ALIGNED_ROWS, :] = canon_w1
    b1[: answer_skip.ALIGNED_ROWS] = canon_b1
    params["w1"] = jnp.asarray(w1, dtype=jnp.float32)
    params["b1"] = jnp.asarray(b1, dtype=jnp.float32)
    return params


def test_feedback_memory_env_encodes_previous_action() -> None:
    world = memory_world.make_world(seed=1402, delay=3, order=0, goal=0, mode="clean")
    env = integrated_stream._FeedbackMemoryEnv(world)
    obs0 = env.reset()
    assert obs0.shape == (feedback_batch.PACK_DIM,)
    assert float(obs0[feedback_batch.FEEDBACK_SLOT_0]) == 0.0
    assert float(obs0[feedback_batch.FEEDBACK_SLOT_1]) == 0.0

    obs1, _outcome, _done = env.step(branch_env.INSPECT_0)
    assert float(obs1[feedback_batch.FEEDBACK_SLOT_0]) == 1.0
    assert float(obs1[feedback_batch.FEEDBACK_SLOT_1]) == 0.0

    obs2, _outcome, _done = env.step(branch_env.INSPECT_1)
    assert float(obs2[feedback_batch.FEEDBACK_SLOT_0]) == 0.0
    assert float(obs2[feedback_batch.FEEDBACK_SLOT_1]) == 1.0


def test_offline_branch_env_guards_read() -> None:
    from experiments import revise_world

    cases = list(revise_world.cases(seed=1403, n=1, delays=(3,)))
    key, world = cases[0]
    d = int(key[1])
    env = integrated_stream._OfflineBranchEnv(
        world,
        max_ops=revise_world.budget_for_delay(d),
        fork_id=revise_world.fork_node_for_delay(d),
    )
    obs0 = env.reset()
    assert obs0 is not None
    assert env.offline_read is False
    assert env.reads == 0

    _obs1, outcome, done = env.step(read_action.READ)
    assert done is True
    assert outcome == branch_env.OUTCOME_INVALID
    assert env.offline_read is True
    assert env.reads == 1


def test_run_stream_dev_single_policy_and_saved_mismatch() -> None:
    params = _make_aligned_params(1402)
    answer_skip.validate_alignment(params)
    policies = {"rotated_2901": params}

    rows = integrated_stream.run_stream(
        policies,
        memory_seed=1402,
        revision_seed=1403,
        delay=3,
        validate=True,
    )
    assert len(rows) == 34  # 28 memory + 6 revision
    qids = [r["query_id"] for r in rows]
    assert len(set(qids)) == 34

    mem_rows = [r for r in rows if r["task"] == "memory"]
    rev_rows = [r for r in rows if r["task"] == "revision"]
    assert len(mem_rows) == 28
    assert len(rev_rows) == 6

    for r in rows:
        assert r["policy"] == "rotated_2901"
        assert r["variant"] == "aligned"
        assert r["stream_ok"] is True
        assert r["tiles"] == len(r["actions"])
        assert len(r["digests"]) == r["tiles"]
        assert r["text_s"] >= 0.0
        for idx, d in enumerate(r["digests"]):
            assert d["query_id"] == r["query_id"]
            assert d["segment_index"] == idx
            assert isinstance(d["digest"], str) and len(d["digest"]) > 0

    # Saved-action mismatch preserves trajectory and marks stream_ok=False.
    bad_mem = [
        {
            "policy": mem_rows[0]["policy"],
            "variant": "aligned",
            "seed": mem_rows[0]["seed"],
            "delay": mem_rows[0]["delay"],
            "order": mem_rows[0]["order"],
            "goal": mem_rows[0]["goal"],
            "mode": mem_rows[0]["mode"],
            "actions": [999],
        }
    ]
    with pytest.raises(ValueError, match="Missing saved memory"):
        integrated_stream.run_stream(policies, memory_seed=1402, revision_seed=1403, saved_memory=[])
    bad_mem.extend(mem_rows[1:])
    rows_mismatch = integrated_stream.run_stream(
        policies,
        memory_seed=1402,
        revision_seed=1403,
        delay=3,
        saved_memory=bad_mem,
        validate=True,
    )
    first_mem = next(r for r in rows_mismatch if r["task"] == "memory")
    assert first_mem["stream_ok"] is False
    assert first_mem["saved_actions_match"] is False
    assert first_mem["actions"] == mem_rows[0]["actions"]
    assert first_mem["tiles"] == len(first_mem["actions"])


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "stream.jsonl"
    out.write_text("{}\n", encoding="utf-8")
    mem = tmp_path / "mem.jsonl"
    rev = tmp_path / "rev.jsonl"
    mem.write_text("", encoding="utf-8")
    rev.write_text("", encoding="utf-8")
    with pytest.raises(FileExistsError):
        integrated_stream.main(
            [
                "--root",
                str(tmp_path),
                "--memory",
                str(mem),
                "--revision",
                str(rev),
                "--out",
                str(out),
            ]
        )
