"""Focused DEV-only mock tests for experiments.revision_eval (J315)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.branch_env import INSPECT_0, INSPECT_1, VEC_DIM, _unit_vec
from experiments.memory_world import MemoryWorld
from experiments.revision_eval import (
    ALL_DELAY_PAIRS,
    CASES_PER_GROUP,
    MODES,
    SCRIPT_VARIANTS,
    RevisionScript,
    _evaluate_policy_pair_stats,
    _pooled_fork_correctness,
    _run_episode,
    run_evaluation,
)
from experiments.memory_world import MemoryEnv
from jepa_play import read_action
from jepa_play.vector_memory import VectorMemory


def _mock_revision_world(
    seed: int,
    d1: int,
    d2: int,
    order: int,
    goal: int,
    mode: str,
) -> MemoryWorld:
    """Minimal J313-contract mock world for DEV testing only."""
    rng = np.random.default_rng(seed)
    e0 = np.eye(VEC_DIM, dtype=np.float32)[0]
    e2 = np.eye(VEC_DIM, dtype=np.float32)[2]
    e3 = np.eye(VEC_DIM, dtype=np.float32)[3]

    vec_a = _unit_vec(rng)
    vec_b = _unit_vec(rng)
    neutral_d1 = [_unit_vec(rng) for _ in range(3)]
    neutral_q = _unit_vec(rng)
    neutral_d2 = [_unit_vec(rng) for _ in range(3)]
    keep_reply = _unit_vec(rng)

    previews = [vec_a, vec_b] if order == 0 else [vec_b, vec_a]
    goal_vec = vec_a if goal == 0 else vec_b

    node_vecs: Dict[int, np.ndarray] = {}
    edges: Dict[Tuple[int, int], int] = {}

    start_id, p0_id, p1_id = 0, 1, 2
    node_vecs[start_id] = e2
    node_vecs[p0_id] = previews[0]
    node_vecs[p1_id] = previews[1]
    edges[(start_id, 0)] = p0_id
    edges[(p0_id, 0)] = p1_id

    prev_id = p1_id
    next_id = 3
    for i in range(d1):
        nid = next_id
        next_id += 1
        node_vecs[nid] = neutral_d1[i]
        edges[(prev_id, 0)] = nid
        prev_id = nid

    q_id = next_id
    next_id += 1
    is_uncertain = mode in ("flip", "keep", "absent", "offline_uncertain")
    node_vecs[q_id] = e3 if is_uncertain else neutral_q
    edges[(prev_id, 0)] = q_id

    first_d2_id = next_id
    d2_ids = []
    for i in range(d2):
        nid = next_id
        next_id += 1
        node_vecs[nid] = neutral_d2[i]
        d2_ids.append(nid)
    edges[(q_id, 0)] = first_d2_id
    for a, b in zip(d2_ids, d2_ids[1:]):
        edges[(a, 0)] = b

    fork_id = next_id
    next_id += 1
    node_vecs[fork_id] = e0
    edges[(d2_ids[-1], 0)] = fork_id

    reply_node_id = next_id
    next_id += 1
    w_vec_to_node: Tuple[Tuple[np.ndarray, int], ...] = ()
    memory = None

    if mode in ("online_clean", "flip", "keep", "absent"):
        keys = [_unit_vec(rng) for _ in range(8)]
        vals = [_unit_vec(rng) for _ in range(8)]
        if mode == "flip":
            keys[0] = e3
            vals[0] = goal_vec
            node_vecs[reply_node_id] = goal_vec
            edges[(reply_node_id, 0)] = first_d2_id
            w_vec_to_node = ((goal_vec, reply_node_id),)
        elif mode == "keep":
            keys[0] = e3
            vals[0] = keep_reply
            node_vecs[reply_node_id] = keep_reply
            edges[(reply_node_id, 0)] = first_d2_id
            w_vec_to_node = ((keep_reply, reply_node_id),)
        memory = VectorMemory(
            keys=np.stack(keys, axis=0),
            values=np.stack(vals, axis=0),
        )

    leaf0_id = next_id
    leaf1_id = next_id + 1
    if mode == "flip":
        node_vecs[leaf0_id] = previews[1]
        node_vecs[leaf1_id] = previews[0]
    else:
        node_vecs[leaf0_id] = previews[0]
        node_vecs[leaf1_id] = previews[1]
    edges[(fork_id, 0)] = leaf0_id
    edges[(fork_id, 1)] = leaf1_id

    expected_side = order ^ goal ^ int(mode == "flip")
    goal_leaf_id = leaf1_id if expected_side == 1 else leaf0_id

    return MemoryWorld(
        seed=seed,
        delay=d1 + d2,
        order=order,
        goal=goal,
        mode=mode,
        root_id=start_id,
        fork_id=fork_id,
        goal_vec=goal_vec,
        goal_leaf_id=goal_leaf_id,
        node_vecs=node_vecs,
        edges=edges,
        w_vec_to_node=w_vec_to_node,
        memory=memory,
        budget=16,
    )


def _mock_params() -> Dict[str, jnp.ndarray]:
    return {
        key: jnp.zeros(shape, dtype=jnp.float32)
        for key, shape in read_action.PARAM_SHAPES.items()
    }


def test_scripts_and_pooled_fork_correctness() -> None:
    seed = 1402
    for variant in SCRIPT_VARIANTS:
        script = RevisionScript(variant)
        records = []
        for d1, d2 in ALL_DELAY_PAIRS:
            for order in (0, 1):
                for goal in (0, 1):
                    for mode in MODES:
                        world = _mock_revision_world(seed, d1, d2, order, goal, mode)
                        env = MemoryEnv(world)
                        script.reset()
                        records.append(
                            _run_episode(
                                env,
                                policy_name=variant,
                                seed=seed,
                                d1=d1,
                                d2=d2,
                                order=order,
                                goal=goal,
                                mode=mode,
                                choose_action=script.act,
                            )
                        )
        stats = _evaluate_policy_pair_stats(
            records, seeds=(seed,), delay_pairs=ALL_DELAY_PAIRS
        )
        if variant == "script":
            for pk, pstat in stats.items():
                assert pstat["passed_groups"] == 1, f"script failed on {pk}: {pstat}"
                assert pstat["unsupported"] == 0
                assert pstat["erroneous_reads"] == 0
                assert pstat["missed_required_read"] == 0
                assert pstat["wrong_fork_choices_after_valid_reply"] == 0
                assert pstat["failed_abstentions"] == 0
        else:
            acc = _pooled_fork_correctness(records)
            assert acc == pytest.approx(0.5), f"{variant} got {acc}"


def test_run_evaluation_outputs_and_gate_failures(tmp_path: Path) -> None:
    out_dir = tmp_path / "eval_out"
    fits = {2501: _mock_params()}
    summary = run_evaluation(
        fits,
        out_dir,
        seeds=(1402,),
        delay_pairs=ALL_DELAY_PAIRS,
        make_world_fn=_mock_revision_world,
        min_groups_per_pair=1,
    )

    assert summary["fingerprints"]["unchanged"] is True
    assert summary["gate_passed"] is False
    assert any(f.startswith("fit_2501:") for f in summary["gate_failures"])
    assert summary["pooled_fork_correctness"]["keep_initial"] == pytest.approx(0.5)
    assert summary["pooled_fork_correctness"]["reply_only"] == pytest.approx(0.5)

    traces_path = out_dir / "traces.jsonl"
    summary_path = out_dir / "summary.json"
    assert traces_path.exists()
    assert summary_path.exists()

    lines = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    expected_count = (1 + len(SCRIPT_VARIANTS)) * len(ALL_DELAY_PAIRS) * CASES_PER_GROUP
    assert len(lines) == expected_count

    keys = {
        (r["policy"], r["seed"], r["d1"], r["d2"], r["order"], r["goal"], r["mode"])
        for r in lines
    }
    assert len(keys) == expected_count

    required_fields = {
        "policy",
        "seed",
        "d1",
        "d2",
        "order",
        "goal",
        "mode",
        "actions",
        "outcomes",
        "success",
        "unsupported",
        "reads",
        "scans",
        "invalid",
        "termination",
        "at_goal",
        "fork_choice",
    }
    for rec in lines:
        assert required_fields.issubset(rec.keys())

    # Exclusive output directory check.
    with pytest.raises(FileExistsError):
        run_evaluation(
            fits,
            out_dir,
            seeds=(1402,),
            delay_pairs=((1, 1),),
            make_world_fn=_mock_revision_world,
        )


def test_missing_evidence_marks_unsupported_and_missed_read() -> None:
    world = _mock_revision_world(1402, 1, 1, 0, 0, "flip")
    env = MemoryEnv(world)
    # Blindly march forward with INSPECT_0 skipping READ at Q, then ANSWER.
    script = RevisionScript("script")
    script._available = False  # force skipping READ won't trigger abstain if we override

    def _skip_read(obs: np.ndarray) -> int:
        # Advance with INSPECT_0 until fork, then INSPECT_0, then ANSWER.
        if np.allclose(obs[:32], np.eye(32, dtype=np.float32)[0], atol=1e-4):
            return INSPECT_0
        return INSPECT_0 if env._ops_used < 6 else 4  # ANSWER

    rec = _run_episode(
        env,
        policy_name="skip_read",
        seed=1402,
        d1=1,
        d2=1,
        order=0,
        goal=0,
        mode="flip",
        choose_action=_skip_read,
    )
    assert rec["termination"] == "ANSWER"
    assert rec["unsupported"] is True
    assert rec["success"] is False
    assert rec["q_reads"] == 0


def test_dev_pipeline_and_reply_only_independence(tmp_path):
    from experiments import memory_fit, revision_eval, revision_fit

    batch = revision_fit.training_batch(seeds=(1402,))
    assert batch.observations.shape == (96, 16, 78)
    out = tmp_path / "live"
    summary = revision_eval.run_evaluation(
        {1402: memory_fit.init_memory_params(1402)}, out, seeds=(1402,)
    )
    assert all(v["passed_groups"] == 1 for v in summary["policies"]["script"].values())
    rows = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]
    assert len(rows) == 4 * 6 * 24
    for mode in ("flip", "keep"):
        assert {r["fork_choice"] for r in rows if r["policy"] == "reply_only"
                and r["mode"] == mode} == {int(mode == "flip")}
    with pytest.raises(ValueError, match="requires models"):
        revision_eval.run_evaluation({}, tmp_path / "empty", seeds=(1402,))
