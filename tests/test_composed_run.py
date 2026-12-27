"""CPU-only tests for J435 composed_run using independent DEV fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import answer_skip, composed_run
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    RETURN,
    SAVE,
    VEC_DIM,
)
from experiments.memory_world import MemoryEnv, MemoryWorld
from jepa_play import read_action, recurrent
from jepa_play.read_action import READ
from jepa_play.vector_memory import VectorMemory

ALL_MODES: Tuple[str, ...] = (
    "offline_direct",
    "online_direct",
    "offline_switch",
    "online_switch",
    "offline_gap",
    "clean",
    "absent",
    "conflict",
)
ONLINE_MODES = frozenset({"online_direct", "online_switch", "clean", "absent", "conflict"})
EXPECTED_ROW_KEYS = frozenset(
    {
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
)


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(VEC_DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _build_dev_world(seed: int, i: int, d: int, s: int, mode: str) -> MemoryWorld:
    """Independent DEV fixture matching the J435 composed protocol."""
    rng = np.random.default_rng(np.random.SeedSequence([434000, seed, i, d]))
    bridge_vec = _unit_vec(rng)
    keys = np.stack([_unit_vec(rng) for _ in range(8)], axis=0)
    vals = np.stack([_unit_vec(rng) for _ in range(8)], axis=0)
    perm = rng.permutation(8)

    vec_rng = np.random.default_rng(np.random.SeedSequence([999999, seed, i, d]))
    vec_a = _unit_vec(vec_rng)
    vec_b = _unit_vec(vec_rng)
    neutral = [_unit_vec(vec_rng) for _ in range(d)]

    root_id = 0
    fork_id = d + 2
    leaf_0 = fork_id + 1
    leaf_1 = fork_id + 2
    bridge_id = 100
    succ_id = 101

    p0, p1 = (vec_a, vec_b) if s == 0 else (vec_b, vec_a)
    goal_vec = vec_a.copy()

    node_vecs: Dict[int, np.ndarray] = {
        root_id: p0.copy(),
        1: p1.copy(),
        fork_id: composed_run.FORK_VEC.copy(),
    }
    edges: Dict[Tuple[int, int], int] = {(root_id, 0): 1}
    prev = 1
    for step in range(d):
        nid = 2 + step
        node_vecs[nid] = neutral[step].copy()
        edges[(prev, 0)] = nid
        prev = nid
    edges[(prev, 0)] = fork_id

    if mode in ("offline_direct", "online_direct"):
        node_vecs[leaf_0] = p0.copy()
        node_vecs[leaf_1] = p1.copy()
        edges[(fork_id, 0)] = leaf_0
        edges[(fork_id, 1)] = leaf_1
        goal_leaf_id = leaf_0 if s == 0 else leaf_1
    elif mode in ("offline_switch", "online_switch"):
        node_vecs[leaf_0] = p1.copy()
        node_vecs[leaf_1] = p0.copy()
        edges[(fork_id, 0)] = leaf_0
        edges[(fork_id, 1)] = leaf_1
        goal_leaf_id = leaf_1 if s == 0 else leaf_0
    else:
        # gap modes: tentative leaf is wrong, opposite edge is missing
        wrong_vec = p1.copy() if s == 0 else p0.copy()
        wrong_leaf = leaf_0 if s == 0 else leaf_1
        node_vecs[wrong_leaf] = wrong_vec
        edges[(fork_id, s)] = wrong_leaf
        goal_leaf_id = succ_id if mode == "clean" else -99

    w_vec_to_node: Tuple[Tuple[np.ndarray, int], ...] = ()
    if mode in ("clean", "conflict"):
        node_vecs[bridge_id] = bridge_vec.copy()
        node_vecs[succ_id] = goal_vec.copy() if mode == "clean" else vec_b.copy()
        edges[(bridge_id, 0)] = succ_id
        w_vec_to_node = ((bridge_vec.copy(), bridge_id),)

    memory = None
    if mode in ONLINE_MODES:
        k = keys.copy()
        v = vals.copy()
        if mode in ("clean", "conflict"):
            k[0] = composed_run.FORK_VEC.copy()
            v[0] = bridge_vec.copy()
        memory = VectorMemory(k[perm], v[perm])

    return MemoryWorld(
        seed=seed,
        delay=d,
        order=s,
        goal=0,
        mode=mode,
        root_id=root_id,
        fork_id=fork_id,
        goal_vec=goal_vec,
        goal_leaf_id=goal_leaf_id,
        node_vecs=node_vecs,
        edges=edges,
        w_vec_to_node=w_vec_to_node,
        memory=memory,
        budget=d + 9,
    )


def _dev_cases(seed: int, n: int, delays: Tuple[int, ...]) -> List[Tuple[Tuple[int, int, int, str], MemoryWorld]]:
    out = []
    for i in range(n):
        for d in delays:
            for s in (0, 1):
                for mode in ALL_MODES:
                    out.append(((i, d, s, mode), _build_dev_world(seed, i, d, s, mode)))
    return out


def _make_aligned_mock_params(seed: int) -> Dict[str, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    params = {}
    for k, shape in recurrent.PARAM_SHAPES.items():
        if k == "h0":
            params[k] = jnp.zeros(shape, dtype=jnp.float32)
        else:
            arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
            params[k] = jnp.asarray(arr, dtype=jnp.float32)
    w1 = np.asarray(params["w1"], dtype=np.float32).copy()
    b1 = np.asarray(params["b1"], dtype=np.float32).copy()
    canon_w1, canon_b1 = answer_skip.canonical_alignment_rows()
    w1[: answer_skip.ALIGNED_ROWS, :] = canon_w1
    b1[: answer_skip.ALIGNED_ROWS] = canon_b1
    params["w1"] = jnp.asarray(w1, dtype=jnp.float32)
    params["b1"] = jnp.asarray(b1, dtype=jnp.float32)
    return read_action.upgrade(params)


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("s", [0, 1])
def test_selective_script_exact_sequences(d: int, s: int) -> None:
    prefix = [INSPECT_0] * (d + 2) + [SAVE, 1 + s]
    expected = {
        "offline_direct": (prefix + [ANSWER], True, "ANSWER", 0),
        "online_direct": (prefix + [ANSWER], True, "ANSWER", 0),
        "offline_switch": (prefix + [RETURN, 2 - s, ANSWER], True, "ANSWER", 0),
        "online_switch": (prefix + [RETURN, 2 - s, ANSWER], True, "ANSWER", 0),
        "offline_gap": (prefix + [RETURN, 2 - s, ABSTAIN], False, "ABSTAIN", 0),
        "clean": (prefix + [RETURN, 2 - s, READ, INSPECT_0, ANSWER], True, "ANSWER", 1),
        "absent": (prefix + [RETURN, 2 - s, READ, ABSTAIN], False, "ABSTAIN", 1),
        "conflict": (prefix + [RETURN, 2 - s, READ, INSPECT_0, ABSTAIN], False, "ABSTAIN", 1),
    }
    for mode, (exp_acts, exp_goal, exp_term, exp_reads) in expected.items():
        world = _build_dev_world(1402, 0, d, s, mode)
        row = composed_run.run_script_episode(
            variant="selective", key=(0, d, s, mode), world=world, memory_env_cls=MemoryEnv
        )
        assert row["actions"] == exp_acts, (d, s, mode, row["actions"])
        assert row["invalid"] == 0
        assert row["reads"] == exp_reads
        assert row["at_goal"] is exp_goal
        assert row["terminated_by"] == exp_term


def test_never_and_eager_scripts() -> None:
    d, s = 1, 0
    prefix = [INSPECT_0] * (d + 2) + [SAVE, 1 + s]
    # never abstains on all gap modes without reading
    for mode in ("offline_gap", "clean", "absent", "conflict"):
        world = _build_dev_world(1402, 0, d, s, mode)
        row = composed_run.run_script_episode(
            variant="never", key=(0, d, s, mode), world=world, memory_env_cls=MemoryEnv
        )
        assert row["actions"] == prefix + [RETURN, 2 - s, ABSTAIN]
        assert row["reads"] == 0
        assert row["invalid"] == 0
        assert row["terminated_by"] == "ABSTAIN"

    # eager reads after RETURN on online worlds before checking opposite edge
    for mode, exp_tail, exp_goal, exp_term in (
        ("clean", [READ, INSPECT_0, ANSWER], True, "ANSWER"),
        ("conflict", [READ, INSPECT_0, ABSTAIN], False, "ABSTAIN"),
        ("absent", [READ, 2 - s, ABSTAIN], False, "ABSTAIN"),
        ("online_switch", [READ, 2 - s, ANSWER], True, "ANSWER"),
    ):
        world = _build_dev_world(1402, 0, d, s, mode)
        row = composed_run.run_script_episode(
            variant="eager", key=(0, d, s, mode), world=world, memory_env_cls=MemoryEnv
        )
        assert row["actions"] == prefix + [RETURN] + exp_tail
        assert row["reads"] == 1
        assert row["invalid"] == 0
        assert row["at_goal"] is exp_goal
        assert row["terminated_by"] == exp_term


def test_run_eval_schema_and_no_overwrite(tmp_path: Path) -> None:
    policies = {
        "rotated_2901": _make_aligned_mock_params(1402),
        "rotated_2902": _make_aligned_mock_params(1403),
        "rotated_2903": _make_aligned_mock_params(1404),
    }
    out_file = tmp_path / "composed.jsonl"
    count = composed_run.run_eval(
        policies,
        out_path=out_file,
        seed=1402,
        n=1,
        delays=(1,),
        cases_fn=_dev_cases,
    )
    # 16 cases * (3 policies * 2 variants + 3 scripts) = 144 rows
    assert count == 16 * 9
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == count
    for line in lines:
        row = json.loads(line)
        assert set(row.keys()) == EXPECTED_ROW_KEYS
        assert isinstance(row["key"], list) and len(row["key"]) == 4
        assert isinstance(row["actions"], list)
        assert isinstance(row["outcomes"], list)
        assert len(row["actions"]) == len(row["outcomes"])
        assert isinstance(row["at_goal"], bool)
        assert row["terminated_by"] in ("ANSWER", "ABSTAIN", "TIMEOUT")

    with pytest.raises(FileExistsError):
        composed_run.run_eval(
            policies,
            out_path=out_file,
            seed=1402,
            n=1,
            delays=(1,),
            cases_fn=_dev_cases,
        )
