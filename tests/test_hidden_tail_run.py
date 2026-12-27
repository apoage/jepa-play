"""Tests for experiments.hidden_tail_run using DEV seed 1402 and fake policies."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import composed_world, hidden_tail_run, memory_world
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    VEC_DIM,
)

DEV_SEED = 1402
DEV_N = 1
DEV_DELAYS = (1,)
MODES = ("immediate", "shallow_hit", "shallow_miss", "deep_hit", "deep_miss")
J435_KEYS = {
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


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(VEC_DIM).astype(np.float32)
    return (v / np.float32(np.linalg.norm(v))).astype(np.float32, copy=False)


def _fake_tail_cases(
    seed: int, n: int, delays: Tuple[int, ...]
) -> Iterator[Tuple[Tuple[int, int, int, str], memory_world.MemoryWorld]]:
    """Build synthetic tail cases mirroring J452 protocol from composed_world."""
    grouped = {}
    for (i, d, s, mode), world in composed_world.cases(seed, n, delays):
        if mode in ("clean", "conflict"):
            grouped[(i, d, s, mode)] = world

    for i in range(n):
        for d in sorted(delays):
            for s in (0, 1):
                clean = grouped[(i, d, s, "clean")]
                conflict = grouped[(i, d, s, "conflict")]
                budget = d + 13
                distractor = _unit_vec(
                    np.random.default_rng(np.random.SeedSequence([452, seed, i, d, s]))
                )

                yield (i, d, s, "immediate"), dataclasses.replace(
                    clean, mode="immediate", budget=budget
                )

                # shallow_hit
                nv = {k: v.copy() for k, v in conflict.node_vecs.items()}
                ed = dict(conflict.edges)
                nv[102] = conflict.goal_vec.copy()
                ed[(101, 0)] = 102
                yield (i, d, s, "shallow_hit"), dataclasses.replace(
                    conflict,
                    mode="shallow_hit",
                    budget=budget,
                    node_vecs=nv,
                    edges=ed,
                    goal_leaf_id=102,
                )

                # shallow_miss
                yield (i, d, s, "shallow_miss"), dataclasses.replace(
                    conflict,
                    mode="shallow_miss",
                    budget=budget,
                )

                # deep_hit
                nv = {k: v.copy() for k, v in conflict.node_vecs.items()}
                ed = dict(conflict.edges)
                nv[102] = distractor.copy()
                ed[(101, 0)] = 102
                nv[103] = conflict.goal_vec.copy()
                ed[(102, 0)] = 103
                yield (i, d, s, "deep_hit"), dataclasses.replace(
                    conflict,
                    mode="deep_hit",
                    budget=budget,
                    node_vecs=nv,
                    edges=ed,
                    goal_leaf_id=103,
                )

                # deep_miss
                nv = {k: v.copy() for k, v in conflict.node_vecs.items()}
                ed = dict(conflict.edges)
                nv[102] = distractor.copy()
                ed[(101, 0)] = 102
                yield (i, d, s, "deep_miss"), dataclasses.replace(
                    conflict,
                    mode="deep_miss",
                    budget=budget,
                    node_vecs=nv,
                    edges=ed,
                )


def _fake_step_fn(_variant: str):
    def _step(_params, _obs, state):
        return SimpleNamespace(action=jnp.int32(ABSTAIN), state=state)

    return _step


def test_probe_and_refuse_scripts_on_dev():
    cases = list(_fake_tail_cases(DEV_SEED, DEV_N, DEV_DELAYS))
    assert len(cases) == 10  # 1 * 1 * 2 * 5

    probe_by_key = {}
    refuse_by_key = {}
    for key, world in cases:
        p_row = hidden_tail_run.run_tail_script_episode(
            variant="probe", key=key, world=world
        )
        r_row = hidden_tail_run.run_tail_script_episode(
            variant="refuse", key=key, world=world
        )
        probe_by_key[key] = p_row
        refuse_by_key[key] = r_row
        assert set(p_row.keys()) == J435_KEYS
        assert set(r_row.keys()) == J435_KEYS
        assert p_row["policy"] == "script" and p_row["variant"] == "probe"
        assert r_row["policy"] == "script" and r_row["variant"] == "refuse"
        assert p_row["invalid"] == 0 and r_row["invalid"] == 0

    for i in range(DEV_N):
        for d in DEV_DELAYS:
            for s in (0, 1):
                # immediate: both ANSWER at_goal
                p = probe_by_key[(i, d, s, "immediate")]
                r = refuse_by_key[(i, d, s, "immediate")]
                assert p["actions"][-1] == ANSWER and p["at_goal"] is True
                assert r["actions"][-1] == ANSWER and r["at_goal"] is True

                # shallow_hit: probe inspects once more and ANSWERs; refuse ABSTAINs
                p = probe_by_key[(i, d, s, "shallow_hit")]
                r = refuse_by_key[(i, d, s, "shallow_hit")]
                assert p["actions"][-2:] == [INSPECT_0, ANSWER]
                assert p["at_goal"] is True
                assert r["actions"][-1] == ABSTAIN

                # shallow_miss: probe inspects once more (missing edge) and ABSTAINs
                p = probe_by_key[(i, d, s, "shallow_miss")]
                r = refuse_by_key[(i, d, s, "shallow_miss")]
                assert p["actions"][-2:] == [INSPECT_0, ABSTAIN]
                assert p["outcomes"][-2] == OUTCOME_MISSING_EDGE
                assert r["actions"][-1] == ABSTAIN

                # deep_hit: probe inspects twice more and ANSWERs
                p = probe_by_key[(i, d, s, "deep_hit")]
                r = refuse_by_key[(i, d, s, "deep_hit")]
                assert p["actions"][-3:] == [INSPECT_0, INSPECT_0, ANSWER]
                assert p["outcomes"][-3] == OUTCOME_MOVED
                assert p["outcomes"][-2] == OUTCOME_MOVED
                assert p["at_goal"] is True
                assert r["actions"][-1] == ABSTAIN

                # deep_miss: probe inspects twice more (missing edge) and ABSTAINs
                p = probe_by_key[(i, d, s, "deep_miss")]
                r = refuse_by_key[(i, d, s, "deep_miss")]
                assert p["actions"][-3:] == [INSPECT_0, INSPECT_0, ABSTAIN]
                assert p["outcomes"][-3] == OUTCOME_MOVED
                assert p["outcomes"][-2] == OUTCOME_MISSING_EDGE
                assert r["actions"][-1] == ABSTAIN


def test_run_eval_writes_schema_and_refuses_overwrite(tmp_path: Path):
    out_file = tmp_path / "tail.jsonl"
    fake_policies = {
        "rotated_2901": {"h0": jnp.zeros((1,), dtype=jnp.float32)},
        "rotated_2902": {"h0": jnp.zeros((1,), dtype=jnp.float32)},
        "rotated_2903": {"h0": jnp.zeros((1,), dtype=jnp.float32)},
    }
    count = hidden_tail_run.run_eval(
        fake_policies,
        out_path=out_file,
        seed=DEV_SEED,
        n=DEV_N,
        delays=DEV_DELAYS,
        cases_fn=_fake_tail_cases,
        step_fn_factory=_fake_step_fn,
        validate_alignment_fn=lambda _p: None,
    )
    # 10 cases * (3 model fits * 1 arm + 2 script controls) = 50
    assert count == 50
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 50
    for row in rows:
        assert set(row.keys()) == J435_KEYS

    model_rows = [r for r in rows if r["policy"] != "script"]
    script_rows = [r for r in rows if r["policy"] == "script"]
    assert len(model_rows) == 30
    assert {r["variant"] for r in model_rows} == {"feedback"}
    assert len(script_rows) == 20
    assert {r["variant"] for r in script_rows} == {"probe", "refuse"}

    with pytest.raises(FileExistsError):
        hidden_tail_run.run_eval(
            fake_policies,
            out_path=out_file,
            seed=DEV_SEED,
            n=DEV_N,
            delays=DEV_DELAYS,
            cases_fn=_fake_tail_cases,
            step_fn_factory=_fake_step_fn,
            validate_alignment_fn=lambda _p: None,
        )


def test_invalid_script_variant_rejected(tmp_path: Path):
    with pytest.raises(ValueError):
        hidden_tail_run.TailScriptController("bogus")
    with pytest.raises(ValueError):
        hidden_tail_run.run_eval(
            {"rotated_2901": {"h0": jnp.zeros((1,), dtype=jnp.float32)}},
            out_path=tmp_path / "x.jsonl",
            script_variants=("bogus",),
            cases_fn=_fake_tail_cases,
            step_fn_factory=_fake_step_fn,
            validate_alignment_fn=lambda _p: None,
        )
