"""Unit tests for experiments.revisit_run (J476-revisit-run) using DEV fixtures."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import composed_world, hidden_tail, revisit_run
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    RETURN,
    SAVE,
    VEC_DIM,
)
from experiments.memory_world import MemoryEnv, MemoryWorld
from jepa_play.read_action import READ


def _build_dev_cases(
    seed: int = 1402,
    n: int = 1,
    delays: Tuple[int, ...] = (1, 3, 6),
) -> List[Tuple[Tuple[int, int, int, str], MemoryWorld]]:
    """Build DEV revisit worlds from composed_world and hidden_tail."""
    composed = {
        (i, d, s, mode): w
        for (i, d, s, mode), w in composed_world.cases(seed, n, delays)
    }
    tail = {
        (i, d, s, mode): w
        for (i, d, s, mode), w in hidden_tail.cases(seed, n, delays)
    }

    out: List[Tuple[Tuple[int, int, int, str], MemoryWorld]] = []
    for i in range(n):
        for d in delays:
            for s in (0, 1):
                cw = composed[(i, d, s, "online_switch")]
                branch_miss = hidden_tail._copy_world(
                    cw,
                    mode="branch_miss",
                    delay=d,
                    goal_leaf_id=cw.goal_leaf_id,
                )
                out.append(((i, d, s, "branch_miss"), branch_miss))

                # Build branch_hit: add edge 0 from first leaf (fork edge s) to
                # new node 104 carrying goal vector, make it goal, remove
                # opposite fork edge.
                fork_node = d + 2
                first_edge = s
                opp_edge = 1 - s
                first_leaf = cw.edges[(fork_node, first_edge)]
                branch_hit = hidden_tail._copy_world(
                    cw,
                    mode="branch_hit",
                    delay=d,
                    goal_leaf_id=104,
                    extra_node_vecs={104: np.array(cw.goal_vec, copy=True)},
                    extra_edges={(first_leaf, 0): 104},
                )
                branch_hit.edges.pop((fork_node, opp_edge), None)
                out.append(((i, d, s, "branch_hit"), branch_hit))

                bh = tail[(i, d, s, "shallow_hit")]
                bm = tail[(i, d, s, "shallow_miss")]
                out.append(
                    (
                        (i, d, s, "bridge_hit"),
                        hidden_tail._copy_world(
                            bh,
                            mode="bridge_hit",
                            delay=d,
                            goal_leaf_id=bh.goal_leaf_id,
                        ),
                    )
                )
                out.append(
                    (
                        (i, d, s, "bridge_miss"),
                        hidden_tail._copy_world(
                            bm,
                            mode="bridge_miss",
                            delay=d,
                            goal_leaf_id=bm.goal_leaf_id,
                        ),
                    )
                )
    return out


def _expected_route(d: int, s: int, mode: str) -> List[int]:
    prefix = [INSPECT_0] * (d + 2) + [SAVE, 1 + s, INSPECT_0]
    if mode == "branch_hit":
        return prefix + [ANSWER]
    if mode == "branch_miss":
        return prefix + [RETURN, 2 - s, ANSWER]
    if mode == "bridge_hit":
        return prefix + [RETURN, 2 - s, READ, INSPECT_0, INSPECT_0, ANSWER]
    if mode == "bridge_miss":
        return prefix + [RETURN, 2 - s, READ, INSPECT_0, INSPECT_0, ABSTAIN]
    raise ValueError(f"Unknown mode: {mode}")


def _state_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


def test_explore_script_exact_routes_all_modes() -> None:
    cases = _build_dev_cases(seed=1402, n=1, delays=(1, 3, 6))
    assert len(cases) == 24

    for (i, d, s, mode), world in cases:
        row = revisit_run.run_script_episode(
            variant="explore",
            key=(i, d, s, mode),
            world=world,
        )
        assert row["policy"] == "script"
        assert row["variant"] == "explore"
        assert row["states"] == []
        assert row["invalid"] == 0
        assert row["actions"] == _expected_route(d, s, mode)
        if mode in ("branch_hit", "branch_miss", "bridge_hit"):
            assert row["at_goal"] is True
        else:
            assert row["at_goal"] is False


def test_run_eval_writes_exact_schema_and_hashes(tmp_path) -> None:
    cases = _build_dev_cases(seed=1402, n=1, delays=(1,))
    h0 = np.array([0.25, -0.5, 1.0], dtype=np.float32)
    policies: Dict[str, Dict[str, Any]] = {
        "rotated_2901": {"h0": jnp.asarray(h0)},
    }

    def fake_step_fn(params, obs, state):
        # Always ABSTAIN so episode ends in 1 step, updating state deterministically.
        return SimpleNamespace(action=jnp.asarray(ABSTAIN), state=state + 1.0)

    out_path = tmp_path / "out.jsonl"
    count = revisit_run.run_eval(
        policies,
        out_path,
        seed=1402,
        n=1,
        delays=(1,),
        cases_fn=lambda seed, n, delays: cases,
        step_fn=fake_step_fn,
    )
    assert count == (len(policies) + 2) * len(cases)

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == count

    expected_keys = {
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
        "states",
    }
    expected_h0_hash = _state_hash(h0)
    for row in rows:
        assert set(row.keys()) == expected_keys
        if row["policy"] == "script":
            assert row["variant"] in ("explore", "probe")
            assert row["states"] == []
        else:
            assert row["variant"] == "feedback"
            assert len(row["states"]) == len(row["actions"])
            assert row["states"][0] == expected_h0_hash
            assert len(row["states"][0]) == 64

    with pytest.raises(FileExistsError):
        revisit_run.run_eval(
            policies,
            out_path,
            seed=1402,
            n=1,
            delays=(1,),
            cases_fn=lambda seed, n, delays: cases,
            step_fn=fake_step_fn,
        )


def test_bridge_miss_matched_obs_byte_equality() -> None:
    cases = _build_dev_cases(seed=1402, n=1, delays=(1, 3, 6))
    for (i, d, s, mode), world in cases:
        if mode != "bridge_miss":
            continue
        env = MemoryEnv(world)
        obs = env.reset()
        route = _expected_route(d, s, mode)
        obs_by_t = {0: np.asarray(obs, dtype=np.float32).tobytes()}
        for t, action in enumerate(route, start=1):
            obs, _outcome, _done = env.step(action)
            obs_by_t[t] = np.asarray(obs, dtype=np.float32).tobytes()
        assert obs_by_t[d + 5] == obs_by_t[d + 10]


def test_main_cli_uses_persistence_fit_and_run_eval(tmp_path, monkeypatch) -> None:
    called: Dict[str, Any] = {}

    class FakePersistenceFit:
        @staticmethod
        def load_all(root):
            called["root"] = root
            return {"rotated_2901": {"h0": jnp.zeros((VEC_DIM,), dtype=jnp.float32)}}

    monkeypatch.setattr(revisit_run, "_get_persistence_fit", lambda: FakePersistenceFit)

    def fake_run_eval(policies, out_path):
        called["policies"] = list(policies.keys())
        called["out_path"] = out_path
        return 1920

    monkeypatch.setattr(revisit_run, "run_eval", fake_run_eval)

    out_file = tmp_path / "res.jsonl"
    rc = revisit_run.main(["--root", str(tmp_path), "--out", str(out_file)])
    assert rc == 0
    assert called["root"] == tmp_path
    assert called["policies"] == ["rotated_2901"]
    assert called["out_path"] == out_file


def test_model_sees_previous_inspection():
    from experiments import revisit_world
    key, world = next(iter(revisit_world.cases(1402, 1, (1,))))
    seen = []

    def step(params, obs, state):
        seen.append(tuple(np.asarray(obs)[66:68]))
        return SimpleNamespace(action=1 if len(seen) == 1 else ABSTAIN, state=state)

    revisit_run.run_model_episode(policy_name="dev", variant="feedback", key=key,
                                  world=world, params={"h0": np.zeros(32, np.float32)}, step_fn=step)
    assert seen == [(0, 0), (1, 0)]
