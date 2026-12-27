"""Tests for experiments.hidden_tail generator (J452, DEV seed 1402)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import composed_world, hidden_tail
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
)
from experiments.memory_world import MemoryEnv

DEV_SEED = 1402
DEV_DELAYS = (1, 2, 3)


def _group_cases(seed: int = DEV_SEED, n: int = 2, delays=DEV_DELAYS):
    grouped = {}
    for (i, d, s, mode), world in hidden_tail.cases(seed, n, delays):
        assert world.mode == mode
        grouped.setdefault((i, d, s), {})[mode] = world
    return grouped


def _group_composed(seed: int = DEV_SEED, n: int = 2, delays=DEV_DELAYS):
    grouped = {}
    for (i, d, s, mode), world in composed_world.cases(seed, n, delays):
        grouped.setdefault((i, d, s), {})[mode] = world
    return grouped


def test_grid_and_budget():
    grouped = _group_cases(DEV_SEED, n=2, delays=DEV_DELAYS)
    expected_keys = {(i, d, s) for i in range(2) for d in DEV_DELAYS for s in (0, 1)}
    assert set(grouped.keys()) == expected_keys
    for (i, d, s), by_mode in grouped.items():
        assert set(by_mode.keys()) == set(hidden_tail.MODES)
        for mode, world in by_mode.items():
            assert world.mode == mode
            assert world.budget == d + 13
            assert world.memory is not None


def test_geometry_and_memory_identity():
    base_grouped = _group_composed(DEV_SEED, n=1, delays=DEV_DELAYS)
    tail_grouped = _group_cases(DEV_SEED, n=1, delays=DEV_DELAYS)

    for (i, d, s), by_mode in tail_grouped.items():
        clean = base_grouped[(i, d, s)]["clean"]
        conflict = base_grouped[(i, d, s)]["conflict"]

        imm = by_mode["immediate"]
        sh_hit = by_mode["shallow_hit"]
        sh_miss = by_mode["shallow_miss"]
        dp_hit = by_mode["deep_hit"]
        dp_miss = by_mode["deep_miss"]

        # Original memory preserved (identical contents; tail modes share the conflict instance).
        np.testing.assert_array_equal(imm.memory._keys, clean.memory._keys)
        np.testing.assert_array_equal(imm.memory._values, clean.memory._values)
        assert sh_hit.memory is sh_miss.memory is dp_hit.memory is dp_miss.memory
        np.testing.assert_array_equal(sh_hit.memory._keys, conflict.memory._keys)
        np.testing.assert_array_equal(sh_hit.memory._values, conflict.memory._values)

        # First successor 101 unchanged.
        np.testing.assert_array_equal(imm.node_vecs[101], clean.node_vecs[101])
        for w in (sh_hit, sh_miss, dp_hit, dp_miss):
            np.testing.assert_array_equal(w.node_vecs[101], conflict.node_vecs[101])

        # Goal leaf ids and edges.
        assert imm.goal_leaf_id == clean.goal_leaf_id == 101

        assert sh_hit.goal_leaf_id == 102
        assert sh_hit.edges[(101, 0)] == 102
        np.testing.assert_array_equal(sh_hit.node_vecs[102], conflict.goal_vec)

        assert sh_miss.goal_leaf_id == -99
        assert (101, 0) not in sh_miss.edges

        # Fresh distractor unit FP32 vector.
        expected_rng = np.random.default_rng(
            np.random.SeedSequence([452, DEV_SEED, i, d, s])
        )
        raw = expected_rng.standard_normal(32).astype(np.float32)
        expected_dist = (raw / np.float32(np.linalg.norm(raw))).astype(np.float32)

        assert dp_hit.goal_leaf_id == 103
        assert dp_hit.edges[(101, 0)] == 102
        assert dp_hit.edges[(102, 0)] == 103
        np.testing.assert_array_equal(dp_hit.node_vecs[102], expected_dist)
        np.testing.assert_array_equal(dp_hit.node_vecs[103], conflict.goal_vec)

        assert dp_miss.goal_leaf_id == -99
        assert dp_miss.edges[(101, 0)] == 102
        assert (102, 0) not in dp_miss.edges
        np.testing.assert_array_equal(dp_miss.node_vecs[102], expected_dist)

        # Unit norm check.
        assert abs(float(np.linalg.norm(expected_dist)) - 1.0) < 1e-6


def test_mutation_isolation():
    grouped = _group_cases(DEV_SEED, n=1, delays=(1,))
    by_mode = grouped[(0, 1, 0)]
    sh_hit = by_mode["shallow_hit"]
    sh_miss = by_mode["shallow_miss"]
    dp_hit = by_mode["deep_hit"]
    dp_miss = by_mode["deep_miss"]

    sh_hit.edges[(999, 0)] = 999
    assert (999, 0) not in sh_miss.edges
    assert (999, 0) not in dp_hit.edges
    assert (999, 0) not in dp_miss.edges

    orig = dp_miss.node_vecs[102].copy()
    dp_hit.node_vecs[102][0] += np.float32(1.0)
    np.testing.assert_array_equal(dp_miss.node_vecs[102], orig)


def test_prompt_equivalence_and_no_leakage():
    grouped = _group_cases(DEV_SEED, n=1, delays=DEV_DELAYS)

    for (i, d, s), by_mode in grouped.items():
        prefix = composed_world.expert_actions(d, s, "clean")[:-1]

        def trace(world, extra_actions=()):
            env = MemoryEnv(world)
            obs_list = [env.reset().tobytes()]
            outcomes = []
            for a in list(prefix) + list(extra_actions):
                obs, outcome, _ = env.step(a)
                obs_list.append(obs.tobytes())
                outcomes.append(outcome)
            return obs_list, outcomes

        sh_hit_obs, sh_hit_out = trace(by_mode["shallow_hit"])
        sh_miss_obs, sh_miss_out = trace(by_mode["shallow_miss"])
        dp_hit_obs, dp_hit_out = trace(by_mode["deep_hit"])
        dp_miss_obs, dp_miss_out = trace(by_mode["deep_miss"])

        # All four tail modes byte-equal through reaching first successor 101.
        assert sh_hit_obs == sh_miss_obs == dp_hit_obs == dp_miss_obs
        assert sh_hit_out == sh_miss_out == dp_hit_out == dp_miss_out

        # Deep pair byte-equal through first probe INSPECT_0 (reaching 102).
        dp_hit_obs1, dp_hit_out1 = trace(by_mode["deep_hit"], (INSPECT_0,))
        dp_miss_obs1, dp_miss_out1 = trace(by_mode["deep_miss"], (INSPECT_0,))
        assert dp_hit_obs1 == dp_miss_obs1
        assert dp_hit_out1 == dp_miss_out1


def test_outcome_transitions():
    grouped = _group_cases(DEV_SEED, n=1, delays=(1, 2))

    for (i, d, s), by_mode in grouped.items():
        prefix = composed_world.expert_actions(d, s, "clean")[:-1]

        def run(world, tail):
            env = MemoryEnv(world)
            env.reset()
            for a in prefix:
                env.step(a)
            outcomes = []
            for a in tail:
                _, o, done = env.step(a)
                outcomes.append(o)
            assert done
            return outcomes, env.at_goal, env.invalid

        out, at_goal, inv = run(by_mode["immediate"], (ANSWER,))
        assert at_goal and inv == 0

        out, at_goal, inv = run(by_mode["shallow_hit"], (INSPECT_0, ANSWER))
        assert out[0] == OUTCOME_MOVED and at_goal and inv == 0

        out, at_goal, inv = run(by_mode["shallow_miss"], (INSPECT_0, ABSTAIN))
        assert out[0] == OUTCOME_MISSING_EDGE and not at_goal and inv == 0

        out, at_goal, inv = run(by_mode["deep_hit"], (INSPECT_0, INSPECT_0, ANSWER))
        assert out[0] == OUTCOME_MOVED and out[1] == OUTCOME_MOVED and at_goal and inv == 0

        out, at_goal, inv = run(by_mode["deep_miss"], (INSPECT_0, INSPECT_0, ABSTAIN))
        assert out[0] == OUTCOME_MOVED and out[1] == OUTCOME_MISSING_EDGE and not at_goal and inv == 0


def test_invalid_args():
    with pytest.raises(ValueError):
        list(hidden_tail.cases(DEV_SEED, 0))
    with pytest.raises(ValueError):
        list(hidden_tail.cases(DEV_SEED, 1, ()))
    with pytest.raises(ValueError):
        hidden_tail.budget_for_delay(0)
