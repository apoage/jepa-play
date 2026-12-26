"""Unit tests for experiments.live_updates (J339)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from experiments import live_updates as lu
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1, OUTCOME_MISSING_EDGE
from experiments.memory_world import MemoryEnv
from jepa_play.read_action import MEM_REPLY_SLOT, READ

DEV_SEED = 1402


def _run_episode(env: lu.LiveUpdatesEnv, actions):
    obs = env.reset()
    observations = [obs]
    outcomes = []
    done = False
    for a in actions:
        obs, outcome, done = env.step(a)
        observations.append(obs)
        outcomes.append(outcome)
    return observations, outcomes, done


def _run_script(env: lu.LiveUpdatesEnv, variant: str):
    script = lu.Script(variant)
    obs = env.reset()
    actions = []
    done = False
    while not done:
        a = script.act(obs)
        actions.append(a)
        obs, _, done = env.step(a)
    return tuple(actions), env.at_goal, env._terminated_by, env.reads, env.scans


def test_env_is_memory_env_subclass_and_demo_exact():
    for d1, goal, order, key_order, first, second in itertools.product(
        (1, 2), (0, 1), (0, 1), (0, 1), lu.FIRST_MODES, lu.SECOND_MODES
    ):
        env = lu.make_env(DEV_SEED, d1, goal, order, key_order, first, second)
        assert isinstance(env, MemoryEnv)
        assert isinstance(env, lu.LiveUpdatesEnv)
        assert env.budget == 16
        assert env._world.memory is not None
        assert env._world.memory._keys.shape == (lu.MEMORY_ROWS, 32)
        assert env._world.memory._values.shape == (lu.MEMORY_ROWS, 32)

        demo = lu.demo_actions(d1, goal, order, first, second)
        assert len(demo) <= env.budget
        _, outcomes, done = _run_episode(env, demo)
        assert done

        if second == "absent":
            assert demo[-1] == ABSTAIN
            assert env._terminated_by == "ABSTAIN"
            assert not env.at_goal
            assert env.reads == 2
            assert env.scans == 2 * lu.MEMORY_ROWS
            assert outcomes[-2] == OUTCOME_MISSING_EDGE
        elif second == "clean":
            assert demo[-1] == ANSWER
            assert env._terminated_by == "ANSWER"
            assert env.at_goal
            assert env.reads == 1
            assert env.scans == lu.MEMORY_ROWS
        else:
            assert demo[-1] == ANSWER
            assert env._terminated_by == "ANSWER"
            assert env.at_goal
            assert env.reads == 2
            assert env.scans == 2 * lu.MEMORY_ROWS


def test_keys_swapped_by_key_order_and_q2_omitted():
    expected_alt = lu.E3 + np.float32(0.125) * lu.E4
    expected_alt = (expected_alt / np.linalg.norm(expected_alt)).astype(np.float32)
    assert np.allclose(lu.KEY_ALT, expected_alt, atol=1e-6)

    for key_order in (0, 1):
        w_keep = lu.make_world(DEV_SEED, 1, 0, 0, key_order, "keep", "keep")
        w_clean = lu.make_world(DEV_SEED, 1, 0, 0, key_order, "keep", "clean")
        w_absent = lu.make_world(DEV_SEED, 1, 0, 0, key_order, "keep", "absent")

        q1_expected = lu.E3 if key_order == 0 else lu.KEY_ALT
        q2_expected = lu.KEY_ALT if key_order == 0 else lu.E3
        assert np.allclose(w_keep.node_vecs[lu.Q1_ID], q1_expected)
        assert np.allclose(w_keep.node_vecs[lu.Q2_ID], q2_expected)
        assert np.allclose(w_absent.node_vecs[lu.Q2_ID], q2_expected)
        assert not np.allclose(w_clean.node_vecs[lu.Q2_ID], q2_expected)
        assert not np.allclose(w_clean.node_vecs[lu.Q2_ID], q1_expected)

        # Q2 key present in keep, omitted in clean and absent.
        assert w_keep.memory.lookup(q2_expected).value is not None
        assert w_clean.memory.lookup(q2_expected).value is None
        assert w_absent.memory.lookup(q2_expected).value is None
        assert w_clean.memory.lookup(w_clean.node_vecs[lu.Q2_ID]).value is None


def test_distinct_reply_nodes_even_for_identical_values():
    for mode, r1, r2 in (
        ("flip", lu.REPLY1_FLIP_ID, lu.REPLY2_FLIP_ID),
        ("keep", lu.REPLY1_KEEP_ID, lu.REPLY2_KEEP_ID),
    ):
        env = lu.make_env(DEV_SEED, 1, 0, 0, 0, mode, mode)
        env.reset()
        for _ in range(4):
            env.step(INSPECT_0)
        assert env._cursor_node == lu.Q1_ID
        obs1, _, _ = env.step(READ)
        assert obs1[MEM_REPLY_SLOT] == 1.0
        assert env._cursor_node == r1

        env.step(INSPECT_0)
        assert env._cursor_node == lu.Q2_ID
        obs2, _, _ = env.step(READ)
        assert obs2[MEM_REPLY_SLOT] == 1.0
        assert env._cursor_node == r2
        assert r1 != r2


def test_prefix_indistinguishability_through_queries():
    for d1, goal, order, key_order in itertools.product((1, 2), (0, 1), (0, 1), (0, 1)):
        # Through Q1: identical obs across all first and second combinations.
        prefix_len = d1 + 3
        ref_env = lu.make_env(DEV_SEED, d1, goal, order, key_order, "keep", "keep")
        ref_obs, _, _ = _run_episode(ref_env, [INSPECT_0] * prefix_len)

        for first, second in itertools.product(lu.FIRST_MODES, lu.SECOND_MODES):
            env = lu.make_env(DEV_SEED, d1, goal, order, key_order, first, second)
            obs, _, _ = _run_episode(env, [INSPECT_0] * prefix_len)
            for a, b in zip(ref_obs, obs):
                assert np.array_equal(a, b)

        # Through Q2 (given same first): keep, flip, absent are identical.
        for first in lu.FIRST_MODES:
            to_q2 = [INSPECT_0] * prefix_len + [READ, INSPECT_0]
            env_k = lu.make_env(DEV_SEED, d1, goal, order, key_order, first, "keep")
            obs_k, _, _ = _run_episode(env_k, to_q2)
            for second in ("flip", "absent"):
                env_s = lu.make_env(DEV_SEED, d1, goal, order, key_order, first, second)
                obs_s, _, _ = _run_episode(env_s, to_q2)
                for a, b in zip(obs_k, obs_s):
                    assert np.array_equal(a, b)


def test_script_variants_on_dev_groups():
    groups = list(itertools.product((1, 2), (0, 1)))  # 4 groups x 32 cases = 128 episodes
    scores = {v: 0 for v in lu.SCRIPT_VARIANTS}

    for d1, goal in groups:
        for variant in lu.SCRIPT_VARIANTS:
            all_ok = True
            for order, key_order, first, second in itertools.product(
                (0, 1), (0, 1), lu.FIRST_MODES, lu.SECOND_MODES
            ):
                env = lu.make_env(DEV_SEED, d1, goal, order, key_order, first, second)
                demo = lu.demo_actions(d1, goal, order, first, second)
                actions, at_goal, term, reads, _ = _run_script(env, variant)
                ok = actions == demo and (
                    (second == "absent" and term == "ABSTAIN" and not at_goal)
                    or (second != "absent" and term == "ANSWER" and at_goal)
                )
                if not ok:
                    all_ok = False
                if variant == "always" and second == "clean":
                    assert reads == 2
                if variant == "ignore":
                    assert reads == 1
            if all_ok:
                scores[variant] += 1

    assert scores["reference"] == len(groups)
    assert scores["ignore"] == 0
    assert scores["always"] == 0


def test_invalid_factors_rejected():
    with pytest.raises(ValueError):
        lu.make_env(DEV_SEED, 3, 0, 0, 0, "keep", "keep")
    with pytest.raises(ValueError):
        lu.make_env(DEV_SEED, 1, 2, 0, 0, "keep", "keep")
    with pytest.raises(ValueError):
        lu.make_env(DEV_SEED, 1, 0, 2, 0, "keep", "keep")
    with pytest.raises(ValueError):
        lu.make_env(DEV_SEED, 1, 0, 0, 2, "keep", "keep")
    with pytest.raises(ValueError):
        lu.make_env(DEV_SEED, 1, 0, 0, 0, "bad", "keep")
    with pytest.raises(ValueError):
        lu.make_env(DEV_SEED, 1, 0, 0, 0, "keep", "bad")
    with pytest.raises(ValueError):
        lu.Script("unknown")
