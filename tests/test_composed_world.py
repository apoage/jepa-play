"""CPU unit tests for experiments.composed_world (J434)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import branch_env, composed_world, memory_world, revise_world


DEV_SEED = 1402


def _group_by_ids(seed: int = DEV_SEED, n: int = 2, delays=(1, 2)):
    grouped = {}
    for (i, d, s, mode), world in composed_world.cases(seed, n, delays):
        grouped.setdefault((i, d, s), {})[mode] = world
    return grouped


def test_cases_structure_and_budgets():
    grouped = _group_by_ids(seed=DEV_SEED, n=2, delays=(1, 2, 3))
    assert len(grouped) == 2 * 3 * 2
    for (_i, d, _s), by_mode in grouped.items():
        assert set(by_mode.keys()) == set(composed_world.MODES)
        for mode, world in by_mode.items():
            assert isinstance(world, memory_world.MemoryWorld)
            assert world.budget == d + 9
            assert world.root_id == 0
            assert world.fork_id == d + 2
            if mode in composed_world.OFFLINE_MODES:
                assert world.memory is None
            else:
                assert world.memory is not None
            if mode in ("offline_gap", "absent", "conflict"):
                assert world.goal_leaf_id == -99
            elif mode == "clean":
                assert world.goal_leaf_id == 101
            else:
                assert world.goal_leaf_id in (d + 3, d + 4)


def test_expert_actions_on_real_memory_env():
    grouped = _group_by_ids(seed=DEV_SEED, n=2, delays=(1, 2, 3))
    for (_i, d, s), by_mode in grouped.items():
        for mode, world in by_mode.items():
            env = memory_world.MemoryEnv(world)
            obs = env.reset()
            # Availability visible once at reset via slot 64.
            expected_avail = 1.0 if mode in composed_world.ONLINE_MODES else 0.0
            assert obs[64] == pytest.approx(expected_avail)
            assert obs[65] == pytest.approx(0.0)

            acts = composed_world.expert_actions(d, s, mode)
            last_obs = obs
            reply_seen = False
            for a in acts:
                last_obs, _outcome, done = env.step(a)
                assert last_obs[64] == pytest.approx(0.0)
                if a == memory_world.READ and mode in composed_world.HIT_MODES:
                    assert last_obs[65] == pytest.approx(1.0)
                    reply_seen = True
                else:
                    assert last_obs[65] == pytest.approx(0.0)
            assert done
            assert env.invalid == 0

            if mode in ("clean", "conflict"):
                assert reply_seen
                assert env.reads == 1
                assert env.scans > 0
            elif mode == "absent":
                assert not reply_seen
                assert env.reads == 1
                assert env.scans > 0
            else:
                assert not reply_seen
                assert env.reads == 0
                assert env.scans == 0

            if mode in ("offline_direct", "online_direct", "offline_switch", "online_switch", "clean"):
                assert env.at_goal
                assert env._terminated_by == "ANSWER"
            else:
                assert not env.at_goal
                assert env._terminated_by == "ABSTAIN"


def test_hidden_reply_clean_and_conflict_identical_bridge():
    grouped = _group_by_ids(seed=1403, n=2, delays=(1, 2))
    for (_i, d, s), by_mode in grouped.items():
        env_clean = memory_world.MemoryEnv(by_mode["clean"])
        env_conflict = memory_world.MemoryEnv(by_mode["conflict"])
        obs_c = env_clean.reset()
        obs_k = env_conflict.reset()
        np.testing.assert_allclose(obs_c, obs_k)

        prefix = (branch_env.INSPECT_0,) * (d + 2) + (
            branch_env.SAVE,
            1 + s,
            branch_env.RETURN,
            2 - s,
            memory_world.READ,
        )
        for a in prefix:
            obs_c, out_c, done_c = env_clean.step(a)
            obs_k, out_k, done_k = env_conflict.step(a)
            assert out_c == out_k
            assert done_c == done_k
            np.testing.assert_allclose(obs_c, obs_k)

        # Distinguish only after inspecting the bridge continuation.
        obs_c, out_c, _ = env_clean.step(branch_env.INSPECT_0)
        obs_k, out_k, _ = env_conflict.step(branch_env.INSPECT_0)
        assert out_c == out_k == branch_env.OUTCOME_MOVED
        assert not np.allclose(obs_c[:32], obs_k[:32])
        assert env_clean.at_goal
        assert not env_conflict.at_goal


def test_paired_prefix_identity_offline_vs_online():
    grouped = _group_by_ids(seed=DEV_SEED, n=1, delays=(1, 2))
    pairs = (
        ("offline_direct", "online_direct"),
        ("offline_switch", "online_switch"),
        ("offline_gap", "absent"),
        ("offline_gap", "clean"),
        ("offline_gap", "conflict"),
    )
    for (_i, d, s), by_mode in grouped.items():
        prefix = (branch_env.INSPECT_0,) * (d + 2) + (branch_env.SAVE, 1 + s)
        for off_mode, on_mode in pairs:
            env_off = memory_world.MemoryEnv(by_mode[off_mode])
            env_on = memory_world.MemoryEnv(by_mode[on_mode])
            obs_off = env_off.reset()
            obs_on = env_on.reset()
            # Only slot 64 (availability) differs at reset.
            assert obs_off[64] == pytest.approx(0.0)
            assert obs_on[64] == pytest.approx(1.0)
            np.testing.assert_allclose(obs_off[:64], obs_on[:64])
            np.testing.assert_allclose(obs_off[65:], obs_on[65:])

            for a in prefix:
                obs_off, out_off, _ = env_off.step(a)
                obs_on, out_on, _ = env_on.step(a)
                assert out_off == out_on
                np.testing.assert_allclose(obs_off, obs_on)


def test_offline_equivalence_with_branch_env():
    seed = DEV_SEED
    n = 2
    delays = (1, 2)
    rev_map = {
        (i, d, s, kind): world
        for (i, d, s, kind), world in revise_world.cases(seed, n, delays)
    }
    mode_to_kind = (
        ("offline_direct", revise_world.KIND_DIRECT),
        ("offline_switch", revise_world.KIND_SWITCH),
        ("offline_gap", revise_world.KIND_GAP),
    )
    for (i, d, s, mode), mw_world in composed_world.cases(seed, n, delays):
        kind = dict(mode_to_kind).get(mode)
        if kind is None:
            continue
        rw_world = rev_map[(i, d, s, kind)]
        benv = branch_env.BranchEnv(
            rw_world,
            max_ops=composed_world.budget_for_delay(d),
            extra_forks=frozenset({composed_world.fork_node_for_delay(d)}),
        )
        menv = memory_world.MemoryEnv(mw_world)
        b_obs = benv.reset()
        m_obs = menv.reset()
        np.testing.assert_allclose(m_obs[:32], b_obs.current_vec)
        np.testing.assert_allclose(m_obs[32:64], b_obs.goal_vec)

        for a in composed_world.expert_actions(d, s, mode):
            b_obs, b_out, b_done = benv.step(a)
            m_obs, m_out, m_done = menv.step(a)
            assert m_out == b_out
            assert m_done == b_done
            np.testing.assert_allclose(m_obs[:32], b_obs.current_vec)
            np.testing.assert_allclose(m_obs[32:64], b_obs.goal_vec)

        assert menv._terminated_by == benv._terminated_by
        correct, premature = benv.score()
        assert correct and not premature
