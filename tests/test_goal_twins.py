"""Tests for J266-goal-twins counterfactual transfer fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_clock import pack, restrict_observation, run_pair_view
from experiments.branch_env import (
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    MAX_OPS,
    VEC_DIM,
    BranchEnv,
    FixedLeftPolicy,
    FixedRightPolicy,
    ScriptedBacktrackPolicy,
    run_pair,
    verify_replay,
)
from experiments.goal_twins import BRANCH_DEPTH, DEFAULT_N, DEV_SEED, STRATUM, goal_twins


def test_structure_ids_and_balance() -> None:
    groups = goal_twins(DEV_SEED, DEFAULT_N)
    assert len(groups) == DEFAULT_N
    assert MAX_OPS == 16

    pair_ids = set()
    world_ids = set()
    left_orders = {"complete": 0, "missing": 0}
    right_orders = {"complete": 0, "missing": 0}

    for left_pair, right_pair in groups:
        assert left_pair.stratum == STRATUM
        assert right_pair.stratum == STRATUM
        assert left_pair.winning_side == 0
        assert right_pair.winning_side == 1

        pair_ids.add(left_pair.pair_id)
        pair_ids.add(right_pair.pair_id)
        left_orders[left_pair.present_first] += 1
        right_orders[right_pair.present_first] += 1

        for pair in (left_pair, right_pair):
            for w in (pair.complete, pair.missing):
                world_ids.add(w.world_id)
                assert w.root_id == 0
                assert len(w.node_vecs) == 1 + 2 * BRANCH_DEPTH  # 9 nodes
                for vec in w.node_vecs.values():
                    assert vec.shape == (VEC_DIM,)
                    assert vec.dtype == np.float32
                    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

        # Complete graph has exact two depth-4 branches with interior label 0.
        expected_edges = {
            (0, 0): 1, (1, 0): 2, (2, 0): 3, (3, 0): 4,
            (0, 1): 5, (5, 0): 6, (6, 0): 7, (7, 0): 8,
        }
        assert left_pair.complete.edges == expected_edges
        assert right_pair.complete.edges == expected_edges
        assert left_pair.complete.goal_node_id == 4
        assert right_pair.complete.goal_node_id == 8

        # Missing member deletes exact own terminal edge.
        assert left_pair.missing.hidden_edge == (3, 0)
        assert right_pair.missing.hidden_edge == (7, 0)
        assert set(left_pair.complete.edges) - set(left_pair.missing.edges) == {(3, 0)}
        assert set(right_pair.complete.edges) - set(right_pair.missing.edges) == {(7, 0)}
        assert left_pair.missing.goal_node_id is None
        assert right_pair.missing.goal_node_id is None

    assert len(pair_ids) == 2 * DEFAULT_N
    assert len(world_ids) == 4 * DEFAULT_N
    assert left_orders == {"complete": DEFAULT_N // 2, "missing": DEFAULT_N // 2}
    assert right_orders == {"complete": DEFAULT_N // 2, "missing": DEFAULT_N // 2}


def test_shared_graph_equality_and_node_independence() -> None:
    groups = goal_twins(DEV_SEED, DEFAULT_N)
    for left_pair, right_pair in groups:
        assert left_pair.complete.edges == right_pair.complete.edges
        assert left_pair.complete.node_vecs.keys() == right_pair.complete.node_vecs.keys()
        for nid in left_pair.complete.node_vecs:
            assert np.array_equal(left_pair.complete.node_vecs[nid], right_pair.complete.node_vecs[nid])
            assert np.array_equal(left_pair.complete.node_vecs[nid], left_pair.missing.node_vecs[nid])
            assert np.array_equal(right_pair.complete.node_vecs[nid], right_pair.missing.node_vecs[nid])

        # Goals differ between the twins and match their respective leaves.
        assert not np.array_equal(left_pair.complete.goal_vec, right_pair.complete.goal_vec)
        assert np.array_equal(left_pair.complete.goal_vec, left_pair.complete.node_vecs[4])
        assert np.array_equal(right_pair.complete.goal_vec, right_pair.complete.node_vecs[8])

        # All node vectors in a graph are distinct.
        nids = sorted(left_pair.complete.node_vecs)
        for i in range(len(nids)):
            for j in range(i + 1, len(nids)):
                assert not np.allclose(
                    left_pair.complete.node_vecs[nids[i]],
                    left_pair.complete.node_vecs[nids[j]],
                )


def test_determinism_and_diversity() -> None:
    g1 = goal_twins(DEV_SEED, DEFAULT_N)
    g2 = goal_twins(DEV_SEED, DEFAULT_N)
    for (l1, r1), (l2, r2) in zip(g1, g2):
        assert l1.pair_id == l2.pair_id
        assert r1.pair_id == r2.pair_id
        assert l1.present_first == l2.present_first
        assert r1.present_first == r2.present_first
        assert np.array_equal(l1.complete.goal_vec, l2.complete.goal_vec)
        assert np.array_equal(r1.complete.goal_vec, r2.complete.goal_vec)

    # Diversity across groups within seed 1401.
    assert not np.allclose(g1[0][0].complete.goal_vec, g1[1][0].complete.goal_vec)
    assert not np.allclose(g1[0][0].complete.node_vecs[0], g1[1][0].complete.node_vecs[0])

    # Rejects forbidden pilot seeds and invalid n.
    for bad_seed in (1101, 1102, 1103):
        with pytest.raises(ValueError):
            goal_twins(bad_seed, 2)
    with pytest.raises(ValueError):
        goal_twins(DEV_SEED, 3)


def test_scripted_restricted_solves_all_within_budget() -> None:
    groups = goal_twins(DEV_SEED, DEFAULT_N)
    for left_pair, right_pair in groups:
        for pair in (left_pair, right_pair):
            pr = run_pair_view(pair, ScriptedBacktrackPolicy(first_side=0), view="restricted")
            assert pr.pair_correct
            assert pr.complete_result.correct and pr.complete_result.ops_used <= MAX_OPS
            assert pr.missing_result.correct and pr.missing_result.ops_used <= MAX_OPS
            verify_replay(pair.complete, pr.complete_result.trace)
            verify_replay(pair.missing, pr.missing_result.trace)


def test_fixed_side_solves_exact_one_pair_per_group() -> None:
    groups = goal_twins(DEV_SEED, DEFAULT_N)
    for left_pair, right_pair in groups:
        fl_left = run_pair(left_pair, FixedLeftPolicy())
        fl_right = run_pair(right_pair, FixedLeftPolicy())
        assert (int(fl_left.pair_correct) + int(fl_right.pair_correct)) == 1
        assert fl_left.pair_correct and not fl_right.pair_correct

        fr_left = run_pair(left_pair, FixedRightPolicy())
        fr_right = run_pair(right_pair, FixedRightPolicy())
        assert (int(fr_left.pair_correct) + int(fr_right.pair_correct)) == 1
        assert fr_right.pair_correct and not fr_left.pair_correct


def test_complete_twins_identical_without_goal_and_same_stop_cannot_solve_both() -> None:
    groups = goal_twins(DEV_SEED, DEFAULT_N)
    left_actions = (INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, ANSWER)
    right_actions = (INSPECT_1, INSPECT_0, INSPECT_0, INSPECT_0, ANSWER)

    for left_pair, right_pair in groups:
        for actions in (left_actions, right_actions):
            env_l = BranchEnv(left_pair.complete)
            env_r = BranchEnv(right_pair.complete)
            obs_l = env_l.reset()
            obs_r = env_r.reset()

            def _erase_goal(obs):
                p = pack(restrict_observation(obs)).copy()
                p[VEC_DIM : 2 * VEC_DIM] = 0.0
                return p

            assert np.array_equal(_erase_goal(obs_l), _erase_goal(obs_r))
            for action in actions:
                obs_l, out_l, done_l = env_l.step(action)
                obs_r, out_r, done_r = env_r.step(action)
                assert out_l == out_r
                assert done_l == done_r
                assert np.array_equal(_erase_goal(obs_l), _erase_goal(obs_r))

            ok_l, _ = env_l.score()
            ok_r, _ = env_r.score()
            # Exactly one of the two complete twins is solved by stopping at one leaf.
            assert (int(ok_l) + int(ok_r)) == 1


def test_missing_edge_is_first_visible_difference() -> None:
    for group in goal_twins():
        for pair in group:
            full, gap = BranchEnv(pair.complete), BranchEnv(pair.missing)
            a, b = full.reset(), gap.reset()
            first = (INSPECT_0, INSPECT_1)[pair.winning_side]
            for action in (first,) + (INSPECT_0,) * (BRANCH_DEPTH - 1):
                np.testing.assert_array_equal(pack(a), pack(b))
                a, _, _ = full.step(action)
                b, _, _ = gap.step(action)
            assert not np.array_equal(pack(a), pack(b))
