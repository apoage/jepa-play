"""Tests for J279-preview-worlds DEV fixtures and demonstration policy."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import (
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    SAVE,
    VEC_DIM,
    BranchEnv,
)
from experiments.preview_worlds import (
    DEFAULT_DELAYS,
    DEFAULT_N,
    DEV_SEED,
    FORK_VEC,
    PreviewDemoPolicy,
    budget_for_delay,
    collect_packed_trajectory,
    preview_worlds,
    run_preview_episode,
)


def test_reproducible_order_and_validation() -> None:
    for delay in DEFAULT_DELAYS:
        q1 = preview_worlds(DEV_SEED, DEFAULT_N, delay=delay)
        q2 = preview_worlds(DEV_SEED, DEFAULT_N, delay=delay)
        assert len(q1) == DEFAULT_N
        for a, b in zip(q1, q2):
            assert a.group_id == b.group_id
            assert a.budget == delay + 4
            assert a.presentation_order == b.presentation_order
            np.testing.assert_array_equal(a.vec_a, b.vec_a)
            np.testing.assert_array_equal(a.vec_b, b.vec_b)
            for na, nb in zip(a.neutral_vecs, b.neutral_vecs):
                np.testing.assert_array_equal(na, nb)
            np.testing.assert_array_equal(a.fork_vec, FORK_VEC)
            assert a.fork_vec.shape == (VEC_DIM,)
            assert a.fork_vec.dtype == np.float32

    for bad_seed in (1101, 1102, 1103):
        with pytest.raises(ValueError):
            preview_worlds(bad_seed, 2, delay=1)
    with pytest.raises(ValueError):
        preview_worlds(DEV_SEED, 0, delay=1)
    with pytest.raises(ValueError):
        preview_worlds(DEV_SEED, 2, delay=0)


def test_both_counterfactual_axes() -> None:
    for delay in DEFAULT_DELAYS:
        for q in preview_worlds(DEV_SEED, DEFAULT_N, delay=delay):
            # Same-goal twins differ in order and winning side.
            for goal_label in ("A", "B"):
                ab, ba = q.same_goal_twins(goal_label)
                assert ab.winning_side != ba.winning_side
                np.testing.assert_array_equal(ab.goal_vec, ba.goal_vec)
                np.testing.assert_array_equal(ab.node_vecs[0], ba.node_vecs[1])
                np.testing.assert_array_equal(ab.node_vecs[1], ba.node_vecs[0])

            # Same-order twins differ in goal and winning side.
            for order in ("AB", "BA"):
                ga, gb = q.same_order_twins(order)
                assert ga.winning_side != gb.winning_side
                assert not np.array_equal(ga.goal_vec, gb.goal_vec)
                assert ga.edges == gb.edges
                for nid in ga.node_vecs:
                    np.testing.assert_array_equal(ga.node_vecs[nid], gb.node_vecs[nid])


def test_identical_packed_suffix_across_order_twins() -> None:
    for delay in DEFAULT_DELAYS:
        prefix = (INSPECT_0,) * (2 + delay)
        for q in preview_worlds(DEV_SEED, DEFAULT_N, delay=delay):
            for goal_label in ("A", "B"):
                ab, ba = q.same_goal_twins(goal_label)
                traj_ab = collect_packed_trajectory(ab, prefix, delay=delay)
                traj_ba = collect_packed_trajectory(ba, prefix, delay=delay)
                # Indices 0, 1 are preview nodes (different); 2..2+delay are neutral + fork (identical).
                assert not np.array_equal(traj_ab[0], traj_ba[0])
                assert not np.array_equal(traj_ab[1], traj_ba[1])
                for step in range(2, 3 + delay):
                    np.testing.assert_array_equal(traj_ab[step], traj_ba[step])
                # Fork vector is shared e0 across all groups and delays.
                np.testing.assert_array_equal(traj_ab[2 + delay][:VEC_DIM], FORK_VEC)


def test_demo_policy_solves_all_delays_exact_budget() -> None:
    policy = PreviewDemoPolicy()
    for delay in DEFAULT_DELAYS:
        for q in preview_worlds(DEV_SEED, DEFAULT_N, delay=delay):
            for world in q.ordered_worlds():
                res = run_preview_episode(world, policy, delay=delay, pair_id=q.group_id)
                assert res.correct
                assert not res.timeout
                assert res.ops_used == budget_for_delay(delay)


def test_wrong_branch_and_early_answer_fail() -> None:
    for delay in DEFAULT_DELAYS:
        q = preview_worlds(DEV_SEED, 1, delay=delay)[0]
        world = q.worlds[("AB", "A")]  # winning_side == 0
        # Wrong branch at fork fails.
        env = BranchEnv(world, max_ops=budget_for_delay(delay))
        env.reset()
        for a in (INSPECT_0,) * (2 + delay) + (INSPECT_1, ANSWER):
            env.step(a)
        ok, _ = env.score()
        assert not ok

        # Early answer at preview, delay, or fork fails even though vector matches goal at preview 0.
        for stop_after in range(0, 3 + delay):
            env = BranchEnv(world, max_ops=budget_for_delay(delay))
            env.reset()
            for _ in range(stop_after):
                env.step(INSPECT_0)
            env.step(ANSWER)
            ok, _ = env.score()
            assert not ok


def test_inserting_wait_times_out() -> None:
    for delay in DEFAULT_DELAYS:
        q = preview_worlds(DEV_SEED, 1, delay=delay)[0]
        world = q.worlds[("AB", "A")]
        env = BranchEnv(world, max_ops=budget_for_delay(delay))
        env.reset()
        # Inserting a single SAVE consumes 1 op from the zero-slack budget.
        actions = (SAVE,) + (INSPECT_0,) * (2 + delay) + (INSPECT_0, ANSWER)
        done = False
        for a in actions:
            _obs, _out, done = env.step(a)
            if done:
                break
        assert done
        ok, _ = env.score()
        assert not ok
        assert env._terminated_by == "TIMEOUT"


def test_fixed_side_wins_half_and_zero_paired() -> None:
    for delay in DEFAULT_DELAYS:
        quartets = preview_worlds(DEV_SEED, DEFAULT_N, delay=delay)
        for side in (0, 1):
            policy = PreviewDemoPolicy(fixed_side=side)
            total = 0
            wins = 0
            paired_wins = 0
            for q in quartets:
                for goal_label in ("A", "B"):
                    ab, ba = q.same_goal_twins(goal_label)
                    r_ab = run_preview_episode(ab, policy, delay=delay, pair_id=q.group_id)
                    r_ba = run_preview_episode(ba, policy, delay=delay, pair_id=q.group_id)
                    total += 2
                    wins += int(r_ab.correct) + int(r_ba.correct)
                    if r_ab.correct and r_ba.correct:
                        paired_wins += 1
            assert wins * 2 == total
            assert paired_wins == 0


def test_reset_memory_at_fork_cannot_solve_both_twins() -> None:
    policy = PreviewDemoPolicy(reset_at_fork=True)
    for delay in DEFAULT_DELAYS:
        for q in preview_worlds(DEV_SEED, DEFAULT_N, delay=delay):
            for goal_label in ("A", "B"):
                ab, ba = q.same_goal_twins(goal_label)
                r_ab = run_preview_episode(ab, policy, delay=delay, pair_id=q.group_id)
                r_ba = run_preview_episode(ba, policy, delay=delay, pair_id=q.group_id)
                assert (int(r_ab.correct) + int(r_ba.correct)) == 1


def test_world_ids_are_unique_opaque_hex():
    ids = [w.world_id for q in preview_worlds() for w in q.ordered_worlds()]
    assert len(set(ids)) == 16
    assert all(len(bytes.fromhex(wid)) == 16 for wid in ids)
