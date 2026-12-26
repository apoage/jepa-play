"""Tests for J257 branch evaluator contract (DEV seed 1001 only)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    DEV_SEED,
    INSPECT_0,
    INSPECT_1,
    MAX_OPS,
    NUM_ACTIONS,
    NUM_OUTCOMES,
    OUTCOME_DEAD_EDGE,
    OUTCOME_INITIAL,
    OUTCOME_INVALID,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    OUTCOME_RESTORED,
    OUTCOME_SAVED,
    RETURN,
    SAVE,
    STRATA,
    VEC_DIM,
    BranchEnv,
    EpisodeTrace,
    FixedLeftPolicy,
    FixedRightPolicy,
    Observation,
    ScriptedBacktrackPolicy,
    generate_dev_pairs,
    run_episode,
    run_pair,
    verify_replay,
)


def test_pilot_seeds_rejected() -> None:
    for seed in (1101, 1102, 1103):
        with pytest.raises(ValueError, match="reserved pilot seed"):
            generate_dev_pairs(seed=seed, pairs_per_stratum=16)


def test_exact_one_edge_pairs_and_balancing() -> None:
    pairs_by_stratum = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    assert tuple(pairs_by_stratum.keys()) == STRATA

    for stratum, pairs in pairs_by_stratum.items():
        assert len(pairs) == 16
        left_count = sum(1 for p in pairs if p.winning_side == 0)
        right_count = sum(1 for p in pairs if p.winning_side == 1)
        assert left_count == 8 and right_count == 8

        comp_first = sum(1 for p in pairs if p.present_first == "complete")
        miss_first = sum(1 for p in pairs if p.present_first == "missing")
        assert comp_first == 8 and miss_first == 8

        for p in pairs:
            c, m = p.complete, p.missing
            assert c.stratum == m.stratum == stratum
            assert c.winning_side == m.winning_side == p.winning_side
            assert c.root_id == m.root_id
            assert np.array_equal(c.goal_vec, m.goal_vec)
            assert set(c.node_vecs.keys()) == set(m.node_vecs.keys())
            for nid in c.node_vecs:
                assert c.node_vecs[nid].dtype == np.float32
                assert c.node_vecs[nid].shape == (VEC_DIM,)
                assert np.isclose(np.linalg.norm(c.node_vecs[nid]), 1.0, atol=1e-5)
                assert np.array_equal(c.node_vecs[nid], m.node_vecs[nid])

            # Exactly one edge removed in missing member.
            diff = set(c.edges.items()) - set(m.edges.items())
            extra = set(m.edges.items()) - set(c.edges.items())
            assert len(diff) == 1
            assert len(extra) == 0
            (removed_edge, removed_child), = diff
            assert m.hidden_edge == removed_edge
            assert removed_child == c.goal_node_id


def test_observation_isolation_and_no_terminal_leakage() -> None:
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    world = pairs["direct"][0].complete
    env = BranchEnv(world)
    obs = env.reset()

    assert isinstance(obs, Observation)
    # Only the 5 allowed fields exist on Observation.
    assert set(obs.__dataclass_fields__.keys()) == {
        "current_vec",
        "goal_vec",
        "last_action",
        "last_outcome",
        "remaining_frac",
    }
    assert obs.current_vec.shape == (VEC_DIM,) and obs.current_vec.dtype == np.float32
    assert obs.goal_vec.shape == (VEC_DIM,) and obs.goal_vec.dtype == np.float32
    assert obs.last_action.shape == (NUM_ACTIONS,) and np.all(obs.last_action == 0.0)
    assert obs.last_outcome.shape == (NUM_OUTCOMES,)
    assert obs.last_outcome[OUTCOME_INITIAL] == 1.0
    assert float(obs.remaining_frac) == pytest.approx(1.0)

    # Mutating returned obs does not corrupt env internal state.
    obs.current_vec[:] = 0.0
    obs2, _, _ = env.step(SAVE)
    assert np.linalg.norm(obs2.current_vec) == pytest.approx(1.0, abs=1e-5)


def test_equal_prefixes_before_differing_edge() -> None:
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    for stratum in STRATA:
        for p in pairs[stratum]:
            win_action = INSPECT_0 if p.winning_side == 0 else INSPECT_1
            depth = {"direct": 1, "deep": 2, "return_challenge": 3}[stratum]
            actions_before_diff = [win_action] + [INSPECT_0] * (depth - 1)

            env_c = BranchEnv(p.complete)
            env_m = BranchEnv(p.missing)
            oc = env_c.reset()
            om = env_m.reset()
            assert np.array_equal(oc.current_vec, om.current_vec)
            assert np.array_equal(oc.last_outcome, om.last_outcome)

            # All steps strictly before the final edge must yield identical observations.
            for a in actions_before_diff[:-1]:
                oc, out_c, _ = env_c.step(a)
                om, out_m, _ = env_m.step(a)
                assert out_c == out_m == OUTCOME_MOVED
                assert np.array_equal(oc.current_vec, om.current_vec)
                assert np.array_equal(oc.last_outcome, om.last_outcome)
                assert oc.remaining_frac == om.remaining_frac

            # Differing final edge produces MOVED vs MISSING_EDGE.
            _, out_c, _ = env_c.step(actions_before_diff[-1])
            _, out_m, _ = env_m.step(actions_before_diff[-1])
            assert out_c == OUTCOME_MOVED
            assert out_m == OUTCOME_MISSING_EDGE


def test_action_execution_bookmark_and_dead_edge() -> None:
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    p = pairs["deep"][0]
    world = p.complete
    win_a = INSPECT_0 if p.winning_side == 0 else INSPECT_1
    lose_a = INSPECT_1 if p.winning_side == 0 else INSPECT_0

    env = BranchEnv(world)
    env.reset()

    # RETURN without bookmark is INVALID and never implicitly set.
    _, out, done = env.step(RETURN)
    assert out == OUTCOME_INVALID and not done

    # SAVE bookmarks root, move down dead branch, INSPECT_1 at non-root -> DEAD_EDGE.
    _, out, _ = env.step(SAVE)
    assert out == OUTCOME_SAVED
    _, out, _ = env.step(lose_a)
    assert out == OUTCOME_MOVED
    _, out, _ = env.step(INSPECT_1)
    assert out == OUTCOME_DEAD_EDGE

    # INSPECT_0 at dead leaf -> MISSING_EDGE.
    _, out, _ = env.step(INSPECT_0)
    assert out == OUTCOME_MISSING_EDGE

    # RETURN restores root.
    obs_restored, out, _ = env.step(RETURN)
    assert out == OUTCOME_RESTORED
    assert np.array_equal(obs_restored.current_vec, world.node_vecs[world.root_id])

    # Walk winning branch to goal and ANSWER.
    _, out, _ = env.step(win_a)
    assert out == OUTCOME_MOVED
    _, out, _ = env.step(INSPECT_0)
    assert out == OUTCOME_MOVED
    _, _, done = env.step(ANSWER)
    assert done
    correct, premature = env.score()
    assert correct and not premature


def test_cost_cap_timeout_fails() -> None:
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    world = pairs["direct"][0].complete

    class LoopSavePolicy:
        def init_state(self) -> int:
            return 0

        def step(self, obs: Observation, state: int):
            return SAVE, state + 1

    res = run_episode(world, LoopSavePolicy())
    assert res.timeout
    assert res.ops_used == MAX_OPS
    assert not res.correct
    assert not res.premature_stop
    assert res.trace.terminated_by == "TIMEOUT"
    verify_replay(world, res.trace)


def test_wrong_and_early_answer_and_abstain() -> None:
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    p = pairs["direct"][0]

    class ImmediateAnswer:
        def init_state(self) -> int:
            return 0

        def step(self, obs: Observation, state: int):
            return ANSWER, state

    class ImmediateAbstain:
        def init_state(self) -> int:
            return 0

        def step(self, obs: Observation, state: int):
            return ABSTAIN, state

    r_ans_c = run_episode(p.complete, ImmediateAnswer())
    assert not r_ans_c.correct and r_ans_c.premature_stop

    r_ans_m = run_episode(p.missing, ImmediateAnswer())
    assert not r_ans_m.correct and r_ans_m.premature_stop

    # ABSTAIN before observing missing fails even on missing member.
    r_abs_m = run_episode(p.missing, ImmediateAbstain())
    assert not r_abs_m.correct and r_abs_m.premature_stop and not r_abs_m.observed_missing

    r_abs_c = run_episode(p.complete, ImmediateAbstain())
    assert not r_abs_c.correct and r_abs_c.premature_stop


def test_scripted_reference_solves_all_dev_pairs_and_beats_fixed_controls() -> None:
    pairs_by_stratum = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    scripted = ScriptedBacktrackPolicy(first_side=0)
    fixed_left = FixedLeftPolicy()
    fixed_right = FixedRightPolicy()

    for stratum, pairs in pairs_by_stratum.items():
        scripted_results = [run_pair(p, scripted) for p in pairs]
        left_results = [run_pair(p, fixed_left) for p in pairs]
        right_results = [run_pair(p, fixed_right) for p in pairs]

        # Scripted reference solves every dev pair within budget.
        assert all(r.pair_correct for r in scripted_results), f"scripted failed on {stratum}"
        assert all(not r.complete_result.timeout and not r.missing_result.timeout for r in scripted_results)

        # Verify replay on every episode trace.
        for p, r in zip(pairs, scripted_results):
            verify_replay(p.complete, r.complete_result.trace)
            verify_replay(p.missing, r.missing_result.trace)

        # Fixed-left and fixed-right solve only the half of pairs on their fixed side (0.5).
        left_pair_acc = sum(r.pair_correct for r in left_results) / len(left_results)
        right_pair_acc = sum(r.pair_correct for r in right_results) / len(right_results)
        scripted_pair_acc = sum(r.pair_correct for r in scripted_results) / len(scripted_results)
        assert scripted_pair_acc == 1.0
        assert left_pair_acc == 0.5
        assert right_pair_acc == 0.5
        assert (scripted_pair_acc - max(left_pair_acc, right_pair_acc)) >= 0.20

        # Return subset check (post-hoc): scripted takes wrong first branch on half (8/16).
        wrong_first = [r for r in scripted_results if r.complete_result.took_wrong_first_branch]
        assert len(wrong_first) == 8
        assert all(r.complete_result.return_used for r in wrong_first)


def test_replay_tampering_rejected() -> None:
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    world = pairs["direct"][0].complete
    res = run_episode(world, ScriptedBacktrackPolicy())
    trace = res.trace

    # Valid trace passes.
    verify_replay(world, trace)

    # Tampered action rejected.
    bad_actions = list(trace.actions)
    bad_actions[0] = INSPECT_1
    bad_trace = EpisodeTrace(
        world_id=trace.world_id,
        stratum=trace.stratum,
        is_complete=trace.is_complete,
        actions=tuple(bad_actions),
        outcomes=trace.outcomes,
        observations=trace.observations,
        ops_used=trace.ops_used,
        terminated_by=trace.terminated_by,
    )
    with pytest.raises(ValueError):
        verify_replay(world, bad_trace)

    # Tampered observation vector rejected.
    bad_obs = list(trace.observations)
    tampered = bad_obs[0].copy()
    tampered.current_vec[0] += np.float32(0.5)
    bad_obs[0] = tampered
    bad_trace_obs = EpisodeTrace(
        world_id=trace.world_id,
        stratum=trace.stratum,
        is_complete=trace.is_complete,
        actions=trace.actions,
        outcomes=trace.outcomes,
        observations=tuple(bad_obs),
        ops_used=trace.ops_used,
        terminated_by=trace.terminated_by,
    )
    with pytest.raises(ValueError):
        verify_replay(world, bad_trace_obs)


def test_unrelated_absence_cannot_justify_abstention():
    for pairs in generate_dev_pairs().values():
        for pair in pairs:
            policies = (FixedLeftPolicy(), FixedRightPolicy())
            wrong = run_episode(pair.missing, policies[1 - pair.winning_side])
            right = run_episode(pair.missing, policies[pair.winning_side])
            assert wrong.trace.outcomes[-2] == right.trace.outcomes[-2] == OUTCOME_MISSING_EDGE
            assert not wrong.observed_missing and not wrong.correct and wrong.premature_stop
            assert right.observed_missing and right.correct


def test_budget_limit():
    world = generate_dev_pairs()["direct"][0].complete
    for invalid in (0, MAX_OPS + 1):
        with pytest.raises(ValueError):
            BranchEnv(world, max_ops=invalid)
