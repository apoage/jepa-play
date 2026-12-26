"""Pure unit tests for J276-interior-stop (DEV seed 1401, n=2, no real weights)."""

from __future__ import annotations

import numpy as np

from experiments import branch_env as j257
from experiments import interior_stop as j276
from jepa_play import recurrent as j272


def test_dev_construction_identity_and_hidden_edges():
    groups = j276.build_interior_stop_groups(seed=j276.DEV_SEED, n=2)
    assert len(groups) == 2

    world_ids = set()
    pair_ids = set()
    for g in groups:
        # All 4 complete worlds share identical raw graph and node vectors
        ref = g.left_leaf.complete
        for pair in (g.left_leaf, g.left_interior, g.right_leaf, g.right_interior):
            assert pair.pair_id not in pair_ids
            pair_ids.add(pair.pair_id)
            assert pair.complete.world_id not in world_ids
            assert pair.missing.world_id not in world_ids
            world_ids.add(pair.complete.world_id)
            world_ids.add(pair.missing.world_id)

            assert pair.complete.edges == ref.edges
            assert pair.complete.root_id == ref.root_id
            assert set(pair.complete.node_vecs.keys()) == set(ref.node_vecs.keys())
            for nid, vec in ref.node_vecs.items():
                assert np.array_equal(pair.complete.node_vecs[nid], vec)

        # Interior targets and hidden incoming edges only
        assert g.left_interior.complete.goal_node_id == j276.LEFT_INTERIOR_NODE
        assert g.left_interior.missing.hidden_edge == j276.LEFT_INTERIOR_EDGE
        assert j276.LEFT_INTERIOR_EDGE not in g.left_interior.missing.edges
        assert len(g.left_interior.missing.edges) == len(ref.edges) - 1
        # Continuation past interior node still exists in both complete and missing
        assert (j276.LEFT_INTERIOR_NODE, 0) in g.left_interior.complete.edges
        assert (j276.LEFT_INTERIOR_NODE, 0) in g.left_interior.missing.edges

        assert g.right_interior.complete.goal_node_id == j276.RIGHT_INTERIOR_NODE
        assert g.right_interior.missing.hidden_edge == j276.RIGHT_INTERIOR_EDGE
        assert j276.RIGHT_INTERIOR_EDGE not in g.right_interior.missing.edges
        assert len(g.right_interior.missing.edges) == len(ref.edges) - 1
        assert (j276.RIGHT_INTERIOR_NODE, 0) in g.right_interior.complete.edges
        assert (j276.RIGHT_INTERIOR_NODE, 0) in g.right_interior.missing.edges

        # Presentation order inherited per side
        assert g.left_interior.present_first == g.left_leaf.present_first
        assert g.right_interior.present_first == g.right_leaf.present_first


def test_goal_masked_env_adapter_only_changes_observed_goal():
    g = j276.build_interior_stop_groups(seed=j276.DEV_SEED, n=2)[0]
    world = g.left_interior.complete
    leaf_goal = g.left_leaf.complete.goal_vec

    raw = j257.BranchEnv(world, max_ops=j276.MAX_OPS)
    adapter = j276.GoalMaskedEnvAdapter(raw, leaf_goal)
    obs0 = adapter.reset()
    assert np.array_equal(obs0.goal_vec, leaf_goal)
    assert not np.array_equal(obs0.goal_vec, world.goal_vec)

    obs1, _outcome, _done = adapter.step(j257.INSPECT_0)
    assert np.array_equal(obs1.goal_vec, leaf_goal)
    # True scorer still checks against world.goal_node_id (node 2)
    adapter.step(j257.INSPECT_0)
    assert adapter.cursor == j276.LEFT_INTERIOR_NODE
    adapter.step(j257.ANSWER)
    correct, premature = adapter.score()
    assert correct is True
    assert premature is False


def test_scripted_solves_dev_groups():
    groups = j276.build_interior_stop_groups(seed=j276.DEV_SEED, n=2)
    res = j276.evaluate_policy_on_groups(
        policy_id="script",
        policy_kind="scripted",
        groups=groups,
        scripted_name="scripted",
    )
    assert res["all_eight_rate"] == 1.0
    assert res["left_dual_complete_rate"] == 1.0
    assert res["right_dual_complete_rate"] == 1.0
    assert res["left_interior_pair_rate"] == 1.0
    assert res["right_interior_pair_rate"] == 1.0


def test_negative_control_deterministic_and_zero_dual():
    groups = j276.build_interior_stop_groups(seed=j276.DEV_SEED, n=2)
    params = j272.init_params(1234, kind="glorot")
    res = j276.evaluate_policy_on_groups(
        policy_id="dummy_goal_fixed",
        policy_kind="neural",
        groups=groups,
        params=params,
        hold_goal_to_leaf=True,
    )
    assert res["left_complete_actions_identical_rate"] == 1.0
    assert res["right_complete_actions_identical_rate"] == 1.0
    assert res["left_dual_complete_rate"] == 0.0
    assert res["right_dual_complete_rate"] == 0.0


def test_gate_thresholds_and_inconclusive():
    perfect_script = {
        "all_eight_rate": 1.0,
        "left_dual_complete_rate": 1.0,
        "right_dual_complete_rate": 1.0,
        "left_interior_pair_rate": 1.0,
        "right_interior_pair_rate": 1.0,
    }
    good_neg = {
        "left_dual_complete_rate": 0.0,
        "right_dual_complete_rate": 0.0,
        "left_complete_actions_identical_rate": 1.0,
        "right_complete_actions_identical_rate": 1.0,
    }
    passing = {
        "all_eight_rate": 0.90,
        "left_dual_complete_rate": 0.90,
        "right_dual_complete_rate": 0.90,
        "left_interior_pair_rate": 0.90,
        "right_interior_pair_rate": 0.90,
    }
    assert j276.evaluate_block_gates(
        aligned=passing, script=perfect_script, aligned_goal_fixed=good_neg
    )["status"] == "PASS"

    failing = dict(passing, left_interior_pair_rate=0.89)
    assert j276.evaluate_block_gates(
        aligned=failing, script=perfect_script, aligned_goal_fixed=good_neg
    )["status"] == "FAIL"

    bad_neg = dict(good_neg, left_dual_complete_rate=0.5)
    assert j276.evaluate_block_gates(
        aligned=passing, script=perfect_script, aligned_goal_fixed=bad_neg
    )["status"] == "INCONCLUSIVE"
