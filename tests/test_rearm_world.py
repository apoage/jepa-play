"""Tests for experiments/rearm_world.py (J378)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_clock import PACK_DIM, pack
from experiments.branch_env import (
    INSPECT_0,
    OUTCOME_INITIAL,
    OUTCOME_MOVED,
    SAVE,
    STRATA,
    BranchEnv,
    generate_dev_pairs,
)
from experiments.rearm_world import cases, pack_next


DEV_SEED = 1402


def test_cases_count_and_keys():
    n = 2
    items = list(cases(DEV_SEED, n))
    assert len(items) == n * 48

    keys = [k for k, _, _ in items]
    assert len(set(keys)) == len(keys)

    expected_keys = {
        (i, s, w1, w2, m1, m2)
        for i in range(n)
        for s in STRATA
        for w1 in (0, 1)
        for w2 in (0, 1)
        for m1 in (0, 1)
        for m2 in (0, 1)
    }
    assert set(keys) == expected_keys


def test_cases_rejects_odd_or_non_positive_n():
    with pytest.raises(ValueError):
        list(cases(DEV_SEED, 0))
    with pytest.raises(ValueError):
        list(cases(DEV_SEED, 1))
    with pytest.raises(ValueError):
        list(cases(DEV_SEED, 3))


def test_exact_alias_interior_vs_masked_second_reset():
    for key, w1, w2 in cases(DEV_SEED, 2):
        env1 = BranchEnv(w1)
        env1.reset()
        env1.step(SAVE)
        obs_interior, outcome, _ = env1.step(INSPECT_0)
        assert outcome == OUTCOME_MOVED

        env2 = BranchEnv(w2)
        obs_reset2 = env2.reset()
        assert obs_reset2.last_outcome[OUTCOME_INITIAL] > 0.5

        packed_interior = pack(obs_interior)
        packed_next = pack_next(obs_reset2)
        assert packed_interior.shape == (PACK_DIM,)
        assert packed_next.shape == (PACK_DIM,)
        assert np.array_equal(packed_interior, packed_next), f"Alias mismatch for {key}"


def test_pack_next_rejects_non_initial_and_masks_clock_action():
    _, w1, w2 = next(cases(DEV_SEED, 2))
    env1 = BranchEnv(w1)
    env1.reset()
    obs_saved, _, _ = env1.step(SAVE)
    with pytest.raises(ValueError):
        pack_next(obs_saved)

    env2 = BranchEnv(w2)
    obs2 = env2.reset()
    packed = pack_next(obs2)
    # last_action (slice 64:70) and remaining_frac (index 77) must be zero.
    assert np.all(packed[64:70] == 0.0)
    assert packed[77] == 0.0
    # last_outcome (slice 70:77) must be MOVED, not INITIAL.
    assert packed[70 + OUTCOME_MOVED] == 1.0
    assert packed[70 + OUTCOME_INITIAL] == 0.0


def test_no_goal_duplication_within_tree_and_matched_interventions():
    items = list(cases(DEV_SEED, 2))
    by_key = {k: (w1, w2) for k, w1, w2 in items}

    for key, w1, w2 in items:
        # w1 is always return_challenge (depth 3).
        assert w1.stratum == "return_challenge"
        assert np.array_equal(w1.goal_vec, w2.goal_vec)

        # Exactly one node matches goal_vec in complete world1.
        if w1.is_complete:
            matches1 = [
                nid for nid, v in w1.node_vecs.items() if np.allclose(v, w1.goal_vec, atol=1e-6)
            ]
            assert matches1 == [w1.goal_node_id]

        # In world2, goal node vector matches goal_vec (and only that node).
        matches2 = [
            nid for nid, v in w2.node_vecs.items() if np.allclose(v, w2.goal_vec, atol=1e-6)
        ]
        assert len(matches2) == 1
        if w2.is_complete:
            assert matches2 == [w2.goal_node_id]

        # Matched complete/missing pair preserves nodes and only removes hidden_edge.
        i, s, w1s, w2s, m1, m2 = key
        if m2 == 0:
            _, w2_miss = by_key[(i, s, w1s, w2s, m1, 1)]
            assert set(w2.node_vecs.keys()) == set(w2_miss.node_vecs.keys())
            for nid in w2.node_vecs:
                assert np.array_equal(w2.node_vecs[nid], w2_miss.node_vecs[nid])
            assert w2_miss.hidden_edge is not None
            assert len(w2.edges) == len(w2_miss.edges) + 1
            assert w2_miss.hidden_edge in w2.edges
            assert w2_miss.hidden_edge not in w2_miss.edges


def test_no_mutation_of_source_pairs():
    src1 = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=2)["return_challenge"][0]
    src2 = generate_dev_pairs(seed=DEV_SEED + 1000, pairs_per_stratum=2)["direct"][0]
    orig_g1 = src1.complete.goal_vec.copy()
    orig_g2 = src2.complete.goal_vec.copy()
    orig_r2 = src2.complete.node_vecs[src2.complete.root_id].copy()

    # Materialize and mutate returned worlds.
    _, w1, w2 = next(cases(DEV_SEED, 2))
    w1.goal_vec[:] = 0.0
    w2.goal_vec[:] = 0.0
    w2.node_vecs[w2.root_id][:] = 0.0

    fresh1 = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=2)["return_challenge"][0]
    fresh2 = generate_dev_pairs(seed=DEV_SEED + 1000, pairs_per_stratum=2)["direct"][0]
    assert np.array_equal(fresh1.complete.goal_vec, orig_g1)
    assert np.array_equal(fresh2.complete.goal_vec, orig_g2)
    assert np.array_equal(fresh2.complete.node_vecs[fresh2.complete.root_id], orig_r2)
