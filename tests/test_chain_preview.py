"""Unit tests for J384-chain-preview (DEV seeds 1402 and 2402, n=2 only)."""

from __future__ import annotations

import numpy as np

from experiments import branch_env, chain_preview

DEV_SEED_1 = 1402
DEV_SEED_2 = 2402


def test_coverage_and_lexicographic_keys():
    train_cases = list(chain_preview.cases(DEV_SEED_1, n=2, train=True))
    assert len(train_cases) == 2 * 4 * 12  # 96
    train_keys = [k for k, _, _ in train_cases]
    assert train_keys == sorted(train_keys)
    # s1=m1=1 excluded in train
    assert all(not (k[3] == 1 and k[4] == 1) for k in train_keys)

    eval_cases = list(chain_preview.cases(DEV_SEED_2, n=2, train=False))
    assert len(eval_cases) == 2 * 2 * 16  # 64
    eval_keys = [k for k, _, _ in eval_cases]
    assert eval_keys == sorted(eval_keys)
    # s1=m1=1 included in eval
    assert sum(1 for k in eval_keys if k[3] == 1 and k[4] == 1) == 2 * 2 * 4


def test_budget_and_reference_script_joint_correct():
    for seed, train in ((DEV_SEED_1, True), (DEV_SEED_2, False)):
        for key, w1, w2 in chain_preview.cases(seed, n=2, train=train):
            _i, d1, d2, s1, m1, s2, m2 = key
            assert chain_preview.budget_for_delay(d1) == d1 + 4
            assert chain_preview.budget_for_delay(d2) == d2 + 4
            ep = chain_preview.run_reference_pair(w1, w2, key)
            assert ep["correct1"] and not ep["premature1"], f"E1 failed for {key}"
            assert ep["correct2"] and not ep["premature2"], f"E2 failed for {key}"
            assert ep["joint_correct"]
            assert len(ep["actions1"]) == d1 + 4
            assert len(ep["actions2"]) == d2 + 4


def test_exact_e2_root_aliases_and_no_initial_outcome():
    for seed, train in ((DEV_SEED_1, True), (DEV_SEED_2, False)):
        for key, w1, w2 in chain_preview.cases(seed, n=2, train=train):
            _i, d1, d2, s1, m1, s2, m2 = key
            ep = chain_preview.run_reference_pair(w1, w2, key)
            e2_root_obs = ep["obs2"][0]
            e2_root_vec = e2_root_obs[:32]
            e2_goal_vec = e2_root_obs[32:64]
            e2_outcome = e2_root_obs[70:77]

            # Masked: OUTCOME_MOVED, not OUTCOME_INITIAL
            assert e2_outcome[branch_env.OUTCOME_MOVED] == 1.0
            assert e2_outcome[branch_env.OUTCOME_INITIAL] == 0.0

            # Same goal as E1
            np.testing.assert_array_equal(e2_goal_vec, w1.goal_vec)

            if s2 == 0:
                # Identical E2 root as E1 goal (A)
                np.testing.assert_array_equal(e2_root_vec, w1.goal_vec)
            else:
                # Identical E2 root as E1 first distractor (neutral_vecs[0] at node 2)
                np.testing.assert_array_equal(e2_root_vec, w1.node_vecs[2])


def test_missing_twin_prefix_and_counterfactual_fork():
    by_key = {k: (w1, w2) for k, w1, w2 in chain_preview.cases(DEV_SEED_2, n=2, train=False)}
    # Missing twins identical before fork action
    k_comp = (0, 2, 1, 0, 0, 0, 0)
    k_miss = (0, 2, 1, 0, 1, 0, 0)
    ep_c = chain_preview.run_reference_pair(*by_key[k_comp], k_comp)
    ep_m = chain_preview.run_reference_pair(*by_key[k_miss], k_miss)
    fork_idx = 2 + 2  # d1=2 -> 4th index (after 4 INSPECT_0 steps)
    for t in range(fork_idx + 1):
        np.testing.assert_array_equal(ep_c["obs1"][t], ep_m["obs1"][t])

    # Counterfactual fork inputs bit-identical across sides (s1=0 vs s1=1)
    k_s0 = (0, 2, 1, 0, 0, 0, 0)
    k_s1 = (0, 2, 1, 1, 0, 0, 0)
    ep_0 = chain_preview.run_reference_pair(*by_key[k_s0], k_s0)
    ep_1 = chain_preview.run_reference_pair(*by_key[k_s1], k_s1)
    np.testing.assert_array_equal(ep_0["obs1"][fork_idx], ep_1["obs1"][fork_idx])


def test_training_batch_contract_and_reset_flag():
    batch = chain_preview.training_batch(seed=DEV_SEED_1, n=2)
    N = 2 * 4 * 12
    assert batch["obs"].shape == (N, 12, 78)
    assert batch["obs"].dtype == np.float32
    assert batch["actions"].shape == (N, 12)
    assert batch["actions"].dtype == np.int32
    assert batch["valid"].shape == (N, 12)
    assert batch["valid"].dtype == bool
    assert batch["reset"].shape == (N, 12)
    assert batch["reset"].dtype == bool
    assert batch["keys"].shape == (N, 7)
    assert batch["keys"].dtype == np.int32

    for row in range(N):
        d1, d2 = int(batch["keys"][row, 1]), int(batch["keys"][row, 2])
        len1 = d1 + 4
        len2 = d2 + 4
        total = len1 + len2
        assert np.all(batch["valid"][row, :total])
        assert not np.any(batch["valid"][row, total:])
        # Padding is zero
        assert np.all(batch["obs"][row, total:] == 0.0)
        assert np.all(batch["actions"][row, total:] == 0)
        # reset is True ONLY on first E2 frame
        assert int(batch["reset"][row].sum()) == 1
        assert bool(batch["reset"][row, len1])
        # No leakage of reset into obs (e.g. OUTCOME_INITIAL is 0 everywhere on E2)
        assert batch["obs"][row, len1, 70 + branch_env.OUTCOME_INITIAL] == 0.0
        assert batch["obs"][row, len1, 70 + branch_env.OUTCOME_MOVED] == 1.0
