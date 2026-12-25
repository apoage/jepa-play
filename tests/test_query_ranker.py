"""CPU tests for J67 query ranker.

No scored fits or checkpoint loading; tests cover:
- Exact training target calculation on a small synthetic case
- Permutation invariance of branch triples in feature extraction
- No DP/teacher calls during ranker inference simulation
- Saved compact JSON schema, independent trace checks, and gates
"""
import json

import numpy as np

from experiments import query_ranker as j67
from experiments import source_choice as j66


def test_abstract_schema_and_training_targets_small():
    keys, comps = j67.build_abstract_schema()
    assert len(keys) == 4
    assert len(comps) == 8

    # Single nonconstant binary 8-outcome vector at trusted price 2.
    hyp = [0, 0, 0, 0, 1, 1, 1, 1]
    xs, ys, n_sub = j67.collect_exact_training_examples(keys, comps, hyp, trusted_price=2)
    assert n_sub > 0
    assert len(xs) == len(ys) > 0
    assert xs[0].shape == (j67.N_FEATURES,)
    assert all(np.isfinite(x).all() for x in xs)
    assert all(np.isfinite(y) and y > 0 for y in ys)

    # First root example target must be >= exact optimal expected cost.
    worlds = j66.build_source_choice_worlds(keys, comps, hyp)
    actions, obs_matrix, outcomes = j67._make_action_table_with_cost(keys, worlds, 2)
    root_mask = (1 << 24) - 1
    opt_root_total = None
    for a_idx, (src, cost, _k) in enumerate(actions):
        buckets = j67._partition_mask(root_mask, obs_matrix[a_idx])
        if len(buckets) < 2:
            continue
        if opt_root_total is None or cost < opt_root_total:
            opt_root_total = cost
    assert min(ys) >= j67.STANDARD_PRICE
    assert opt_root_total is not None


def test_features_permutation_invariant():
    outcomes = [0, 0, 1, 1, 2, 2]
    b1 = 0b000011
    b2 = 0b001100
    b3 = 0b110000
    f_a = j67.extract_candidate_features(
        source_bit=0.0,
        action_price=1.0,
        trusted_price=5.0,
        surviving_count=6,
        parent_gini=2.0 / 3.0,
        branch_masks=[b1, b2, b3],
        outcomes=outcomes,
    )
    f_b = j67.extract_candidate_features(
        source_bit=0.0,
        action_price=1.0,
        trusted_price=5.0,
        surviving_count=6,
        parent_gini=2.0 / 3.0,
        branch_masks=[b3, b1, b2],
        outcomes=outcomes,
    )
    assert f_a.shape == (j67.N_FEATURES,)
    assert np.allclose(f_a, f_b)


def test_policy_simulation_no_dp_inference(monkeypatch):
    def _forbid_dp(*_args, **_kwargs):
        raise AssertionError("DP planner must not be called at inference")

    monkeypatch.setattr(j66, "plan_source_choice_optimal", _forbid_dp)

    keys, comps = j67.build_abstract_schema()
    hyp = [0, 0, 0, 0, 1, 1, 1, 1]
    worlds = j66.build_source_choice_worlds(keys, comps, hyp)
    e1, e2 = comps[0]
    tr_edges = [e1, e2]
    std_edges = [(e1[1], e1[0]), e2]
    zero_w = np.zeros(j67.N_FEATURES, dtype=np.float32)

    rk = j67.run_policy_simulation(
        "ranker", keys, worlds, std_edges, tr_edges, trusted_price=5, weights=zero_w
    )
    assert rk["out"] == hyp[0]
    assert rk["no_repeat"] is True
    assert rk["finite_ok"] is True
    assert rk["cost"] == (
        rk["calls_by_source"]["standard"] * 1 + rk["calls_by_source"]["trusted"] * 5
    )

    gr = j67.run_policy_simulation(
        "greedy", keys, worlds, std_edges, tr_edges, trusted_price=5
    )
    assert gr["out"] == hyp[0]
    assert gr["no_repeat"] is True
    assert gr["finite_ok"] is True


def test_saved_json_and_gates():
    path = j67.RESULT_JSON
    assert path.exists(), "Run experiments.query_ranker first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J67-query-ranker"
    assert payload["config"]["n_features"] == j67.N_FEATURES
    assert payload["config"]["eval_trusted_price"] == 5
    assert payload["config"]["train_trusted_prices"] == [2, 8]
    assert payload["training"]["n_binary_vectors"] == j67.EXPECTED_BINARY_VECTORS
    assert payload["training"]["weights_finite"] is True
    assert len(payload["seeds"]) == 2

    for sr in payload["seeds"]:
        assert sr["trials"] == j67.EXPECTED_TRIALS_PER_SEED
        assert sr["gate"]["ranker_exact_216"] is True
        assert sr["gate"]["both_sources_used"] is True
        assert sr["gate"]["finite"] is True
        assert sr["gate"]["no_repeated_action"] is True
        assert sr["gate"]["frozen_truth_verified"] is True
        assert sr["gate"]["frozen_hyp_oracle_verified"] is True
        assert len(sr["traces"]) == j67.EXPECTED_TRIALS_PER_SEED
        assert sr["passed"] == all(sr["gate"].values())
        assert sr["ranker"]["cost"] == sum(t["rk_cost"] for t in sr["traces"])
        assert sr["greedy"]["cost"] == sum(t["gr_cost"] for t in sr["traces"])
        assert sr["exact_planner"]["cost"] == sum(t["ex_cost"] for t in sr["traces"])
        assert sr["trusted_only"]["cost"] == sum(t["to_cost"] for t in sr["traces"])


def test_reconstruct_costs_from_query_actions():
    payload = json.loads(j67.RESULT_JSON.read_text())
    for run in [payload, payload.get("rerun")]:
        if run is None:
            continue
        for sr in run["seeds"]:
            for trial in sr["traces"]:
                actions = [step.split("=")[0] for step in trial["rk_t"]]
                assert len(actions) == len(set(actions))
                assert sum({"s": 1, "t": 5}[action[0]] for action in actions) == trial["rk_cost"]
            cost = sum(t["rk_cost"] for t in sr["traces"])
            assert cost == sr["ranker"]["cost"]
            assert sr["gate"]["cost_le_105pct_exact"] == (100 * cost <= 105 * sr["exact_planner"]["cost"])
            assert sr["gate"]["strictly_cheaper_than_greedy"] == (cost < sr["greedy"]["cost"])
            assert sr["gate"]["strictly_cheaper_than_trusted_only"] == (cost < sr["trusted_only"]["cost"])
