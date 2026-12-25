"""CPU tests for J69 relative query ranker.

No scored fits or checkpoint loading; tests cover:
- Per-mask grouping counts and exact correspondence to rows
- Float64 group mean centering and score-difference cancellation invariance
- Saved compact JSON schema, independent cost/gate reconstruction, and trace equality
"""
import json

import numpy as np

from experiments import query_ranker as j67
from experiments import relative_ranker as j69


def test_grouping_and_centering_and_cancellation():
    candidate_keys, completions = j67.build_abstract_schema()
    vec = [0, 1, 0, 1, 1, 0, 0, 1]
    group_counts: list[int] = []
    xs, ys, n_sub = j67.collect_exact_training_examples(
        candidate_keys, completions, vec, trusted_price=5, group_counts=group_counts
    )
    assert len(group_counts) == n_sub
    assert sum(group_counts) == len(xs) == len(ys)
    assert all(c >= 1 for c in group_counts)

    X = np.stack(xs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.float32)
    Xc, yc = j69.center_groups_f64(X, y, group_counts)

    assert Xc.dtype == np.float64
    assert yc.dtype == np.float64
    assert np.allclose(Xc[:, 0], 0.0, atol=1e-15)

    # Every group has zero mean in Xc and yc, and pairwise score differences
    # under any weight vector match raw features exactly.
    rng = np.random.default_rng(0)
    w = rng.normal(size=X.shape[1])
    offset = 0
    for c in group_counts:
        end = offset + c
        xg_c = Xc[offset:end]
        yg_c = yc[offset:end]
        assert np.allclose(np.mean(xg_c, axis=0), 0.0, atol=1e-12)
        assert np.isclose(np.mean(yg_c), 0.0, atol=1e-12)
        if c >= 2:
            raw_scores = X[offset:end].astype(np.float64) @ w
            ctr_scores = xg_c @ w
            raw_diffs = raw_scores - raw_scores[0]
            ctr_diffs = ctr_scores - ctr_scores[0]
            assert np.allclose(raw_diffs, ctr_diffs, atol=1e-11)
        offset = end


def test_saved_json_gates_costs_and_trace_equality():
    path = j69.RESULT_JSON
    assert path.exists(), "Run experiments.relative_ranker first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J69-relative-ranker"
    assert payload["config"]["n_features"] == j67.N_FEATURES
    assert payload["config"]["eval_trusted_price"] == 5
    assert payload["config"]["train_trusted_prices"] == [2, 8]
    assert payload["training"]["n_binary_vectors"] == j67.EXPECTED_BINARY_VECTORS
    assert payload["training"]["n_examples"] == j69.EXPECTED_RAW_ROWS
    assert payload["training"]["n_groups"] == j69.EXPECTED_GROUPS
    assert payload["training"]["matches_j67_exact"] is True
    assert set(payload["fits"].keys()) == {"original", "reversed"}

    st = payload["stability"]
    assert st["coef_discrepancy_ok"] == (st["max_abs_coef_discrepancy"] <= j69.MAX_COEF_DISCREPANCY)

    for fit_name in ("original", "reversed"):
        fit = payload["fits"][fit_name]
        assert fit["weights_finite"] is True
        assert fit["dtype"] == "float64"
        assert len(fit["seeds"]) == 2
        for sr in fit["seeds"]:
            assert sr["trials"] == j67.EXPECTED_TRIALS_PER_SEED
            assert len(sr["traces"]) == j67.EXPECTED_TRIALS_PER_SEED
            for trial in sr["traces"]:
                actions = [step.split("=")[0] for step in trial["rk_t"]]
                assert len(actions) == len(set(actions))
                assert sum({"s": 1, "t": 5}[a[0]] for a in actions) == trial["rk_cost"]
            rk_cost = sum(t["rk_cost"] for t in sr["traces"])
            gr_cost = sum(t["gr_cost"] for t in sr["traces"])
            ex_cost = sum(t["ex_cost"] for t in sr["traces"])
            to_cost = sum(t["to_cost"] for t in sr["traces"])
            assert rk_cost == sr["ranker"]["cost"]
            assert gr_cost == sr["greedy"]["cost"]
            assert ex_cost == sr["exact_planner"]["cost"]
            assert to_cost == sr["trusted_only"]["cost"]
            assert sr["gate"]["cost_le_105pct_exact"] == (100 * rk_cost <= 105 * ex_cost)
            assert sr["gate"]["strictly_cheaper_than_greedy"] == (rk_cost < gr_cost)
            assert sr["gate"]["strictly_cheaper_than_trusted_only"] == (rk_cost < to_cost)
            assert sr["passed"] == all(sr["gate"].values())
        assert fit["passed"] == all(sr["passed"] for sr in fit["seeds"])

    matches_by_seed = {}
    all_eq = True
    for so, sr in zip(payload["fits"]["original"]["seeds"], payload["fits"]["reversed"]["seeds"]):
        assert so["seed"] == sr["seed"]
        m = sum(1 for a, b in zip(so["traces"], sr["traces"]) if a["rk_t"] == b["rk_t"])
        matches_by_seed[str(so["seed"])] = m
        if m != len(so["traces"]):
            all_eq = False
    assert st["identical_actions_by_seed"] == matches_by_seed
    assert st["identical_actions_all_432"] == all_eq
    assert st["passed"] == (st["coef_discrepancy_ok"] and all_eq)
    assert payload["passed"] == (payload["cost_passed"] and st["passed"])
