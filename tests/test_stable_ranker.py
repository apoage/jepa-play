"""CPU tests for J68 stable query ranker.

No scored fits or checkpoint loading; tests cover:
- Tiny analytical ridge solution via scoped float64 reduced QR
- Row-order invariance and scoped precision (global x64 stays disabled)
- Saved compact JSON schema, independent cost/gate reconstruction, and trace equality
"""
import json

import jax
import numpy as np

from experiments import query_ranker as j67
from experiments import stable_ranker as j68


def test_analytical_ridge_qr_and_row_order_and_scoped_precision():
    was_x64 = bool(jax.config.jax_enable_x64)
    assert was_x64 is False

    # Tiny well-conditioned problem with intercept column and exact analytical solution.
    X = np.array(
        [
            [1.0, 2.0, -1.0],
            [1.0, 0.0, 3.0],
            [1.0, -2.0, 1.0],
            [1.0, 1.0, 2.0],
        ],
        dtype=np.float32,
    )
    y = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
    penalty = 0.1

    w_orig, m_orig = j68.fit_ridge_qr_jax_f64(X, y, penalty=penalty)
    w_rev, m_rev = j68.fit_ridge_qr_jax_f64(X[::-1], y[::-1], penalty=penalty)

    # Global x64 must remain disabled after scoped context.
    assert bool(jax.config.jax_enable_x64) is False
    assert w_orig.dtype == np.float64
    assert w_rev.dtype == np.float64
    assert m_orig["weights_finite"] is True
    assert m_rev["weights_finite"] is True

    # Independent analytical float64 solution for this tiny system.
    X64 = X.astype(np.float64)
    y64 = y.astype(np.float64)
    w_ref = np.linalg.solve(X64.T @ X64 + penalty * np.eye(3), X64.T @ y64)
    assert np.allclose(w_orig, w_ref, atol=1e-12, rtol=1e-12)
    assert np.max(np.abs(w_orig - w_rev)) <= 1e-12

    ref_obj = float(np.sum((X64 @ w_ref - y64) ** 2) + penalty * np.sum(w_ref ** 2))
    assert np.isclose(m_orig["objective"], ref_obj, atol=1e-12)
    assert np.isclose(m_rev["objective"], ref_obj, atol=1e-12)


def test_saved_json_gates_costs_and_trace_equality():
    path = j68.RESULT_JSON
    assert path.exists(), "Run experiments.stable_ranker first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J68-stable-ranker"
    assert payload["config"]["n_features"] == j67.N_FEATURES
    assert payload["config"]["eval_trusted_price"] == 5
    assert payload["config"]["train_trusted_prices"] == [2, 8]
    assert payload["training"]["n_binary_vectors"] == j67.EXPECTED_BINARY_VECTORS
    assert set(payload["fits"].keys()) == {"original", "reversed"}

    st = payload["stability"]
    assert st["coef_discrepancy_ok"] == (st["max_abs_coef_discrepancy"] <= j68.MAX_COEF_DISCREPANCY)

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

    # Independent trace equality check across all 432 trials.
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
