"""Unit and saved-result verification tests for J54 (experiments/lookup_value.py)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import frontier_reads as j51
from experiments import lookup_value as j54


def _make_dummy_params(channels=j45.CHANNELS):
    """Simple deterministic linear weights for unit tests (no scored training)."""
    rng = np.random.default_rng(0)
    return {
        "Wf": np.eye(channels, dtype=np.float32) * 0.5,
        "Wr": np.eye(channels, dtype=np.float32) * 0.5,
        "V": rng.normal(size=(channels, len(j45.CLASSES))).astype(np.float32) * 0.1,
        "b": np.zeros((len(j45.CLASSES),), dtype=np.float32),
    }


def test_targets_independent():
    expected = {
        ("F",): 0.25,
        ("R",): 0.25,
        ("F", "F"): 0.25,
        ("F", "R"): -0.25,
        ("R", "F"): -0.25,
        ("R", "R"): 0.25,
    }
    assert set(j54.TRAIN_PREFIXES) == set(expected.keys())
    for prefix, exp_val in expected.items():
        got = j54.compute_prefix_target(prefix, cost=0.25)
        assert abs(got - exp_val) < 1e-6, f"{prefix}: {got} != {exp_val}"


def test_dual_ridge_matches_primal():
    rng = np.random.default_rng(7)
    H = rng.normal(size=(6, 4)).astype(np.float32)
    X = np.concatenate([H, np.ones((6, 1), dtype=np.float32)], axis=1)
    y = np.array([0.25, 0.25, 0.25, -0.25, -0.25, 0.25], dtype=np.float32)
    lam = 0.01
    w_dual = j54.fit_ridge_dual_jax(X, y, penalty=lam)
    w_primal = np.linalg.solve(X.T @ X + lam * np.eye(5, dtype=np.float32), X.T @ y)
    assert np.allclose(w_dual, w_primal, atol=1e-4)


def test_private_lookup_and_caching():
    c1 = j44.format_clause("alpha", "left", "beta")
    c2 = j44.format_clause("beta", "left", "gamma")
    c3 = j44.format_clause("beta", "left", "delta")
    clauses = [c1, c2, c3]
    c2e = {c1: ("alpha", "beta"), c2: ("beta", "gamma"), c3: ("beta", "delta")}
    store = j51.PrivateFactStore.from_clauses(clauses, c2e)
    params = _make_dummy_params()

    res = j54.run_value_junction_policy(
        store, "alpha", "delta", params, continue_fn=lambda h: 1.0, step_cap=9
    )
    # Each requested name must be looked up at most once (cached per question).
    req = res["requested_names"]
    assert len(req) == len(set(req))
    assert res["calls"] == len(req)
    assert res["rows"] == store.rows_returned
    assert "delta" not in req  # never expand target Y


def test_value_only_decision_disagrees_with_logits(monkeypatch):
    c1 = j44.format_clause("alpha", "left", "beta")
    c2 = j44.format_clause("beta", "left", "gamma")
    clauses = [c1, c2]
    c2e = {c1: ("alpha", "beta"), c2: ("beta", "gamma")}
    params = _make_dummy_params()

    # Force logits to always predict 'unknown' (not left/right).
    monkeypatch.setattr(j45, "predict_from_logits", lambda logits: np.array([2], dtype=np.int32))
    store_cont = j51.PrivateFactStore.from_clauses(clauses, c2e)
    res_cont = j54.run_value_junction_policy(
        store_cont, "alpha", "gamma", params, continue_fn=lambda h: 0.5, step_cap=9
    )
    # Must still continue to beta despite 'unknown' logit.
    assert "beta" in res_cont["requested_names"]
    assert res_cont["vs_hand"]["policy_only_continue"] >= 1

    # Force logits to always predict 'left'.
    monkeypatch.setattr(j45, "predict_from_logits", lambda logits: np.array([0], dtype=np.int32))
    store_stop = j51.PrivateFactStore.from_clauses(clauses, c2e)
    res_stop = j54.run_value_junction_policy(
        store_stop, "alpha", "gamma", params, continue_fn=lambda h: -0.5, step_cap=9
    )
    # Must stop before beta despite 'left' logit.
    assert "beta" not in res_stop["requested_names"]
    assert res_stop["vs_hand"]["hand_only_continue"] >= 1


def test_order_invariance():
    c1 = j44.format_clause("alpha", "left", "beta")
    c2 = j44.format_clause("beta", "left", "gamma")
    c3 = j44.format_clause("alpha", "left", "delta")
    c4 = j44.format_clause("delta", "left", "gamma")
    c2e = {
        c1: ("alpha", "beta"),
        c2: ("beta", "gamma"),
        c3: ("alpha", "delta"),
        c4: ("delta", "gamma"),
    }
    params = _make_dummy_params()
    s1 = j51.PrivateFactStore.from_clauses([c1, c2, c3, c4], c2e)
    s2 = j51.PrivateFactStore.from_clauses([c4, c2, c3, c1], c2e)
    r1 = j54.run_value_junction_policy(s1, "alpha", "gamma", params, continue_fn=lambda h: 1.0, step_cap=9)
    r2 = j54.run_value_junction_policy(s2, "alpha", "gamma", params, continue_fn=lambda h: 1.0, step_cap=9)
    assert r1["pred"] == r2["pred"]
    assert r1["calls"] == r2["calls"]
    assert r1["readouts"] == r2["readouts"]


def test_saved_counts_and_gates_if_present():
    path = j54.RESULT_JSON
    if not path.exists():
        return
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text(encoding="utf-8"))
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        assert "weights" not in json.dumps(sr["train_value"]).lower()
        recomputed = j54.compute_metrics(
            sr["records"],
            sr["metrics"]["edges"],
            sr["leakage"]["passed"],
            sr["train_stable"],
            sr["train_value"]["finite_ok"],
            sr["metrics"]["vs_hand_decisions"],
        )
        assert recomputed["gate"] == sr["metrics"]["gate"]
        for arm in j54.ARMS:
            assert recomputed["overall"][arm]["correct"] == sr["metrics"]["overall"][arm]["correct"]
            assert recomputed["overall"][arm]["calls"] == sr["metrics"]["overall"][arm]["calls"]
            assert recomputed["overall"][arm]["ties"] == sr["metrics"]["overall"][arm]["ties"]
