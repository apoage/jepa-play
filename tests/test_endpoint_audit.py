"""Unit tests for J57 endpoint audit (no scored fit in tests)."""
import json
from pathlib import Path

import numpy as np

from experiments import chain_messages as j45
from experiments import endpoint_audit as j57
from experiments import frontier_reads as j51
from experiments import proof_audit as j56
from experiments import route_reads as j52


def _analytic_stable_params():
    """Minimal analytic J45/J46 parameters for conditional execution tests."""
    c = j45.CHANNELS
    Wf = np.zeros((c, c), dtype=np.float32)
    Wr = np.zeros((c, c), dtype=np.float32)
    V = np.zeros((c, len(j45.CLASSES)), dtype=np.float32)
    b = np.zeros((len(j45.CLASSES),), dtype=np.float32)
    # State channels:
    # ch 0: start (unknown)
    # ch 1: left
    # ch 2: right
    # Forward edge moves start->left, left->left, right->right
    # Reverse edge moves start->right, left->left, right->right
    Wf[0, 1] = 2.0
    Wf[1, 1] = 2.0
    Wf[2, 2] = 2.0
    Wr[0, 2] = 2.0
    Wr[1, 1] = 2.0
    Wr[2, 2] = 2.0
    # Logits: classes are ('left', 'right', 'unknown')
    V[1, 0] = 3.0
    V[2, 1] = 3.0
    V[0, 2] = 3.0
    return {"Wf": Wf, "Wr": Wr, "V": V, "b": b}


def _make_conflict_two_route_store():
    """Build a two-route graph from x to y:
    - left route:  x -> a -> y
    - right route: x <- b <- y
    """
    clauses = [
        "the x is left of the a",
        "the a is left of the y",
        "the b is left of the x",
        "the y is left of the b",
    ]
    clause_to_edge = {
        clauses[0]: ("x", "a"),
        clauses[1]: ("a", "y"),
        clauses[2]: ("b", "x"),
        clauses[3]: ("y", "b"),
    }
    return j51.PrivateFactStore.from_clauses(clauses, clause_to_edge)


def _analytic_weights():
    w_left_only = np.zeros((j45.CHANNELS + 1,), dtype=np.float32)
    w_left_only[1] = 2.0
    w_left_only[-1] = -0.5  # negative bias so 'right' and 'unknown' are pruned
    w_generic = np.zeros((j45.CHANNELS + 1,), dtype=np.float32)
    w_generic[1] = 2.0
    w_generic[2] = 2.0
    w_generic[-1] = -0.5
    return w_left_only, w_generic


def test_real_conditional_audit_catches_terminal_conflict():
    """With a goal-only head (left only), stage 1 endorses left and stage 2 catches conflict."""
    params = _analytic_stable_params()
    w_left_only, w_generic = _analytic_weights()

    store = _make_conflict_two_route_store()
    res = j56.run_proof_audit_pair(
        store, "x", "y", params, w_left_only, w_generic, goal="left", step_cap=9
    )
    assert res["unaudited_out"] == j56.OUT_SUPPORT
    assert res["s2_ran"] == 1
    assert res["audited_out"] == j56.OUT_CONFLICT
    assert res["s2_new_calls"] > 0
    assert res["s2_new_hits"] > 0


def test_cache_isolation_between_trials():
    """Two separate trials on separate fresh stores do not share cached rows or call counts."""
    params = _analytic_stable_params()
    w_left_only, w_generic = _analytic_weights()

    s1 = _make_conflict_two_route_store()
    r1 = j56.run_proof_audit_pair(
        s1, "x", "y", params, w_left_only, w_generic, goal="left", step_cap=9
    )
    s2 = _make_conflict_two_route_store()
    r2 = j56.run_proof_audit_pair(
        s2, "x", "y", params, w_left_only, w_generic, goal="left", step_cap=9
    )
    assert r1["audited_calls"] == r2["audited_calls"]
    assert r1["s1_calls"] == r2["s1_calls"]
    assert r1["s1_hits"] == 0
    assert r2["s1_hits"] == 0


def test_order_invariance_and_length_bucket():
    """Reversing clause order does not change audit outcome; length buckets match J52."""
    params = _analytic_stable_params()
    w_left_only, w_generic = _analytic_weights()

    clauses_fwd = [
        "the x is left of the a",
        "the a is left of the y",
        "the b is left of the x",
        "the y is left of the b",
    ]
    clauses_rev = list(reversed(clauses_fwd))
    edges = {
        clauses_fwd[0]: ("x", "a"),
        clauses_fwd[1]: ("a", "y"),
        clauses_fwd[2]: ("b", "x"),
        clauses_fwd[3]: ("y", "b"),
    }
    rf = j56.run_proof_audit_pair(
        j51.PrivateFactStore.from_clauses(clauses_fwd, edges),
        "x", "y", params, w_left_only, w_generic, goal="left", step_cap=9,
    )
    rr = j56.run_proof_audit_pair(
        j51.PrivateFactStore.from_clauses(clauses_rev, edges),
        "x", "y", params, w_left_only, w_generic, goal="left", step_cap=9,
    )
    assert rf["audited_out"] == rr["audited_out"] == j56.OUT_CONFLICT
    assert rf["unaudited_out"] == rr["unaudited_out"] == j56.OUT_SUPPORT
    assert j57.length_bucket([3, 3]) == "equal"
    assert j57.length_bucket([4, 4]) == "equal"
    assert j57.length_bucket([3, 4]) == "staggered"
    assert j57.length_bucket([3, 5]) == "staggered"


def test_saved_results_independent_recompute():
    """Independently verify saved J57 JSON paired counts and gates by regenerating queries."""
    path = Path(j57.RESULT_JSON)
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J57-endpoint-audit"
    assert set(payload["seeds"].keys()) == {"3", "4"}
    for s_key, sd in payload["seeds"].items():
        seed = int(s_key)
        queries = j52.generate_queries(seed + j57.QUERY_SEED_OFFSET)
        assert len(queries) == j57.EXPECTED_QUESTIONS_PER_SEED
        q_truth = {int(q["query_id"]): int(q["truth"]) for q in queries}
        q_bucket = {int(q["query_id"]): j57.length_bucket(q["lengths"]) for q in queries}

        fields = sd["record_fields"]
        records = [dict(zip(fields, row)) for row in sd["records"]]
        assert len(records) == j57.EXPECTED_TRIALS_PER_SEED
        for r in records:
            assert int(r["truth_class"]) == q_truth[int(r["query_id"])]
            assert r["length_bucket"] == q_bucket[int(r["query_id"])]

        recomputed = j57.compute_metrics(
            records,
            sd["metrics"]["edge_stats"],
            sd["leakage"]["passed"],
            sd["train_stable"],
            sd["train_finite_ok"],
        )
        assert recomputed["gate"] == sd["metrics"]["gate"]
        assert recomputed["passed"] == sd["metrics"]["passed"]

        assert {(r["query_id"], r["goal"]) for r in records} == {
            (qid, goal) for qid in range(720) for goal in ("left", "right")
        }
        for r in records:
            truth = r["truth_class"]
            conflict = truth == j56.j53.CLASS_TO_ID["conflict"]
            support = truth == j56.j53.CLASS_TO_ID[r["goal"]]
            expected = j56.OUT_CONFLICT if conflict else int(support)
            assert r["audited_out"] == r["generic_out"] == expected
            assert r["unaudited_out"] == r["s2_ran"] == int(support or conflict)
            assert r["audited_calls"] == r["s1_calls"] + r["s2_new_calls"] <= r["generic_calls"]
            assert r["s2_new_hits"] + r["s2_new_calls"] == r["s2_ran"] * r["generic_calls"]
            assert r["audited_readouts"] == r["s1_readouts"] + r["s2_readouts"]
            for arm in ("audited", "generic", "unaudited"):
                assert r[f"{arm}_ties"] == r[f"{arm}_non_finite"] == 0
        assert sum(r["audited_out"] == j56.OUT_SUPPORT for r in records) == 480
        assert sum(r["audited_out"] == j56.OUT_CONFLICT for r in records) == 320
        assert sum(r["audited_calls"] for r in records) < sum(r["generic_calls"] for r in records)
        assert all(sd["metrics"]["gate"].values())
