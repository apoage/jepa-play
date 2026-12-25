"""CPU tests for J58 resume audit.

No scored fits or checkpoint loading; tests cover:
- Real resume with analytic states (no replay of stage-1 path extensions)
- Cache isolation across trials/stores
- Order invariance of resumed vs restarted audit on a conflict graph
- Independent reconstruction of saved paired counts and gates, regenerating queries
"""
import json
from pathlib import Path

import numpy as np

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import frontier_reads as j51
from experiments import proof_audit as j56
from experiments import resume_audit as j58
from experiments import route_reads as j52


def _analytic_params():
    """Minimal deterministic message-net params: forward->left, reverse->right."""
    read = np.zeros((j45.CHANNELS, len(j45.CLASSES)), dtype=np.float32)
    # Row-vector multiply h @ W: channel 1 encodes forward, channel 2 encodes reverse
    w_fwd = np.zeros((j45.CHANNELS, j45.CHANNELS), dtype=np.float32)
    w_fwd[0, 1] = 1.0
    w_fwd[1, 1] = 1.0
    w_fwd[2, 2] = 1.0
    w_rev = np.zeros((j45.CHANNELS, j45.CHANNELS), dtype=np.float32)
    w_rev[0, 2] = 1.0
    w_rev[2, 2] = 1.0
    w_rev[1, 1] = 1.0
    left_id = j45.CLASSES.index("left")
    right_id = j45.CLASSES.index("right")
    read[1, left_id] = 2.0
    read[1, right_id] = -2.0
    read[2, right_id] = 2.0
    read[2, left_id] = -2.0
    return {
        "Wf": w_fwd,
        "Wr": w_rev,
        "V": read,
        "b": np.zeros((len(j45.CLASSES),), dtype=np.float32),
    }


def _head_weights(left_val, right_val):
    """Linear head w over [h, 1] returning left_val for ch1>0, right_val for ch2>0."""
    w = np.zeros((j45.CHANNELS + 1,), dtype=np.float32)
    w[1] = left_val
    w[2] = right_val
    return w


def test_real_resume_no_replay_and_catches_conflict():
    """Stage 1 follows 'left' route X->A->Y (SUPPORT), deferring 'right' route X<-B<-Y.
    Stage 2 resumes from B without replaying X->A or A->Y, and catches CONFLICT at Y.
    """
    params = _analytic_params()
    clauses = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "y"),
        j44.format_clause("b", "left", "x"),
        j44.format_clause("y", "left", "b"),
    ]
    clause_to_edge = {
        clauses[0]: ("x", "a"),  # forward from x -> left
        clauses[1]: ("a", "y"),  # forward from a -> left
        clauses[2]: ("b", "x"),  # reverse from x -> right (deferred by left-only head)
        clauses[3]: ("y", "b"),  # reverse from b -> right
    }
    w_left = _head_weights(1.0, -1.0)
    w_generic = _head_weights(1.0, 1.0)

    store_res = j51.PrivateFactStore.from_clauses(clauses, clause_to_edge)
    res = j58.run_resumed_audit_pair(store_res, "x", "y", params, w_left, w_generic, "left", step_cap=5)

    store_rst = j51.PrivateFactStore.from_clauses(clauses, clause_to_edge)
    rst = j56.run_proof_audit_pair(store_rst, "x", "y", params, w_left, w_generic, "left", step_cap=5)

    assert res["s1_out"] == j58.OUT_SUPPORT
    assert res["s2_ran"] == 1
    assert res["resumed_out"] == j58.OUT_CONFLICT
    assert res["resumed_out"] == rst["audited_out"]
    assert res["resumed_calls"] == rst["audited_calls"]
    assert res["s2_deferred_val_evals"] == 1
    assert res["peak_deferred_states"] == 1
    assert res["peak_deferred_vec_bytes"] == j45.CHANNELS * 4
    # Resumed never replays stage 1 extensions, so strictly fewer readouts than restarted
    assert res["resumed_readouts"] < rst["audited_readouts"]
    assert res["s2_readouts"] == 1


def test_cache_isolation_and_order_invariance():
    """Two independent stores never share cache state; edge order does not change outcome."""
    params = _analytic_params()
    w_left = _head_weights(1.0, -1.0)
    w_generic = _head_weights(1.0, 1.0)

    clauses_a = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "y"),
        j44.format_clause("b", "left", "x"),
        j44.format_clause("y", "left", "b"),
    ]
    clauses_b = list(reversed(clauses_a))
    edges = {
        clauses_a[0]: ("x", "a"),
        clauses_a[1]: ("a", "y"),
        clauses_a[2]: ("b", "x"),
        clauses_a[3]: ("y", "b"),
    }
    s_a = j51.PrivateFactStore.from_clauses(clauses_a, edges)
    s_b = j51.PrivateFactStore.from_clauses(clauses_b, edges)
    res_a = j58.run_resumed_audit_pair(s_a, "x", "y", params, w_left, w_generic, "left", step_cap=5)
    res_b = j58.run_resumed_audit_pair(s_b, "x", "y", params, w_left, w_generic, "left", step_cap=5)

    assert res_a["resumed_out"] == res_b["resumed_out"] == j58.OUT_CONFLICT
    assert res_a["resumed_calls"] == res_b["resumed_calls"]
    assert res_a["resumed_readouts"] == res_b["resumed_readouts"]
    # Each store was queried independently (no cross-store cache leakage)
    assert s_a.calls == res_a["resumed_calls"]
    assert s_b.calls == res_b["resumed_calls"]


def test_independent_saved_counts_and_gates():
    """Reconstruct per-seed metrics and gates from saved JSON and regenerated queries."""
    path = j58.RESULT_JSON
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J58-resume-audit"
    for s_key, sd in payload["seeds"].items():
        seed = int(s_key)
        queries = j52.generate_queries(seed + j58.QUERY_SEED_OFFSET)
        assert len(queries) == j58.EXPECTED_QUESTIONS_PER_SEED
        fields = sd["record_fields"]
        records = [dict(zip(fields, row)) for row in sd["records"]]
        assert len(records) == j58.EXPECTED_TRIALS_PER_SEED
        recomputed = j58.compute_metrics(
            records,
            sd["metrics"]["edge_stats"],
            sd["leakage"]["passed"],
            sd["train_stable"],
            sd["train_finite_ok"],
            sd["metrics"]["subset_check"],
        )
        assert recomputed["gate"] == sd["metrics"]["gate"]
        assert recomputed["passed"] == sd["metrics"]["passed"]
        assert recomputed["overall"] == sd["metrics"]["overall"]

        assert {(r["query_id"], r["goal"]) for r in records} == {
            (qid, goal) for qid in range(720) for goal in ("left", "right")
        }
        truth = {q["query_id"]: q["truth"] for q in queries}
        for r in records:
            label = truth[r["query_id"]]
            assert label == r["truth_class"]
            conflict = label == j52.j49.CLASS_TO_ID["conflict"]
            support = label == j52.j49.CLASS_TO_ID[r["goal"]]
            expected = j58.OUT_CONFLICT if conflict else int(support)
            assert r["resumed_out"] == r["restarted_out"] == r["generic_out"] == expected
            assert r["resumed_s1_out"] == r["restarted_s1_out"] == int(conflict or support)
            assert r["resumed_s2_ran"] == int(conflict or support)
            assert r["resumed_calls"] == r["restarted_calls"]
            assert r["resumed_readouts"] <= min(r["generic_readouts"], r["restarted_readouts"])
            assert r["peak_deferred_vec_bytes"] == 4 * j45.CHANNELS * r["peak_deferred_states"]
            assert r["resumed_s2_deferred_val_evals"] == r["resumed_s2_ran"] * r["peak_deferred_states"]
            for arm in ("resumed", "restarted", "generic"):
                assert r[f"{arm}_ties"] == r[f"{arm}_non_finite"] == 0
        assert sum(r["resumed_out"] == j58.OUT_CONFLICT for r in records) == 320
        assert sum(r["resumed_out"] == j58.OUT_SUPPORT for r in records) == 480
        assert 100 * sum(r["resumed_calls"] for r in records) <= 85 * sum(r["generic_calls"] for r in records)
        reads = sum(r["resumed_readouts"] for r in records)
        assert reads < sum(r["generic_readouts"] for r in records)
        assert 5 * reads <= 4 * sum(r["restarted_readouts"] for r in records)
