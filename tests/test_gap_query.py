"""CPU tests for J62 counterfactual gap querying.

No scored fits or checkpoint loading; tests cover:
- ExactPairStore isolation and unordered key invariance
- infer_gap_pair on intact vs single-cut prompts
- Independent symbolic oracle on both orientations
- Indistinguishable visible prompts differing in hidden completion
- Independent saved paired counts and query regeneration
"""
import json

import numpy as np
import pytest

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import gap_query as j62
from experiments import interior_gap as j61
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52


def _analytic_params():
    read = np.zeros((j45.CHANNELS, len(j45.CLASSES)), dtype=np.float32)
    w_fwd = np.zeros((j45.CHANNELS, j45.CHANNELS), dtype=np.float32)
    w_fwd[0, 1] = 1.0
    w_fwd[1, 1] = 1.0
    w_rev = np.zeros((j45.CHANNELS, j45.CHANNELS), dtype=np.float32)
    w_rev[0, 2] = 1.0
    w_rev[2, 2] = 1.0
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
    w = np.zeros((j45.CHANNELS + 1,), dtype=np.float32)
    w[1] = left_val
    w[2] = right_val
    return w


def _two_hidden_completions():
    # Route 0: x -> a -> m -> y (intact x->y)
    # Route 1: y -> n ? b -> x (missing edge between n and b)
    base_clauses = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "m"),
        j44.format_clause("m", "left", "y"),
        j44.format_clause("y", "left", "n"),
        j44.format_clause("b", "left", "x"),
    ]
    base_gold = [("x", "a"), ("a", "m"), ("m", "y"), ("y", "n"), ("b", "x")]
    # Completion A: n -> b (creates y->x, so CONFLICT)
    cl_conflict = base_clauses + [j44.format_clause("n", "left", "b")]
    # Completion B: b -> n (no y->x, so SUPPORT for left)
    cl_support = base_clauses + [j44.format_clause("b", "left", "n")]
    return list(zip(base_gold, base_clauses)), base_gold, cl_conflict, cl_support


def test_store_isolation_and_key_invariance():
    _rows, _gold, cl_conflict, _cl_support = _two_hidden_completions()
    store = j62.ExactPairStore(cl_conflict)
    assert store.fetch(("n", "b")) == j44.format_clause("n", "left", "b")
    assert store.fetch(("b", "n")) == j44.format_clause("n", "left", "b")
    assert store.calls == 2
    assert store.requested_keys == [("b", "n"), ("b", "n")]
    assert store.fetch(("a", "b")) is None

    # Offline mode refuses a store object.
    with pytest.raises(ValueError, match="Offline mode must not receive a store"):
        j62.run_policy_trial(
            "x", "y", "left", _rows, _analytic_params(),
            _head_weights(1.0, -1.0), _head_weights(1.0, 1.0),
            mode="offline", store=store,
        )


def test_gap_inference_and_indistinguishable_hidden_completions():
    vis_rows, vis_gold, cl_conflict, cl_support = _two_hidden_completions()
    assert j62.infer_gap_pair(vis_rows) == ("b", "n")

    # Independent symbolic oracle: left goal differs (CONFLICT vs SUPPORT)
    oracle_left = j62.symbolic_oracle_needs_request(vis_gold, ("b", "n"), "x", "y", "left")
    assert oracle_left["needs_request"] is True
    assert {oracle_left["out_uv"], oracle_left["out_vu"]} == {j58.OUT_CONFLICT, j58.OUT_SUPPORT}

    # Offline returns distinct GAP abstention and makes zero store calls.
    off_res = j62.run_policy_trial(
        "x", "y", "left", vis_rows, _analytic_params(),
        _head_weights(1.0, -1.0), _head_weights(1.0, 1.0),
        mode="offline", store=None,
    )
    assert off_res["out"] == j62.OUT_GAP
    assert off_res["store_calls"] == 0
    assert off_res["requested"] is False
    assert off_res["hyp_readouts"] > 0

    # Connected distinguishes the two indistinguishable visible prompts via exact-pair fetch.
    def read_fn(clauses):
        out = []
        for cl in clauses:
            a, b = j44.extract_surface_names(cl)
            out.append(((a, b), cl))
        return out

    store_c = j62.ExactPairStore(cl_conflict)
    res_c = j62.run_policy_trial(
        "x", "y", "left", vis_rows, _analytic_params(),
        _head_weights(1.0, -1.0), _head_weights(1.0, 1.0),
        mode="connected", store=store_c, read_clause_fn=read_fn,
    )
    assert res_c["out"] == j58.OUT_CONFLICT
    assert res_c["requested"] is True
    assert res_c["requested_key"] == ["b", "n"]
    assert res_c["store_calls"] == 1

    store_s = j62.ExactPairStore(cl_support)
    res_s = j62.run_policy_trial(
        "x", "y", "left", vis_rows, _analytic_params(),
        _head_weights(1.0, -1.0), _head_weights(1.0, 1.0),
        mode="connected", store=store_s, read_clause_fn=read_fn,
    )
    assert res_s["out"] == j58.OUT_SUPPORT
    assert res_s["requested"] is True
    assert res_s["requested_key"] == ["b", "n"]
    assert res_s["store_calls"] == 1


def test_independent_saved_counts_and_query_regeneration():
    path = j62.RESULT_JSON
    assert path.exists(), "Run experiments.gap_query first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J62-gap-query"
    assert payload["passed"] is True

    cfg = payload["config"]
    assert cfg["seeds"] == [3, 4]
    assert len(payload["seeds"]) == 2

    for sr in payload["seeds"]:
        seed = sr["seed"]
        m = sr["metrics"]
        assert m["passed"] is True
        assert m["trials"] == j62.EXPECTED_TRIALS_PER_SEED
        assert m["connected"]["exact"] == j62.EXPECTED_TRIALS_PER_SEED
        assert m["connected"]["conflicts"] == j62.EXPECTED_CONFLICTS
        assert m["connected"]["supports"] == j62.EXPECTED_SUPPORTS
        assert m["connected"]["wrong_keys"] == 0
        assert m["offline"]["non_gap_mistakes"] == 0
        assert m["offline"]["calls"] == 0
        assert m["j61_endorsements_blocked"] == j62.EXPECTED_J61_HIDDEN_ENDORSEMENTS
        assert m["controls"]["symbolic_oracle"]["matched_connected"] is True
        assert m["controls"]["always_fetch"]["calls"] == j62.EXPECTED_ALWAYS_FETCH_CALLS
        assert m["request_ratio_vs_always_fetch"] <= j62.MAX_REQUEST_RATIO

        all_q = j52.generate_queries(seed + cfg["query_seed_offset"])
        strat_q = j59.select_stratified_queries(all_q)
        assert len(strat_q) == j62.EXPECTED_GRAPHS_PER_SEED
        q_map = {int(q["query_id"]): q for q in strat_q}

        records = sr["records"]
        assert len(records) == j62.EXPECTED_TRIALS_PER_SEED
        seen_keys = set()
        for r in records:
            key = (r["query_id"], r["goal"], r["cond"])
            assert key not in seen_keys
            seen_keys.add(key)

            q = q_map[r["query_id"]]
            x_name, y_name = j44.parse_surface_question(q["question"])
            cuts = j61.build_interior_cuts(list(q["clauses"]), x_name, y_name)
            info = cuts[r["cond"]]
            assert r["removed_idx"] == info["removed_indices"]
            orig_gold = [tuple(e) for e in q["gold_edges"]]
            full_truth = j61.directed_reachability_truth(orig_gold, x_name, y_name, r["goal"])
            assert r["conn_out"] == full_truth["expected_out"]
            assert r["off_calls"] == 0
            if r["off_out"] != j62.OUT_GAP:
                assert r["off_out"] == full_truth["expected_out"]
            if r["conn_requested"]:
                assert r["conn_key"] == r["expected_gap_key"]
                assert r["conn_calls"] == 1
            else:
                assert r["conn_calls"] == 0
            assert r["af_out"] == full_truth["expected_out"]
            assert r["conn_requested"] == (r["off_out"] == j62.OUT_GAP)
            assert r["ties"] == r["non_finite"] == 0
            if r["removed_idx"]:
                idx, = r["removed_idx"]
                pair = orig_gold[idx]
                assert sorted(pair) == r["expected_gap_key"]
                remaining = [e for i, e in enumerate(orig_gold) if i != idx]
                outcomes = {
                    j61.directed_reachability_truth(remaining + [e], x_name, y_name, r["goal"])["expected_out"]
                    for e in (pair, pair[::-1])
                }
                assert r["conn_requested"] == (len(outcomes) == 2)
            else:
                assert not r["conn_requested"]
        for arm, field in (("connected_fetch", "conn_calls"), ("always_fetch", "af_calls")):
            stats = m["edge_stats"][arm]
            assert stats["correct"] == stats["total"] == sum(r[field] for r in records)
            assert stats["ties"] == 0
