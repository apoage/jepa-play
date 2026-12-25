"""CPU tests for J63 two-gap sequential query planning.

No scored fits or checkpoint loading; tests cover:
- Store isolation, unordered key invariance, and clause-order invariance
- Enumeration of 2 matchings x 4 orientations = 8 completions
- Absence branch filtering and fail-closed GAP on impossible observation
- Independent symbolic oracle agreement and saved paired counts regeneration
"""
import json

import pytest

from experiments import chain_reader as j44
from experiments import gap_query as j62
from experiments import interior_gap as j61
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52
from experiments import two_gaps as j63


def _two_gap_fixture():
    # Component A: a -- x -- c (a -> x -> c)
    # Component B: b -- y -- d (b -> y -> d)
    vis_clauses = [
        j44.format_clause("a", "left", "x"),
        j44.format_clause("x", "left", "c"),
        j44.format_clause("b", "left", "y"),
        j44.format_clause("y", "left", "d"),
    ]
    vis_gold = [("a", "x"), ("x", "c"), ("b", "y"), ("y", "d")]
    vis_rows = list(zip(vis_gold, vis_clauses))
    return vis_rows, vis_gold


def test_enumeration_and_order_invariance():
    vis_rows, _vis_gold = _two_gap_fixture()
    keys_1, comps_1 = j63.enumerate_two_gap_completions(vis_rows)
    keys_2, comps_2 = j63.enumerate_two_gap_completions(list(reversed(vis_rows)))
    assert keys_1 == keys_2
    assert comps_1 == comps_2
    assert len(keys_1) == 4
    assert len(comps_1) == 8
    assert len(set(comps_1)) == 8


def test_absence_branch_and_fail_closed_gap():
    vis_rows, _vis_gold = _two_gap_fixture()
    keys, comps = j63.enumerate_two_gap_completions(vis_rows)
    # Force outcomes that differ on matching (first 4 vs last 4).
    hyp_outcomes = [0, 0, 0, 0, 1, 1, 1, 1]

    # Store containing only comps[-1] -> querying keys[0] (from comps[0]) hits absence branch.
    alt_e1, alt_e2 = comps[-1]
    store_clauses = [
        j44.format_clause(alt_e1[0], "left", alt_e1[1]),
        j44.format_clause(alt_e2[0], "left", alt_e2[1]),
    ]
    store = j62.ExactPairStore(store_clauses)

    def read_fn(clauses):
        out = []
        for cl in clauses:
            a, b = j44.extract_surface_names(cl)
            out.append(((a, b), cl))
        return out

    res = j63.run_connected_arm("adaptive", keys, comps, hyp_outcomes, store, read_fn)
    assert res["misses"] >= 1
    assert res["calls"] <= j63.MAX_CALLS_PER_TRIAL
    assert res["out"] in (0, 1)

    # Empty store makes all observations absent -> impossible under full_recon -> fail closed OUT_GAP.
    empty_store = j62.ExactPairStore([])
    res_empty = j63.run_connected_arm("full_recon", keys, comps, hyp_outcomes, empty_store, read_fn)
    assert res_empty["out"] == j63.OUT_GAP
    assert res_empty["misses"] == res_empty["calls"]


def test_independent_saved_counts_and_query_regeneration():
    path = j63.RESULT_JSON
    assert path.exists(), "Run experiments.two_gaps first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J63-two-gaps"
    assert payload["passed"] is True

    cfg = payload["config"]
    assert cfg["seeds"] == [3, 4]
    assert cfg["condition"] == "cut_both"
    assert len(payload["seeds"]) == 2

    for sr in payload["seeds"]:
        seed = sr["seed"]
        m = sr["metrics"]
        assert m["passed"] is True
        assert m["trials"] == j63.EXPECTED_TRIALS_PER_SEED
        assert m["hyp_total"] == j63.EXPECTED_HYPOTHETICALS_PER_SEED
        assert m["adaptive"]["exact"] == j63.EXPECTED_TRIALS_PER_SEED
        assert m["adaptive"]["conflicts"] == j63.EXPECTED_CONFLICTS
        assert m["adaptive"]["supports"] == j63.EXPECTED_SUPPORTS
        assert m["lexical"]["exact"] == j63.EXPECTED_TRIALS_PER_SEED
        assert m["offline"]["non_gap_mistakes"] == 0
        assert m["adaptive"]["calls"] < m["lexical"]["calls"]
        assert m["ratio_adaptive_vs_full_recon"] <= j63.MAX_RATIO_VS_FULL_RECON

        all_q = j52.generate_queries(seed + cfg["query_seed_offset"])
        strat_q = j59.select_stratified_queries(all_q)
        assert len(strat_q) == j63.EXPECTED_GRAPHS_PER_SEED
        q_map = {int(q["query_id"]): q for q in strat_q}

        records = sr["records"]
        assert len(records) == j63.EXPECTED_TRIALS_PER_SEED
        for r in records:
            q = q_map[r["query_id"]]
            x_name, y_name = j44.parse_surface_question(q["question"])
            cuts = j61.build_interior_cuts(list(q["clauses"]), x_name, y_name)
            info = cuts["cut_both"]
            assert r["removed_idx"] == info["removed_indices"]
            orig_gold = [tuple(e) for e in q["gold_edges"]]
            full_truth = j61.directed_reachability_truth(orig_gold, x_name, y_name, r["goal"])
            assert r["ad_out"] == full_truth["expected_out"]
            assert r["lx_out"] == full_truth["expected_out"]
            assert r["fr_out"] == full_truth["expected_out"]
            assert r["hyp_outcomes"] == r["oracle_outcomes"]
            assert r["ad_calls"] <= j63.MAX_CALLS_PER_TRIAL
            assert r["lx_calls"] <= j63.MAX_CALLS_PER_TRIAL
            assert r["fr_calls"] <= j63.MAX_CALLS_PER_TRIAL
            assert r["ties"] == r["non_finite"] == 0
            if r["off_out"] != j63.OUT_GAP:
                assert r["off_out"] == full_truth["expected_out"]
            assert len(r["ad_trace"]) == r["ad_calls"]
            assert len(r["lx_trace"]) == r["lx_calls"]
            assert len(r["fr_trace"]) == r["fr_calls"]
            _verify_saved_plan(r, orig_gold)


def _verify_saved_plan(record, gold):
    """Rebuild the observation table independently and replay all three traces."""
    from itertools import combinations, product

    keys = [tuple(k) for k in record["candidate_keys"]]
    assert len(set(keys)) == 4
    worlds = []
    for a, b in combinations(sorted(keys), 2):
        if set(a).isdisjoint(b):
            worlds.extend(product((a, a[::-1]), (b, b[::-1])))
    assert len(worlds) == 8
    assert tuple(sorted(gold[i] for i in record["removed_idx"])) in [
        tuple(sorted(w)) for w in worlds
    ]

    def observe(edges, key):
        return "forward" if key in edges else "reverse" if key[::-1] in edges else "absent"

    outcomes = record["hyp_outcomes"]

    def choose(ids, arm):
        if len(ids) == 1 or (arm != "fr" and len({outcomes[i] for i in ids}) == 1):
            return 0, None
        options = []
        for key in sorted(keys):
            groups = {}
            for i in ids:
                groups.setdefault(observe(worlds[i], key), []).append(i)
            if len(groups) > 1:
                if arm != "ad":
                    return None, key
                options.append((len(ids) + sum(choose(g, arm)[0] for g in groups.values()), key))
        return min(options)

    assert choose(range(8), "ad")[0] == record["ad_pred_total"]
    for arm in ("ad", "lx", "fr"):
        ids = list(range(8))
        for step in record[f"{arm}_trace"]:
            key = tuple(step["key"])
            assert key == choose(ids, arm)[1]
            assert step["obs"] == observe(gold, key)
            ids = [i for i in ids if observe(worlds[i], key) == step["obs"]]
        assert ids and choose(ids, arm)[1] is None
        assert {outcomes[i] for i in ids} == {record[f"{arm}_out"]}
