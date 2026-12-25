"""CPU tests for J65 flipped-store planner.

No scored fits or checkpoint loading; tests cover:
- Direction reversal preserving relation wording
- Indistinguishable corruption collapsing to GAP
- Fail-closed GAP on impossible observation
- Store isolation and independent symbolic oracle
- Saved paired gates and query regeneration
"""
import json

from experiments import chain_reader as j44
from experiments import flipped_store as j65
from experiments import gap_query as j62
from experiments import interior_gap as j61
from experiments import partial_store as j64
from experiments import proof_stream as j59
from experiments import route_reads as j52
from experiments import two_gaps as j63


def _two_gap_fixture():
    vis_clauses = [
        j44.format_clause("a", "left", "x"),
        j44.format_clause("x", "left", "c"),
        j44.format_clause("b", "left", "y"),
        j44.format_clause("y", "left", "d"),
    ]
    vis_gold = [("a", "x"), ("x", "c"), ("b", "y"), ("y", "d")]
    vis_rows = list(zip(vis_gold, vis_clauses))
    return vis_rows, vis_gold


def test_reverse_clause_preserves_wording():
    cl_left = j44.format_clause("alpha", "left", "beta")
    rev_left = j65.reverse_clause_preserving_wording(cl_left)
    assert j44.extract_surface_names(rev_left) == ("beta", "alpha")
    assert "left" in rev_left

    cl_right = j44.format_clause("alpha", "right", "beta")
    rev_right = j65.reverse_clause_preserving_wording(cl_right)
    assert j44.extract_surface_names(rev_right) == ("beta", "alpha")
    assert "right" in rev_right


def test_indistinguishable_corruption_collapses_to_gap():
    vis_rows, _vis_gold = _two_gap_fixture()
    keys, comps = j63.enumerate_two_gap_completions(vis_rows)
    # Give opposite outcomes to comp[0] and its first-edge reversal.
    hyp_outcomes = [0] * 8
    e1, e2 = comps[0]
    rev_idx = comps.index(((e1[1], e1[0]), e2))
    hyp_outcomes[rev_idx] = 1

    groups = j65.build_flip_groups(keys, comps, hyp_outcomes)
    assert sum(g["weight"] for g in groups) == 24
    # Observing comp[0] directly can arise from intact comp[0] or reversed rev_idx.
    sig = tuple(j64._observe_edges((e1, e2), k) for k in keys)
    matching = [g for g in groups if g["sig"] == sig]
    assert len(matching) == 1
    assert matching[0]["weight"] >= 2
    assert matching[0]["label"] == j65.OUT_GAP


def test_fail_closed_impossible_observation():
    vis_rows, _vis_gold = _two_gap_fixture()
    keys, comps = j63.enumerate_two_gap_completions(vis_rows)
    hyp_outcomes = [0, 0, 0, 0, 1, 1, 1, 1]
    groups = j65.build_flip_groups(keys, comps, hyp_outcomes)

    def read_fn_invalid(clauses):
        return [(None, cl) for cl in clauses]

    full_store = j62.ExactPairStore(
        [j44.format_clause(e[0], "left", e[1]) for e in comps[0]]
    )
    res = j64.run_partial_planner(keys, groups, full_store, read_fn_invalid)
    assert res["out"] == j65.OUT_GAP
    assert res["hits"] >= 1


def test_store_isolation_and_symbolic_oracle():
    vis_rows, vis_gold = _two_gap_fixture()
    keys, comps = j63.enumerate_two_gap_completions(vis_rows)
    e1, e2 = comps[0]
    label = j65.independent_attainable_label(
        keys, vis_gold, vis_gold + [e1, e2], "x", "y", "left"
    )
    assert isinstance(label, int)


def test_saved_gates_and_query_regeneration():
    path = j65.RESULT_JSON
    assert path.exists(), "Run experiments.flipped_store first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J65-flipped-store"
    assert payload["passed"] is True

    cfg = payload["config"]
    assert cfg["seeds"] == [3, 4]
    assert cfg["query_seed_offset"] == j65.QUERY_SEED_OFFSET
    assert len(payload["seeds"]) == 2

    for sr in payload["seeds"]:
        seed = sr["seed"]
        m = sr["metrics"]
        assert m["passed"] is True
        assert m["trials"] == j65.EXPECTED_TRIALS_PER_SEED
        assert m["primary"]["match_attainable"] == j65.EXPECTED_TRIALS_PER_SEED
        assert m["primary"]["wrong_non_gap"] == 0
        assert m["primary"]["flip_non_gap"] >= j65.MIN_FLIP_NON_GAP
        assert m["primary"]["calls"] < j65.SCAN_ALL_CALLS_PER_SEED
        assert (
            m["control"]["flip_missed_conflict"] >= 1
            or m["control"]["flip_false_support"] >= 1
        )

        all_q = j52.generate_queries(seed + cfg["query_seed_offset"])
        strat_q = j59.select_stratified_queries(all_q)
        assert len(strat_q) == j65.EXPECTED_GRAPHS_PER_SEED
        q_map = {int(q["query_id"]): q for q in strat_q}

        records = sr["records"]
        assert len(records) == j65.EXPECTED_TRIALS_PER_SEED
        for r in records:
            q = q_map[r["query_id"]]
            x_name, y_name = j44.parse_surface_question(q["question"])
            cuts = j61.build_interior_cuts(list(q["clauses"]), x_name, y_name)
            removed = cuts["cut_both"]["removed_indices"]
            original = [tuple(e) for e in q["gold_edges"]]
            observed = original.copy()
            if r["cond"] != "intact":
                idx = removed[{"flip_first": 0, "flip_second": 1}[r["cond"]]]
                observed[idx] = observed[idx][::-1]

            def label(edges):
                closure = set(edges)
                for node in sorted({v for edge in edges for v in edge}):
                    closure |= {(a, d) for a, b in closure for c, d in closure if b == c == node}
                start, end = (x_name, y_name) if r["goal"] == "left" else (y_name, x_name)
                if (start, end) not in closure:
                    return j65.j58.OUT_UNPROVEN
                return j65.j58.OUT_CONFLICT if (end, start) in closure else j65.j58.OUT_SUPPORT

            assert label(original) == r["full_out"]
            assert label(observed) == r["ct_out"]
            possible = {label(observed)}
            for i in removed:
                variant = observed.copy()
                variant[i] = variant[i][::-1]
                possible.add(label(variant))
            assert r["attainable"] == (possible.pop() if len(possible) == 1 else j65.OUT_GAP)
            for arm in ("pr", "ct"):
                seen = set()
                for step in r[f"{arm}_trace"]:
                    key = tuple(step["key"])
                    assert key not in seen
                    seen.add(key)
                    obs = "forward" if key in observed else "reverse" if key[::-1] in observed else "absent"
                    assert step["obs"] == obs
            assert r["pr_out"] == r["attainable"]
            if r["pr_out"] != j65.OUT_GAP:
                assert r["pr_out"] == r["full_out"]
            assert len(r["pr_trace"]) == r["pr_calls"]
            assert len(r["ct_trace"]) == r["ct_calls"]
        assert len({(r["query_id"], r["goal"], r["cond"]) for r in records}) == 216
        charges = m["hyp_readouts"]
        grouped = {}
        for r in records:
            key = (r["query_id"], r["goal"])
            assert r["hyp_readouts"] == grouped.setdefault(key, r["hyp_readouts"]) > 0
        assert len(grouped) == 72
        assert charges["executed"] == sum(grouped.values())
        assert charges["primary"] == charges["control"] == 3 * charges["executed"]
        assert charges["primary"] == sum(r["hyp_readouts"] for r in records)
