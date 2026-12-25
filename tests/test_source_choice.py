"""CPU tests for J66 source-choice planner.

No scored fits or checkpoint loading; tests cover:
- Store isolation between fallible standard and always-original trusted stores
- Actual source/pair decisions and no repeated (source, key) actions
- Fail-closed GAP on impossible observation
- Independent symbolic oracle and saved paired gates regenerating queries
"""
import json

from experiments import chain_reader as j44
from experiments import gap_query as j62
from experiments import interior_gap as j61
from experiments import proof_stream as j59
from experiments import route_reads as j52
from experiments import source_choice as j66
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


def test_build_worlds_and_store_isolation():
    vis_rows, _vis_gold = _two_gap_fixture()
    keys, comps = j63.enumerate_two_gap_completions(vis_rows)
    hyp_outcomes = [0, 0, 0, 0, 1, 1, 1, 1]
    worlds = j66.build_source_choice_worlds(keys, comps, hyp_outcomes)
    assert len(worlds) == 24

    e1, e2 = comps[0]
    rev_e1 = (e1[1], e1[0])
    std_store = j62.ExactPairStore(
        [j44.format_clause(rev_e1[0], "left", rev_e1[1]), j44.format_clause(e2[0], "left", e2[1])]
    )
    tr_store = j62.ExactPairStore(
        [j44.format_clause(e1[0], "left", e1[1]), j44.format_clause(e2[0], "left", e2[1])]
    )

    def read_fn(clauses):
        return [(j44.extract_surface_names(cl), cl) for cl in clauses]

    res = j66.run_source_choice_planner(
        keys,
        worlds,
        {"standard": std_store, "trusted": tr_store},
        {"standard": read_fn, "trusted": read_fn},
    )
    assert res["out"] == hyp_outcomes[0]
    seen = set()
    for step in res["trace"]:
        action = (step["source"], tuple(step["key"]))
        assert action not in seen
        seen.add(action)
    assert res["cost"] == (
        res["calls_by_source"]["standard"] * j66.COST_STANDARD
        + res["calls_by_source"]["trusted"] * j66.COST_TRUSTED
    )


def test_fail_closed_impossible_observation():
    vis_rows, _vis_gold = _two_gap_fixture()
    keys, comps = j63.enumerate_two_gap_completions(vis_rows)
    hyp_outcomes = [0, 0, 0, 0, 1, 1, 1, 1]
    worlds = j66.build_source_choice_worlds(keys, comps, hyp_outcomes)

    e1, e2 = comps[0]
    store = j62.ExactPairStore(
        [j44.format_clause(e1[0], "left", e1[1]), j44.format_clause(e2[0], "left", e2[1])]
    )

    def read_invalid(clauses):
        return [(None, cl) for cl in clauses]

    res = j66.run_source_choice_planner(
        keys,
        worlds,
        {"standard": store, "trusted": store},
        {"standard": read_invalid, "trusted": read_invalid},
    )
    assert res["out"] == j66.OUT_GAP
    assert res["hits"] >= 1


def test_planner_chooses_optimal_no_repeat():
    vis_rows, _vis_gold = _two_gap_fixture()
    keys, comps = j63.enumerate_two_gap_completions(vis_rows)
    # Outcome constant -> should stop immediately with 0 cost.
    worlds = j66.build_source_choice_worlds(keys, comps, [2] * 8)
    total_cost, act = j66.plan_source_choice_optimal(keys, worlds, (1 << 24) - 1, 0)
    assert total_cost == 0
    assert act is None


def test_saved_gates_and_query_regeneration():
    path = j66.RESULT_JSON
    assert path.exists(), "Run experiments.source_choice first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J66-source-choice"
    assert payload["passed"] is True

    cfg = payload["config"]
    assert cfg["seeds"] == [3, 4]
    assert cfg["query_seed_offset"] == j66.QUERY_SEED_OFFSET
    assert cfg["cost_standard"] == j66.COST_STANDARD
    assert cfg["cost_trusted"] == j66.COST_TRUSTED
    assert len(payload["seeds"]) == 2

    for sr in payload["seeds"]:
        seed = sr["seed"]
        m = sr["metrics"]
        assert m["passed"] is True
        assert m["trials"] == j66.EXPECTED_TRIALS_PER_SEED
        assert m["conflicts"] == j66.EXPECTED_CONFLICTS_PER_SEED
        assert m["supports"] == j66.EXPECTED_SUPPORTS_PER_SEED
        assert m["primary"]["exact"] == j66.EXPECTED_TRIALS_PER_SEED
        assert m["trusted_only"]["exact"] == j66.EXPECTED_TRIALS_PER_SEED
        assert m["primary"]["cost"] < m["trusted_only"]["cost"]
        assert m["primary"]["tr_calls"] < m["trusted_only"]["tr_calls"]
        assert m["primary"]["std_calls"] > 0 and m["primary"]["tr_calls"] > 0

        all_q = j52.generate_queries(seed + cfg["query_seed_offset"])
        strat_q = j59.select_stratified_queries(all_q)
        assert len(strat_q) == j66.EXPECTED_GRAPHS_PER_SEED
        q_map = {int(q["query_id"]): q for q in strat_q}

        records = sr["records"]
        assert len(records) == j66.EXPECTED_TRIALS_PER_SEED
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
                    return j66.j58.OUT_UNPROVEN
                return j66.j58.OUT_CONFLICT if (end, start) in closure else j66.j58.OUT_SUPPORT

            assert label(original) == r["full_out"]
            assert r["pr_out"] == r["full_out"]
            assert r["to_out"] == r["full_out"]
            if r["so_out"] == j66.OUT_GAP:
                assert r["pr_out"] == r["full_out"]

            seen_pr = set()
            for step in r["pr_trace"]:
                src = step["source"]
                key = tuple(step["key"])
                assert (src, key) not in seen_pr
                seen_pr.add((src, key))
                edges = observed if src == "standard" else original
                obs = "forward" if key in edges else "reverse" if key[::-1] in edges else "absent"
                assert step["obs"] == obs
            assert len(r["pr_trace"]) == r["pr_std_calls"] + r["pr_tr_calls"]
            assert r["pr_cost"] == (
                r["pr_std_calls"] * j66.COST_STANDARD + r["pr_tr_calls"] * j66.COST_TRUSTED
            )
            assert len(r["to_trace"]) == r["to_tr_calls"]
            assert r["to_cost"] == r["to_tr_calls"] * j66.COST_TRUSTED
            assert len(r["so_trace"]) == r["so_std_calls"]
            assert len(r["hyp_outcomes"]) == 8

        assert len({(r["query_id"], r["goal"], r["cond"]) for r in records}) == 216
        charges = m["hyp_readouts"]
        grouped = {}
        for r in records:
            key = (r["query_id"], r["goal"])
            assert r["hyp_readouts"] == grouped.setdefault(key, r["hyp_readouts"]) > 0
        assert len(grouped) == 72
        assert charges["executed"] == sum(grouped.values())
        assert charges["primary"] == charges["trusted_only"] == charges["standard_only"] == 3 * charges["executed"]
