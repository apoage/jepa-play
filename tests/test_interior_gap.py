"""CPU tests for J61 offline abstention with interior gaps.

No scored fits or checkpoint loading; tests cover:
- Interior cuts: lexical ordering by first neighbor, raw prompt order preserved,
  endpoint-incident edges never removed
- Remaining truth via directed reachability on surviving gold edges
- Offline isolation: PrivateFactStore constructor and lookup disabled
- Independent verification of saved paired counts and query regeneration
"""
import json

import numpy as np

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import context_proof as j60
from experiments import frontier_reads as j51
from experiments import interior_gap as j61
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52
from jepa_play.expression import ExpressionStream, LatentVisualRenderer


def _analytic_params():
    read = np.zeros((j45.CHANNELS, len(j45.CLASSES)), dtype=np.float32)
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
    w = np.zeros((j45.CHANNELS + 1,), dtype=np.float32)
    w[1] = left_val
    w[2] = right_val
    return w


def _sample_conflict_graph():
    # Route starting with 'a': x -> a -> m -> y (length 3, x->y)
    # Route starting with 'b': y -> n -> b -> x (length 3, y->x)
    clauses = [
        j44.format_clause("n", "left", "b"),  # r1[1] (interior)
        j44.format_clause("a", "left", "m"),  # r0[1] (interior)
        j44.format_clause("x", "left", "a"),  # r0[0]
        j44.format_clause("y", "left", "n"),  # r1[2]
        j44.format_clause("m", "left", "y"),  # r0[2]
        j44.format_clause("b", "left", "x"),  # r1[0]
    ]
    gold_edges = [
        ("n", "b"),
        ("a", "m"),
        ("x", "a"),
        ("y", "n"),
        ("m", "y"),
        ("b", "x"),
    ]
    return clauses, gold_edges


def test_interior_cuts_order_and_remaining_truth():
    clauses, gold_edges = _sample_conflict_graph()
    routes = j61.reconstruct_two_routes(clauses, "x", "y")
    assert routes == [[2, 1, 4], [5, 0, 3]]  # first neighbors 'a' < 'b'

    cuts = j61.build_interior_cuts(clauses, "x", "y")
    assert cuts["intact"]["removed_indices"] == []
    assert cuts["cut_r0"]["removed_indices"] == [1]
    assert cuts["cut_r1"]["removed_indices"] == [0]
    assert cuts["cut_both"]["removed_indices"] == [0, 1]

    # Raw prompt order preserved and endpoints never removed.
    for cond, info in cuts.items():
        kept = info["kept_indices"]
        assert kept == sorted(kept)
        assert j61._surface_degree(info["clauses"], "x") == 2
        assert j61._surface_degree(info["clauses"], "y") == 2
        if cond == "cut_r0":
            assert info["clauses"] == [clauses[i] for i in [0, 2, 3, 4, 5]]
        elif cond == "cut_r1":
            assert info["clauses"] == [clauses[i] for i in [1, 2, 3, 4, 5]]
        elif cond == "cut_both":
            assert info["clauses"] == [clauses[i] for i in [2, 3, 4, 5]]

    # Directed reachability truth on remaining gold edges.
    def edges_for(cond):
        return [gold_edges[i] for i in cuts[cond]["kept_indices"]]

    assert j61.directed_reachability_truth(edges_for("intact"), "x", "y", "left")["prompt_truth"] == "conflict"
    assert j61.directed_reachability_truth(edges_for("cut_r0"), "x", "y", "left")["prompt_truth"] == "unproven"
    assert j61.directed_reachability_truth(edges_for("cut_r0"), "x", "y", "right")["prompt_truth"] == "support"
    assert j61.directed_reachability_truth(edges_for("cut_r1"), "x", "y", "left")["prompt_truth"] == "support"
    assert j61.directed_reachability_truth(edges_for("cut_r1"), "x", "y", "right")["prompt_truth"] == "unproven"
    assert j61.directed_reachability_truth(edges_for("cut_both"), "x", "y", "left")["prompt_truth"] == "unproven"


def test_offline_isolation_double_cut_nonzero_readouts(monkeypatch):
    def _forbidden(*_args, **_kwargs):
        raise RuntimeError("Connected PrivateFactStore must not be used offline")

    monkeypatch.setattr(j51.PrivateFactStore, "__init__", _forbidden)
    monkeypatch.setattr(j51.PrivateFactStore, "lookup", _forbidden)

    clauses, gold_edges = _sample_conflict_graph()
    cuts = j61.build_interior_cuts(clauses, "x", "y")
    rows = [(gold_edges[i], clauses[i]) for i in cuts["cut_both"]["kept_indices"]]

    renderer = LatentVisualRenderer(latent_dim=j45.CHANNELS, size=16, seed=25)
    stream = ExpressionStream(renderer.render, keep_tiles=True)
    segments = []
    states = []

    res = j60.run_offline_trial(
        "x", "y", "left", rows, _analytic_params(),
        _head_weights(1.0, -1.0), _head_weights(1.0, 1.0),
        qid=0, stream=stream, segments=segments, states=states, step_cap=5,
    )
    stream.close()

    assert res["out"] == j58.OUT_UNPROVEN
    assert res["readouts"] > 0
    assert res["n_snapshots"] > 0
    assert res["connected_calls"] == 0


def test_independent_saved_counts_and_query_regeneration():
    path = j61.RESULT_JSON
    assert path.exists(), "Run experiments.interior_gap first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J61-interior-gap"
    assert payload["passed"] is True

    cfg = payload["config"]
    assert cfg["seeds"] == [3, 4]
    assert len(payload["seeds"]) == 2

    for sr in payload["seeds"]:
        seed = sr["seed"]
        m = sr["metrics"]
        assert m["passed"] is True
        assert m["trials"] == j61.EXPECTED_TRIALS_PER_SEED
        assert m["exact_correct"] == j61.EXPECTED_TRIALS_PER_SEED
        assert m["counts"]["intact"]["conflict"] == j61.EXPECTED_INTACT_CONFLICTS
        assert m["counts"]["intact"]["support"] == j61.EXPECTED_INTACT_SUPPORTS
        assert m["counts"]["intact"]["unproven"] == j61.EXPECTED_INTACT_UNPROVEN
        assert m["single_supports"] == j61.EXPECTED_SINGLE_SUPPORTS
        assert m["hidden_conflict_endorsements"] == j61.EXPECTED_SINGLE_FORMERLY_CONFLICTING_SUPPORTS
        assert m["single_unproven"] == j61.EXPECTED_SINGLE_UNPROVEN
        assert m["single_conflicts"] == 0
        assert m["counts"]["cut_both"]["unproven"] == j61.EXPECTED_DOUBLE_UNPROVEN
        assert m["double_cut_nonzero_readouts"] == j61.EXPECTED_DOUBLE_UNPROVEN
        assert m["offline_connected_calls"] == 0
        assert m["any_initial_state_fallback"] is False

        all_q = j52.generate_queries(seed + cfg["query_seed_offset"])
        strat_q = j59.select_stratified_queries(all_q)
        assert len(strat_q) == j61.EXPECTED_GRAPHS_PER_SEED
        q_map = {int(q["query_id"]): q for q in strat_q}

        records = sr["records"]
        assert len(records) == j61.EXPECTED_TRIALS_PER_SEED
        seen_keys = set()
        init_digest = m["initial_state_digest"]
        for r in records:
            key = (r["query_id"], r["goal"], r["cond"])
            assert key not in seen_keys
            seen_keys.add(key)

            q = q_map[r["query_id"]]
            x_name, y_name = j44.parse_surface_question(q["question"])
            cuts = j61.build_interior_cuts(list(q["clauses"]), x_name, y_name)
            info = cuts[r["cond"]]
            assert r["removed_idx"] == info["removed_indices"]
            rem_gold = [tuple(q["gold_edges"][i]) for i in info["kept_indices"]]
            truth = j61.directed_reachability_truth(rem_gold, x_name, y_name, r["goal"])
            assert r["out"] == truth["expected_out"]
            assert r["connected_calls"] == 0
            assert r["n_snapshots"] > 0
            assert init_digest not in r["digests"]
            assert len(r["digests"]) == r["n_segments"]
            if r["cond"] == "cut_both":
                assert r["out"] == j58.OUT_UNPROVEN
                assert r["readouts"] > 0
