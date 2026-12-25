"""Unit tests for J49 two-route graphs (no scored fits or checkpoint loads)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_messages as j45
from experiments import two_routes as j49


def test_generate_queries_integrity_and_surface_truth():
    q1 = j49.generate_queries(3)
    q2 = j49.generate_queries(3)
    assert [q["query_id"] for q in q1] == [q["query_id"] for q in q2]
    assert [q["clauses"] for q in q1] == [q["clauses"] for q in q2]

    ig = j49.check_queries_integrity(q1)
    assert ig["total_queries"] == 360
    assert ig["distinct_names_ok"] is True
    assert ig["clause_count_ok"] is True
    assert ig["balance_ok"] is True

    for q in q1:
        x_name, y_name = j49.j44.parse_surface_question(q["question"])
        sym = j49.symbolic_both_directions(q["gold_edges"], x_name, y_name)
        s1, s2 = q["status_pair"][0], q["status_pair"][1]
        assert sym == j49.status_pair_truth(s1, s2)
        assert sym == q["truth"]


def test_symbolic_both_directions_fixtures():
    edges_l = [("a", "b"), ("b", "c")]
    edges_r = [("c", "b"), ("b", "a")]
    edges_both = edges_l + [("a", "d"), ("d", "c"), ("c", "e"), ("e", "a")]
    edges_none = [("a", "b"), ("c", "b")]
    assert j49.symbolic_both_directions(edges_l, "a", "c") == j49.CLASS_TO_ID["left"]
    assert j49.symbolic_both_directions(edges_r, "a", "c") == j49.CLASS_TO_ID["right"]
    assert j49.symbolic_both_directions(edges_both, "a", "c") == j49.CLASS_TO_ID["conflict"]
    assert j49.symbolic_both_directions(edges_none, "a", "c") == j49.CLASS_TO_ID["unknown"]


def test_decide_from_trace_order_and_tie_fixtures():
    # No signal everywhere -> unknown
    logits = np.zeros((9, 3), dtype=np.float32)
    sig = np.zeros((9,), dtype=bool)
    trace, primary, first_dec = j49.decide_from_trace(logits, sig)
    assert trace == ["no_signal"] * 9
    assert primary == j49.CLASS_TO_ID["unknown"]
    assert first_dec == j49.CLASS_TO_ID["unknown"]

    # Tie at t=1, unknown at t=2, left at t=3, right at t=5 -> conflict, first_dec=left
    logits = np.zeros((9, 3), dtype=np.float32)
    sig = np.zeros((9,), dtype=bool)
    sig[[0, 1, 2, 4]] = True
    logits[0] = [1.0, 1.0, 0.0]       # tie
    logits[1] = [0.0, 0.0, 2.0]       # unknown
    logits[2] = [2.0, 0.0, 0.0]       # left
    logits[4] = [0.0, 2.0, 0.0]       # right
    trace, primary, first_dec = j49.decide_from_trace(logits, sig)
    assert trace[0] == "tie"
    assert trace[1] == "unknown"
    assert trace[2] == "left"
    assert trace[3] == "no_signal"
    assert trace[4] == "right"
    assert primary == j49.CLASS_TO_ID["conflict"]
    assert first_dec == j49.CLASS_TO_ID["left"]

    # Singleton right after ties -> right
    logits = np.zeros((9, 3), dtype=np.float32)
    sig = np.zeros((9,), dtype=bool)
    sig[[1, 3]] = True
    logits[1] = [1.0, 1.0, 1.0]       # tie
    logits[3] = [0.0, 3.0, 0.0]       # right
    trace, primary, first_dec = j49.decide_from_trace(logits, sig)
    assert primary == j49.CLASS_TO_ID["right"]
    assert first_dec == j49.CLASS_TO_ID["right"]


def test_trace_all_steps_matches_j45_forward_one():
    import jax.numpy as jnp

    params = j45.init_params(0)
    # Two-route graph: 0->1->2->3 (len 3 fwd) and 3->4->5->6->0 (len 4 rev)
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0)]
    A = np.zeros((j49.MAX_NODES, j49.MAX_NODES), dtype=np.float32)
    for u, v in edges:
        A[u, v] = 1.0
    A_j = jnp.asarray(A)
    logits_seq, sig_seq = j49.trace_all_steps_one(params, A_j, 0, 3, cap=9)
    logits_np = np.asarray(logits_seq, dtype=np.float32)
    sig_np = np.asarray(sig_seq, dtype=bool)
    assert logits_np.shape == (9, 3)
    assert sig_np.shape == (9,)
    # Steps 1, 2 cannot reach node 3 from node 0.
    assert not sig_np[0]
    assert not sig_np[1]
    assert sig_np[2]
    for step in range(1, 10):
        ref = np.asarray(j45.forward_one(params, A_j, 0, 3, step), dtype=np.float32)
        np.testing.assert_allclose(logits_np[step - 1], ref, rtol=1e-5, atol=1e-6)


def test_compute_metrics_gate_reconstruction():
    records = []
    for pair in j49.LENGTH_PAIRS:
        for s1, s2 in j49.STATUS_PAIRS:
            truth = j49.status_pair_truth(s1, s2)
            for _ in range(j49.EXAMPLES_PER_CELL):
                records.append({
                    "lengths": list(pair),
                    "status_pair": f"{s1}{s2}",
                    "truth": truth,
                    "primary": truth,
                    "first_arrival": truth if truth != j49.CLASS_TO_ID["conflict"] else j49.CLASS_TO_ID["left"],
                    "first_decisive": truth if truth != j49.CLASS_TO_ID["conflict"] else j49.CLASS_TO_ID["left"],
                    "symbolic_both": truth,
                })
    edge_stats = {"correct": 10, "total": 10, "acc": 1.0, "ties": 0}
    m = j49.compute_metrics(records, edge_stats, leakage_passed=True)
    assert m["gate"]["passed"] is True
    for pk in ("3,4", "3,5"):
        assert m["by_pair"][pk]["gate"]["passed"] is True
        assert m["by_pair"][pk]["methods"]["primary"]["accepted_wrong_direction"] == 0
        assert m["by_pair"][pk]["methods"]["first_arrival"]["accepted_wrong_direction"] == 40
        assert m["by_pair"][pk]["late_vote_diagnostics"]["repaired_error"] == 40

    # Flip one conflict row to 'left' -> gate must fail due to both conflict<40 and wrong_dir>0.
    records[0]["primary"] = j49.CLASS_TO_ID["left"]
    if records[0]["truth"] != j49.CLASS_TO_ID["conflict"]:
        for r in records:
            if r["truth"] == j49.CLASS_TO_ID["conflict"]:
                r["primary"] = j49.CLASS_TO_ID["left"]
                break
    m_fail = j49.compute_metrics(records, edge_stats, leakage_passed=True)
    assert m_fail["gate"]["passed"] is False


def test_saved_traces_and_gates_against_surface():
    import json
    from collections import Counter

    report = json.loads(j49.RESULT_JSON.read_text())
    passed = []
    assert set(report["seeds"]) == {"3", "4"}
    for seed, result in report["seeds"].items():
        rows = result["records"]
        assert result["leakage"]["passed"]
        for q, r in zip(j49.generate_queries(int(seed)), rows, strict=True):
            edges = []
            for clause in q["clauses"]:
                _, a, _, side, _, _, b = clause.split()
                assert side in ("left", "right")
                edges.append((a, b) if side == "left" else (b, a))
            assert len(edges) == sum(r["lengths"])
            x, y = j49.j44.parse_surface_question(q["question"])
            closure = set(edges)
            for _ in range(4):
                closure |= {(a, d) for a, b in closure for c, d in closure if b == c}
            truth = {(True, False): 0, (False, True): 1, (False, False): 2, (True, True): 3}
            assert r["truth"] == truth[(x, y) in closure, (y, x) in closure]
            assert len(r["trace"]) == 9
            signals = [v for v in r["trace"] if v != "no_signal"]
            codes = {"left": 0, "right": 1, "unknown": 2, "tie": -1}
            assert r["first_arrival"] == (codes[signals[0]] if signals else 2)
            votes = [codes[v] for v in signals if v in ("left", "right")]
            assert r["first_decisive"] == (votes[0] if votes else 2)
            assert r["primary"] == truth[0 in votes, 1 in votes]
        for pair in ((3, 4), (3, 5)):
            group = [r for r in rows if tuple(r["lengths"]) == pair]
            assert Counter(r["status_pair"] for r in group) == {a+b: 20 for a in "FRM" for b in "FRM"}
            assert Counter(r["truth"] for r in group) == {0: 60, 1: 60, 2: 20, 3: 40}
            ok = (sum(r["truth"] == r["primary"] < 2 for r in group) >= 108
                  and all(r["primary"] == r["truth"] for r in group
                          if r["truth"] >= 2 or r["primary"] < 2))
            assert result["metrics"]["by_pair"][j49.pair_key(pair)]["gate"]["passed"] == ok
            passed.append(ok)
    assert report["overall_passed"] == all(passed)
