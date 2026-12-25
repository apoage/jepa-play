"""Unit tests for J50 simultaneous opposing signals (no scored fits or checkpoint loads)."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_messages as j45
from experiments import simultaneous as j50
from experiments import two_routes as j49


def test_generate_queries_integrity_and_surface_truth():
    q1 = j50.generate_queries(3)
    q2 = j50.generate_queries(3)
    assert [q["query_id"] for q in q1] == [q["query_id"] for q in q2]
    assert [q["clauses"] for q in q1] == [q["clauses"] for q in q2]

    ig = j50.check_queries_integrity(q1)
    assert ig["total_queries"] == 720
    assert ig["distinct_names_ok"] is True
    assert ig["clause_count_ok"] is True
    assert ig["balance_ok"] is True
    assert list(ig["by_pair"].keys()) == ["3,3", "4,4", "3,4", "3,5"]

    for q in q1:
        x_name, y_name = j50.j44.parse_surface_question(q["question"])
        sym = j49.symbolic_both_directions(q["gold_edges"], x_name, y_name)
        s1, s2 = q["status_pair"][0], q["status_pair"][1]
        assert sym == j49.status_pair_truth(s1, s2)
        assert sym == q["truth"]


def test_decide_fixtures_null_tie_orientation_and_permutation():
    # Null (no signal everywhere) -> unknown
    logits = np.zeros((9, 4, 3), dtype=np.float32)
    sig = np.zeros((9, 4), dtype=bool)
    p_trace, p_pred = j50.decide_primary_from_trace(logits, sig)
    assert p_trace == [[] for _ in range(9)]
    assert p_pred == j50.CLASS_TO_ID["unknown"]

    # Same-step opposed evidence (node 1 votes L, node 2 votes R) + tie (node 0)
    logits = np.zeros((9, 4, 3), dtype=np.float32)
    sig = np.zeros((9, 4), dtype=bool)
    sig[2, [0, 1, 2]] = True
    logits[2, 0] = [1.0, 1.0, 0.0]   # tie -> ignored
    logits[2, 1] = [2.0, 0.0, 0.0]   # L
    logits[2, 2] = [0.0, 2.0, 0.0]   # R
    p_trace, p_pred = j50.decide_primary_from_trace(logits, sig)
    assert p_trace[2] == ["L", "R"]
    assert p_pred == j50.CLASS_TO_ID["conflict"]

    # Node permutation invariance
    perm = [3, 2, 0, 1]
    p_trace_perm, p_pred_perm = j50.decide_primary_from_trace(logits[:, perm, :], sig[:, perm])
    assert p_trace_perm == p_trace
    assert p_pred_perm == p_pred

    # Singleton right orientation
    logits_r = np.zeros((9, 4, 3), dtype=np.float32)
    sig_r = np.zeros((9, 4), dtype=bool)
    sig_r[3, 1] = True
    logits_r[3, 1] = [0.0, 3.0, 0.0]
    p_trace_r, p_pred_r = j50.decide_primary_from_trace(logits_r, sig_r)
    assert p_trace_r[3] == ["R"]
    assert p_pred_r == j50.CLASS_TO_ID["right"]


def test_aggregate_recurrence_matches_j49_and_separate_is_non_interfering():
    import jax.numpy as jnp

    params = j45.init_params(0)
    # Equal-length (3,3) two-route graph: 0->1->2->3 (fwd) and 3->4->5->0 (rev)
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
    A = np.zeros((j50.MAX_NODES, j50.MAX_NODES), dtype=np.float32)
    for u, v in edges:
        A[u, v] = 1.0
    A_j = jnp.asarray(A)

    agg_l, agg_s, sep_l, sep_s = j50.trace_separate_and_aggregate_one(params, A_j, 0, 3, cap=9)
    ref_l, ref_s = j49.trace_all_steps_one(params, A_j, 0, 3, cap=9)

    np.testing.assert_allclose(np.asarray(agg_l), np.asarray(ref_l), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(agg_s), np.asarray(ref_s))
    assert sep_l.shape == (9, j50.MAX_NODES, 3)
    assert sep_s.shape == (9, j50.MAX_NODES)
    # Steps 1 and 2 cannot send a message to node 3 from node 0
    assert not bool(np.asarray(sep_s[0]).any())
    assert not bool(np.asarray(sep_s[1]).any())
    assert bool(np.asarray(sep_s[2]).any())


def test_saved_traces_and_gates_against_surface():
    if not j50.RESULT_JSON.exists():
        import pytest
        pytest.skip("simultaneous.json not generated yet")

    report = json.loads(j50.RESULT_JSON.read_text())
    assert set(report["seeds"]) == {"3", "4"}
    all_primary_ok = True
    all_control_ok = True
    all_improvement_ok = True

    for seed, result in report["seeds"].items():
        rows = result["records"]
        assert result["leakage"]["passed"]
        assert len(rows) == 720
        for q, r in zip(j50.generate_queries(int(seed)), rows, strict=True):
            edges = []
            for clause in q["clauses"]:
                _, a, _, side, _, _, b = clause.split()
                assert side in ("left", "right")
                edges.append((a, b) if side == "left" else (b, a))
            assert len(edges) == sum(r["lengths"])
            x, y = j50.j44.parse_surface_question(q["question"])
            closure = set(edges)
            for _ in range(4):
                closure |= {(a, d) for a, b in closure for c, d in closure if b == c}
            truth = {(True, False): 0, (False, True): 1, (False, False): 2, (True, True): 3}
            assert r["truth"] == truth[(x, y) in closure, (y, x) in closure]
            assert len(r["primary_trace"]) == 9
            assert len(r["control_trace"]) == 9

            p_votes = {v for step in r["primary_trace"] for v in step}
            c_votes = {v for step in r["control_trace"] for v in step}
            assert r["primary"] == truth["L" in p_votes, "R" in p_votes]
            assert r["control"] == truth["L" in c_votes, "R" in c_votes]

        seed_prim_ok = True
        seed_ctrl_ok = True
        eq_gains = {}
        for pair in j50.LENGTH_PAIRS:
            pk = j50.pair_key(pair)
            group = [r for r in rows if tuple(r["lengths"]) == pair]
            assert Counter(r["status_pair"] for r in group) == {a + b: 20 for a in "FRM" for b in "FRM"}
            assert Counter(r["truth"] for r in group) == {0: 60, 1: 60, 2: 20, 3: 40}
            for arm in ("primary", "control", "symbolic_both"):
                ok = (
                    sum(r["truth"] == r[arm] < 2 for r in group) >= 108
                    and all(r[arm] == r["truth"] for r in group if r["truth"] >= 2 or r[arm] < 2)
                )
                assert result["metrics"]["by_pair"][pk]["gates"][arm]["passed"] == ok
                if arm == "primary":
                    seed_prim_ok = seed_prim_ok and ok
                elif arm == "control":
                    seed_ctrl_ok = seed_ctrl_ok and ok
            if pair in j50.EQUAL_LENGTH_PAIRS:
                p_conf = sum(1 for r in group if r["truth"] == 3 and r["primary"] == 3)
                c_conf = sum(1 for r in group if r["truth"] == 3 and r["control"] == 3)
                eq_gains[pk] = p_conf - c_conf
                assert result["metrics"]["by_pair"][pk]["paired_vs_control"]["conflict_gain"] == p_conf - c_conf

        assert result["metrics"]["gates"]["by_arm"]["primary"] == seed_prim_ok
        assert result["metrics"]["gates"]["by_arm"]["control"] == seed_ctrl_ok
        seed_imp = seed_prim_ok and all(g >= 20 for g in eq_gains.values())
        assert result["metrics"]["gates"]["improvement_claim"] == seed_imp
        all_primary_ok = all_primary_ok and seed_prim_ok
        all_control_ok = all_control_ok and seed_ctrl_ok
        all_improvement_ok = all_improvement_ok and seed_imp

    assert report["primary_passed"] == all_primary_ok
    assert report["control_passed"] == all_control_ok
    assert report["improvement_claim"] == all_improvement_ok
