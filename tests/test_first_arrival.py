"""Unit tests for J48 first-arrival stopping rule (no scored fits or checkpoint loads)."""
import jax.numpy as jnp
import numpy as np

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import first_arrival as j48


def _make_simple_params():
    """Deterministic toy weights with nonzero forward/backward propagation and class logits."""
    Wf = np.zeros((j45.CHANNELS, j45.CHANNELS), dtype=np.float32)
    Wr = np.zeros((j45.CHANNELS, j45.CHANNELS), dtype=np.float32)
    Wf[0, 0] = 1.0  # forward signal stays in channel 0
    Wr[0, 1] = 1.0  # backward signal moves to channel 1
    Wr[1, 1] = 1.0
    V = np.zeros((j45.CHANNELS, len(j44.CLASSES)), dtype=np.float32)
    V[0, j44.CLASS_TO_ID["left"]] = 2.0
    V[1, j44.CLASS_TO_ID["right"]] = 2.0
    b = np.zeros((len(j44.CLASSES),), dtype=np.float32)
    return {
        "Wf": jnp.asarray(Wf),
        "Wr": jnp.asarray(Wr),
        "V": jnp.asarray(V),
        "b": jnp.asarray(b),
    }


def test_generate_queries_integrity_and_surface_distances():
    queries = j48.generate_queries(seed=3)
    ig = j48.check_queries_integrity(queries)
    assert ig["total_queries"] == 720
    assert ig["connected_count"] == 360
    assert ig["disconnected_count"] == 360
    assert ig["distinct_names_ok"] is True
    assert ig["nine_clauses_ok"] is True
    assert ig["paired_balance_ok"] is True
    assert ig["connected_class_counts"] == {"left": 120, "right": 120, "cannot tell": 120}

    # Check surface graph matches truth and undirected distance for a sample of queries.
    for q in queries[:60]:
        x_name, y_name = j44.parse_surface_question(q["question"])
        dist = j48.undirected_distance(q["gold_edges"], x_name, y_name)
        bfs_label = j44.CLASS_TO_ID[j44.decide_from_edges(q["gold_edges"], x_name, y_name)]
        assert bfs_label == q["truth"]
        if q["connected"]:
            assert dist == q["edges"]
            assert dist == q["gold_distance"]
        else:
            assert dist is None
            assert q["truth"] == j44.CLASS_TO_ID["cannot tell"]


def test_first_arrival_permutation_invariance():
    params = _make_simple_params()
    edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
    A1 = np.zeros((j48.MAX_NODES, j48.MAX_NODES), dtype=np.float32)
    for u, v in edges:
        A1[u, v] = 1.0
    logits1, steps1, arr1 = j48.first_arrival_one(params, jnp.asarray(A1), 0, 4, cap=9)

    perm = np.array([7, 2, 10, 0, 5, 1, 3, 4, 6, 8, 9], dtype=np.int32)
    inv = np.argsort(perm)
    A2 = np.zeros((j48.MAX_NODES, j48.MAX_NODES), dtype=np.float32)
    for u, v in edges:
        A2[inv[u], inv[v]] = 1.0
    logits2, steps2, arr2 = j48.first_arrival_one(params, jnp.asarray(A2), int(inv[0]), int(inv[4]), cap=9)

    assert bool(arr1) is True and bool(arr2) is True
    assert int(steps1) == 4 and int(steps2) == 4
    np.testing.assert_allclose(np.asarray(logits1), np.asarray(logits2), atol=1e-6)


def test_first_arrival_branch_and_timeout():
    params = _make_simple_params()
    # Main path 0->1->2->3 plus distracting branches attached to internal nodes 1, 2
    A = np.zeros((j48.MAX_NODES, j48.MAX_NODES), dtype=np.float32)
    for u, v in [(0, 1), (1, 2), (2, 3), (4, 1), (2, 5), (9, 10)]:
        A[u, v] = 1.0

    # Connected query (0 -> 3): unaffected by branches, stops at step 3 with 'left'
    logits_c, steps_c, arr_c = j48.first_arrival_one(params, jnp.asarray(A), 0, 3, cap=9)
    assert bool(arr_c) is True
    assert int(steps_c) == 3
    assert int(j48.predict_first_arrival(logits_c[None, :], np.array([bool(arr_c)]))[0]) == j44.CLASS_TO_ID["left"]

    # Disconnected query (0 -> 10): hits cap=9, no arrival, refused as 'cannot tell'
    logits_d, steps_d, arr_d = j48.first_arrival_one(params, jnp.asarray(A), 0, 10, cap=9)
    assert bool(arr_d) is False
    assert int(steps_d) == 9
    assert int(j48.predict_first_arrival(logits_d[None, :], np.array([bool(arr_d)]))[0]) == j44.CLASS_TO_ID["cannot tell"]


def test_first_arrival_exact_zero_no_tolerance():
    # Tiny nonzero weight must trigger arrival (exact != 0.0, no tolerance).
    tiny_params = _make_simple_params()
    Wf_tiny = np.zeros((j45.CHANNELS, j45.CHANNELS), dtype=np.float32)
    Wf_tiny[0, 0] = 1e-6
    tiny_params["Wf"] = jnp.asarray(Wf_tiny)
    A = np.zeros((j48.MAX_NODES, j48.MAX_NODES), dtype=np.float32)
    A[0, 1] = 1.0
    _, steps_t, arr_t = j48.first_arrival_one(tiny_params, jnp.asarray(A), 0, 1, cap=9)
    assert bool(arr_t) is True
    assert int(steps_t) == 1

    # Exact zero weight must NOT trigger arrival.
    zero_params = _make_simple_params()
    zero_params["Wf"] = jnp.zeros((j45.CHANNELS, j45.CHANNELS), dtype=jnp.float32)
    _, steps_z, arr_z = j48.first_arrival_one(zero_params, jnp.asarray(A), 0, 1, cap=9)
    assert bool(arr_z) is False
    assert int(steps_z) == 9


def test_compute_metrics_independent_gate_reconstruction():
    records = []
    qid = 0
    for L in j48.LENGTHS:
        for cid in range(3):
            for _ in range(j48.EXAMPLES_PER_CELL):
                records.append({
                    "query_id": qid,
                    "graph_id": qid // 2,
                    "edges": L,
                    "connected": True,
                    "truth": cid,
                    "primary": cid,
                    "fixed_9": 2,
                    "fixed_2": 2,
                    "bfs": cid,
                    "steps": L,
                    "arrived": True,
                })
                qid += 1
                records.append({
                    "query_id": qid,
                    "graph_id": qid // 2,
                    "edges": L,
                    "connected": False,
                    "truth": 2,
                    "primary": 2,
                    "fixed_9": 2,
                    "fixed_2": 2,
                    "bfs": 2,
                    "steps": 9,
                    "arrived": False,
                })
                qid += 1

    edge_stats = {"correct": 3240, "total": 3240, "acc": 1.0, "ties": 0}
    m = j48.compute_metrics(records, edge_stats, leakage_passed=True)
    assert m["gate"]["passed"] is True
    assert m["disconnected"]["no_arrival_and_refused"] == 360
    assert m["arrival_diagnostics"]["uniform_exact_distance_steps"] == 240
    assert m["connected"]["paired_primary_minus"]["fixed_9"]["net"] == 240
    assert m["connected"]["paired_primary_minus"]["fixed_2"]["net"] == 240


def test_saved_gates_from_surface_graphs():
    import json
    from collections import Counter

    report = json.loads(j48.RESULT_JSON.read_text())
    assert set(report["seeds"]) == {"3", "4"}
    passed = []
    for key, result in report["seeds"].items():
        rows = result["records"]
        assert len(rows) == 720
        pairs = {}
        for q, r in zip(j48.generate_queries(int(key)), rows, strict=True):
            for field in ("query_id", "graph_id", "connected", "truth", "edges"):
                assert q[field] == r[field]
            edges = []
            for clause in q["clauses"]:
                _, a, _, side, _, _, b = clause.split()
                assert side in ("left", "right")
                edges.append((a, b) if side == "left" else (b, a))
            assert len(edges) == 9 and len(set(sum(edges, ()))) == 11
            x, y = j44.parse_surface_question(q["question"])
            pair = pairs.setdefault(r["graph_id"], {})
            assert r["connected"] not in pair
            pair[r["connected"]] = (x, edges)
            assert j48.undirected_distance(edges, x, y) == (r["edges"] if r["connected"] else None)
            assert j44.CLASS_TO_ID[j44.decide_from_edges(edges, x, y)] == r["truth"]
        assert len(pairs) == 360 and all(p[True] == p[False] for p in pairs.values())
        conn = [r for r in rows if r["connected"]]
        assert Counter(r["truth"] for r in conn) == {0: 120, 1: 120, 2: 120}
        counts = {m: sum(r[m] == r["truth"] for r in conn)
                  for m in ("primary", "fixed_2", "fixed_9", "bfs")}
        for ctrl in ("fixed_2", "fixed_9"):
            assert result["metrics"]["connected"]["paired_primary_minus"][ctrl]["net"] == (
                counts["primary"] - counts[ctrl])
        ok = (result["leakage"]["passed"]
              and min(sum(r["primary"] == r["truth"] == c for r in conn) for c in range(3)) >= 108
              and counts["primary"] >= max(counts["fixed_2"], counts["fixed_9"]) + 54
              and all(r["arrived"] and r["steps"] == r["edges"] for r in conn if r["truth"] != 2)
              and all(not r["arrived"] and r["steps"] == 9 and r["primary"] == 2
                      for r in rows if not r["connected"]))
        assert ok == result["metrics"]["gate"]["passed"]
        passed.append(ok)
    assert report["overall_passed"] == all(passed)
