"""Unit tests for J53 internal junction conflict detection (CPU, no scored fit)."""
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import frontier_reads as j51
from experiments import junction as j53


def _pure_directional_params():
    """Hand-constructed params that distinguish pure forward (left) and pure reverse (right)."""
    import jax.numpy as jnp

    C = j45.CHANNELS
    Wf = np.zeros((C, C), dtype=np.float32)
    Wr = np.zeros((C, C), dtype=np.float32)
    Wf[0, 0] = 1.0
    Wf[1, 2] = 1.0
    Wf[2, 2] = 1.0
    Wr[0, 1] = 1.0
    Wr[1, 1] = 1.0
    Wr[2, 2] = 1.0

    V = np.zeros((C, 3), dtype=np.float32)
    V[0, 0] = 5.0
    V[1, 1] = 5.0
    V[2, 2] = 10.0
    b = np.array([0.0, 0.0, 0.1], dtype=np.float32)
    return {
        "Wf": jnp.asarray(Wf),
        "Wr": jnp.asarray(Wr),
        "V": jnp.asarray(V),
        "b": jnp.asarray(b),
    }


class InstrumentedStore(j51.PrivateFactStore):
    def __init__(self, indexed_rows):
        super().__init__(indexed_rows)
        self.returned_by_call = []

    def lookup(self, name):
        rows = super().lookup(name)
        self.returned_by_call.append((name, list(rows)))
        return rows


def _make_store(clauses, edge_map):
    return j51.PrivateFactStore.from_clauses(clauses, edge_map)


def test_lookup_isolation_and_no_repeat_requests():
    clauses = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "z"),
        j44.format_clause("b", "left", "x"),
        j44.format_clause("z", "left", "b"),
        j44.format_clause("z", "left", "y"),
        j44.format_clause("key", "left", "pin"),
    ]
    edge_map = {
        clauses[0]: ("x", "a"),
        clauses[1]: ("a", "z"),
        clauses[2]: ("b", "x"),
        clauses[3]: ("z", "b"),
        clauses[4]: ("z", "y"),
        clauses[5]: ("key", "pin"),
    }
    raw = _make_store(clauses, edge_map)
    store = InstrumentedStore(raw._index)
    params = _pure_directional_params()

    res = j53.run_junction_policy(store, "x", "y", params)
    assert len(res["requested_names"]) == len(set(res["requested_names"]))
    assert "y" not in res["requested_names"]
    assert "key" not in res["requested_names"]
    assert "pin" not in res["requested_names"]
    for name, rows in store.returned_by_call:
        for edge, cl in rows:
            assert name in edge
            assert cl in clauses[:5]
    assert res["calls"] == store.calls
    assert res["rows"] == store.rows_returned
    assert res["pred"] == j53.CLASS_TO_ID["conflict"]
    assert res["conflict_nodes"] >= 1


def test_junction_flags_hidden_conflict_both_tail_directions():
    params = _pure_directional_params()
    base_clauses = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "z"),
        j44.format_clause("b", "left", "x"),
        j44.format_clause("z", "left", "b"),
    ]
    base_edges = {
        base_clauses[0]: ("x", "a"),
        base_clauses[1]: ("a", "z"),
        base_clauses[2]: ("b", "x"),
        base_clauses[3]: ("z", "b"),
    }
    for tail_edge in (("z", "y"), ("y", "z")):
        tail_cl = j44.format_clause(tail_edge[0], "left", tail_edge[1])
        clauses = base_clauses + [tail_cl]
        edges = dict(base_edges)
        edges[tail_cl] = tail_edge
        res_p = j53.run_junction_policy(_make_store(clauses, edges), "x", "y", params)
        res_c = j53.j52.run_route_policy(_make_store(clauses, edges), "x", "y", params, prune=True)
        assert res_p["pred"] == j53.CLASS_TO_ID["conflict"]
        assert res_p["calls"] == res_c["calls"]
        assert res_c["pred"] != j53.CLASS_TO_ID["conflict"]


@pytest.mark.parametrize("seed", [3, 4])
def test_paired_truth_graph_integrity_and_shuffled_order(seed):
    queries = j53.generate_queries(seed)
    integrity = j53.check_queries_integrity(queries)
    assert integrity["n_queries"] == 720
    assert integrity["n_base_queries"] == 360
    assert integrity["distinct_names_ok"]
    assert integrity["clause_count_ok"]
    assert integrity["tail_degree_ok"]
    assert integrity["symbolic_ok"]
    assert integrity["cycle_check_ok"]
    assert integrity["balance_ok"]
    assert integrity["class_counts"] == {"left": 120, "right": 120, "unknown": 320, "conflict": 160}

    # Verify shuffled order (not sorted by base_id or tail_forward).
    base_ids = [q["base_id"] for q in queries]
    assert base_ids != sorted(base_ids)
    assert [q["tail_forward"] for q in queries[:20]] not in ([True] * 20, [False] * 20)


@pytest.mark.parametrize("seed", [3, 4])
def test_saved_counts_and_gate_reconstruction(seed):
    path = Path(__file__).resolve().parents[1] / "notes/results/junction.json"
    if not path.exists():
        pytest.skip("junction.json not generated yet")
    payload = json.loads(path.read_text(encoding="utf-8"))
    saved = payload["seeds"][str(seed)]
    rows = saved["records"]
    queries = j53.generate_queries(seed)
    assert len(rows) == len(queries) == 720
    assert {r["query_id"] for r in rows} == set(range(720))

    for row, query in zip(rows, queries):
        assert row["query_id"] == query["query_id"]
        assert row["base_id"] == query["base_id"]
        assert row["truth"] == query["truth"]
        assert row["lengths"] == query["lengths"]
        assert row["status_pair"] == query["status_pair"]
        assert row["tail_forward"] == query["tail_forward"]
        assert row["primary_calls"] <= row["control_calls"]
        assert row["primary_ties"] == row["control_ties"] == 0

    recomputed = j53.compute_metrics(
        rows,
        saved["metrics"]["edges"],
        saved["leakage"]["passed"],
        saved["train_stable"],
    )
    assert recomputed["gate"] == saved["metrics"]["gate"]
    assert recomputed["control_conflicts"] == saved["metrics"]["control_conflicts"]
    assert recomputed["call_comparison"] == saved["metrics"]["call_comparison"]
    assert path.stat().st_size < 1_000_000
