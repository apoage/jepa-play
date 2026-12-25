"""Unit tests for J52 route-preserving selective lookups (CPU, no scored fit)."""
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import frontier_reads as j51
from experiments import route_reads as j52


def _analytic_params():
    """Hand-constructed 4-channel params for unit tests (no fit).

    ch0: left-only / start marker (H[0]=1.0)
    ch1: right-only
    ch2: mixed/unknown (dominates readout)
    """
    import jax.numpy as jnp

    C = j45.CHANNELS
    assert C >= 4
    Wf = np.zeros((C, C), dtype=np.float32)
    Wr = np.zeros((C, C), dtype=np.float32)
    # Forward: ch0 -> ch0 (left), ch1 -> ch2 (mixed), ch2 -> ch2 (mixed)
    Wf[0, 0] = 1.0
    Wf[1, 2] = 1.0
    Wf[2, 2] = 1.0
    # Reverse: ch0 -> ch2 (unknown/mixed) so a reversal after left becomes unknown
    Wr[0, 2] = 1.0
    Wr[1, 1] = 1.0
    Wr[2, 2] = 1.0

    V = np.zeros((C, 3), dtype=np.float32)
    V[0, 0] = 5.0   # left
    V[1, 1] = 5.0   # right
    V[2, 2] = 10.0  # unknown / cannot tell
    b = np.array([0.0, 0.0, 0.1], dtype=np.float32)
    return {
        "Wf": jnp.asarray(Wf),
        "Wr": jnp.asarray(Wr),
        "V": jnp.asarray(V),
        "b": jnp.asarray(b),
    }


def _pure_directional_params():
    """Hand-constructed params that distinguish pure forward (left) and pure reverse (right) from x.

    Uses ch0 as start/left-only? With H0=[1,0,0,0], a single step forward gives ch0 (left)
    and a single step reverse gives ch1 (right). Once mixed, goes to ch2 (unknown).
    """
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
    V[0, 0] = 5.0   # left
    V[1, 1] = 5.0   # right
    V[2, 2] = 10.0  # unknown
    b = np.array([0.0, 0.0, 0.1], dtype=np.float32)
    return {
        "Wf": jnp.asarray(Wf),
        "Wr": jnp.asarray(Wr),
        "V": jnp.asarray(V),
        "b": jnp.asarray(b),
    }


def _make_store(clauses, edge_map):
    return j51.PrivateFactStore.from_clauses(clauses, edge_map)


class InstrumentedStore(j51.PrivateFactStore):
    def __init__(self, indexed_rows):
        super().__init__(indexed_rows)
        self.returned_by_call = []

    def lookup(self, name):
        rows = super().lookup(name)
        self.returned_by_call.append((name, list(rows)))
        return rows


def test_lookup_isolation_and_no_repeat_requests():
    clauses = [
        j44.format_clause("cup", "left", "hat"),
        j44.format_clause("hat", "left", "box"),
        j44.format_clause("key", "left", "pin"),
    ]
    edge_map = {
        clauses[0]: ("cup", "hat"),
        clauses[1]: ("hat", "box"),
        clauses[2]: ("key", "pin"),
    }
    raw = _make_store(clauses, edge_map)
    store = InstrumentedStore(raw._index)
    params = _analytic_params()

    res = j52.run_route_policy(store, "cup", "box", params, prune=True)
    assert len(res["requested_names"]) == len(set(res["requested_names"]))
    assert "box" not in res["requested_names"]  # never expand Y
    assert "key" not in res["requested_names"]
    assert "pin" not in res["requested_names"]
    for name, rows in store.returned_by_call:
        for edge, cl in rows:
            assert name in edge
            assert cl in clauses[:2]
    assert res["calls"] == store.calls
    assert res["rows"] == store.rows_returned
    assert res["pred"] == j52.CLASS_TO_ID["left"]


def test_pruning_saves_calls_vs_exhaustive():
    # a -> b <- c -> d -> e
    # Under _analytic_params(), b is left, c is unknown, so primary prunes c and saves calls.
    clauses = [
        j44.format_clause("a", "left", "b"),
        j44.format_clause("c", "left", "b"),
        j44.format_clause("c", "left", "d"),
        j44.format_clause("d", "left", "e"),
    ]
    edge_map = {
        clauses[0]: ("a", "b"),
        clauses[1]: ("c", "b"),
        clauses[2]: ("c", "d"),
        clauses[3]: ("d", "e"),
    }
    params = _analytic_params()
    res_p = j52.run_route_policy(_make_store(clauses, edge_map), "a", "e", params, prune=True)
    res_e = j52.run_route_policy(_make_store(clauses, edge_map), "a", "e", params, prune=False)

    assert res_p["pred"] == j52.CLASS_TO_ID["unknown"]
    assert res_e["pred"] == j52.CLASS_TO_ID["unknown"]
    assert res_p["calls"] < res_e["calls"]
    assert "c" not in res_p["requested_names"]
    assert "c" in res_e["requested_names"]


def test_simultaneous_and_staggered_conflict():
    params = _pure_directional_params()
    # Equal-length conflict: x -> a -> y AND x <- b <- y
    eq_clauses = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "y"),
        j44.format_clause("b", "left", "x"),
        j44.format_clause("y", "left", "b"),
    ]
    eq_edges = {
        eq_clauses[0]: ("x", "a"),
        eq_clauses[1]: ("a", "y"),
        eq_clauses[2]: ("b", "x"),
        eq_clauses[3]: ("y", "b"),
    }
    res_eq = j52.run_route_policy(_make_store(eq_clauses, eq_edges), "x", "y", params, prune=True)
    assert res_eq["pred"] == j52.CLASS_TO_ID["conflict"]
    assert res_eq["votes"] == ["L", "R"]
    assert "y" not in res_eq["requested_names"]

    # Staggered conflict: x -> a -> y (2) AND x <- b <- c <- y (3)
    st_clauses = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "y"),
        j44.format_clause("b", "left", "x"),
        j44.format_clause("c", "left", "b"),
        j44.format_clause("y", "left", "c"),
    ]
    st_edges = {
        st_clauses[0]: ("x", "a"),
        st_clauses[1]: ("a", "y"),
        st_clauses[2]: ("b", "x"),
        st_clauses[3]: ("c", "b"),
        st_clauses[4]: ("y", "c"),
    }
    res_st = j52.run_route_policy(_make_store(st_clauses, st_edges), "x", "y", params, prune=True)
    assert res_st["pred"] == j52.CLASS_TO_ID["conflict"]
    assert res_st["votes"] == ["L", "R"]


def test_order_invariance():
    params = _pure_directional_params()
    clauses = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "y"),
        j44.format_clause("b", "left", "x"),
        j44.format_clause("y", "left", "b"),
    ]
    edges = {
        clauses[0]: ("x", "a"),
        clauses[1]: ("a", "y"),
        clauses[2]: ("b", "x"),
        clauses[3]: ("y", "b"),
    }
    r1 = j52.run_route_policy(_make_store(clauses, edges), "x", "y", params, prune=True)
    r2 = j52.run_route_policy(_make_store(list(reversed(clauses)), edges), "x", "y", params, prune=True)
    assert r1["pred"] == r2["pred"]
    assert r1["votes"] == r2["votes"]
    assert r1["calls"] == r2["calls"]
    assert r1["distinct_facts"] == r2["distinct_facts"]


@pytest.mark.parametrize("seed", [3, 4])
def test_saved_counts_and_gate_reconstruction(seed):
    path = Path(__file__).resolve().parents[1] / "notes/results/route-reads.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    saved = payload["seeds"][str(seed)]
    rows = saved["records"]
    queries = j52.generate_queries(seed)
    assert len(rows) == len(queries) == 720
    assert {r["query_id"] for r in rows} == set(range(720))

    for row, query in zip(rows, queries):
        assert row["query_id"] == query["query_id"]
        assert row["truth"] == query["truth"]
        assert row["lengths"] == query["lengths"]
        assert row["status_pair"] == query["status_pair"]
        assert 0 < row["j51_readouts"] <= sum(row["lengths"]) - 1
        assert row["primary_calls"] <= row["exhaustive_calls"]
        assert row["primary_pred"] == row["exhaustive_pred"] == row["truth"]
        assert row["primary_ties"] == row["exhaustive_ties"] == 0

    recomputed = j52.compute_metrics(
        rows,
        saved["metrics"]["edges"],
        saved["leakage"]["passed"],
        saved["train_stable"],
    )
    assert recomputed["gate"] == saved["metrics"]["gate"]
    assert recomputed["call_comparison"] == saved["metrics"]["call_comparison"]
    assert recomputed["j51_conflicts"] == saved["metrics"]["j51_conflicts"]
    assert path.stat().st_size < 1_000_000
