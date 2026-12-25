"""Unit tests for J51 frontier-gated private fact-store reads (CPU, no scored fit)."""
import numpy as np
import pytest

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import frontier_reads as j51


def _analytic_params():
    """Hand-constructed 4-channel params reproducing uniform/mixed propagation (no fit).

    Channel 0: initial marker / left-only count (>0 iff reachable via left edges only)
    Channel 1: right-only count (>0 iff reachable via right edges only)
    """
    import jax.numpy as jnp

    C = j45.CHANNELS
    Wf = np.zeros((C, C), dtype=np.float32)
    Wr = np.zeros((C, C), dtype=np.float32)
    # Forward edge (u -> v): A.T propagates u to v via Wf
    Wf[0, 0] = 1.0  # left propagates left
    Wf[1, 1] = 1.0  # right becomes mixed (both > 0)
    Wf[1, 0] = 1.0
    # Reverse edge (v -> u): A propagates v to u via Wr
    Wr[0, 1] = 1.0  # left becomes right
    Wr[1, 1] = 1.0  # right propagates right
    Wr[0, 0] = 1.0  # wait: keep pure channels distinct using ch 0 (left), ch 1 (right), ch 2 (mixed)
    # Re-do cleanly:
    Wf.fill(0.0)
    Wr.fill(0.0)
    # Forward edge (u -> v):
    # - left (ch0) -> left (ch0)
    # - right (ch1) -> mixed (ch2)
    # - mixed (ch2) -> mixed (ch2)
    Wf[0, 0] = 1.0
    Wf[1, 2] = 1.0
    Wf[2, 2] = 1.0
    # Reverse edge (v -> u):
    # - left (ch0) -> right (ch1)
    # - right (ch1) -> right (ch1)
    # - mixed (ch2) -> mixed (ch2)
    Wr[0, 1] = 1.0
    Wr[1, 1] = 1.0
    Wr[2, 2] = 1.0
    # Note: initial H[x, 0] = 1.0. To make first step along forward give left,
    # and along reverse give right, and any later step mixed:
    # Actually above: from x(ch0), 1 fwd -> ch0 (left), 1 rev -> ch1 (right).
    # From ch0, 1 rev -> ch1 (right)! So use ch3 as "left-seen" vs "right-seen"?
    # Simpler: in V, left if ch0>0 and ch1==0 and ch2==0; right if ch1>0 and ch0==0 and ch2==0; else cannot tell.
    # For 1st step from x: x has ch0=1.0, ch1=0.0.
    # So use Wf: ch0 -> ch0 (left-only); Wr: ch0 -> ch1 (right-only).
    # From ch0, next Wr gives ch1 AND we need it to be mixed:
    # If x starts at ch3=1.0 (start marker):
    # - Wf[3, 0] = 1.0 (start --fwd--> left)
    # - Wr[3, 1] = 1.0 (start --rev--> right)
    # - Wf[0, 0] = 1.0 (left --fwd--> left)
    # - Wr[0, 2] = 1.0 (left --rev--> mixed)
    # - Wf[1, 2] = 1.0 (right --fwd--> mixed)
    # - Wr[1, 1] = 1.0 (right --rev--> right)
    # - Wf[2, 2] = 1.0, Wr[2, 2] = 1.0 (mixed stays mixed)
    Wf.fill(0.0)
    Wr.fill(0.0)
    assert C >= 4
    Wf[0, 0] = 1.0  # start=ch0? No, run_frontier_policy sets H[0, 0] = 1.0!
    # So start is ch0! We can't distinguish start from left-only with a single step,
    # so for unit testing pruning we just let ch0 be left-only and use a 2-channel readout
    # where ch0>0 & ch1>0 -> mixed, wait: let's just make a simple directional test:
    # For a mixed edge chain a -> b <- c -> d:
    # At round 1: a(ch0) --fwd--> b(ch0, left)
    # At round 2: b(ch0) --rev--> c(ch1, right)  <-- if we want c to be cannot tell,
    # we put Wr[0, 2] = 1.0, Wf[0, 0] = 1.0, and V scores ch2 >> ch0, ch1.
    # That makes c read as cannot tell in our synthetic test!
    Wf[0, 0] = 1.0
    Wr[0, 2] = 1.0
    Wf[2, 2] = 1.0
    Wr[2, 2] = 1.0

    V = np.zeros((C, 3), dtype=np.float32)
    V[0, 0] = 5.0   # left
    V[1, 1] = 5.0   # right
    V[2, 2] = 10.0  # cannot tell (dominates)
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
    raw_store = j51.PrivateFactStore.from_clauses(clauses, edge_map)
    store = InstrumentedStore(raw_store._index)
    params = _analytic_params()

    res = j51.run_frontier_policy(store, "cup", "box", params, prune=True)
    # Never revisits any name.
    assert len(res["requested_names"]) == len(set(res["requested_names"]))
    # Never sees unrelated disconnected edge.
    assert "key" not in res["requested_names"]
    assert "pin" not in res["requested_names"]
    for name, rows in store.returned_by_call:
        for edge, cl in rows:
            assert name in edge
            assert cl in clauses[:2]
    assert res["calls"] == store.calls
    assert res["rows"] == store.rows_returned
    assert res["distinct_facts"] == 2
    assert res["pred"] == j51.CLASS_TO_ID["left"]


def test_pruning_vs_matched_control_mixed_chain():
    # a -> b <- c -> d -> e
    # Under _analytic_params(), b is left, c is cannot tell, so primary prunes c
    # and stops before requesting c or d! Control expands c and d until e is found.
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
    res_p = j51.run_frontier_policy(_make_store(clauses, edge_map), "a", "e", params, prune=True)
    res_c = j51.run_frontier_policy(_make_store(clauses, edge_map), "a", "e", params, prune=False)

    assert res_p["pred"] == j51.CLASS_TO_ID["cannot tell"]
    assert res_c["pred"] == j51.CLASS_TO_ID["cannot tell"]
    assert res_p["calls"] < res_c["calls"]
    assert "c" not in res_p["requested_names"]
    assert "d" not in res_p["requested_names"]
    assert "c" in res_c["requested_names"]
    assert "d" in res_c["requested_names"]


def test_shuffled_rows_same_answer_and_facts():
    clauses = [
        j44.format_clause("a", "left", "b"),
        j44.format_clause("b", "left", "c"),
        j44.format_clause("c", "left", "d"),
        j44.format_clause("b", "left", "f"),
    ]
    edge_map = {
        clauses[0]: ("a", "b"),
        clauses[1]: ("b", "c"),
        clauses[2]: ("c", "d"),
        clauses[3]: ("b", "f"),
    }
    params = _analytic_params()
    r1 = j51.run_frontier_policy(_make_store(clauses, edge_map), "a", "d", params, prune=True)
    r2 = j51.run_frontier_policy(_make_store(list(reversed(clauses)), edge_map), "a", "d", params, prune=True)
    assert r1["pred"] == r2["pred"]
    assert r1["calls"] == r2["calls"]
    assert r1["distinct_facts"] == r2["distinct_facts"]


def test_disconnected_returns_cannot_tell():
    clauses = [
        j44.format_clause("a", "left", "b"),
        j44.format_clause("x", "left", "y"),
    ]
    edge_map = {
        clauses[0]: ("a", "b"),
        clauses[1]: ("x", "y"),
    }
    params = _analytic_params()
    res = j51.run_frontier_policy(_make_store(clauses, edge_map), "a", "y", params, prune=True)
    assert res["pred"] == j51.CLASS_TO_ID["cannot tell"]
    assert res["calls"] == 2
    assert len(res["requested_names"]) == len(set(res["requested_names"]))


def test_compute_metrics_gate_reconstruction():
    records = [
        {
            "query_id": 0, "edges": 3, "connected": True, "truth": 0,
            "primary_ties": 0, "control_ties": 0,
            "primary_pred": 0, "control_pred": 0,
            "primary_calls": 3, "control_calls": 4,
            "primary_rows": 4, "control_rows": 6,
            "primary_facts": 3, "control_facts": 4,
            "primary_rounds": 3, "control_rounds": 3,
        },
        {
            "query_id": 1, "edges": 4, "connected": False, "truth": 2,
            "primary_ties": 0, "control_ties": 0,
            "primary_pred": 2, "control_pred": 2,
            "primary_calls": 2, "control_calls": 6,
            "primary_rows": 2, "control_rows": 8,
            "primary_facts": 2, "control_facts": 6,
            "primary_rounds": 2, "control_rounds": 4,
        },
    ]
    edge_stats = {"correct": 10, "total": 10, "acc": 1.0, "ties": 0}
    stable_train = {"train_correct": 6, "train_total": 6}
    m = j51.compute_metrics(records, edge_stats, leakage_passed=True, stable_train=stable_train)
    assert m["call_comparison"]["primary_calls"] == 5
    assert m["call_comparison"]["control_calls"] == 10
    assert m["call_comparison"]["ratio"] == 0.5
    assert m["call_comparison"]["per_query_increases"] == 0
    assert m["gate"]["passed"] is True

    # Failing when one per-query call increase occurs.
    bad = [dict(records[0], primary_calls=5), records[1]]
    m_bad = j51.compute_metrics(bad, edge_stats, leakage_passed=True, stable_train=stable_train)
    assert m_bad["gate"]["no_per_query_call_increases"] is False
    assert m_bad["gate"]["passed"] is False

    tied = [records[0], dict(records[1], primary_ties=1)]
    assert not j51.compute_metrics(tied, edge_stats, True, stable_train)["gate"]["passed"]


def test_pruned_tie_before_unseen_target():
    params = _analytic_params()
    for key in ("V", "b"):
        params[key] = np.zeros_like(params[key])
    clause = j44.format_clause("a", "left", "b")
    store = _make_store([clause], {clause: ("a", "b")})
    result = j51.run_frontier_policy(store, "a", "y", params, prune=True)
    assert result["pred"] == j51.CLASS_TO_ID["cannot tell"]
    assert result["readout_ties"] == 1


@pytest.mark.parametrize("seed", [3, 4])
def test_saved_queries_and_resource_counts(seed):
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "notes/results/frontier-reads.json"
    payload = json.loads(path.read_text())
    saved = payload["seeds"][str(seed)]
    rows = saved["records"]
    queries = j51.j48.generate_queries(seed + 500)
    assert len(rows) == len(queries) == 720
    assert {r["query_id"] for r in rows} == set(range(720))
    for row, query in zip(rows, queries):
        for key in ("query_id", "connected", "edges", "truth"):
            assert row[key] == query[key]
        assert row["primary_calls"] <= row["control_calls"]
        assert row["primary_pred"] == row["control_pred"] == query["truth"]
        assert row["primary_ties"] == row["control_ties"] == 0
    metrics = saved["metrics"]
    for arm in ("primary", "control"):
        for field in ("calls", "rows", "facts", "rounds"):
            total = sum(r[f"{arm}_{field}"] for r in rows)
            key = "distinct_facts" if field == "facts" else field
            assert total == metrics["overall"][arm][key]
    assert 10 * sum(r["primary_calls"] for r in rows) <= 9 * sum(r["control_calls"] for r in rows)
    assert metrics["edges"]["total"] == metrics["edges"]["correct"] == 6480
    assert metrics["edges"]["ties"] == 0
    assert saved["train_stable"]["train_correct"] == saved["train_stable"]["train_total"] == 6
    assert saved["leakage"]["passed"] and all(metrics["gate"].values())
    assert payload["overall_passed"]
