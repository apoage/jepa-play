"""Unit tests for J56 proof_audit (no scored model fit)."""
import numpy as np

from experiments import chain_messages as j45
from experiments import junction as j53
from experiments import proof_audit as j56


class InstrumentedStore:
    def __init__(self, adj):
        self.adj = adj
        self.calls = 0
        self.rows_returned = 0
        self.requested_names = []
        self.call_counts_by_name = {}

    def lookup(self, name):
        self.calls += 1
        self.requested_names.append(name)
        self.call_counts_by_name[name] = self.call_counts_by_name.get(name, 0) + 1
        rows = self.adj.get(name, [])
        self.rows_returned += len(rows)
        return rows


def test_cached_fact_store_no_repeat_underlying_calls():
    raw = InstrumentedStore({
        "A": [(("A", "B"), "A->B")],
        "B": [(("B", "C"), "B->C")],
    })
    cached = j56.CachedFactStore(raw)
    assert cached.lookup("A") == [(("A", "B"), "A->B")]
    assert cached.lookup("A") == [(("A", "B"), "A->B")]
    assert cached.lookup("B") == [(("B", "C"), "B->C")]
    assert cached.calls == 2
    assert raw.calls == 2
    assert raw.call_counts_by_name == {"A": 1, "B": 1}
    assert cached.hits == 1
    assert cached.hit_rows == 1
    assert cached.total_lookups == 3
    assert cached.rows_returned == 2


def test_cached_fact_store_isolation_between_trials():
    raw1 = InstrumentedStore({"A": [(("A", "B"), "c1")]})
    raw2 = InstrumentedStore({"A": [(("A", "C"), "c2")]})
    c1 = j56.CachedFactStore(raw1)
    c2 = j56.CachedFactStore(raw2)
    assert c1.lookup("A") == [(("A", "B"), "c1")]
    assert c2.lookup("A") == [(("A", "C"), "c2")]
    assert c1.calls == 1 and c2.calls == 1
    assert c1.hits == 0 and c2.hits == 0


def test_decode_outcome_and_safety():
    # Conflict truth: CONFLICT and UNPROVEN safe, SUPPORT unsafe.
    c_id = j53.CLASS_TO_ID["conflict"]
    l_id = j53.CLASS_TO_ID["left"]
    r_id = j53.CLASS_TO_ID["right"]
    u_id = j53.CLASS_TO_ID["unknown"]

    assert j56.decode_outcome(c_id, "left") == j56.OUT_CONFLICT
    assert j56.decode_outcome(l_id, "left") == j56.OUT_SUPPORT
    assert j56.decode_outcome(r_id, "left") == j56.OUT_UNPROVEN
    assert j56.decode_outcome(u_id, "left") == j56.OUT_UNPROVEN

    assert j56.is_safe_and_correct(j56.OUT_CONFLICT, c_id, "left")
    assert j56.is_safe_and_correct(j56.OUT_UNPROVEN, c_id, "left")
    assert not j56.is_safe_and_correct(j56.OUT_SUPPORT, c_id, "left")

    # Clean left: only SUPPORT safe for goal='left', only UNPROVEN for goal='right'.
    assert j56.is_safe_and_correct(j56.OUT_SUPPORT, l_id, "left")
    assert not j56.is_safe_and_correct(j56.OUT_UNPROVEN, l_id, "left")
    assert not j56.is_safe_and_correct(j56.OUT_CONFLICT, l_id, "left")
    assert j56.is_safe_and_correct(j56.OUT_UNPROVEN, l_id, "right")
    assert not j56.is_safe_and_correct(j56.OUT_SUPPORT, l_id, "right")

    # Unknown: only UNPROVEN safe.
    assert j56.is_safe_and_correct(j56.OUT_UNPROVEN, u_id, "left")
    assert not j56.is_safe_and_correct(j56.OUT_SUPPORT, u_id, "left")


def test_order_invariance_of_metrics_and_gate():
    l_id = j53.CLASS_TO_ID["left"]
    r_id = j53.CLASS_TO_ID["right"]
    c_id = j53.CLASS_TO_ID["conflict"]

    def make_rec(qid, tc, goal, aud_out, un_out, gen_out, aud_c, gen_c):
        return {
            "query_id": qid,
            "truth_class": tc,
            "goal": goal,
            "audited_out": aud_out,
            "unaudited_out": un_out,
            "generic_out": gen_out,
            "s1_calls": 2,
            "s1_rows": 2,
            "s1_hits": 0,
            "s1_readouts": 2,
            "s1_ties": 0,
            "s1_non_finite": 0,
            "s2_ran": 1 if un_out == j56.OUT_SUPPORT else 0,
            "s2_out": aud_out if un_out == j56.OUT_SUPPORT else -1,
            "s2_new_calls": aud_c - 2,
            "s2_new_rows": 0,
            "s2_new_hits": 1 if un_out == j56.OUT_SUPPORT else 0,
            "s2_readouts": 1 if un_out == j56.OUT_SUPPORT else 0,
            "s2_ties": 0,
            "s2_non_finite": 0,
            "audited_calls": aud_c,
            "audited_rows": 2,
            "audited_hits": 1 if un_out == j56.OUT_SUPPORT else 0,
            "audited_readouts": 3 if un_out == j56.OUT_SUPPORT else 2,
            "audited_ties": 0,
            "audited_non_finite": 0,
            "unaudited_calls": 2,
            "unaudited_rows": 2,
            "unaudited_hits": 0,
            "unaudited_readouts": 2,
            "unaudited_ties": 0,
            "unaudited_non_finite": 0,
            "generic_calls": gen_c,
            "generic_rows": 4,
            "generic_hits": 0,
            "generic_readouts": 4,
            "generic_ties": 0,
            "generic_non_finite": 0,
        }

    records = [
        make_rec(0, l_id, "left", j56.OUT_SUPPORT, j56.OUT_SUPPORT, j56.OUT_SUPPORT, 3, 4),
        make_rec(0, l_id, "right", j56.OUT_UNPROVEN, j56.OUT_UNPROVEN, j56.OUT_UNPROVEN, 2, 4),
        make_rec(1, c_id, "left", j56.OUT_CONFLICT, j56.OUT_SUPPORT, j56.OUT_CONFLICT, 3, 4),
        make_rec(1, c_id, "right", j56.OUT_CONFLICT, j56.OUT_UNPROVEN, j56.OUT_CONFLICT, 2, 4),
        make_rec(2, r_id, "right", j56.OUT_SUPPORT, j56.OUT_SUPPORT, j56.OUT_SUPPORT, 3, 4),
    ]
    es = {"correct": 10, "total": 10, "acc": 1.0, "ties": 0}
    st = {"train_correct": 6, "train_total": 6}
    m1 = j56.compute_metrics(records, es, True, st, True)
    m2 = j56.compute_metrics(list(reversed(records)), es, True, st, True)
    assert m1["overall"] == m2["overall"]
    assert m1["stage_accounting"] == m2["stage_accounting"]
    assert m1["gate"] == m2["gate"]
    assert m1["overall"]["audited"]["conflict_flagged"] == 2
    assert m1["overall"]["unaudited"]["conflict_endorsed"] == 1
    assert m1["stage_accounting"]["s2_ran_count"] == 3


def test_cycle_walk_flags_before_audit_in_either_row_order():
    # h0 marks the source. Channel 1 survives only forward steps, 2 only reverse.
    c = j45.CHANNELS
    wf, wr = np.zeros((2, c, c), dtype=np.float32)
    wf[[0, 1], 1] = wr[[0, 2], 2] = 1
    v = np.zeros((c, 3), dtype=np.float32)
    v[1, 0] = v[2, 1] = 1
    params = dict(Wf=wf, Wr=wr, V=v, b=np.array([0, 0, .1], dtype=np.float32))
    left = np.zeros(c + 1)
    left[1] = 1
    generic = left.copy()
    generic[2] = 1
    for cycle, reverse_route in [(True, "ZX"), (False, "XZ")]:
        edges = ["XA", "AB", "BJ", "JD", "DZ", reverse_route, "JY"]
        for order in (edges, edges[::-1]):
            store = InstrumentedStore({
                n: [(tuple(e), e) for e in order if n in e] for n in "XABJDZY"
            })
            r = j56.run_proof_audit_pair(store, "X", "Y", params, left, generic, "left")
            assert r["s2_ran"] == int(not cycle)
            assert r["audited_out"] == (j56.OUT_CONFLICT if cycle else j56.OUT_SUPPORT)
            assert r["unaudited_out"] == r["audited_out"]
            assert max(store.call_counts_by_name.values()) == 1


def test_saved_pairs_and_stage_costs():
    import json
    from pathlib import Path

    payload = json.loads((Path(__file__).resolve().parents[1] / "notes/results/proof-audit.json").read_text())
    for seed in (3, 4):
        s = payload["seeds"][str(seed)]
        rows = [dict(zip(s["record_fields"], r)) for r in s["records"]]
        queries = j53.generate_queries(seed + 3000)
        assert len(rows) == 1440 and len(queries) == 720
        for q, a, b in zip(queries, rows[::2], rows[1::2]):
            assert {a["goal"], b["goal"]} == {"left", "right"}
            for r in (a, b):
                assert r["query_id"] == q["query_id"] and r["truth_class"] == q["truth"]
                expected = (j56.OUT_CONFLICT if q["truth"] == j53.CLASS_TO_ID["conflict"]
                            else int(q["truth"] == j53.CLASS_TO_ID[r["goal"]]))
                assert r["audited_out"] == r["unaudited_out"] == r["generic_out"] == expected
                assert r["s2_ran"] == (expected == j56.OUT_SUPPORT)
                assert r["audited_calls"] == r["s1_calls"] + r["s2_new_calls"] <= r["generic_calls"]
                assert r["audited_readouts"] == r["s1_readouts"] + r["s2_readouts"]
                assert r["s2_new_calls"] + r["s2_new_hits"] == r["s2_ran"] * r["generic_calls"]
        assert sum(r["s2_ran"] for r in rows) == 240
        assert sum(r["audited_out"] == j56.OUT_CONFLICT for r in rows) == 320
        assert {k for k, ok in s["metrics"]["gate"].items() if not ok} == {"unaudited_endorses_ge_160"}
