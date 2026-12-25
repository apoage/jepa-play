"""Unit tests for J55 goal-specific lookup-value heads (no scored fit)."""
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import chain_messages as j45
from experiments import first_arrival as j48
from experiments import frontier_reads as j51
from experiments import goal_reads as j55
from experiments import lookup_value as j54
from experiments import route_reads as j52


def test_goal_prefix_targets_independent():
    # For goal='left':
    #   ('F',) -> ('F','F')=left (1), ('F','R')=unknown (0) -> mean 0.5 - 0.25 = 0.25
    #   ('R',) -> ('R','F')=unknown (0), ('R','R')=right (0) -> mean 0.0 - 0.25 = -0.25
    #   ('F','F') -> ('F','F','F')=left (1), ('F','F','R')=unknown (0) -> 0.25
    #   ('F','R') -> both unknown -> -0.25
    #   ('R','F') -> both unknown -> -0.25
    #   ('R','R') -> both not left -> -0.25
    expected_left = {
        ("F",): 0.25,
        ("R",): -0.25,
        ("F", "F"): 0.25,
        ("F", "R"): -0.25,
        ("R", "F"): -0.25,
        ("R", "R"): -0.25,
    }
    expected_right = {
        ("F",): -0.25,
        ("R",): 0.25,
        ("F", "F"): -0.25,
        ("F", "R"): -0.25,
        ("R", "F"): -0.25,
        ("R", "R"): 0.25,
    }
    for p in j55.TRAIN_PREFIXES:
        assert j55.compute_goal_prefix_target(p, "left") == pytest.approx(expected_left[p])
        assert j55.compute_goal_prefix_target(p, "right") == pytest.approx(expected_right[p])


def test_decode_support():
    left_id = j54.CLASS_TO_ID["left"]
    right_id = j54.CLASS_TO_ID["right"]
    unk_id = j54.CLASS_TO_ID["unknown"]
    conf_id = j54.CLASS_TO_ID["conflict"]

    assert j55.decode_support(left_id, "left") == 1
    assert j55.decode_support(right_id, "left") == 0
    assert j55.decode_support(unk_id, "left") == 0
    assert j55.decode_support(conf_id, "left") == 0

    assert j55.decode_support(right_id, "right") == 1
    assert j55.decode_support(left_id, "right") == 0
    assert j55.decode_support(unk_id, "right") == 0
    assert j55.decode_support(conf_id, "right") == 0


def test_request_set_mask_order_invariant():
    sorted_names = ["a", "b", "c", "d"]
    m1 = j55.request_set_mask(["d", "a", "a", "c"], sorted_names)
    m2 = j55.request_set_mask(["c", "d", "a"], sorted_names)
    assert m1 == m2
    assert m1 == (1 << 0) | (1 << 2) | (1 << 3)
    assert j55.request_set_mask([], sorted_names) == 0


def test_instrumented_private_lookup_and_paired_head_swap(monkeypatch):
    # Tiny hand-crafted graph: x -> a -> y (left path) and x <- b <- y (right path)
    from experiments import chain_reader as j44
    clauses = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "y"),
        j44.format_clause("b", "left", "x"),
        j44.format_clause("y", "left", "b"),
    ]
    clause_to_edge = {
        clauses[0]: ("x", "a"),
        clauses[1]: ("a", "y"),
        clauses[2]: ("b", "x"),
        clauses[3]: ("y", "b"),
    }
    # Stub state transitions so h[0]=forward flag, h[1]=backward flag
    def fake_step(params, h, forward):
        out = np.zeros((j45.CHANNELS,), dtype=np.float32)
        if forward:
            out[0] = 1.0
        else:
            out[1] = 1.0
        return out

    def fake_logits(params, h):
        # [left, right, unknown]
        if h[0] > 0.5:
            return np.array([[2.0, -1.0, -1.0]], dtype=np.float32)
        if h[1] > 0.5:
            return np.array([[-1.0, 2.0, -1.0]], dtype=np.float32)
        return np.array([[-1.0, -1.0, 2.0]], dtype=np.float32)

    monkeypatch.setattr(j52, "_step_path_state_np", fake_step)
    monkeypatch.setattr(j52, "_read_logits_np", fake_logits)

    # Matching 'left' head continues forward (h[0]>0.5), stops backward
    store_l = j51.PrivateFactStore.from_clauses(clauses, clause_to_edge)
    res_l = j54.run_value_junction_policy(
        store_l, "x", "y", params=None,
        continue_fn=lambda h: 1.0 if h[0] > 0.5 else -1.0,
        step_cap=j55.STEP_CAP,
    )
    # Matching 'right' head continues backward (h[1]>0.5), stops forward
    store_r = j51.PrivateFactStore.from_clauses(clauses, clause_to_edge)
    res_r = j54.run_value_junction_policy(
        store_r, "x", "y", params=None,
        continue_fn=lambda h: 1.0 if h[1] > 0.5 else -1.0,
        step_cap=j55.STEP_CAP,
    )

    assert "a" in res_l["requested_names"] and "b" not in res_l["requested_names"]
    assert "b" in res_r["requested_names"] and "a" not in res_r["requested_names"]
    assert res_l["calls"] == store_l.calls
    assert res_r["calls"] == store_r.calls


def test_saved_json_independent_reconstruction_and_size():
    path = Path(j55.RESULT_JSON)
    assert path.stat().st_size < 1_000_000

    payload = json.loads(path.read_text(encoding="utf-8"))
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        fields = sr["record_fields"]
        records = [dict(zip(fields, row)) for row in sr["records"]]
        recomputed = j55.compute_metrics(
            records,
            m["edges"],
            sr["leakage"]["passed"],
            sr["train_stable"],
            sr["train_value"]["finite_ok"],
        )
        assert recomputed["gate"] == m["gate"]
        assert recomputed["overall"] == m["overall"]
        assert recomputed["call_comparison"] == m["call_comparison"]
        assert recomputed["paired_set_changes"] == m["paired_set_changes"]
        assert "weights" not in sr["train_value"]
        queries = j48.generate_queries(int(s) + 5000)
        assert len(records) == 1440 and len(queries) == 720
        for query, left, right in zip(queries, records[::2], records[1::2]):
            assert {left["goal"], right["goal"]} == {"left", "right"}
            assert left["matching_mask"] != right["matching_mask"]
            assert left["generic_mask"] == right["generic_mask"]
            assert left["matching_mask"] | right["matching_mask"] == left["generic_mask"]
            for row in (left, right):
                assert row["query_id"] == query["query_id"]
                expected = row["goal"] == j48.CLASSES[query["truth"]]
                assert row["matching_support"] == row["generic_support"] == expected
                assert not row["swapped_support"]
                for arm in ("matching", "swapped", "generic"):
                    assert row[f"{arm}_mask"].bit_count() == row[f"{arm}_calls"]
