"""CPU unit tests for J235 query-and-resume (no training in tests)."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import crossed_paths as cp
from experiments import missing_link as ml
from experiments import query_resume as qr
from experiments import text_transitions as tt


def test_build_stores_preserves_edges_and_orientation() -> None:
    clauses, starts, _ = cp.generate(253, count=8)
    stores, store_sources = qr.build_stores(253, clauses)
    assert stores.shape == (2, 8, 22, 3)
    assert store_sources.shape == (2, 8, 22)
    for arm_idx in range(2):
        for i in range(8):
            orig_adj, _ = ml.clause_edges_map(clauses[arm_idx, i])
            store_adj, _ = ml.clause_edges_map(stores[arm_idx, i])
            assert orig_adj == store_adj
            for j in range(22):
                assert store_sources[arm_idx, i, j] == qr.edge_source(stores[arm_idx, i, j])


def test_make_unavailable_store_removes_only_required_source() -> None:
    clauses, starts, _ = cp.generate(253, count=8)
    _, _, missing_sources, _ = ml.build_variants(clauses, starts)
    stores, store_sources = qr.build_stores(253, clauses)
    unavail, unavail_src = qr.make_unavailable_store(stores[0], store_sources[0], missing_sources[0])
    assert unavail.shape == (8, 21, 3)
    assert unavail_src.shape == (8, 21)
    for i in range(8):
        req = int(missing_sources[0, i])
        assert req not in unavail_src[i].tolist()
        assert req in store_sources[0, i].tolist()


def test_spy_no_store_access_when_no_gap() -> None:
    """When no gap is predicted, the store callback must never be called."""
    rng = np.random.default_rng(0)
    base, _ = tt.make_embeddings(253)
    vocab = base.copy()
    # Simple identity-like params with positive routing on pos0 (key) and pos2 (value)
    w1 = jnp.zeros((3 * tt.EMB_DIM, tt.MLP_HIDDEN), dtype=jnp.float32)
    b1 = jnp.zeros((tt.MLP_HIDDEN,), dtype=jnp.float32)
    w2 = jnp.zeros((tt.MLP_HIDDEN, 6), dtype=jnp.float32)
    b2 = jnp.array([20.0, -20.0, -20.0, -20.0, -20.0, 20.0], dtype=jnp.float32)
    params = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}
    # Absence head that never fires (logit always negative)
    head = {"w": jnp.array(0.0, dtype=jnp.float32), "b": jnp.array(-10.0, dtype=jnp.float32)}

    clauses, starts, _ = cp.generate(253, count=4)
    spy_calls = []

    def spy_cb(row_indices, query_states):
        spy_calls.append(len(row_indices))
        raise AssertionError("Store callback must not be called when no gap is predicted")

    out = qr.run_rollout(params, head, vocab, clauses[0], starts, store_callback=spy_cb, steps=8)
    assert spy_calls == []
    assert int(np.sum(out["calls"])) == 0
    assert not bool(np.any(out["abstained"]))


def test_score_mode_and_mutation_rejection() -> None:
    targets = np.zeros((4, 8), dtype=np.int32)
    targets[:, -1] = 20
    hops = np.array([1, 2, 3, 4], dtype=np.int32)
    miss_src = np.array([10, 11, 12, 13], dtype=np.int32)
    store_src = np.tile(np.arange(22, dtype=np.int32)[None, :], (4, 1))

    out_clean = {
        "final_ids": np.array([20, 20, 20, 20], dtype=np.int32),
        "abstained": np.array([False, False, False, False], dtype=bool),
        "calls": np.array([1, 1, 1, 1], dtype=np.int32),
        "query_hops": np.array([1, 2, 3, 4], dtype=np.int32),
        "query_sources": np.array([10, 11, 12, 13], dtype=np.int32),
        "selected_slots": np.array([10, 11, 12, 13], dtype=np.int32),
    }
    sc = qr.score_mode("clean_missing", out_clean, targets, hops, miss_src, store_sources=store_src)
    assert sc["exact_count"] == 4
    assert sc["exact"] == pytest.approx(1.0)

    # Mutate selected slot on row 0 -> must fail row 0
    out_mut = dict(out_clean)
    out_mut["selected_slots"] = np.array([0, 11, 12, 13], dtype=np.int32)
    sc_mut = qr.score_mode("clean_missing", out_mut, targets, hops, miss_src, store_sources=store_src)
    assert sc_mut["exact_count"] == 3
    assert sc_mut["exact"] == pytest.approx(0.75)

    # Mutate calls on row 1 to 2 -> must fail row 1
    out_mut2 = dict(out_clean)
    out_mut2["calls"] = np.array([1, 2, 1, 1], dtype=np.int32)
    sc_mut2 = qr.score_mode("clean_missing", out_mut2, targets, hops, miss_src, store_sources=store_src)
    assert sc_mut2["exact_count"] == 3


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_persisted_replay(suffix):
    path = Path(f"notes/results/query-resume{suffix}.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["experiment"] == "J235-query-resume"
    assert [r["seed"] for r in payload["results"]] == [253, 254, 255]
    for r in payload["results"]:
        assert r["disjoint"] and r["frozen"]
        assert not {"w", "b"}.intersection(r["head"])
        clauses, starts, targets = cp.generate(r["seed"], count=qr.CASES)
        assert starts.tolist() == r["starts"]
        hops = np.arange(qr.CASES, dtype=np.int32) % 8 + 1
        assert hops.tolist() == r["hops"]
        stores, sources = qr.build_stores(r["seed"], clauses)
        assert clauses.tolist() == r["clauses"] and stores.tolist() == r["stores"]
        assert ml.digest(stores) == r["sha256"]["stores"]
        assert ml.digest(clauses) == r["sha256"]["clauses_complete"]
        assert r["passed"] and payload["passed"]
        for arm_idx, arm_name in enumerate(qr.ARMS):
            a = r["arms"][arm_name]
            rep = a["replay"]
            assert targets[arm_idx].tolist() == rep["targets"]
            store_src = np.asarray(rep["store_sources"], dtype=np.int32)
            miss_src = np.asarray(rep["missing_sources"], dtype=np.int32)
            assert np.array_equal(store_src, sources[arm_idx])
            path_sources = np.column_stack((starts, targets[arm_idx, :, :-1]))
            assert np.array_equal(miss_src, path_sources[np.arange(qr.CASES), hops-1])
            for mode_name in qr.ALL_MODES:
                m = rep["modes"][mode_name]
                out = {
                    "final_ids": np.asarray(m["final_ids"], dtype=np.int32),
                    "abstained": np.asarray(m["abstained"], dtype=bool),
                    "calls": np.asarray(m["calls"], dtype=np.int32),
                    "query_hops": np.asarray(m["query_hops"], dtype=np.int32),
                    "query_sources": np.asarray(m["query_sources"], dtype=np.int32),
                    "selected_slots": np.asarray(m["selected_slots"], dtype=np.int32),
                }
                s_src = store_src if mode_name in ("clean_missing", "broken_missing") else None
                sc = qr.score_mode(mode_name, out, targets[arm_idx], hops, miss_src, store_sources=s_src)
                assert sc == a["scores"][mode_name]
                assert sc["exact_count"] == a["scores"][mode_name]["exact_count"]
                assert sc["total_calls"] == a["scores"][mode_name]["total_calls"]
                if mode_name in ("offline_complete", "clean_complete", "offline_irrelevant", "clean_irrelevant"):
                    assert sc["total_calls"] == 0
                    assert sc["exact"] >= 0.98
                elif mode_name == "offline_missing":
                    assert sc["total_calls"] == 0
                    assert sc["exact"] >= 0.95
                    assert sc["silent"] <= 0.01
                elif mode_name == "clean_missing":
                    assert sc["exact"] >= 0.95
            assert (
                a["scores"]["clean_missing"]["endpoint_acc"]
                - a["scores"]["broken_missing"]["endpoint_acc"]
                >= 0.40
            )
            assert a["scores"]["unavailable_missing"]["exact"] >= 0.95
            assert a["scores"]["unavailable_missing"]["silent"] <= 0.01
