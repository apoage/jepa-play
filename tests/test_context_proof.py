"""CPU tests for J60 offline context proof and visual abstention.

No scored fits or checkpoint loading; tests cover:
- Store isolation: offline execution works with PrivateFactStore constructor and lookup disabled
- Erasure: removing X removes both X clauses and forces UNPROVEN with zero readouts
- Initial-state fallback tile and segment/tile alignment
- Independent reconstruction of saved counts and query regeneration
"""
import json

import numpy as np
import pytest

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import context_proof as j60
from experiments import frontier_reads as j51
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest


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


def _sample_rows():
    clauses = [
        j44.format_clause("x", "left", "a"),
        j44.format_clause("a", "left", "y"),
        j44.format_clause("b", "left", "x"),
        j44.format_clause("y", "left", "b"),
    ]
    rows = [
        (("x", "a"), clauses[0]),
        (("a", "y"), clauses[1]),
        (("b", "x"), clauses[2]),
        (("y", "b"), clauses[3]),
    ]
    return clauses, rows


def test_offline_store_isolation_and_erasure_fallback(monkeypatch):
    """Offline mode never touches PrivateFactStore; erasing X yields UNPROVEN + fallback tile."""

    def _forbidden(*_args, **_kwargs):
        raise RuntimeError("Connected PrivateFactStore must not be used offline")

    monkeypatch.setattr(j51.PrivateFactStore, "__init__", _forbidden)
    monkeypatch.setattr(j51.PrivateFactStore, "lookup", _forbidden)

    params = _analytic_params()
    w_left = _head_weights(1.0, -1.0)
    w_generic = _head_weights(1.0, 1.0)
    clauses, rows = _sample_rows()

    kept, removed = j60.erase_clauses_for_name(clauses, "x")
    assert removed == 2
    assert len(kept) == 2
    for cl in kept:
        assert "x" not in j44.extract_surface_names(cl)

    erased_rows = [r for r in rows if r[1] in kept]

    renderer = LatentVisualRenderer(latent_dim=j45.CHANNELS, size=16, seed=25)
    stream = ExpressionStream(renderer.render, keep_tiles=True)
    segments = []
    states = []

    full_res = j60.run_offline_trial(
        "x", "y", "left", rows, params, w_left, w_generic,
        qid=0, stream=stream, segments=segments, states=states, step_cap=5,
    )
    erased_res = j60.run_offline_trial(
        "x", "y", "left", erased_rows, params, w_left, w_generic,
        qid=1, stream=stream, segments=segments, states=states, step_cap=5,
    )
    tiles = stream.close()

    assert full_res["out"] == j58.OUT_CONFLICT
    assert full_res["connected_calls"] == 0
    assert full_res["prompt_scans"] > 0

    assert erased_res["out"] == j58.OUT_UNPROVEN
    assert erased_res["readouts"] == 0
    assert erased_res["n_snapshots"] == 0
    assert erased_res["n_segments"] == 1
    assert erased_res["connected_calls"] == 0

    init_digest = tile_digest(renderer.render(j60.initial_state()))
    tile_map = {(t.query_id, t.segment_index): t for t in tiles}
    assert tile_map[(1, 0)].digest == init_digest
    assert [(s.query_id, s.segment_index) for s in segments] == [
        (t.query_id, t.segment_index) for t in tiles
    ]


def test_independent_saved_counts_and_query_regeneration():
    """Independently verify saved J60 JSON counts, digests, gates, and query regeneration."""
    path = j60.RESULT_JSON
    assert path.exists(), "Run experiments.context_proof first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J60-context-proof"

    cfg = payload["config"]
    all_q = j52.generate_queries(cfg["seed"] + cfg["query_seed_offset"])
    strat_q = j59.select_stratified_queries(all_q)
    assert len(strat_q) == j60.EXPECTED_GRAPHS

    records = payload["records"]
    assert len(records) == j60.EXPECTED_TRIALS

    m = payload["metrics"]
    assert m["passed"] is True
    assert m["full_exact_correct"] == j60.EXPECTED_TRIALS
    assert m["supports"] == j60.EXPECTED_SUPPORTS
    assert m["conflicts"] == j60.EXPECTED_CONFLICTS
    assert m["unproven"] == j60.EXPECTED_UNPROVEN
    assert m["full_ref_mismatches"] == 0
    assert m["erased_unproven"] == j60.EXPECTED_TRIALS
    assert m["erased_readouts_total"] == 0
    assert m["offline_connected_calls"] == 0
    assert m["full_segments_total"] == j60.EXPECTED_FULL_SEGMENTS
    assert m["erased_segments_total"] == j60.EXPECTED_ERASED_SEGMENTS
    assert m["segments_total"] == j60.EXPECTED_TOTAL_SEGMENTS
    assert m["tiles_total"] == j60.EXPECTED_TOTAL_SEGMENTS

    init_digest = m["initial_state_digest"]
    for r in records:
        f = r["full"]
        e = r["erased"]
        assert r["removed_x_clauses"] == 2
        assert f["connected_calls"] == 0 and e["connected_calls"] == 0
        assert f["out"] == r["ref_out"] and f["readouts"] == r["ref_readouts"]
        assert e["out"] == j58.OUT_UNPROVEN and e["readouts"] == 0
        assert all(d == init_digest for d in e["digests"])
        assert len(f["digests"]) == f["n_segments"] == len(f["texts"])
        assert len(e["digests"]) == e["n_segments"] == len(e["texts"])

    expected_pairs = {(q["query_id"], g): q for q in strat_q for g in ("left", "right")}
    assert set(expected_pairs) == {(r["query_id"], r["goal"]) for r in records}
    for r in records:
        q = expected_pairs[r["query_id"], r["goal"]]
        truth = j52.CLASSES[q["truth"]]
        expected = j58.OUT_CONFLICT if truth == "conflict" else int(truth == r["goal"])
        assert r["full"]["out"] == expected
        assert r["erased"]["n_segments"] == 1
        assert r["erased"]["rows_scanned"] == len(q["clauses"]) - 2


@pytest.mark.parametrize("method", ["__init__", "lookup"])
def test_scored_guard_rejects_connected_access(monkeypatch, method):
    original = getattr(j51.PrivateFactStore, method)

    def leaking_search(*args, **kwargs):
        getattr(j51.PrivateFactStore, method)(None, None)

    monkeypatch.setattr(j58, "run_resumed_audit_pair", leaking_search)
    with pytest.raises(AssertionError, match="offline"):
        j60.run_offline_trial("x", "y", "left", [], {}, np.zeros(1), np.zeros(1),
                              qid=0, stream=None, segments=[], states=[])
    assert getattr(j51.PrivateFactStore, method) is original
