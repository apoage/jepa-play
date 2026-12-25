"""CPU tests for J59 proof stream.

No scored fits or checkpoint loading; tests cover:
- Blocked renderer (Event): final text across queries delivered before renderer released
- Callback isolation: mutating callback snapshot never affects decisions/calls/readouts
- Segment/tile alignment, sync replay identity, and text contract
- Independent reconstruction of saved counts and gates
"""
import json
import threading

import numpy as np

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52
from jepa_play.expression import LatentVisualRenderer, tile_digest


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


def _sample_query(query_id=0):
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
    q = {
        "query_id": query_id,
        "question": "where is the x from the y?",
        "clauses": clauses,
        "gold_edges": [("x", "a"), ("a", "y"), ("b", "x"), ("y", "b")],
        "truth": j52.CLASS_TO_ID["conflict"],
        "lengths": (2, 2),
        "status_pair": ("left", "right"),
    }
    return q, clause_to_edge


def test_blocked_renderer_delivers_all_text_before_release():
    """All final text across queries must arrive while the renderer is still blocked."""
    params = _analytic_params()
    w_heads = {
        "left": _head_weights(1.0, -1.0),
        "right": _head_weights(-1.0, 1.0),
    }
    w_generic = _head_weights(1.0, 1.0)
    q0, edges = _sample_query(0)
    q1, _ = _sample_query(1)

    renderer = LatentVisualRenderer(latent_dim=j45.CHANNELS, size=16, seed=25)
    release = threading.Event()
    started = threading.Event()
    text_done = threading.Event()
    delivered_texts = []

    def blocked_render(vec):
        started.set()
        assert release.wait(timeout=5.0), "renderer release timed out (deadlock)"
        return renderer.render(vec)

    def on_text(seg):
        delivered_texts.append((seg.query_id, seg.segment_index, seg.key, seg.text))
        if len([t for t in delivered_texts if t[2] == "final_answer"]) == 4:
            text_done.set()

    out = {}

    def runner():
        out["res"] = j59.run_streaming_trials(
            [q0, q1],
            edges,
            params,
            w_heads,
            w_generic,
            render_fn=blocked_render,
            keep_tiles=False,
            on_text=on_text,
            step_cap=5,
        )

    th = threading.Thread(target=runner)
    th.start()
    try:
        assert started.wait(timeout=5.0), "renderer never started"
        assert text_done.wait(timeout=5.0), "final text blocked on renderer"
        assert len(delivered_texts) == 8  # 4 trials * (stage1 + final)
    finally:
        release.set()
        th.join(timeout=5.0)

    assert not th.is_alive()
    res = out["res"]
    assert len(res["tiles"]) == len(res["segments"]) == 8
    sync_digests = [tile_digest(renderer.render(st)) for st in res["states"]]
    assert [t.digest for t in res["tiles"]] == sync_digests


def test_callback_isolation_and_text_contract():
    """Mutating callback snapshots does not alter search; text contract holds."""
    params = _analytic_params()
    w_left = _head_weights(1.0, -1.0)
    w_generic = _head_weights(1.0, 1.0)
    q, edges = _sample_query(0)

    from experiments import frontier_reads as j51

    def corrupt_on_state(h_next, _stage, _is_endpoint):
        h_next[:] = 999.0

    store_cb = j51.PrivateFactStore.from_clauses(q["clauses"], edges)
    en = j58.run_resumed_audit_pair(
        store_cb, "x", "y", params, w_left, w_generic, "left", step_cap=5, on_state=corrupt_on_state
    )
    store_ref = j51.PrivateFactStore.from_clauses(q["clauses"], edges)
    ref = j58.run_resumed_audit_pair(
        store_ref, "x", "y", params, w_left, w_generic, "left", step_cap=5
    )

    assert en["s1_out"] == ref["s1_out"] == j58.OUT_SUPPORT
    assert en["resumed_out"] == ref["resumed_out"] == j58.OUT_CONFLICT
    assert en["resumed_calls"] == ref["resumed_calls"]
    assert en["resumed_readouts"] == ref["resumed_readouts"]

    prog = j59.stage1_progress_text("x", "y", "left")
    assert "x" in prog and "y" in prog and "left" in prog
    assert "support" not in prog.lower()
    assert "contrary" in prog.lower()

    for out_code, kw in (
        (j58.OUT_SUPPORT, "supported"),
        (j58.OUT_CONFLICT, "conflict"),
        (j58.OUT_UNPROVEN, "unproven"),
    ):
        txt = j59.final_answer_text("x", "y", "left", out_code)
        assert "x" in txt and "y" in txt and "left" in txt and kw in txt.lower()


def test_independent_saved_counts_and_gates():
    """Independently verify saved J59 JSON counts, digests, and gate."""
    path = j59.RESULT_JSON
    assert path.exists(), "Run experiments.proof_stream first"
    assert path.stat().st_size < 1_000_000
    payload = json.loads(path.read_text())
    assert payload["experiment"] == "J59-proof-stream"
    records = payload["records"]
    assert len(records) == j59.EXPECTED_TRIALS

    m = payload["metrics"]
    assert m["passed"] is True
    assert m["exact_correct"] == j59.EXPECTED_TRIALS
    assert m["supports"] == j59.EXPECTED_SUPPORTS
    assert m["conflicts"] == j59.EXPECTED_CONFLICTS
    assert m["unproven"] == j59.EXPECTED_UNPROVEN
    assert m["ref_mismatches"] == 0
    assert m["segments_total"] == j59.EXPECTED_SEGMENTS
    assert m["tiles_total"] == j59.EXPECTED_SEGMENTS
    assert m["distinct_digests"] >= j59.MIN_DISTINCT_DIGESTS

    all_digests = []
    for r in records:
        assert r["enabled_s1_out"] == r["ref_s1_out"]
        assert r["enabled_s2_ran"] == r["ref_s2_ran"]
        assert r["enabled_out"] == r["ref_out"]
        assert r["enabled_calls"] == r["ref_calls"]
        assert r["enabled_readouts"] == r["ref_readouts"]
        assert len(r["digests"]) == r["n_segments"] == len(r["texts"])
        all_digests.extend(r["digests"])
    assert len(all_digests) == j59.EXPECTED_SEGMENTS
    assert len(set(all_digests)) >= j59.MIN_DISTINCT_DIGESTS
