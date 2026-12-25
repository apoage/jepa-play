"""Unit tests for J25 asynchronous latent visual expression stream.

No training and no timing thresholds inside unit tests.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading

import numpy as np
import pytest

from experiments import live_expression as le
from jepa_play import expression as expr

ROOT = Path(__file__).resolve().parents[1]


def test_blocked_renderer_does_not_block_producer():
    started = threading.Event()
    release = threading.Event()
    renderer = expr.LatentVisualRenderer(latent_dim=4, size=16, seed=25)

    def gated_render(vec):
        started.set()
        release.wait()
        return renderer.render(vec)

    stream = expr.ExpressionStream(gated_render, keep_tiles=True)
    # Producer submits multiple items while worker is held on `release`.
    for i in range(4):
        stream.submit(query_id=0, segment_index=i, latent=np.full(4, float(i), dtype=np.float32))

    # Worker has entered the gated renderer, yet producer already finished all submits.
    assert started.wait(timeout=2.0)
    assert stream.pending_count >= 1
    assert len(stream.results()) == 0

    release.set()
    tiles = stream.close()
    assert [(t.query_id, t.segment_index) for t in tiles] == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_identity_and_fifo_order():
    renderer = expr.LatentVisualRenderer(latent_dim=8, size=16, seed=25)
    expected_ids = [(q, s) for q in range(5) for s in range(3)]
    with expr.ExpressionStream(renderer.render, keep_tiles=False) as stream:
        for q, s in expected_ids:
            vec = np.linspace(q, s + 1, 8, dtype=np.float32)
            stream.submit(q, s, vec)
        tiles = stream.drain()
    assert [(t.query_id, t.segment_index) for t in tiles] == expected_ids
    assert all(t.rgb is None for t in tiles)


def test_mutation_isolation():
    renderer = expr.LatentVisualRenderer(latent_dim=6, size=16, seed=25)
    release = threading.Event()
    base = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6], dtype=np.float32)
    expected_digest = expr.tile_digest(renderer.render(base))

    def gated_render(vec):
        release.wait()
        return renderer.render(vec)

    stream = expr.ExpressionStream(gated_render, keep_tiles=True)
    stream.submit(0, 0, base)
    # Mutate caller buffer immediately after submit.
    base[:] = 999.0
    release.set()
    tiles = stream.close()
    assert len(tiles) == 1
    assert tiles[0].digest == expected_digest


def test_error_propagation_on_drain_and_close():
    def boom(_vec):
        raise ValueError("renderer failed")

    stream = expr.ExpressionStream(boom)
    stream.submit(0, 0, np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="renderer failed"):
        stream.drain()
    # Second close should succeed cleanly once error was surfaced.
    stream.close()


def test_distinct_nonconstant_tiles_from_distinct_latents():
    renderer = expr.LatentVisualRenderer(latent_dim=16, size=16, seed=25)
    rng = np.random.default_rng(25)
    vecs = rng.standard_normal((4, 16)).astype(np.float32)
    tiles = [renderer.render(v) for v in vecs]
    digests = {expr.tile_digest(t) for t in tiles}
    assert len(digests) == 4
    for tile in tiles:
        assert tile.shape == (16, 16, 3)
        assert tile.dtype == np.uint8
        assert int(tile.max()) > int(tile.min())


def test_refusal_emits_unknown_segment_and_visual():
    class _StubNavigator:
        codes = np.eye(4, 16, dtype=np.float32)
        maps = np.broadcast_to(np.eye(16, dtype=np.float32), (4, 16, 16)).copy()

    class _StubFamiliar:
        def lookup(self, action, key):
            return None

    stub = le.LiveSystem(
        navigator=_StubNavigator(),
        missing_state=3,
        local_familiar=_StubFamiliar(),
        local_vocab=set(),
        estimate_local=lambda _w: None,
        perm=np.arange(4),
        renderer=expr.LatentVisualRenderer(latent_dim=16, size=16, seed=25),
    )
    with expr.ExpressionStream(stub.renderer.render, keep_tiles=True) as stream:
        ans, segs = le.query_live(stub, "UnknownCity", "German", query_id=7, stream=stream)
        tiles = stream.drain()

    assert ans is None
    assert len(segs) == 1
    assert segs[0].is_unknown is True
    assert "unknown" in segs[0].text
    assert [(t.query_id, t.segment_index) for t in tiles] == [(7, 0)]
    expected_digest = expr.tile_digest(stub.renderer.render(stub.navigator.codes[3]))
    assert tiles[0].digest == expected_digest


def test_gate_logic_and_saved_report_audit():
    ok = le.check_gates(True, True, True, 3, 1.0, 1.29)
    assert ok["passed"] is True
    bad = le.check_gates(True, True, True, 3, 1.0, 1.31)
    assert bad["producer_overhead_ok"] is False
    assert bad["passed"] is False

    report_path = ROOT / "notes/results/live-expression.json"
    from statistics import median

    data = json.loads(report_path.read_text())
    reference = json.loads((ROOT / "notes/results/offline-core.json").read_text())
    modes = ("local_familiar", "local_fresh", "connected_clean_fresh",
             "connected_rotated_checked_fresh")
    counts = {m: len(reference["traces"][m]) for m in modes}
    assert data["mode_counts"] == counts
    assert data["queries_per_pass"] == sum(counts.values()) == 1230
    segments = sum(max(1, len(r[8]) + len(r[9])) for m in modes for r in reference["traces"][m])
    assert len(data["passes"]) == data["measured_passes"] == 3
    for i, row in enumerate(data["passes"]):
        assert row["segments"] == row["tiles"] == segments
        assert row["covered_queries"] == 1230
        assert row["order"] == ["text_only", "with_visuals"][::(-1)**i]
    for arm in ("text_only", "with_visuals"):
        for metric, value in data["medians"][arm].items():
            assert value == median(row[arm][metric] for row in data["passes"])
    gates = data["gates"]
    seconds = lambda arm: data["medians"][arm]["producer_seconds"]
    assert gates["producer_overhead_ok"] == (seconds("with_visuals") <= 1.25 * seconds("text_only") + .05)
    assert gates["distinct_tile_digests_ge_3"] == (data["distinct_tile_digests"] >= 3)
    assert gates["passed"] == all(v for k, v in gates.items() if k != "passed")
