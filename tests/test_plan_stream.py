"""Focused CPU tests for J43 plan stream integration."""
from __future__ import annotations

import threading
import json
from pathlib import Path

import pytest

import jax
import jax.numpy as jnp
import numpy as np

from experiments.hidden_suffix import JaxActionStore
from experiments.plan_stream import (
    RENDERER_SEED,
    RENDERER_SIZE,
    run_batch,
)
from jepa_play.expression import LatentVisualRenderer, tile_digest


@pytest.fixture(autouse=True)
def scoped_precision():
    with jax.enable_x64():
        yield


def _noncommuting_maps(dim: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic invertible non-commuting local (A, B) and external (E) maps."""
    rng = np.random.default_rng(1234)
    q0, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    q1, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    q2, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    # Distinct anisotropic scaling ensures maps do not commute.
    w0 = q0 @ np.diag(np.geomspace(0.5, 2.0, dim))
    w1 = q1 @ np.diag(np.geomspace(2.0, 0.5, dim))
    w_e = q2 @ np.diag(np.geomspace(0.7, 1.8, dim))
    return w0.astype(np.float64), w1.astype(np.float64), w_e.astype(np.float64)


def test_noncommuting_states_and_refusal() -> None:
    """Verify actual submitted intermediate/final states and refusal state."""
    dim = 12
    w0, w1, w_e = _noncommuting_maps(dim)
    assert not np.allclose(w0 @ w1, w1 @ w0)

    k0 = np.asarray(jnp.linalg.solve(jnp.asarray(w0), jnp.eye(dim, dtype=jnp.float64)))
    k1 = np.asarray(jnp.linalg.solve(jnp.asarray(w1), jnp.eye(dim, dtype=jnp.float64)))

    rng = np.random.default_rng(7)
    s_local = rng.normal(size=(dim,))
    s_local /= np.linalg.norm(s_local)
    g_local = s_local @ w0 @ w1 @ w0
    g_local /= np.linalg.norm(g_local)

    s_ext = rng.normal(size=(dim,))
    s_ext /= np.linalg.norm(s_ext)
    g_ext = s_ext @ w_e @ w1 @ w0
    g_ext /= np.linalg.norm(g_ext)

    store = JaxActionStore(["op_ext0"], w_e[None, :, :])
    renderer = LatentVisualRenderer(latent_dim=dim, size=RENDERER_SIZE, seed=RENDERER_SEED)

    starts = np.stack([s_local, s_ext], axis=0)
    goals = np.stack([g_local, g_ext], axis=0)
    out = run_batch(starts, goals, (w0, w1), (k0, k1), store, render_fn=renderer.render)

    assert out["offline_lookup_calls"] == 0
    assert out["connected_lookup_calls"] == 4  # only the abstained ext query

    # Offline query 0: local accept (0, 1, 0)
    q0_states = [st for s, st in zip(out["segments"], out["states"]) if s.query_id == 0]
    assert len(q0_states) == 3
    np.testing.assert_allclose(q0_states[0], s_local @ w0, atol=1e-10)
    np.testing.assert_allclose(q0_states[1], s_local @ w0 @ w1, atol=1e-10)
    np.testing.assert_allclose(q0_states[2], s_local @ w0 @ w1 @ w0, atol=1e-10)

    # Offline query 1: refusal -> emits start vector unchanged
    q1_states = [st for s, st in zip(out["segments"], out["states"]) if s.query_id == 1]
    assert len(q1_states) == 1
    np.testing.assert_allclose(q1_states[0], s_ext, atol=1e-12)

    # Connected query 3: retrieved accept (op_ext0, 1, 0)
    q3_states = [st for s, st in zip(out["segments"], out["states"]) if s.query_id == 3]
    assert len(q3_states) == 3
    np.testing.assert_allclose(q3_states[0], s_ext @ w_e, atol=1e-10)
    np.testing.assert_allclose(q3_states[1], s_ext @ w_e @ w1, atol=1e-10)
    np.testing.assert_allclose(q3_states[2], s_ext @ w_e @ w1 @ w0, atol=1e-10)

    # Digest check against independent sync rerender.
    assert len(out["tiles"]) == len(out["segments"])
    for tile, st in zip(out["tiles"], out["states"], strict=True):
        assert tile.digest == tile_digest(renderer.render(st))


def test_blocked_renderer_does_not_block_text_completion(monkeypatch) -> None:
    """Text emission must complete before a blocked renderer event is released."""
    dim = 12
    w0, w1, w_e = _noncommuting_maps(dim)
    k0 = np.asarray(jnp.linalg.solve(jnp.asarray(w0), jnp.eye(dim, dtype=jnp.float64)))
    k1 = np.asarray(jnp.linalg.solve(jnp.asarray(w1), jnp.eye(dim, dtype=jnp.float64)))

    rng = np.random.default_rng(11)
    s_local = rng.normal(size=(dim,))
    s_local /= np.linalg.norm(s_local)
    g_local = s_local @ w0 @ w1 @ w0
    g_local /= np.linalg.norm(g_local)

    store = JaxActionStore(["op_ext0"], w_e[None, :, :])
    renderer = LatentVisualRenderer(latent_dim=dim, size=RENDERER_SIZE, seed=RENDERER_SEED)

    start_ext = rng.normal(size=dim)
    start_ext /= np.linalg.norm(start_ext)
    goal_ext = start_ext @ w_e @ w0 @ w1
    goal_ext /= np.linalg.norm(goal_ext)
    release = threading.Event()
    started = threading.Event()

    def blocked_render(latent: np.ndarray) -> np.ndarray:
        started.set()
        assert release.wait(timeout=10.0)
        return renderer.render(latent)

    from jepa_play.expression import ExpressionStream

    emitted = []
    original_close = ExpressionStream.close

    def close_after_text(stream):
        try:
            assert started.wait(timeout=3)
            assert [(s.query_id, s.segment_index) for s in emitted] == [
                (q, i) for q, n in enumerate((3, 1, 3, 3)) for i in range(n)
            ]
        finally:
            release.set()
        return original_close(stream)

    monkeypatch.setattr(ExpressionStream, "close", close_after_text)
    result = run_batch(np.stack([s_local, start_ext]), np.stack([g_local, goal_ext]),
                       (w0, w1), (k0, k1), store,
                       render_fn=blocked_render, on_text=emitted.append)
    assert len(result["tiles"]) == len(emitted) == 10
    assert result["segments"] == emitted


def test_saved_stream_against_frozen_decisions():
    root = Path("notes/results")
    run = json.loads((root / "plan-stream.json").read_text())
    ref = json.loads((root / "offline-routing.json").read_text())["seeds"][0]
    assert ref["seed"] == run["config"]["seed"] == 62
    assert len(run["records"]) == 24
    count = calls = 0
    routes = set()
    for i, row in enumerate(run["records"]):
        mode = "offline" if i < 12 else "connected"
        assert (row["query_id"], row["query_index"], row["mode"]) == (i, i % 12, mode)
        expected = ref["queries"][i % 12][mode]
        assert row["accepted"] == expected["accepted"]
        assert row["calls"] == expected.get("calls", 0)
        assert row["route"] == expected.get("route", "local_accept" if row["accepted"] else "offline_abstain")
        def aligned(pick, mapping):
            return [mapping[k] if isinstance(k, int) else k for k in pick or []]
        assert aligned(row["pick"], run["cluster_alignment"]) == aligned(
            expected["pick"], ref["em"]["cluster_alignment"])
        n = 3 if row["accepted"] else 1
        assert row["n_segments"] == len(row["texts"]) == len(row["digests"]) == n
        assert all(row["texts"]) and all(row["digests"])
        routes.add(row["route"])
        count += n
        calls += row["calls"]
    assert run["calls"] == {"offline": 0, "connected": calls}
    assert {"local_accept", "offline_abstain", "retrieved_accept"} <= routes
    assert run["segments_count"] == run["tiles_count"] == count
    assert all(run["verdict"].values())
