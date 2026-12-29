"""Synthetic unit tests for demos.exchange_plan (J883)."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import numpy as np
import pytest

from demos import exchange_plan


def _make_fake_states(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(1, n, n, exchange_plan.EMBED_DIM)).astype(np.float32)


def test_validate_labels_accepts_3_to_16_matching_sets():
    for n in (3, 7, 16):
        start = [f"item{i}" for i in range(n)]
        goal = list(reversed(start))
        s, g = exchange_plan.validate_labels(start, goal)
        assert s == start
        assert g == goal


@pytest.mark.parametrize(
    "start,goal",
    [
        (["a", "b"], ["b", "a"]),
        ([f"x{i}" for i in range(17)], [f"x{i}" for i in range(17)]),
        (["a", "", "c"], ["a", "", "c"]),
        (["a", "   ", "c"], ["a", "   ", "c"]),
        (["a", "a", "c"], ["a", "a", "c"]),
        (["a", "b", "c"], ["a", "b", "b"]),
        (["a", "b", "c"], ["a", "b", "d"]),
    ],
)
def test_validate_labels_rejects_malformed(start, goal):
    with pytest.raises(ValueError):
        exchange_plan.validate_labels(start, goal)


def test_encode_label_deterministic_unit_gaussian():
    v1 = exchange_plan.encode_label("lamp")
    v2 = exchange_plan.encode_label("lamp")
    v3 = exchange_plan.encode_label("book")
    assert v1.shape == (exchange_plan.EMBED_DIM,)
    assert v1.dtype == np.float32
    assert np.allclose(v1, v2)
    assert not np.allclose(v1, v3)
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-5)

    seq = exchange_plan.encode_sequence(["lamp", "book", "bell"])
    assert seq.shape == (1, 3, exchange_plan.EMBED_DIM)
    assert seq.dtype == np.float32
    assert np.allclose(seq[0, 0], v1)


def test_run_exchange_plan_calls_once_and_verifies_match():
    calls: list[dict] = []
    start = ["lamp", "book", "bell"]
    goal = ["bell", "lamp", "book"]
    # For N=3: swap (0, 2) -> cmd = 0*3 + 2 + 1 = 3 -> [bell, book, lamp]
    #          swap (1, 2) -> cmd = 1*3 + 2 + 1 = 6 -> [bell, lamp, book]
    #          STOP        -> cmd = 0
    actions = np.array([[3, 6, 0]], dtype=np.int32)
    states = _make_fake_states(3, seed=1)

    def fake_plan(op, head, s_arr, d_arr, mode="hard"):
        calls.append({"mode": mode, "s_shape": s_arr.shape, "d_shape": d_arr.shape})
        return actions, states

    result = exchange_plan.run_exchange_plan(
        {"op": True},
        {"head": True},
        start,
        goal,
        plan_fn=fake_plan,
        seed=883,
    )
    assert len(calls) == 1
    assert calls[0]["mode"] == "hard"
    assert calls[0]["s_shape"] == (1, 3, 32)
    assert calls[0]["d_shape"] == (1, 3, 32)
    assert result["goal_matched"] is True
    assert result["stopped"] is True
    assert result["stop_step"] == 2
    assert result["timed_out"] is False
    assert result["final_order"] == goal
    assert len(result["events"]) == 3
    for i, ev in enumerate(result["events"]):
        assert ev["index"] == i
        assert ev["digest"]
        assert ev["tile_uri"].startswith("data:image/png;base64,")


def test_run_exchange_plan_timeout_and_mismatch():
    start = ["a", "b", "c"]
    goal = ["c", "b", "a"]
    actions = np.array([[2, 2, 2]], dtype=np.int32)  # repeat a swap, no STOP
    states = _make_fake_states(3, seed=2)

    result = exchange_plan.run_exchange_plan(
        {},
        {},
        start,
        goal,
        plan_fn=lambda op, head, s, d, mode="hard": (actions, states),
    )
    assert result["stopped"] is False
    assert result["timed_out"] is True
    assert result["goal_matched"] is False
    assert len(result["events"]) == 3


def test_async_worker_does_not_block_text_emission():
    release = threading.Event()
    emitted: list[str] = []
    start = ["lamp", "book", "bell"]
    goal = ["lamp", "book", "bell"]
    actions = np.array([[3, 6, 0]], dtype=np.int32)
    states = _make_fake_states(3, seed=3)

    def slow_render(vec: np.ndarray) -> np.ndarray:
        release.wait(timeout=2.0)
        return np.zeros((16, 16, 3), dtype=np.uint8)

    def write_fn(line: str) -> None:
        emitted.append(line)
        if len(emitted) == 3:
            # All text lines were emitted before releasing the renderer.
            release.set()

    t0 = time.perf_counter()
    result = exchange_plan.run_exchange_plan(
        {},
        {},
        start,
        goal,
        plan_fn=lambda op, head, s, d, mode="hard": (actions, states),
        render_fn=slow_render,
        write_fn=write_fn,
    )
    assert len(emitted) == 3
    assert release.is_set()
    assert len(result["events"]) == 3
    assert time.perf_counter() - t0 < 2.0


def test_render_html_offline_escaped_and_no_overwrite(tmp_path: Path):
    evil = '<script>alert("x")</script>'
    start = [evil, "book", "bell"]
    goal = ["bell", "book", evil]
    actions = np.array([[3, 0, -1]], dtype=np.int32)
    states = _make_fake_states(3, seed=4)

    result = exchange_plan.run_exchange_plan(
        {},
        {},
        start,
        goal,
        plan_fn=lambda op, head, s, d, mode="hard": (actions, states),
    )
    assert len(result["events"]) == 2
    doc = exchange_plan.render_html(result)
    assert '<script>alert("x")</script>' not in doc
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in doc
    assert "http://" not in doc
    assert "https://" not in doc
    assert "fetch(" not in doc
    assert "SHA-256" in doc
    assert "First CPU call including compilation" in doc

    out = tmp_path / "replay.html"
    exchange_plan.write_html(out, doc)
    assert out.exists()
    with pytest.raises(FileExistsError):
        exchange_plan.write_html(out, doc)
