"""Unit tests for demos.selective_report using an injected fake run function."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from demos.selective_report import (
    render_html,
    run_selective_report,
)


def _fake_latent(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(38,)).astype(np.float32)


def _fake_tile(latent: np.ndarray) -> np.ndarray:
    val = int(np.clip((float(np.mean(latent)) * 127.0) + 128.0, 0, 255))
    return np.full((16, 16, 3), val, dtype=np.uint8)


def test_html_escaping_and_write_skip_clarity() -> None:
    cue = '<script>alert("cue")</script>'
    reports = [
        ("<b>alpha</b>", 1),
        ("beta&1", -1),
        ("gamma", 1),
        ("delta", -1),
    ]
    rows = [("kitchen<img src=x>", 1, -1), ("roof", -1, None)]

    def fake_run(params, gate, cue_arg, reports_arg, rows_arg, *, emit):
        emit(0, 0, None, 1, _fake_latent(0), True)
        emit(1, 0, None, -1, _fake_latent(1), False)
        emit(2, 1, 0, 1, _fake_latent(2), None)
        emit(3, 2, 0, -1, _fake_latent(3), None)

    result = run_selective_report(
        params=object(),
        gate={"w": np.zeros(2), "b": np.zeros(1)},
        cue=cue,
        reports=reports,
        rows=rows,
        run_fn=fake_run,
        render_fn=_fake_tile,
        seed=11,
    )
    page = render_html(result)

    assert "<script>" not in page
    assert "&lt;script&gt;alert(&quot;cue&quot;)&lt;/script&gt;" in page
    assert "<b>alpha</b>" not in page
    assert "&lt;b&gt;alpha&lt;/b&gt;" in page
    assert "kitchen<img src=x>" not in page
    assert "kitchen&lt;img src=x&gt;" in page
    assert "WRITE" in page
    assert "SKIP" in page
    assert "BODY" in page
    assert "narrow sign protocol" in page.lower()
    assert "http://" not in page
    assert "https://" not in page


def test_ordering_and_coverage() -> None:
    reports = [("r0", 1), ("r1", -1), ("r2", 1), ("r3", -1)]
    rows = [("kitchen", 1, -1), ("roof", -1, 1)]
    emitted_lines: list[str] = []

    def fake_run(params, gate, cue_arg, reports_arg, rows_arg, *, emit):
        emit(0, 0, None, 1, _fake_latent(10), True)
        emit(1, 0, None, -1, _fake_latent(11), False)
        emit(2, 0, None, 1, _fake_latent(12), True)
        emit(3, 0, None, -1, _fake_latent(13), False)
        emit(4, 1, 0, 1, _fake_latent(14), None)
        emit(5, 3, 1, -1, _fake_latent(15), None)

    result = run_selective_report(
        params=object(),
        gate={"w": np.zeros(2), "b": np.zeros(1)},
        cue="kitchen",
        reports=reports,
        rows=rows,
        run_fn=fake_run,
        render_fn=_fake_tile,
        write_fn=emitted_lines.append,
        seed=11,
    )

    events = result["events"]
    assert len(events) == 6
    assert len(emitted_lines) == 6
    assert [e["index"] for e in events] == [0, 1, 2, 3, 4, 5]
    assert [e["tick"] for e in events] == [0, 1, 2, 3, 4, 5]
    assert [e["written"] for e in events] == [True, False, True, False, None, None]
    for event in events:
        assert event["digest"]
        assert event["tile_uri"].startswith("data:image/png;base64,")


def test_text_emission_does_not_wait_for_blocked_renderer() -> None:
    reports = [("r0", 1), ("r1", -1), ("r2", 1), ("r3", -1)]
    rows = [("kitchen", 1, None)]
    unblock = threading.Event()
    emitted_lines: list[str] = []
    all_emitted_before_release = False

    def blocked_render(latent: np.ndarray) -> np.ndarray:
        assert unblock.wait(timeout=5.0), "renderer was never unblocked"
        return _fake_tile(latent)

    def fake_run(params, gate, cue_arg, reports_arg, rows_arg, *, emit):
        nonlocal all_emitted_before_release
        emit(0, 0, None, 1, _fake_latent(1), True)
        emit(1, 0, None, -1, _fake_latent(2), False)
        emit(2, 2, 0, 1, _fake_latent(3), None)
        all_emitted_before_release = len(emitted_lines) == 3
        unblock.set()

    result = run_selective_report(
        params=object(),
        gate={"w": np.zeros(2), "b": np.zeros(1)},
        cue="kitchen",
        reports=reports,
        rows=rows,
        run_fn=fake_run,
        render_fn=blocked_render,
        write_fn=emitted_lines.append,
        seed=11,
    )

    assert all_emitted_before_release is True
    assert len(result["events"]) == 3
    assert all(e["tile_uri"].startswith("data:image/png;base64,") for e in result["events"])


def test_requires_exactly_four_reports() -> None:
    with pytest.raises(ValueError, match="4 reports"):
        run_selective_report(
            params=object(),
            gate={"w": np.zeros(2), "b": np.zeros(1)},
            cue="kitchen",
            reports=[("r0", 1), ("r1", -1)],
            rows=[("kitchen", 1, None)],
            run_fn=lambda *a, **kw: None,
            render_fn=_fake_tile,
        )
