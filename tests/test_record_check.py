"""Focused CPU tests for demos.record_check (J852-record-demo)."""

from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
import pytest

from demos import record_check


def _make_fake_run(events):
    def fake_run(params, cue, history, rows, *, emit=None, reset=False):
        transcript = []
        for idx, (tick, action, row_index, reply) in enumerate(events):
            latent = np.full(38, float(idx + 1) * 0.1, dtype=np.float32)
            if emit is not None:
                emit(tick, action, row_index, reply, latent)
            transcript.append((tick, action, row_index, reply))
        return transcript

    return fake_run


def test_parse_row_and_sign():
    assert record_check.parse_row(["kitchen", "1", "-1"]) == ("kitchen", 1, -1)
    assert record_check.parse_row(["kitchen", "-1", "none"]) == ("kitchen", -1, None)
    assert record_check.parse_row(["roof", "+1", "NONE"]) == ("roof", 1, None)
    with pytest.raises(ValueError):
        record_check.parse_sign("2")
    with pytest.raises(ValueError):
        record_check.parse_sign("none", allow_none=False)
    with pytest.raises(ValueError):
        record_check.parse_row(["", "1", "none"])


def test_streaming_does_not_block_on_slow_renderer():
    release = threading.Event()
    entered = threading.Event()
    seen_texts: list[str] = []

    def blocked_render(latent: np.ndarray) -> np.ndarray:
        entered.set()
        release.wait(timeout=5.0)
        return np.zeros((16, 16, 3), dtype=np.uint8)

    fake_events = [
        (0, 0, None, 1),
        (1, 0, None, -1),
        (2, 1, 0, 1),
        (3, 2, 0, None),
    ]

    result_holder: dict[str, object] = {}

    def worker():
        result_holder["res"] = record_check.run_record_check(
            params={},
            cue="kitchen",
            history=(1, -1),
            rows=[("kitchen", 1, -1)],
            run_fn=_make_fake_run(fake_events),
            render_fn=blocked_render,
            write_fn=seen_texts.append,
        )

    t = threading.Thread(target=worker)
    t.start()
    try:
        assert entered.wait(timeout=2.0)
        # All 4 text segments must already be emitted while renderer is blocked.
        deadline = threading.Event()
        for _ in range(50):
            if len(seen_texts) == 4:
                break
            deadline.wait(0.02)
        assert len(seen_texts) == 4
        assert "nonterminal" in seen_texts[0]
        assert "terminal" in seen_texts[3]
    finally:
        release.set()
        t.join(timeout=5.0)

    assert not t.is_alive()
    res = result_holder["res"]
    assert res["terminated"] is True
    assert len(res["events"]) == 4
    assert [e["index"] for e in res["events"]] == [0, 1, 2, 3]
    assert all(e["tile_uri"].startswith("data:image/png;base64,") for e in res["events"])


def test_html_escapes_unsafe_labels_and_hides_unrequested_payloads():
    unsafe_cue = '<script>alert("cue")</script>'
    unsafe_row = '<img src=x onerror="bad()">'
    rows = [(unsafe_row, 1, -1), ("secret_unseen_row", -1, 1)]
    # Only prefix and one inspect on row 0; row 1 is never requested/revealed.
    fake_events = [
        (0, 0, None, 1),
        (1, 0, None, -1),
        (2, 1, 0, 1),
    ]
    res = record_check.run_record_check(
        params={},
        cue=unsafe_cue,
        history=(1, -1),
        rows=rows,
        run_fn=_make_fake_run(fake_events),
    )
    html_text = record_check.render_html(res)
    assert "<script>" not in html_text
    assert 'onerror="bad()"' not in html_text
    assert "&lt;script&gt;alert(&quot;cue&quot;)&lt;/script&gt;" in html_text
    assert "&lt;img src=x onerror=&quot;bad()&quot;&gt;" in html_text
    assert "secret_unseen_row" not in html_text
    assert "Narrow protocol:" in html_text
    assert "no safety guarantee" in html_text
    assert "nonterminal" in html_text


def test_write_html_fails_closed_on_existing_file(tmp_path: Path):
    out = tmp_path / "existing.html"
    out.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        record_check.write_html(out, "overwrite")
    assert out.read_text(encoding="utf-8") == "original"

    with pytest.raises(FileExistsError):
        record_check.main(
            [
                str(tmp_path),
                str(out),
                "--seed",
                "11",
                "--cue",
                "kitchen",
                "--history",
                "1",
                "-1",
                "--row",
                "kitchen",
                "1",
                "none",
            ]
        )
    assert out.read_text(encoding="utf-8") == "original"
