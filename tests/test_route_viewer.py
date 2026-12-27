"""Synthetic tests for demos.build_route_viewer."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest

from demos.build_route_viewer import build
from jepa_play.expression import tile_digest


def _make_tile(seed: int) -> tuple[str, str]:
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    return rgb.tobytes().hex(), tile_digest(rgb)


def _make_record(
    *,
    query_id: int = 7,
    success: bool = True,
    actions: list[int] | None = None,
    title: str = "Sample route",
    explanation: str = "Synthetic mock record for viewer testing.",
    text_prefix: str = "op=step",
) -> dict:
    acts = actions if actions is not None else [1, 2, 0]
    segments = []
    for idx, act in enumerate(acts):
        rgb_hex, digest = _make_tile(query_id * 100 + idx)
        segments.append(
            {
                "query_id": query_id,
                "segment_index": idx,
                "text": f"{text_prefix} idx={idx} act={act}",
                "action": act,
                "outcome_name": "match" if idx == len(acts) - 1 and success else "move",
                "is_terminal": idx == len(acts) - 1,
                "digest": digest,
                "rgb_hex": rgb_hex,
            }
        )
    return {
        "policy": "mock_policy",
        "family": "mock_family",
        "key": ["A", "B"],
        "query_id": query_id,
        "title": title,
        "explanation": explanation,
        "success": success,
        "segments": segments,
        "actions": acts,
    }


def test_build_writes_standalone_html(tmp_path: Path) -> None:
    out = tmp_path / "viewer.html"
    records = [
        _make_record(query_id=1, success=True, title="Passing trace"),
        _make_record(query_id=2, success=False, title="Failing trace"),
    ]
    result = build(records, out)
    assert result == out
    html = out.read_text(encoding="utf-8")
    assert "<!doctype html>" in html
    assert "Passing trace" in html
    assert "Failing trace" in html
    assert "http://" not in html
    assert "https://" not in html
    assert "prefers-reduced-motion" in html

    # Embedded JSON round-trips cleanly.
    match = re.search(
        r'<script id="trace-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None
    loaded = json.loads(match.group(1))
    assert len(loaded) == 2
    assert loaded[0]["query_id"] == 1
    assert loaded[1]["success"] is False


def test_build_rejects_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "existing.html"
    out.write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build([_make_record()], out)
    assert out.read_text(encoding="utf-8") == "keep me"


def test_build_rejects_empty_records(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nonempty"):
        build([], tmp_path / "empty.html")


def test_build_validates_segment_order_ids_count_and_digest(tmp_path: Path) -> None:
    base = _make_record()

    # Wrong segment_index order.
    bad_order = copy.deepcopy(base)
    bad_order["segments"][1]["segment_index"] = 5
    with pytest.raises(ValueError, match="segment_index"):
        build([bad_order], tmp_path / "bad_order.html")

    # Wrong query_id.
    bad_qid = copy.deepcopy(base)
    bad_qid["segments"][0]["query_id"] = 999
    with pytest.raises(ValueError, match="query_id"):
        build([bad_qid], tmp_path / "bad_qid.html")

    # Mismatched count.
    bad_count = copy.deepcopy(base)
    bad_count["actions"] = [1, 2]
    with pytest.raises(ValueError, match="count"):
        build([bad_count], tmp_path / "bad_count.html")

    # Wrong action alignment.
    bad_action = copy.deepcopy(base)
    bad_action["segments"][0]["action"] = 99
    with pytest.raises(ValueError, match="action"):
        build([bad_action], tmp_path / "bad_action.html")

    # Wrong digest.
    bad_digest = copy.deepcopy(base)
    bad_digest["segments"][0]["digest"] = "0" * 16
    with pytest.raises(ValueError, match="digest"):
        build([bad_digest], tmp_path / "bad_digest.html")


def test_build_escapes_unsafe_html_and_script_tags(tmp_path: Path) -> None:
    out = tmp_path / "safe.html"
    evil = _make_record(
        title="</script><script>alert(1)</script>",
        explanation="<b>bold</b> & 'quotes'",
        text_prefix="op=<img src=x onerror=alert(1)>",
    )
    build([evil], out)
    html = out.read_text(encoding="utf-8")
    assert "</script><script>alert(1)</script>" not in html
    assert "<img src=x" not in html
    assert "\\u003c/script\\u003e" in html
