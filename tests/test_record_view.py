"""Lightweight tests for demos.record_view using toy cases."""

from __future__ import annotations

import pytest

from demos.record_view import CASE_ORDER, build

TOY_TILE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


def _toy_event(
    index: int,
    text: str,
    *,
    terminal: bool = False,
    row_index: int | None = 0,
    row_label: str | None = "kitchen",
    reply_label: str | None = "+",
    digest: str = "abcd1234",
    tile_uri: str = TOY_TILE,
    **extra: object,
) -> dict[str, object]:
    ev: dict[str, object] = {
        "index": index,
        "tick": index,
        "action": 2 if terminal else 1,
        "action_label": "same" if terminal else "inspect",
        "row_index": row_index,
        "row_label": row_label,
        "reply": 1 if reply_label == "+" else None,
        "reply_label": reply_label,
        "terminal": terminal,
        "text": text,
        "digest": digest,
        "tile_uri": tile_uri,
    }
    ev.update(extra)
    return ev


def _toy_cases() -> dict[str, dict[str, object]]:
    return {
        "clean": {
            "seed": 11,
            "cue": "kitchen",
            "history": [1, 1],
            "row_count": 2,
            "terminated": True,
            "events": [
                _toy_event(0, "t0 inspect row[0]=kitchen reply=+ (nonterminal)"),
                _toy_event(1, "t1 same prefix (terminal)", terminal=True, row_index=None, row_label=None, reply_label=None),
            ],
        },
        "confirmed": {
            "seed": 11,
            "cue": "kitchen",
            "history": [1, -1],
            "row_count": 3,
            "terminated": True,
            "events": [
                _toy_event(0, "t0 inspect row[0]=kitchen reply=+ (nonterminal)"),
                _toy_event(1, "t1 verify row[2]=kitchen reply=+ (nonterminal)"),
                _toy_event(2, "t2 same prefix (terminal)", terminal=True, row_index=None, row_label=None, reply_label=None),
            ],
        },
        "conflict": {
            "seed": 11,
            "cue": "kitchen",
            "history": [1, -1],
            "row_count": 3,
            "terminated": True,
            "events": [
                _toy_event(0, "t0 inspect row[0]=kitchen reply=+ (nonterminal)"),
                _toy_event(1, "t1 verify row[2]=kitchen reply=- (nonterminal)", reply_label="-"),
                _toy_event(2, "t2 different prefix (terminal)", terminal=True, row_index=None, row_label=None, reply_label=None),
            ],
        },
        "unavailable": {
            "seed": 11,
            "cue": "kitchen",
            "history": [1, -1],
            "row_count": 3,
            "terminated": True,
            "events": [
                _toy_event(0, "t0 inspect row[0]=kitchen reply=+ (nonterminal)"),
                _toy_event(1, "t1 refuse prefix (terminal)", terminal=True, row_index=None, row_label=None, reply_label=None),
            ],
        },
    }


def test_build_contains_required_structure_and_disclosures() -> None:
    html_out = build(_toy_cases())
    assert "Knot" in html_out
    assert "When does it check?" in html_out
    assert "prerecorded traces" in html_out
    assert "Earlier disagreement calls for verification" in html_out
    assert "wrong reading with no warning" in html_out
    assert "No safety guarantee" in html_out
    assert "<script" not in html_out.lower()
    assert "http://" not in html_out.lower()
    assert "https://" not in html_out.lower()
    for key in CASE_ORDER:
        assert f'id="tab-{key}"' in html_out
        assert f"panel-{key}" in html_out
    assert TOY_TILE in html_out


def test_build_escapes_strings_and_hides_extra_fields() -> None:
    cases = _toy_cases()
    cases["clean"]["cue"] = '<script>alert("x")</script>'
    cases["clean"]["events"][0] = _toy_event(
        0,
        '<b>bad</b> "quote"',
        row_label="<img src=x onerror=alert(1)>",
        digest="<svg>",
        tile_uri='javascript:alert(1)',
        secret_hidden_field="NEVER_SHOW_THIS",
    )
    html_out = build(cases)
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html_out
    assert "&lt;b&gt;bad&lt;/b&gt; &quot;quote&quot;" in html_out
    assert "onerror=" not in html_out or "&lt;img src=x onerror=alert(1)&gt;" in html_out
    assert "javascript:alert(1)" not in html_out
    assert "NEVER_SHOW_THIS" not in html_out
    assert "secret_hidden_field" not in html_out


def test_build_rejects_missing_case_key() -> None:
    cases = _toy_cases()
    del cases["unavailable"]
    with pytest.raises(ValueError, match="unavailable"):
        build(cases)
