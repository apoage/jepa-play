"""Lightweight pure-fixture tests for demos.evidence_viewer (J789)."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from demos import evidence_viewer


def _make_trace(mode: str, n_steps: int, outcome: str, seed_val: int = 10) -> dict:
    actions = [i % 4 for i in range(n_steps)]
    names = {0: "ADVANCE", 1: "INSPECT", 2: "SAME", 3: "DIFFERENT"}
    records = []
    tiles = []
    for i, act in enumerate(actions):
        sign = 1.0 if (i == 1 and mode != "first") else (-1.0 if (i == 2 and mode == "complete") else 0.0)
        records.append(
            {
                "step": i,
                "action": act,
                "action_name": names[act],
                "cue_dot": float(0.25 * (i + 1)),
                "revealed_sign": sign,
            }
        )
        rgb = np.full((2, 2, 3), (seed_val + i * 20) % 255, dtype=np.uint8)
        tiles.append(
            SimpleNamespace(
                query_id=0,
                segment_index=i,
                rgb=rgb,
                digest=f"{mode}-d{i}",
            )
        )
    return {
        "episode": {"seed": 11, "gap": 4, "lead": 2, "a": 1, "b": -1},
        "actions": actions,
        "records": records,
        "tiles": tiles,
        "done": True,
        "correct": outcome == "correct",
        "premature": False,
        "outcome": outcome,
        "steps": n_steps,
        "inspections": 2,
        "mode": mode,
    }


def _fixture_results() -> dict[str, dict]:
    return {
        "complete": _make_trace("complete", 4, "correct", 10),
        "first": _make_trace("first", 3, "correct refusal", 40),
        "second": _make_trace("second", 2, "wrong", 70),
    }


def test_page_renders_all_tabs_controls_and_no_cdn() -> None:
    html = evidence_viewer.page(_fixture_results())
    assert "Both available" in html
    assert "First missing" in html
    assert "Second missing" in html
    assert 'type="range"' in html
    assert 'id="btn-back"' in html
    assert 'id="btn-next"' in html
    assert "http://" not in html
    assert "https://" not in html
    assert "No live training" in html or "no live training" in html
    assert "template" in html.lower()
    assert "rgb(10,10,10)" in html


def test_payload_preserves_identity_and_omits_hidden_signs() -> None:
    html = evidence_viewer.page(_fixture_results())
    match = re.search(
        r'<script type="application/json" id="evidence-data">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["modes"] == ["complete", "first", "second"]
    for mode, expected_n in (("complete", 4), ("first", 3), ("second", 2)):
        trace = payload["traces"][mode]
        assert trace["steps"] == expected_n
        assert len(trace["items"]) == expected_n
        assert [(it["query_id"], it["segment_index"]) for it in trace["items"]] == [
            (0, i) for i in range(expected_n)
        ]
        assert "episode" not in trace
    # Initial non-terminal step hides outcome box
    assert 'id="outcome-box" role="status" hidden' in html


def test_validation_rejects_bad_inputs() -> None:
    base = _fixture_results()
    del base["second"]
    with pytest.raises(ValueError, match="second"):
        evidence_viewer.page(base)

    bad_tile_id = _fixture_results()
    bad_tile_id["complete"]["tiles"][1].segment_index = 9
    with pytest.raises(ValueError, match="identity mismatch"):
        evidence_viewer.page(bad_tile_id)

    bad_len = _fixture_results()
    bad_len["first"]["tiles"].pop()
    with pytest.raises(ValueError, match="does not match"):
        evidence_viewer.page(bad_len)

    bad_record = _fixture_results()
    del bad_record["complete"]["records"][0]["cue_dot"]
    with pytest.raises(ValueError, match="cue_dot"):
        evidence_viewer.page(bad_record)
