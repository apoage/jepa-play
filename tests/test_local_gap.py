"""Unit tests for J80 local gap selective abstention experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import local_gap as lg
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]


def test_gold_path_and_counts():
    blocked = 0
    answerable = 0
    for m_edge in lg.ADJ_EDGES:
        for src, dst in lg.PAIRS_6:
            if lg.is_gold_blocked(src, dst, m_edge):
                blocked += 1
            else:
                answerable += 1
    assert blocked == 8
    assert answerable == 16
    assert blocked * 40 == 320
    assert answerable * 40 == 640
    # Clean never blocked
    for src, dst in lg.PAIRS_6:
        assert lg.is_gold_blocked(src, dst, None) is False
    # Specific directed path checks
    assert lg.directed_path_edges(1, 2) == ((1, 0), (0, 2))
    assert lg.directed_path_edges(2, 1) == ((2, 0), (0, 1))
    assert lg.is_gold_blocked(1, 2, (1, 0)) is True
    assert lg.is_gold_blocked(1, 2, (0, 2)) is True
    assert lg.is_gold_blocked(1, 2, (0, 1)) is False
    assert lg.is_gold_blocked(1, 2, (2, 0)) is False


def test_mask_direction_and_estimator_wiring():
    class _StubFamiliar:
        words = ["France", "Paris", "French", "Germany"]

        def lookup(self, action, word):
            if action == 0 and word == "France":
                return "Paris"
            if action == 1 and word == "Paris":
                return "France"
            if action == 2 and word == "France":
                return "French"
            if action == 0 and word == "Germany":
                return "Berlin"
            return None

    class _StubNavigator:
        codes = np.eye(4, 8, dtype=np.float32)
        maps = np.broadcast_to(np.eye(8, dtype=np.float32), (4, 8, 8)).copy()

    base = _StubFamiliar()
    # Clean country signature is (0, 2)
    unique_sigs = [(0, 2), (1,), (3,)]
    from experiments import live_expression as le

    stub_sys = le.LiveSystem(
        navigator=_StubNavigator(),
        missing_state=3,
        local_familiar=base,
        local_vocab=set(base.words),
        estimate_local=lambda _w: 0,  # would leak if estimator weren't replaced
        perm=np.arange(4),
        renderer=expr.LatentVisualRenderer(latent_dim=8, size=16, seed=25),
    )

    masked_sys, masked_lookup, sig_probes = lg.make_masked_system(
        stub_sys, unique_sigs, blocked_pair=(0, "France")
    )
    # Exact directed mask
    assert masked_sys.local_familiar.lookup(0, "France") is None
    assert masked_lookup.blocked_hits == 1
    # Reverse edge and other actions/words are untouched
    assert masked_sys.local_familiar.lookup(1, "Paris") == "France"
    assert masked_sys.local_familiar.lookup(2, "France") == "French"
    assert masked_sys.local_familiar.lookup(0, "Germany") == "Berlin"
    # Estimator probes the SAME masked lookup: France now has signature (2,), not (0, 2)
    assert masked_sys.estimate_local("France") is None
    assert sig_probes["calls"] == 4
    assert masked_lookup.blocked_hits == 2


def test_saved_report_audit_and_reconstruction():
    json_path = ROOT / "notes/results/local-gap.json"
    md_path = ROOT / "notes/results/local-gap.md"
    assert json_path.exists()
    assert md_path.exists()
    assert json_path.stat().st_size < 1_000_000

    data = json.loads(json_path.read_text())
    for key in (
        "seed",
        "visual_seed",
        "depth",
        "total_queries",
        "segments_emitted",
        "visuals_rendered",
        "visual_ids_match_text_ids",
        "incorrect_emitted_facts",
        "gates",
        "summary",
        "by_source",
        "by_hop",
        "cases",
    ):
        assert key in data

    assert data["seed"] == 23
    assert data["visual_seed"] == 25
    assert data["depth"] == 2
    assert data["teacher"] == "off"
    assert data["external_store"] == "off"
    assert data["total_queries"] == len(data["cases"]) == 1200

    # Independently reconstruct counts from compact case records.
    counts = {
        "clean": {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0},
        "masked_blocked": {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0},
        "masked_answerable": {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0},
    }
    total_segs = 0
    total_bad_facts = 0
    for _qid, _t, src, dst, hop, m_code, gold_blocked, outcome, nseg, bad_facts in data["cases"]:
        m_edge = None if m_code == -1 else tuple(data["edge_codes"][m_code])
        assert int(lg.is_gold_blocked(src, dst, m_edge)) == gold_blocked
        assert hop == len(lg.directed_path_edges(src, dst))
        bucket = "clean" if m_code == -1 else ("masked_blocked" if gold_blocked else "masked_answerable")
        counts[bucket]["total"] += 1
        counts[bucket][outcome] += 1
        counts[bucket]["incorrect_facts"] += bad_facts
        total_segs += nseg
        total_bad_facts += bad_facts

    assert counts == data["summary"]
    assert total_segs == data["segments_emitted"] == data["visuals_rendered"]
    assert total_bad_facts == data["incorrect_emitted_facts"]

    rebuilt_gates = lg.check_gates(
        counts,
        visual_ids_match_text_ids=data["visual_ids_match_text_ids"],
        incorrect_emitted_facts=total_bad_facts,
    )
    assert rebuilt_gates == data["gates"]

    md_text = md_path.read_text()
    assert "/home/" not in md_text
    assert "/run/media/" not in md_text
