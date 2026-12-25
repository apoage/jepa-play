"""Unit and audit tests for J81 partial-state inference experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import live_expression as le
from experiments import local_gap as lg
from experiments import partial_state as ps
from jepa_play import expression as expr

ROOT = Path(__file__).resolve().parents[1]


class _StubFamiliar:
    def __init__(self, table: dict[tuple[int, str], str], words: list[str]) -> None:
        self._table = table
        self.words = words
        self.calls = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.calls += 1
        return self._table.get((int(action), word))


def test_estimator_empty_partial_ambiguous_exact_subset_unknown():
    familiar = _StubFamiliar(
        table={
            (0, "OnlyOne"): "X",
            (2, "PartialUnique"): "Y",
            (1, "AmbigExact"): "Z",
            (3, "EmptyWord"): None,  # type: ignore[dict-item]
        },
        words=["OnlyOne", "PartialUnique", "AmbigExact", "EmptyWord"],
    )
    # Learned active-action signatures (matching probe_local_signature):
    # 0: (0, 2) -> contains {0} and {2} uniquely
    # 1: (1,)   -> exact match for {1}, BUT competing superset (1, 3) exists
    # 2: (1, 3) -> competing superset for {1}
    unique_sigs = [(0, 2), (1,), (1, 3)]
    est, vocab, stats = ps.make_partial_state_estimator(familiar, unique_sigs, n_actions=4)
    assert vocab == {"OnlyOne", "PartialUnique", "AmbigExact", "EmptyWord"}

    # Empty observed action set -> abstain
    assert est("EmptyWord") is None
    # Unknown word -> abstain without probing
    calls_before = familiar.calls
    assert est("UnknownCity") is None
    assert familiar.calls == calls_before
    # Unique partial match: observed {2} is subset of only (0, 2) -> state 0
    assert est("PartialUnique") == 0
    # Ambiguous including exact subset: observed {1} matches both (1,) and (1, 3) -> abstain
    assert est("AmbigExact") is None
    # Observed {0} matches only (0, 2) -> state 0
    assert est("OnlyOne") == 0

    assert stats["empty"] == 1
    assert stats["unknown"] == 1
    assert stats["ambiguous"] == 1
    assert stats["matched"] == 2
    assert stats["calls"] == 5


def test_estimator_mask_wiring():
    class _Base:
        words = ["France", "Paris", "French"]

        def lookup(self, action, word):
            if action == 0 and word == "France":
                return "Paris"
            if action == 1 and word == "Paris":
                return "France"
            if action == 2 and word == "France":
                return "French"
            return None

    class _StubNavigator:
        codes = np.eye(3, 8, dtype=np.float32)
        maps = np.broadcast_to(np.eye(8, dtype=np.float32), (4, 8, 8)).copy()

    base = _Base()
    unique_sigs = [(0, 2), (1,)]
    stub_sys = le.LiveSystem(
        navigator=_StubNavigator(),
        missing_state=1,
        local_familiar=base,
        local_vocab=set(base.words),
        estimate_local=lambda _w: None,
        perm=np.arange(4),
        renderer=expr.LatentVisualRenderer(latent_dim=8, size=16, seed=25),
    )

    masked = lg.MaskedLocalLookup(base, blocked_pair=(0, "France"))
    masked_sys, sig_probes = ps.with_partial_estimator(stub_sys, masked, unique_sigs)
    # France has 0->Paris masked, 2->French live -> unique superset (0, 2) => state 0
    assert masked_sys.estimate_local("France") == 0
    assert masked.blocked_hits == 1
    assert sig_probes["calls"] == 1
    assert sig_probes["matched"] == 1


def test_saved_report_audit_and_reconstruction():
    j80_path = ROOT / "notes/results/local-gap.json"
    j81_path = ROOT / "notes/results/partial-state.json"
    md_path = ROOT / "notes/results/partial-state.md"
    assert j80_path.exists()
    assert j81_path.exists()
    assert md_path.exists()
    assert j81_path.stat().st_size < 1_000_000

    j80 = json.loads(j80_path.read_text())
    data = json.loads(j81_path.read_text())

    assert data["seed"] == 23
    assert data["visual_seed"] == 25
    assert data["depth"] == 2
    assert data["teacher"] == "off"
    assert data["external_store"] == "off"
    assert data["total_queries"] == len(data["cases"]) == 1200

    # Verify full Cartesian coverage: 40 triples * 6 pairs * (1 clean + 4 masked)
    expected_ids = {
        (t, src, dst, m_code)
        for t in range(40)
        for src, dst in lg.PAIRS_6
        for m_code in (-1, 0, 1, 2, 3)
    }
    actual_ids = {ps.case_identity(row) for row in data["cases"]}
    assert actual_ids == expected_ids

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

    rebuilt_paired = ps.compute_paired_comparison(j80["cases"], data["cases"])
    assert rebuilt_paired == data["paired_vs_j80"]

    rebuilt_gates = ps.check_gates(
        counts,
        rebuilt_paired,
        visual_ids_match_text_ids=data["visual_ids_match_text_ids"],
        incorrect_emitted_facts=total_bad_facts,
    )
    assert rebuilt_gates == data["gates"]

    md_text = md_path.read_text()
    assert "/home/" not in md_text
    assert "/run/media/" not in md_text
