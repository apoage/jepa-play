"""Tests for J93 action-support bit mask."""
from __future__ import annotations

from collections import Counter
from itertools import permutations
import json
from pathlib import Path

import pytest

from experiments import action_support as acts
from jepa_play.navigator import key
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "notes/results/action-support.json"
OUT_MD = ROOT / "notes/results/action-support.md"


def test_mask_both_directions_opaque_perm() -> None:
    perm = (2, 0, 3, 1)  # orig 0->2, 1->0, 2->3, 3->1
    evidence = {
        "accepted_cap_pairs": [["France", "Paris"]],
        "accepted_adj_pairs": [["France", "French"]],
    }
    mask = acts.compile_support_mask(evidence, perm)
    assert mask[key("France")] == (1 << 2) | (1 << 3)
    assert mask[key("Paris")] == (1 << 0)
    assert mask[key("French")] == (1 << 1)
    assert key("Germany") not in mask


def test_no_underlying_call_on_miss() -> None:
    called: list[tuple[int, str]] = []

    def store(action: int, entity: str) -> str | None:
        called.append((action, entity))
        return "unexpected"

    mask = {key("France"): 1 << 2}
    wrapper = acts.SupportFilteredLookup(store, mask)

    # Wrong action for known entity -> bypass
    assert wrapper(0, "France") is None
    # Unknown entity -> bypass
    assert wrapper(2, "Unknown") is None
    assert called == []
    assert wrapper.mask_checks == 2
    assert wrapper.bypasses == 2
    assert wrapper.store_calls == 0
    assert wrapper.store_hits == 0
    assert wrapper.store_misses == 0


def test_stale_positive_cannot_answer() -> None:
    called: list[tuple[int, str]] = []

    def empty_store(action: int, entity: str) -> str | None:
        called.append((action, entity))
        return None

    mask = {key("Reykjavik"): 1 << 1}
    wrapper = acts.SupportFilteredLookup(empty_store, mask)

    assert wrapper(1, "Reykjavik") is None
    assert called == [(1, "Reykjavik")]
    assert wrapper.mask_checks == 1
    assert wrapper.bypasses == 0
    assert wrapper.store_calls == 1
    assert wrapper.store_hits == 0
    assert wrapper.store_misses == 1


def _audit(report: dict) -> None:
    cfg = report["config"]
    assert (cfg["nav_seed"], cfg["visual_seed"], cfg["evidence_seed"]) == (23, 25, 31)
    assert (cfg["depth"], cfg["transition_tol"], cfg["n_local"], cfg["n_external"]) == (2, 0.1, 240, 330)
    assert cfg["filtered_call_limit"] == 340

    local = [[*p.split(), adj] for p, adj in zip(PAIRS, DEMONYMS, strict=True)]
    atlas = json.loads((ROOT / "notes/results/atlas-facts.json").read_text(encoding="utf-8"))

    clean_ids = set()
    empty_ids = set()
    for suite, triples in (("local", local), ("external", atlas)):
        for i, triple in enumerate(triples):
            ex = local[(i + 1) % 40] if suite == "local" else local[0]
            for src, dst in permutations(range(3), 2):
                ident = (suite, src, dst, triple[src], ex[dst], triple[dst])
                clean_ids.add(ident)
                if suite == "external":
                    empty_ids.add(ident)
    assert len(clean_ids) == 570 and len(empty_ids) == 330

    reconstructed: dict[str, dict] = {}
    for arm, expected_ids in (
        ("clean_baseline", clean_ids),
        ("clean_filtered", clean_ids),
        ("empty_baseline", empty_ids),
        ("empty_filtered", empty_ids),
    ):
        rows = report["cases"][arm]
        assert len(rows) == len(expected_ids)
        seen = set()
        c = Counter()
        for row in rows:
            (
                qid, suite, pair, outcome, mask_checks, bypasses,
                calls, hits, misses, ret_facts, bad_inter,
                nseg, ntile, vis_ok, text_d, tile_d, src, ex, expected, ans,
            ) = row
            seen.add((suite, *pair, src, ex, expected))
            assert nseg == ntile > 0
            assert calls == hits + misses
            assert outcome == ("abstain" if ans is None else ("correct" if key(ans) == key(expected) else "wrong"))
            c["total"] += 1
            c[suite, "total"] += 1
            c[suite, outcome] += 1
            c[suite, "calls"] += calls
            c["mask_checks"] += mask_checks
            c["bypasses"] += bypasses
            c["store_calls"] += calls
            c["store_hits"] += hits
            c["store_misses"] += misses
            c["returned_facts"] += ret_facts
            c["bad_intermediate"] += bad_inter
            c["vis_ok"] += int(vis_ok)
            if suite == "external" and 0 not in pair:
                c["two_total"] += 1
                c["two_correct"] += int(outcome == "correct")
        assert seen == expected_ids
        summary = {
            "total": c["total"],
            "local_total": c["local", "total"],
            "local_correct": c["local", "correct"],
            "local_external_calls": c["local", "calls"],
            "external_total": c["external", "total"],
            "external_correct": c["external", "correct"],
            "external_abstain": c["external", "abstain"],
            "external_wrong": c["external", "wrong"],
            "external_two_hop_total": c["two_total"],
            "external_two_hop_correct": c["two_correct"],
            "mask_checks": c["mask_checks"],
            "bypasses": c["bypasses"],
            "store_calls": c["store_calls"],
            "store_hits": c["store_hits"],
            "store_misses": c["store_misses"],
            "returned_facts": c["returned_facts"],
            "bad_intermediate": c["bad_intermediate"],
            "visuals_all_ok": c["vis_ok"] == c["total"],
        }
        assert report["summary"][arm] == summary
        reconstructed[arm] = summary

    # Paired output parity from case rows
    for base_arm, filt_arm, pkey in (
        ("clean_baseline", "clean_filtered", "clean"),
        ("empty_baseline", "empty_filtered", "empty"),
    ):
        b_rows = report["cases"][base_arm]
        f_rows = report["cases"][filt_arm]
        assert len(b_rows) == len(f_rows)
        ans_mis = sum(1 for b, f in zip(b_rows, f_rows, strict=True) if b[0] != f[0] or b[19] != f[19])
        txt_mis = sum(1 for b, f in zip(b_rows, f_rows, strict=True) if b[14] != f[14])
        til_mis = sum(1 for b, f in zip(b_rows, f_rows, strict=True) if b[15] != f[15])
        assert ans_mis == report["parity"][pkey]["answer_mismatches"] == 0
        assert txt_mis == report["parity"][pkey]["text_mismatches"] == 0
        assert til_mis == report["parity"][pkey]["tile_digest_mismatches"] == 0
        assert report["parity"][pkey]["identical"] is True

    gates = {
        "baseline_reproduces_j92": report["j92_reproduction"]["reproduced"] and reconstructed["clean_baseline"]["store_calls"] == 409,
        "filtered_clean_calls_le_340": reconstructed["clean_filtered"]["store_calls"] <= 340,
        "filtered_retains_required_correct": (
            reconstructed["clean_filtered"]["external_correct"] >= 245
            and reconstructed["clean_filtered"]["external_two_hop_correct"] >= 74
            and reconstructed["clean_filtered"]["local_correct"] == 240
            and reconstructed["clean_filtered"]["local_external_calls"] == 0
        ),
        "empty_both_330_abstain_zero_facts": (
            reconstructed["empty_baseline"]["external_abstain"] == 330
            and reconstructed["empty_baseline"]["returned_facts"] == 0
            and reconstructed["empty_filtered"]["external_abstain"] == 330
            and reconstructed["empty_filtered"]["returned_facts"] == 0
        ),
        "zero_wrong_or_bad_intermediate": all(
            s["external_wrong"] == 0 and s["bad_intermediate"] == 0 for s in reconstructed.values()
        ),
        "paired_outputs_identical": report["parity"]["clean"]["identical"] and report["parity"]["empty"]["identical"],
        "complete_visuals": all(s["visuals_all_ok"] for s in reconstructed.values()),
    }
    gates["passed"] = all(gates.values())
    assert gates == report["gates"] and gates["passed"] is True


def test_saved_json_independent_audit_and_gates() -> None:
    assert OUT_JSON.is_file() and 0 < OUT_JSON.stat().st_size < 1_000_000
    assert OUT_MD.is_file()
    raw = OUT_JSON.read_text(encoding="utf-8")
    md = OUT_MD.read_text(encoding="utf-8")
    assert "/home/" not in raw and "/run/media/" not in raw
    assert "/home/" not in md and "/run/media/" not in md
    _audit(json.loads(raw))
