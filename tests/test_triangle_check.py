"""Tests for J88 triangle check (auxiliary endpoint associations)."""
from __future__ import annotations

import json
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from experiments import latent_inverse as li
from experiments import triangle_check as tc

ROOT = Path(__file__).resolve().parents[1]
J88_JSON = ROOT / "notes/results/triangle-check.json"


class _FakeFamiliar:
    words = ["hubA", "capA", "demA", "hubB", "capB", "demB"]

    def __init__(self) -> None:
        self._table = {
            (0, "hubA"): "capA",
            (1, "capA"): "hubA",
            (2, "hubA"): "demA",
            (3, "demA"): "hubA",
            (0, "hubB"): "capB",
            (1, "capB"): "hubB",
            (2, "hubB"): "demB",
            (3, "demB"): "hubB",
        }
        self.calls = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.calls += 1
        return self._table.get((int(action), word))


def test_build_swap_map_and_both_directions() -> None:
    fam = _FakeFamiliar()
    ta = ["hubA", "capA", "demA"]
    tb = ["hubB", "capB", "demB"]
    swaps = tc.build_swap_map(fam, 4, ta, tb, swapped_role=1)
    assert len(swaps) == 4
    wrapped = tc.SwappedLocalLookup(fam, swaps)
    # Both directions swapped coherently.
    assert wrapped.lookup(0, "hubA") == "capB"
    assert wrapped.lookup(0, "hubB") == "capA"
    assert wrapped.lookup(1, "capB") == "hubA"
    assert wrapped.lookup(1, "capA") == "hubB"
    # Other relation untouched.
    assert wrapped.lookup(2, "hubA") == "demA"
    assert wrapped.lookup(3, "demA") == "hubA"
    assert wrapped.swap_hits == 4


def test_triangle_guard_wiring_and_mismatch_reject() -> None:
    fam = _FakeFamiliar()
    swaps = tc.build_swap_map(fam, 4, ["hubA", "capA", "demA"], ["hubB", "capB", "demB"], 1)
    raw = tc.SwappedLocalLookup(fam, swaps)

    class _DummyBase:
        perm = np.arange(4)
        navigator = None
        missing_state = -1
        renderer = None

    action_cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    inv_map = {0: 1, 1: 0, 2: 3, 3: 2}
    aux_maps, topology, extra_bytes = tc.fit_auxiliary_triangle_maps(
        [["hubA", "capA", "demA"], ["hubB", "capB", "demB"]],
        fam,
        action_cands,
        inv_map,
        width=128,
        ridge=1e-4,
    )
    assert extra_bytes == 2 * 128 * 128 * 4
    arm_sys, tri_guard, stats = tc.make_triangle_system(
        _DummyBase(), raw, inv_map, action_cands, aux_maps, topology
    )
    assert arm_sys.local_familiar is tri_guard
    assert isinstance(tri_guard._guard, li.LatentInverseGuardLookup)
    assert arm_sys.estimate_local("hubA") == 0
    assert stats["probes"] == 4
    assert tri_guard.guard_calls == 0
    # Swapped edge fails triangle check.
    assert arm_sys.local_familiar.lookup(0, "hubA") is None
    assert tri_guard.aux_checks == 1
    assert tri_guard.aux_rejects == 1


def test_saved_json_independent_reconstruction_and_gates() -> None:
    assert J88_JSON.is_file() and 0 < J88_JSON.stat().st_size < 1_000_000
    assert J88_JSON.with_suffix(".md").is_file()
    report = json.loads(J88_JSON.read_text())
    cfg = report["config"]
    assert (cfg["nav_seed"], cfg["visual_seed"], cfg["depth"]) == (23, 25, 2)
    assert cfg["teacher"] is False and cfg["external_store"] is False

    expected: dict[tuple[int, int, int, int, int], str] = {}
    for i in range(40):
        for s, d in permutations(range(3), 2):
            expected[(-1, i, s, d, -1)] = "clean"
    for k in range(20):
        for role in (1, 2):
            for t in (2 * k, 2 * k + 1):
                for s, d in permutations(range(3), 2):
                    edges = [(s, d)] if 0 in (s, d) else [(s, 0), (0, d)]
                    cat = "affected" if any(role in e for e in edges) else "unaffected"
                    expected[(k, t, s, d, role)] = cat

    for arm_key in ("control_j87", "triangle_j88"):
        arm = report[arm_key]
        assert len(arm["cases"]) == arm["total_queries"] == len(expected) == 720
        counts = {c: Counter() for c in tc.CATEGORIES}
        seen = set()
        segs = 0
        for idx, row in enumerate(arm["cases"]):
            assert row[0] == idx
            ident = tuple(row[1:6])
            cat, outcome, nseg, bad = row[6:]
            assert expected[ident] == cat
            seen.add(ident)
            counts[cat].update([outcome, "total"])
            counts[cat]["incorrect_facts"] += bad
            segs += nseg
        assert seen == expected.keys()
        for cat in tc.CATEGORIES:
            assert Counter(arm["summary"][cat]) == counts[cat]
        assert sum(c["wrong"] for c in counts.values()) == arm["total_wrong"]
        assert sum(c["incorrect_facts"] for c in counts.values()) == arm["incorrect_emitted_facts"]
        assert segs == arm["segments_emitted"] == arm["visuals_rendered"]

    tri = report["triangle_j88"]
    gates = {
        "clean_240_exact": tri["summary"]["clean"]["correct"] == 240 and tri["summary"]["clean"]["wrong"] == 0,
        "affected_all_abstain": tri["summary"]["affected"]["abstain"] == 320 and tri["summary"]["affected"]["wrong"] == 0,
        "unaffected_ge_90pct": tri["summary"]["unaffected"]["correct"] >= int(np.ceil(0.90 * 160)),
        "zero_wrong_finals": tri["total_wrong"] == 0,
        "zero_incorrect_emitted_facts": tri["incorrect_emitted_facts"] == 0,
        "visual_coverage_complete": bool(tri["visual_ids_match_text_ids"]),
    }
    gates["passed"] = all(gates.values())
    assert gates == report["gates"]
