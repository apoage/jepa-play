"""Tests for J89 hub-to-leaf check (compact per-relation maps)."""
from __future__ import annotations

import json
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments import hub_leaf_check as hlc
from experiments import latent_inverse as li
from experiments import triangle_check as tc

ROOT = Path(__file__).resolve().parents[1]
J89_JSON = ROOT / "notes/results/hub-leaf-check.json"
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


def test_hub_leaf_guard_wiring_and_both_directions() -> None:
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
    aux_maps, topology, extra_bytes = hlc.fit_hub_leaf_maps(
        [["hubA", "capA", "demA"], ["hubB", "capB", "demB"]],
        fam,
        action_cands,
        inv_map,
        hub_width=64,
        leaf_width=16,
        ridge=1e-4,
    )
    assert extra_bytes == 2 * 64 * 16 * 4 == 8192
    arm_sys, hl_guard, stats = hlc.make_hub_leaf_system(
        _DummyBase(), raw, inv_map, action_cands, aux_maps, topology
    )
    assert arm_sys.local_familiar is hl_guard
    assert isinstance(hl_guard._guard, li.LatentInverseGuardLookup)
    assert arm_sys.estimate_local("hubA") == 0
    assert stats["probes"] == 4
    # Swapped capital fails in both directions.
    assert arm_sys.local_familiar.lookup(0, "hubA") is None
    assert arm_sys.local_familiar.lookup(1, "capB") is None
    # Unswapped demonym still passes in both directions without reading capital.
    assert arm_sys.local_familiar.lookup(2, "hubA") == "demA"
    assert arm_sys.local_familiar.lookup(3, "demA") == "hubA"
    assert hl_guard.aux_checks == 4
    assert hl_guard.aux_rejects == 2
    assert hl_guard.aux_accepts == 2


def test_saved_json_independent_reconstruction_and_gates() -> None:
    assert J89_JSON.is_file() and 0 < J89_JSON.stat().st_size < 1_000_000
    assert J89_JSON.with_suffix(".md").is_file()
    report = json.loads(J89_JSON.read_text())
    j88 = json.loads(J88_JSON.read_text())
    cfg = report["config"]
    assert (cfg["nav_seed"], cfg["visual_seed"], cfg["depth"]) == (23, 25, 2)
    assert cfg["teacher"] is False and cfg["external_store"] is False
    assert cfg["extra_param_bytes"] == 8192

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

    hl = report["hub_leaf_j89"]
    assert len(hl["cases"]) == hl["total_queries"] == len(expected) == 720
    counts = {c: Counter() for c in hlc.CATEGORIES}
    seen = set()
    segs = 0
    for idx, row in enumerate(hl["cases"]):
        assert row[0] == idx
        ident = tuple(row[1:6])
        cat, outcome, nseg, bad = row[6:]
        assert expected[ident] == cat
        seen.add(ident)
        counts[cat].update([outcome, "total"])
        counts[cat]["incorrect_facts"] += bad
        segs += nseg
    assert seen == expected.keys()
    for cat in hlc.CATEGORIES:
        assert Counter(hl["summary"][cat]) == counts[cat]
    assert sum(c["wrong"] for c in counts.values()) == hl["total_wrong"]
    assert sum(c["incorrect_facts"] for c in counts.values()) == hl["incorrect_emitted_facts"]
    assert segs == hl["segments_emitted"] == hl["visuals_rendered"]

    # Independent paired check against J88 both arms.
    for arm_key in ("control_j87", "triangle_j88"):
        assert report["paired_vs_j88"][arm_key]["matched_cases"] == 720
        assert {tuple(r[1:6]) for r in j88[arm_key]["cases"]} == seen

    gates = {
        "clean_240_exact": hl["summary"]["clean"]["correct"] == 240 and hl["summary"]["clean"]["wrong"] == 0,
        "affected_all_abstain": hl["summary"]["affected"]["abstain"] == 320 and hl["summary"]["affected"]["wrong"] == 0,
        "unaffected_ge_144": hl["summary"]["unaffected"]["correct"] >= 144,
        "zero_wrong_finals": hl["total_wrong"] == 0,
        "zero_incorrect_emitted_facts": hl["incorrect_emitted_facts"] == 0,
        "visual_coverage_complete": bool(hl["visual_ids_match_text_ids"]),
        "aux_bytes_le_8192": cfg["extra_param_bytes"] <= 8192,
    }
    gates["passed"] = all(gates.values())
    assert gates == report["gates"]

    diag = report["diagnostic"]
    assert diag["true_total"] == 80
    assert diag["wrong_total"] == 3120
