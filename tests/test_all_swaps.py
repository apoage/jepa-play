import itertools
import json
from pathlib import Path

import numpy as np

from experiments import all_swaps, edge_check
from jepa_play import navigator as nav
from tools.ro02_probe.fresh import FRESH

ROOT = Path(__file__).resolve().parents[1]


def _toy_table():
    return {
        "Alpha": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "Beta": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "Gamma": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "Alphan": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "Betan": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "Gamman": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }


def test_permutation_and_uniqueness():
    facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    test = [row.split()[:3] for row in FRESH]
    assert len(facts) == 55
    assert len(test) == 55
    assert len({nav.key(r[0]) for r in facts}) == 55
    assert len({nav.key(r[1]) for r in facts}) == 55
    assert len({nav.key(r[2]) for r in facts}) == 55
    assert sorted(r[0] for r in facts) == sorted(r[0] for r in test)
    pairs = list(itertools.combinations(range(len(facts)), 2))
    assert len(pairs) == 1485
    assert len(set(pairs)) == 1485


def test_cached_matches_fresh_on_toy():
    table = _toy_table()
    facts = [
        ["Alpha", "ACap", "Alphan"],
        ["Beta", "BCap", "Betan"],
        ["Gamma", "GCap", "Gamman"],
    ]
    template = edge_check.CheckedMemory(facts, table)
    for i, j in itertools.combinations(range(len(facts)), 2):
        sf = all_swaps.swap_facts(facts, i, j)
        cached = all_swaps.CachedCheckedMemory(sf, template)
        fresh = edge_check.CheckedMemory(sf, table)
        assert cached.countries == fresh.countries
        assert cached.adjectives == fresh.adjectives
        for action, entity in [(2, sf[i][0]), (3, sf[i][2]), (2, sf[j][0]), (3, sf[j][2])]:
            assert cached.lookup(action, entity) == fresh.lookup(action, entity)
            assert cached.lookup(action, entity) is None


def test_toy_tied_and_unknown_refusal():
    v = np.array([1.0, 0.0], dtype=np.float32)
    table = {"Alpha": v, "Beta": v, "Alphan": v, "Betan": v}
    facts = [["Alpha", "ACap", "Alphan"], ["Beta", "BCap", "Betan"]]
    mem = edge_check.CheckedMemory(facts, table)
    assert mem.lookup(2, "Alpha") is None
    assert mem.lookup(3, "Alphan") is None
    assert mem.lookup(2, "Unknown") is None
    assert mem.lookup(3, "Unknown") is None


def test_reconstruct_counts_and_gates_from_json():
    report = json.loads((ROOT / "notes/results/all-swaps.json").read_text())
    facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    test = {row.split()[0]: row.split()[:3] for row in FRESH}
    assert sorted(r[0] for r in facts) == sorted(test.keys())

    # No weights or vector exports.
    for forbidden in ("codes", "maps", "weights", "vectors", "features"):
        assert forbidden not in report

    # Clean counts match stored bits.
    cl = report["clean"]
    assert cl["total"] == 55
    assert len(cl["fwd_bits"]) == 55
    assert len(cl["inv_bits"]) == 55
    assert sum(cl["fwd_bits"]) == cl["primary_fwd_retained"]
    assert sum(cl["inv_bits"]) == cl["primary_inv_retained"]
    clean_dir_mismatch = sum(
        int(a != b) for a, b in zip(cl["fwd_bits"], cl["inv_bits"], strict=True)
    )

    # All 1485 unique swaps present and in order.
    swaps = report["swaps"]
    assert len(swaps) == 1485
    seen_pairs = {(s["i"], s["j"]) for s in swaps}
    expected_pairs = set(itertools.combinations(range(55), 2))
    assert seen_pairs == expected_pairs

    fwd_false = inv_false = any_wrong = dir_mismatch = 0
    for s in swaps:
        b = s["bits"]
        assert len(b) == 4
        assert all(x in (0, 1) for x in b)
        fwd_false += b[0] + b[2]
        inv_false += b[1] + b[3]
        if any(b):
            any_wrong += 1
        if b[0] != b[1]:
            dir_mismatch += 1
        if b[2] != b[3]:
            dir_mismatch += 1

    sw = report["swaps_summary"]
    assert sw["primary_fwd_false_accepts"] == fwd_false
    assert sw["primary_inv_false_accepts"] == inv_false
    assert sw["swaps_with_any_wrong_accept"] == any_wrong
    assert sw["directional_mismatches"] == dir_mismatch + clean_dir_mismatch

    gates = report["gates"]
    assert gates["zero_false_accepts_fwd"] == (fwd_false == 0)
    assert gates["zero_false_accepts_inv"] == (inv_false == 0)
    assert gates["clean_retained_fwd_ge_40"] == (cl["primary_fwd_retained"] >= 40)
    assert gates["clean_retained_inv_ge_40"] == (cl["primary_inv_retained"] >= 40)
    assert gates["plain_fwd_accepts_all_2970"] == (sw["plain_fwd_false_accepts"] == 2970)
    assert gates["plain_inv_accepts_all_2970"] == (sw["plain_inv_false_accepts"] == 2970)
    assert gates["no_directional_discrepancy"] == (sw["directional_mismatches"] == 0)
    assert gates["passed"] == all(
        v for k, v in gates.items() if k != "passed"
    )
