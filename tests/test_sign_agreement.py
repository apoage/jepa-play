"""Tests for J90 exact sign agreement check."""
from __future__ import annotations

import json
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from experiments import latent_inverse as li
from experiments import sign_agreement as sa
from experiments import triangle_check as tc

ROOT = Path(__file__).resolve().parents[1]
J90_JSON = ROOT / "notes/results/sign-agreement.json"
J90_MD = ROOT / "notes/results/sign-agreement.md"
J89_JSON = ROOT / "notes/results/hub-leaf-check.json"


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


def test_exact_sign_agreement_boundaries() -> None:
    a = np.array([1.0, -2.0, 0.5, -0.1], dtype=np.float32)
    b = np.array([0.2, -0.3, 4.0, -1.0], dtype=np.float32)
    assert sa.exact_sign_agreement(a, b) is True

    # Single sign flip rejects
    b_flip = b.copy()
    b_flip[1] = 0.3
    assert sa.exact_sign_agreement(a, b_flip) is False

    # Zero rejects
    b_zero = b.copy()
    b_zero[2] = 0.0
    assert sa.exact_sign_agreement(a, b_zero) is False
    a_zero = a.copy()
    a_zero[0] = 0.0
    assert sa.exact_sign_agreement(a_zero, b) is False

    # Nonfinite rejects
    for bad in (np.nan, np.inf, -np.inf):
        b_bad = b.copy()
        b_bad[3] = bad
        assert sa.exact_sign_agreement(a, b_bad) is False

    # Empty / shape mismatch rejects
    assert sa.exact_sign_agreement(np.array([], dtype=np.float32), np.array([], dtype=np.float32)) is False
    assert sa.exact_sign_agreement(a, b[:3]) is False


def test_sign_agreement_guard_both_directions() -> None:
    from experiments import hub_leaf_check as hlc

    fam = _FakeFamiliar()
    swaps = tc.build_swap_map(fam, 4, ["hubA", "capA", "demA"], ["hubB", "capB", "demB"], 1)
    raw = tc.SwappedLocalLookup(fam, swaps)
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
    assert extra_bytes == 8192
    guard = li.LatentInverseGuardLookup(raw, inv_map)
    s_guard = sa.SignAgreementGuardLookup(guard, aux_maps, topology)

    # Swapped capital fails in both directions.
    assert s_guard.lookup(0, "hubA") is None
    assert s_guard.lookup(1, "capB") is None
    # Unswapped demonym passes in both directions.
    assert s_guard.lookup(2, "hubA") == "demA"
    assert s_guard.lookup(3, "demA") == "hubA"
    assert s_guard.aux_checks == 4
    assert s_guard.aux_rejects == 2
    assert s_guard.aux_accepts == 2


def test_saved_json_independent_reconstruction_and_gates() -> None:
    assert J90_JSON.is_file() and 0 < J90_JSON.stat().st_size < 1_000_000
    assert J90_MD.is_file()
    raw_text = J90_JSON.read_text()
    md_text = J90_MD.read_text()
    assert "/home/" not in raw_text and "/run/media/" not in raw_text
    assert "/home/" not in md_text and "/run/media/" not in md_text

    report = json.loads(raw_text)
    cfg = report["config"]
    assert (cfg["nav_seed"], cfg["visual_seed"], cfg["depth"]) == (23, 25, 2)
    assert cfg["teacher"] is False and cfg["external_store"] is False
    assert cfg["extra_param_bytes"] == 8192

    # Exhaustive Cartesian condition count: C(40, 2) * 2 = 1560
    expected_conds = list(combinations(range(40), 2))
    assert len(expected_conds) == 780
    assert len(expected_conds) * 2 == 1560

    for arm in ("cosine_j89", "sign_j90"):
        p = report["probes"][arm]
        assert p["conditions"] == 1560
        assert p["affected_total"] == 6240
        assert p["unaffected_total"] == 6240
        assert len(p["mask_hex"]) == 1560 * 2
        masks = [int(p["mask_hex"][k : k + 2], 16) for k in range(0, len(p["mask_hex"]), 2)]
        aff_acc = sum(bin(m & 0x0F).count("1") for m in masks)
        unaff_acc = sum(bin((m >> 4) & 0x0F).count("1") for m in masks)
        assert aff_acc == p["affected_accepts"]
        assert aff_acc + p["affected_rejects"] == 6240
        assert unaff_acc == p["unaffected_accepts"]
        assert unaff_acc + p["unaffected_rejects"] == 6240
        assert len(p["false_accepts"]) == p["affected_accepts"]

    # Control reproduces the 4 saved J89 false accepts (8 directed accepts).
    ctrl_p = report["probes"]["cosine_j89"]
    assert ctrl_p["affected_accepts"] == 8
    assert len({(tuple(fa["pair"]), fa["swapped_role"]) for fa in ctrl_p["false_accepts"]}) == 4

    # Live check independent reconstruction from implicated swaps.
    implicated = [tuple(s) for s in report["implicated_swaps"]]
    assert len(implicated) == 4
    expected_live: dict[tuple[int, int, int, int, int, int], str] = {}
    for i in range(40):
        for s, d in permutations(range(3), 2):
            expected_live[(-1, -1, i, s, d, -1)] = "clean"
    for idx_a, idx_b, role in implicated:
        for t in (idx_a, idx_b):
            for s, d in permutations(range(3), 2):
                edges = [(s, d)] if 0 in (s, d) else [(s, 0), (0, d)]
                cat = "affected" if any(role in e for e in edges) else "unaffected"
                expected_live[(idx_a, idx_b, t, s, d, role)] = cat

    for arm in ("cosine_j89", "sign_j90"):
        live = report["live"][arm]
        assert len(live["cases"]) == live["total_queries"] == len(expected_live)
        counts = {c: Counter() for c in sa.CATEGORIES}
        seen = set()
        segs = 0
        for idx, row in enumerate(live["cases"]):
            assert row[0] == idx
            ident = tuple(row[1:7])
            cat, outcome, nseg, bad = row[7:]
            assert expected_live[ident] == cat
            seen.add(ident)
            counts[cat].update([outcome, "total"])
            counts[cat]["incorrect_facts"] += bad
            segs += nseg
        assert seen == expected_live.keys()
        for cat in sa.CATEGORIES:
            assert Counter(live["summary"][cat]) == counts[cat]
        assert sum(c["wrong"] for c in counts.values()) == live["total_wrong"]
        assert sum(c["incorrect_facts"] for c in counts.values()) == live["incorrect_emitted_facts"]
        assert segs == live["segments_emitted"] == live["visuals_rendered"]

    # Reconstruct gates independently.
    rebuilt_gates = sa.check_gates(
        report["probes"]["cosine_j89"],
        report["probes"]["sign_j90"],
        report["live"]["cosine_j89"],
        report["live"]["sign_j90"],
    )
    assert rebuilt_gates == report["gates"]
    assert rebuilt_gates["passed"] is True
