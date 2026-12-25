"""Tests for J30 missing-row robustness experiment and saved report."""
import itertools
import json
from pathlib import Path

import numpy as np

from experiments import edge_check, missing_row
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = ROOT / "notes/results/missing-row.json"
REPORT_MD = ROOT / "notes/results/missing-row.md"


def _load_facts():
    return json.loads((ROOT / "notes/results/atlas-facts.json").read_text())


def test_atlas_matches_fresh_no_duplicates():
    from tools.ro02_probe.fresh import FRESH

    facts = _load_facts()
    fresh_rows = [row.split()[:3] for row in FRESH]
    assert len(facts) == 55
    assert len(fresh_rows) == 55
    countries = [r[0] for r in facts]
    adjectives = [r[2] for r in facts]
    assert len(set(countries)) == 55
    assert len(set(adjectives)) == 55
    assert sorted(countries) == sorted(r[0] for r in fresh_rows)


def test_swap_and_delete_and_delete_only():
    facts = _load_facts()
    i, j = 2, 17
    sd = missing_row.swap_and_delete(facts, i, j)
    assert len(sd) == 54
    assert facts[j][0] not in [r[0] for r in sd]
    assert facts[i][2] not in [r[2] for r in sd]
    # Country i now points to adjective j; reverse holds.
    mem_sd = nav.Memory(sd)
    assert mem_sd.lookup(2, facts[i][0]) == facts[j][2]
    assert mem_sd.lookup(3, facts[j][2]) == facts[i][0]
    assert mem_sd.lookup(2, facts[j][0]) is None
    assert mem_sd.lookup(3, facts[i][2]) is None

    # Deletion-only removes country j and adjective j, keeps country i -> adj i.
    do = missing_row.delete_only(facts, j)
    assert len(do) == 54
    mem_do = nav.Memory(do)
    assert mem_do.lookup(2, facts[i][0]) == facts[i][2]
    assert mem_do.lookup(3, facts[i][2]) == facts[i][0]
    assert mem_do.lookup(2, facts[j][0]) is None
    assert mem_do.lookup(3, facts[j][2]) is None


def test_frozen_verifier_cannot_restore_absent_or_ambiguous_links():
    facts = _load_facts()
    countries = sorted(r[0] for r in facts)
    adjectives = sorted(r[2] for r in facts)
    c_idx = {w: k for k, w in enumerate(countries)}
    a_idx = {w: k for k, w in enumerate(adjectives)}
    # Identity similarity matrix: every (c_i, a_i) is trivially mutual top-1.
    sim = np.eye(55, dtype=np.float32)

    # Absent link: delete row 0, frozen verifier must still return None.
    deleted = missing_row.delete_only(facts, 0)
    fmem = missing_row.FrozenVocabCheckedMemory(deleted, countries, adjectives, sim, c_idx, a_idx)
    assert fmem.lookup(2, facts[0][0]) is None
    assert fmem.lookup(3, facts[0][2]) is None

    # Ambiguous link: duplicate country 1 pointing to two different adjectives.
    ambig = [list(r) for r in facts]
    ambig.append([facts[1][0], "FakeCap", facts[2][2]])
    amem = missing_row.FrozenVocabCheckedMemory(ambig, countries, adjectives, sim, c_idx, a_idx)
    assert amem.lookup(2, facts[1][0]) is None


def test_sliced_primary_matches_rebuilt_on_synthetic_table():
    facts = _load_facts()
    countries = sorted(r[0] for r in facts)
    adjectives = sorted(r[2] for r in facts)
    c_idx = {w: k for k, w in enumerate(countries)}
    a_idx = {w: k for k, w in enumerate(adjectives)}
    rng = np.random.default_rng(30)
    table = {}
    for w in set(countries) | set(adjectives):
        v = rng.standard_normal(16).astype(np.float32)
        table[w] = v / np.linalg.norm(v)
    sim = edge_check._mutual_top1_matrix(countries, adjectives, table)
    checked = missing_row._check_representative_rebuild(
        facts, table, countries, adjectives, sim, c_idx, a_idx, [(0, 1), (10, 42)]
    )
    assert checked == 2


def test_saved_report_recalculates_all_gates():
    assert REPORT_JSON.exists(), "missing-row.json not found"
    assert REPORT_MD.exists(), "missing-row.md not found"
    assert REPORT_JSON.stat().st_size < 500_000, "missing-row.json must be < 500 kB"

    report = json.loads(REPORT_JSON.read_text())
    assert report["seed"] == 30
    assert report["n_facts"] == 55
    assert report["n_ordered_pairs"] == 2970
    assert len(list(itertools.permutations(range(55), 2))) == 2970
    assert report["representative_rebuild_checks"] == 10

    bit_keys = report["bit_key_order"]
    assert bit_keys == [
        "false_fwd", "false_inv", "clean_fwd", "clean_inv",
        "del_swap_fwd", "del_swap_inv", "del_clean_fwd", "del_clean_inv",
    ]

    recalc_stats = {}
    for s in ("primary", "mitigation", "plain"):
        bs = report["bitstrings"][s]
        for k in bit_keys:
            assert len(bs[k]) == 2970
            assert set(bs[k]) <= {"0", "1"}
        dir_mismatches = sum(
            int(a != b) for a, b in zip(bs["false_fwd"], bs["false_inv"], strict=True)
        ) + sum(
            int(a != b) for a, b in zip(bs["clean_fwd"], bs["clean_inv"], strict=True)
        )
        recalc_stats[s] = {
            "false_fwd": bs["false_fwd"].count("1"),
            "false_inv": bs["false_inv"].count("1"),
            "clean_fwd": bs["clean_fwd"].count("1"),
            "clean_inv": bs["clean_inv"].count("1"),
            "dir_mismatches": dir_mismatches,
            "deleted_answers": sum(
                bs[k].count("1")
                for k in ("del_swap_fwd", "del_swap_inv", "del_clean_fwd", "del_clean_inv")
            ),
        }
        assert recalc_stats[s] == report["stats"][s]

    for s in ("primary", "mitigation"):
        st = recalc_stats[s]
        pl = recalc_stats["plain"]
        expected = {
            "zero_false_accepts_fwd": st["false_fwd"] == 0,
            "zero_false_accepts_inv": st["false_inv"] == 0,
            "clean_accepted_fwd_ge_2160": st["clean_fwd"] >= 2160,
            "clean_accepted_inv_ge_2160": st["clean_inv"] >= 2160,
            "no_directional_mismatch": st["dir_mismatches"] == 0,
            "zero_deleted_key_answers": st["deleted_answers"] == 0,
            "plain_fwd_accepts_all_2970": pl["false_fwd"] == 2970,
            "plain_inv_accepts_all_2970": pl["false_inv"] == 2970,
        }
        expected["passed"] = all(expected.values())
        assert report["verdicts"][s] == expected
