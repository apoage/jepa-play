"""Tests for J112 checked paths (synthetic prefix safety + JSON audit, no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import checked_paths as cp
from experiments import checked_reads as cr

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/checked-paths.json"


def test_synthetic_prefix_safety_hop1_and_hop2() -> None:
    inverse_map = {10: 11, 11: 10, 20: 21, 21: 20}

    # Hop 1 fails verification -> zero facts emitted, hop 2 never called.
    store_h1_bad = {
        (10, "city_a"): "country_a",
        (11, "country_a"): "city_b",  # corrupted back-link
        (20, "country_a"): "adj_a",
        (21, "adj_a"): "country_a",
    }
    checker1 = cr.InverseCheckedLookup(lambda a, e: store_h1_bad.get((a, e)), inverse_map)
    emitted1: list[tuple[int, str, str]] = []
    mid1 = checker1(10, "city_a")
    if mid1 is not None:
        emitted1.append((10, "city_a", mid1))
        dst1 = checker1(20, mid1)
        if dst1 is not None:
            emitted1.append((20, mid1, dst1))
    assert mid1 is None
    assert emitted1 == []
    assert checker1.base_calls == 1
    assert checker1.verify_calls == 1
    assert checker1.verify_mismatch == 1

    # Hop 1 passes, hop 2 fails verification -> exact first fact emitted, hop 2 suppressed.
    store_h2_bad = {
        (10, "city_a"): "country_a",
        (11, "country_a"): "city_a",
        (20, "country_a"): "adj_b",  # corrupted forward link
        (21, "adj_b"): "country_b",
    }
    checker2 = cr.InverseCheckedLookup(lambda a, e: store_h2_bad.get((a, e)), inverse_map)
    emitted2: list[tuple[int, str, str]] = []
    mid2 = checker2(10, "city_a")
    if mid2 is not None:
        emitted2.append((10, "city_a", mid2))
        dst2 = checker2(20, mid2)
        if dst2 is not None:
            emitted2.append((20, mid2, dst2))
    assert mid2 == "country_a"
    assert emitted2 == [(10, "city_a", "country_a")]
    assert checker2.base_calls == 2
    assert checker2.verify_calls == 2
    assert checker2.verify_pass == 1
    assert checker2.verify_mismatch == 1


def test_checked_paths_json_reconstruction() -> None:
    assert JSON_PATH.exists(), "Run experiments.checked_paths first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < cp.MAX_JSON_BYTES
    raw_text = raw.decode("utf-8")
    assert "/home/" not in raw_text and "/run/" not in raw_text
    data = json.loads(raw_text)

    disc = data["disclosure"].lower()
    assert "fixed" in disc and "prefiltered" in disc and "coherent" in disc

    def saved(name: str):
        return json.loads(JSON_PATH.with_name(name + ".json").read_text(encoding="utf-8"))

    # Reconstruct J100 166 directed links from J98 outer-agreement.json.
    evidence = saved("outer-agreement")
    cap, city_back, adj, adj_back = evidence["scorer_only"]["trusted_perm"]
    reverse = {cap: city_back, adj: adj_back, city_back: cap, adj_back: adj}
    pair_actions = {(1, 2): (city_back, adj), (2, 1): (adj_back, cap)}
    store: dict[tuple[int, str], str] = {}
    for rec in evidence["records"]:
        action = rec["outer_veto_action"]
        if action is not None:
            x, y = rec["pair"]
            store[(action, x)] = y
            store[(reverse[action], y)] = x
    assert len(store) == 166

    keys_by_action: dict[int, list[str]] = {}
    for act, src_k in store:
        keys_by_action.setdefault(act, []).append(src_k)
    for act in keys_by_action:
        keys_by_action[act].sort(key=str.casefold)

    def cyclic_rep(act: int, src_k: str) -> str:
        src_list = keys_by_action[act]
        n = len(src_list)
        idx = src_list.index(src_k)
        orig = store[(act, src_k)]
        for step in range(1, n):
            cand = store[(act, src_list[(idx + step) % n])]
            if cand != orig:
                return cand
        raise AssertionError(f"No distinct replacement for ({act}, {src_k})")

    # Reconstruct the 74 two-hop paths from J106 blind-reads.json.
    j106 = saved("blind-reads")
    j106_ext = [r for r in j106["cases"]["primary_clean"] if r[1] == "external"]
    j106_by_qid = {r[0]: r for r in j106_ext}

    expected_paths = []
    for r in j106_ext:
        pair = tuple(r[2])
        if pair not in pair_actions:
            continue
        a1, a2 = pair_actions[pair]
        src = r[19]
        mid = store.get((a1, src))
        if mid is None:
            continue
        dst = store.get((a2, mid))
        if dst is None:
            continue
        expected_paths.append((r[0], list(pair), src, r[20], r[21], a1, a2, mid, dst))
    assert len(expected_paths) == 74

    # Verify clean_checked rows match J106 and replay inverse traces.
    def checked_event(s: dict[tuple[int, str], str], act: int, src: str):
        val = s.get((act, src))
        if val is None:
            return [act, src, None, "miss", None, None]
        inv_act = reverse[act]
        back = s.get((inv_act, val))
        if back is None:
            return [act, src, val, "missing_back", inv_act, None]
        status = "ok" if back.casefold() == src.casefold() else "mismatch"
        return [act, src, val, status, inv_act, back]

    clean_rows = data["cases"]["clean_checked"]
    assert len(clean_rows) == 74
    for pid, (ep, row) in enumerate(zip(expected_paths, clean_rows, strict=True)):
        qid, pair, src, ex, exp, a1, a2, mid, dst = ep
        ref = j106_by_qid[qid]
        assert row[0] == pid and row[1] == qid and row[2] == pair
        assert row[14:17] == [src, ex, exp]
        assert row[17] == ref[22] == dst
        assert row[12] == ref[17] and row[13] == ref[18]
        assert row[18] == [[a1, src, mid], [a2, mid, dst]]
        assert row[19] == [checked_event(store, a, x) for _, a, x, _ in ref[24]]
        assert row[4] == len(row[19])
        assert row[5] == sum(1 for t in row[19] if t[3] != "miss")
        assert row[6] == row[4] + row[5]
        assert row[7] == len(row[18]) and row[8] is False
        assert row[9] == row[10] > 0 and row[11] is True

    # Reconstruct all 296 faults and verify stress_checked & stress_raw.
    expected_faults = []
    for pid, ep in enumerate(expected_paths):
        qid, pair, src, ex, exp, a1, a2, mid, dst = ep
        specs = [
            ("hop1_fwd", a1, src),
            ("hop1_back", reverse[a1], mid),
            ("hop2_fwd", a2, mid),
            ("hop2_back", reverse[a2], dst),
        ]
        for kind, act, f_src in specs:
            expected_faults.append((pid, qid, pair, src, ex, exp, a1, a2, mid, dst, kind, act, f_src, store[(act, f_src)], cyclic_rep(act, f_src)))
    assert len(expected_faults) == 296

    sc_rows = data["cases"]["stress_checked"]
    sr_rows = data["cases"]["stress_raw"]
    assert len(sc_rows) == 296 and len(sr_rows) == 296

    for fid, (ef, sc, sr) in enumerate(zip(expected_faults, sc_rows, sr_rows, strict=True)):
        pid, qid, pair, src, ex, exp, a1, a2, mid, dst, kind, act, f_src, orig_val, rep_val = ef
        assert sc[0] == fid and sr[0] == fid
        assert sc[1] == pid and sr[1] == pid
        assert sc[2] == qid and sr[2] == qid
        assert sc[3] == kind and sr[3] == kind
        assert sc[4] == act and sr[4] == act
        assert sc[5] == pair and sr[5] == pair
        assert sc[17:20] == [src, ex, exp] and sr[17:20] == [src, ex, exp]
        assert sc[21] == orig_val and sr[21] == orig_val
        assert sc[22] == rep_val and sr[22] == rep_val

        # Replay against the single modified key. Only the unchecked
        # reader follows the wrong intermediate destination.
        damaged = dict(store)
        damaged[act, f_src] = rep_val
        first = damaged[a1, src]
        last = damaged.get((a2, first))
        raw_steps = [("p", a2, src), ("p", a1, src), ("f", a2, first)]
        assert sr[24] == [[phase, a, x, damaged.get((a, x))] for phase, a, x in raw_steps]
        assert sr[20] == last
        assert sr[23] == [t[1:] for t in sr[24] if t[3] is not None]
        assert sr[11] == any(store.get((a, x)) != y for a, x, y in sr[23])
        assert sr[6] == ("abstain" if last is None else "correct" if last == exp else "wrong")
        checked_steps = raw_steps[:2] if kind.startswith("hop1") else raw_steps
        assert sc[24] == [checked_event(damaged, a, x) for _, a, x in checked_steps]

        # Checked arm checks.
        assert sc[6] == "abstain" and sc[20] is None and sc[11] is False
        assert sc[7] == len(sc[24])
        assert sc[8] == sum(1 for t in sc[24] if t[3] != "miss")
        assert sc[9] == sc[7] + sc[8]
        assert sc[10] == len(sc[23])
        if kind in ("hop1_fwd", "hop1_back"):
            assert sc[23] == []
        else:
            assert sc[23] == [[a1, src, mid]]

        # Raw arm checks.
        assert sr[7] == len(sr[24]) and sr[8] == 0 and sr[9] == sr[7]
        assert sr[10] == len(sr[23])
        if kind in ("hop1_fwd", "hop2_fwd"):
            assert sr[6] == "wrong" or sr[11] is True
        else:
            assert sr[6] == "correct" and sr[20] == dst and sr[11] is False

    # Recompute summaries and gates from rows.
    def sum_clean(rows):
        outcomes = [r[3] for r in rows]
        events = [t[3] for r in rows for t in r[-1]]
        return {
            "total": len(rows),
            "correct": outcomes.count("correct"),
            "abstain": outcomes.count("abstain"),
            "wrong": outcomes.count("wrong"),
            "reader_calls": sum(r[4] for r in rows),
            "verify_calls": sum(r[5] for r in rows),
            "total_calls": sum(r[6] for r in rows),
            "verify_pass": events.count("ok"),
            "verify_mismatch": events.count("mismatch"),
            "verify_missing": events.count("missing_back"),
            "verify_no_inverse": events.count("no_inv"),
            "returned_facts": sum(r[7] for r in rows),
            "bad_intermediate": sum(bool(r[8]) for r in rows),
            "visuals_all_ok": all(r[9] == r[10] > 0 and r[11] for r in rows),
        }

    def sum_fault(rows, has_checker: bool):
        outcomes = [r[6] for r in rows]
        events = [t[3] for r in rows for t in r[-1]] if has_checker else []
        bad_final = outcomes.count("wrong")
        bad_inter = sum(bool(r[11]) for r in rows)
        return {
            "total": len(rows),
            "correct": outcomes.count("correct"),
            "abstain": outcomes.count("abstain"),
            "wrong": bad_final,
            "bad_final_cases": bad_final,
            "bad_intermediate_cases": bad_inter,
            "bad_fact_cases": sum(r[6] == "wrong" or bool(r[11]) for r in rows),
            "reader_calls": sum(r[7] for r in rows),
            "verify_calls": sum(r[8] for r in rows),
            "total_calls": sum(r[9] for r in rows),
            "verify_pass": events.count("ok"),
            "verify_mismatch": events.count("mismatch"),
            "verify_missing": events.count("missing_back"),
            "verify_no_inverse": events.count("no_inv"),
            "returned_facts": sum(r[10] for r in rows),
            "visuals_all_ok": all(r[12] == r[13] > 0 and r[14] for r in rows),
        }

    assert sum_clean(clean_rows) == data["summary"]["clean_checked"]
    assert sum_fault(sc_rows, True) == data["summary"]["stress_checked"]
    assert sum_fault(sr_rows, False) == data["summary"]["stress_raw"]
    for kind in ("hop1_fwd", "hop1_back", "hop2_fwd", "hop2_back"):
        assert sum_fault([r for r in sc_rows if r[3] == kind], True) == data["summary"]["stress_checked_by_kind"][kind]
        assert sum_fault([r for r in sr_rows if r[3] == kind], False) == data["summary"]["stress_raw_by_kind"][kind]

    gates = {
        "exact_match_j106_clean": len(clean_rows) == 74 and all(
            r[17] == j106_by_qid[r[1]][22] and r[12:14] == j106_by_qid[r[1]][17:19]
            for r in clean_rows
        ),
        "checked_all_296_faults_abstain": (
            data["summary"]["stress_checked"]["total"] == 296
            and data["summary"]["stress_checked"]["abstain"] == 296
            and data["summary"]["stress_checked"]["wrong"] == 0
            and data["summary"]["stress_checked"]["bad_intermediate_cases"] == 0
        ),
        "checked_hop1_zero_facts": all(r[10] == 0 for r in sc_rows if r[3] in ("hop1_fwd", "hop1_back")),
        "checked_hop2_exact_first_fact": all(r[10] == 1 for r in sc_rows if r[3] in ("hop2_fwd", "hop2_back")),
        "raw_fwd_all_148_bad_fact": all(r[6] == "wrong" or bool(r[11]) for r in sr_rows if r[3] in ("hop1_fwd", "hop2_fwd")),
        "raw_back_all_148_correct": all(r[6] == "correct" for r in sr_rows if r[3] in ("hop1_back", "hop2_back")),
        "visuals_complete_ordered_all": all(
            data["summary"][k]["visuals_all_ok"] for k in ("clean_checked", "stress_checked", "stress_raw")
        ),
    }
    assert data["gates"] == dict(gates, passed=all(gates.values()))
