"""Tests for J111 checked reads (synthetic + JSON audit, no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import checked_reads as cr

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/checked-reads.json"


def test_inverse_checked_lookup_missing_inverse() -> None:
    calls: list[tuple[int, str]] = []

    def base(act: int, ent: str) -> str | None:
        calls.append((act, ent))
        return "dst" if (act, ent) == (0, "src") else None

    checker = cr.InverseCheckedLookup(base, inverse_map={})
    assert checker(0, "src") is None
    assert calls == [(0, "src")]
    assert checker.base_calls == 1
    assert checker.verify_calls == 0
    assert checker.verify_no_inverse == 1
    assert checker.total_calls == 1


def test_inverse_checked_lookup_missing_back_link() -> None:
    calls: list[tuple[int, str]] = []

    def base(act: int, ent: str) -> str | None:
        calls.append((act, ent))
        return "dst" if (act, ent) == (0, "src") else None

    checker = cr.InverseCheckedLookup(base, inverse_map={0: 1})
    assert checker(0, "src") is None
    assert calls == [(0, "src"), (1, "dst")]
    assert checker.base_calls == 1
    assert checker.verify_calls == 1
    assert checker.verify_missing == 1
    assert checker.total_calls == 2


def test_inverse_checked_lookup_conflicting_result() -> None:
    calls: list[tuple[int, str]] = []
    store = {(0, "src"): "dst", (1, "dst"): "other"}

    def base(act: int, ent: str) -> str | None:
        calls.append((act, ent))
        return store.get((act, ent))

    checker = cr.InverseCheckedLookup(base, inverse_map={0: 1})
    assert checker(0, "src") is None
    assert calls == [(0, "src"), (1, "dst")]
    assert checker.verify_mismatch == 1
    assert checker.total_calls == 2


def test_inverse_checked_lookup_ok_and_no_recursion() -> None:
    calls: list[tuple[int, str]] = []
    store = {(0, "src"): "Dst", (1, "Dst"): "SRC"}

    def base(act: int, ent: str) -> str | None:
        calls.append((act, ent))
        return store.get((act, ent))

    checker = cr.InverseCheckedLookup(base, inverse_map={0: 1, 1: 0})
    assert checker(0, "src") == "Dst"
    # Exactly 2 underlying calls: forward + inverse, never recursive.
    assert calls == [(0, "src"), (1, "Dst")]
    assert checker.base_calls == 1
    assert checker.verify_calls == 1
    assert checker.verify_pass == 1
    assert checker.total_calls == 2


def test_checked_reads_json_reconstruction() -> None:
    assert JSON_PATH.exists(), "Run experiments.checked_reads first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < cr.MAX_JSON_BYTES
    raw_text = raw.decode("utf-8")
    assert "/home/" not in raw_text and "/run/" not in raw_text
    data = json.loads(raw_text)

    disc = data["disclosure"].lower()
    assert "fixed" in disc and "prefiltered" in disc and "coherent" in disc

    def saved(name: str):
        return json.loads(JSON_PATH.with_name(name + ".json").read_text(encoding="utf-8"))

    # Reconstruct 166 directed links from J98 outer-agreement.json.
    evidence = saved("outer-agreement")
    cap, city_back, adj, adj_back = evidence["scorer_only"]["trusted_perm"]
    reverse = {cap: city_back, adj: adj_back, city_back: cap, adj_back: adj}
    action_pair = {cap: [0, 1], city_back: [1, 0], adj: [0, 2], adj_back: [2, 0]}
    store: dict[tuple[int, str], str] = {}
    for rec in evidence["records"]:
        action = rec["outer_veto_action"]
        if action is not None:
            x, y = rec["pair"]
            store[(action, x)] = y
            store[(reverse[action], y)] = x
    assert len(store) == 166

    # Reconstruct the exact 166 single-key cyclic faults.
    keys_by_action: dict[int, list[str]] = {}
    for act, src_k in store:
        keys_by_action.setdefault(act, []).append(src_k)
    for act in keys_by_action:
        keys_by_action[act].sort(key=str.casefold)

    expected_faults = []
    for act in sorted(keys_by_action):
        src_list = keys_by_action[act]
        n = len(src_list)
        for idx, src_k in enumerate(src_list):
            orig_val = store[(act, src_k)]
            rep_val = None
            for step in range(1, n):
                cand_val = store[(act, src_list[(idx + step) % n])]
                if cand_val != orig_val:
                    rep_val = cand_val
                    break
            assert rep_val is not None
            expected_faults.append((act, action_pair[act], src_k, orig_val, rep_val))
    assert len(expected_faults) == 166

    # Verify clean_checked matches J106 primary_clean external rows.
    j106 = saved("blind-reads")
    j106_ext = [r for r in j106["cases"]["primary_clean"] if r[1] == "external"]
    clean_rows = data["cases"]["clean_checked"]
    assert len(clean_rows) == 330 == len(j106_ext)

    for cr_row, rr in zip(clean_rows, j106_ext, strict=True):
        assert (cr_row[0], cr_row[1], cr_row[13], cr_row[14], cr_row[15]) == (
            rr[0], rr[2], rr[19], rr[20], rr[21]
        )
        assert cr_row[16] == rr[22]
        assert cr_row[11] == rr[17]
        assert cr_row[12] == rr[18]
        trace = cr_row[17]
        reader_calls = len(trace)
        verify_calls = sum(1 for t in trace if t[3] != "miss")
        assert cr_row[3] == reader_calls
        assert cr_row[4] == verify_calls
        assert cr_row[5] == reader_calls + verify_calls
        assert cr_row[8] == cr_row[9] > 0 and cr_row[10] is True

    # Verify stress_checked and stress_raw fault identities, replacements, and costs.
    sc_rows = data["cases"]["stress_checked"]
    sr_rows = data["cases"]["stress_raw"]
    assert len(sc_rows) == 166 and len(sr_rows) == 166

    for fid, (exp, sc, sr) in enumerate(zip(expected_faults, sc_rows, sr_rows, strict=True)):
        act, pair, src_k, orig_val, rep_val = exp
        assert sc[0] == fid and sr[0] == fid
        assert sc[2] == act and sr[2] == act
        assert sc[3] == pair and sr[3] == pair
        assert sc[15] == src_k and sr[15] == src_k
        assert sc[19] == orig_val and sr[19] == orig_val
        assert sc[20] == rep_val and sr[20] == rep_val
        assert sc[4] == "abstain"
        assert sr[4] == "wrong" and sr[9] > 0
        sc_trace = sc[21]
        assert sc[5] == len(sc_trace)
        assert sc[6] == sum(1 for t in sc_trace if t[3] != "miss")
        assert sc[7] == sc[5] + sc[6]
        assert sr[5] == len(sr[21]) and sr[6] == 0 and sr[7] == sr[5]

    # Replay physical reads, including the inverse chosen for each hit.
    def checked(action, source, value):
        if value is None:
            return [action, source, None, "miss", None, None]
        back = store[reverse[action], value]
        return [action, source, value, "ok" if back == source else "mismatch", reverse[action], back]

    by_id = {r[0]: r for r in j106_ext}
    for row, ref in zip(clean_rows, j106_ext, strict=True):
        assert row[17] == [checked(a, x, store.get((a, x))) for _, a, x, _ in ref[24]]
        assert row[2] == ref[3] and row[6:8] == ref[12:14]

    orders = {0: sorted([city_back, adj_back]), 1: [cap, adj_back], 2: [adj, city_back]}
    for fault, sc, sr in zip(expected_faults, sc_rows, sr_rows, strict=True):
        action, pair, source, original, replacement = fault
        ref = by_id[sc[1]]
        assert sc[1] == sr[1] and ref[2] == pair
        assert sc[15:18] == sr[15:18] == ref[19:22]
        probes = orders[pair[1]]
        values = [replacement if a == action else store.get((a, source)) for a in probes]
        assert sc[21] == [checked(a, source, v) for a, v in zip(probes, values)]
        assert sr[21] == [["p", a, source, v] for a, v in zip(probes, values)
                          if probes.index(a) <= probes.index(action)]
        assert sc[18] is None and sr[18] == replacement
        assert sc[8:10] == [0, False] and sr[8:10] == [1, True]

    for name, rows in data["cases"].items():
        offset = 0 if name == "clean_checked" else 2
        status = [r[2 + offset] for r in rows]
        events = [t[3] for r in rows for t in r[-1]] if name != "stress_raw" else []
        counts = dict(total=len(rows), correct=status.count("correct"),
                      abstain=status.count("abstain"), wrong=status.count("wrong"),
                      verify_pass=events.count("ok"), verify_mismatch=events.count("mismatch"),
                      verify_missing=events.count("missing_back"), verify_no_inverse=events.count("no_inv"),
                      visuals_all_ok=all(r[8+offset] == r[9+offset] > 0 and r[10+offset] for r in rows))
        for i, key in enumerate(("reader_calls", "verify_calls", "total_calls",
                                 "returned_facts", "bad_intermediate"), 3 + offset):
            counts[key] = sum(r[i] for r in rows)
        if offset:
            counts.update(bad_final_cases=counts["wrong"], bad_intermediate_cases=counts["bad_intermediate"],
                          bad_fact_cases=sum(r[4] == "wrong" or bool(r[9]) for r in rows))
        assert counts == data["summary"][name]

    clean, stress, raw_arm = (data["summary"][k] for k in ("clean_checked", "stress_checked", "stress_raw"))
    gates = dict(
        exact_match_j106_clean=all(r[16] == ref[22] and r[11:13] == ref[17:19]
                                   for r, ref in zip(clean_rows, j106_ext, strict=True)),
        clean_le_1000_calls=clean["total_calls"] <= 1000,
        checked_zero_wrong_or_bad_intermediate=all(not s["wrong"] and not s["bad_intermediate"]
                                                   for s in (clean, stress)),
        checked_all_166_faults_abstain=stress["abstain"] == 166,
        raw_ge_150_bad_fact_cases=raw_arm["bad_fact_cases"] >= 150,
        visuals_complete_ordered_all=all(s["visuals_all_ok"] for s in (clean, stress, raw_arm)),
    )
    assert data["gates"] == dict(gates, passed=all(gates.values()))
