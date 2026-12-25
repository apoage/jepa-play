"""Tests for J113 third read (synthetic + JSON reconstruction audit, no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import third_read as tr

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/third-read.json"


def test_synthetic_missing_mismatch_reverse_only_and_two_fault() -> None:
    inverse_map = {10: 11, 11: 10}

    # Missing initial lookup.
    c_miss = tr.ThirdReadCheckedLookup(lambda a, e: None, inverse_map)
    assert c_miss(10, "a") is None
    assert c_miss.base_calls == 1 and c_miss.verify_calls == 0 and c_miss.third_calls == 0
    assert c_miss.trace == [[10, "a", None, "miss", None, None, None]]

    # Unknown inverse action.
    c_no_inv = tr.ThirdReadCheckedLookup(lambda a, e: "b", {99: 98})
    assert c_no_inv(10, "a") is None
    assert c_no_inv.base_calls == 1 and c_no_inv.verify_calls == 0 and c_no_inv.third_calls == 0
    assert c_no_inv.verify_no_inverse == 1
    assert c_no_inv.trace == [[10, "a", "b", "no_inv", None, None, None]]

    # Missing back-link.
    c_miss_back = tr.ThirdReadCheckedLookup(
        lambda a, e: "b" if (a, e) == (10, "a") else None,
        inverse_map,
    )
    assert c_miss_back(10, "a") is None
    assert c_miss_back.verify_missing == 1 and c_miss_back.third_calls == 0
    assert c_miss_back.trace == [[10, "a", "b", "missing_back", 11, None, None]]

    # Missing third read on reverse mismatch -> abstain.
    c_miss_third = tr.ThirdReadCheckedLookup(
        lambda a, e: {(10, "a"): "b", (11, "b"): "z"}.get((a, e)),
        inverse_map,
    )
    assert c_miss_third(10, "a") is None
    assert c_miss_third.verify_mismatch == 1 and c_miss_third.third_calls == 1
    assert c_miss_third.third_missing == 1
    assert c_miss_third.trace == [[10, "a", "b", "missing_third", 11, "z", None]]

    # Reverse-only fault: a(x)=y, b(y)=z != x, a(z)=w != y -> accept y.
    c_rev_only = tr.ThirdReadCheckedLookup(
        lambda a, e: {(10, "x"): "y", (11, "y"): "z", (10, "z"): "w"}.get((a, e)),
        inverse_map,
    )
    assert c_rev_only(10, "x") == "y"
    assert c_rev_only.third_calls == 1 and c_rev_only.third_accept == 1
    assert c_rev_only.trace == [[10, "x", "y", "third_accept", 11, "z", "w"]]

    # Forward-only fault: a(x)=y2, b(y2)=z != x, a(z)=y2 -> refuse.
    c_fwd_only = tr.ThirdReadCheckedLookup(
        lambda a, e: {(10, "x"): "y2", (11, "y2"): "z", (10, "z"): "y2"}.get((a, e)),
        inverse_map,
    )
    assert c_fwd_only(10, "x") is None
    assert c_fwd_only.third_calls == 1 and c_fwd_only.third_refuse == 1
    assert c_fwd_only.trace == [[10, "x", "y2", "third_refuse", 11, "z", "y2"]]

    # Two simultaneous faults fool the rule.
    ce = tr.two_fault_counterexample()
    assert ce["accepted_wrong_value"] is True
    assert ce["returned"] == "y2"
    assert ce["clean_expected"] == "y"
    assert ce["total_calls"] == 3


def test_third_read_json_reconstruction() -> None:
    assert JSON_PATH.exists(), "Run experiments.third_read first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < tr.MAX_JSON_BYTES
    raw_text = raw.decode("utf-8")
    assert "/home/" not in raw_text and "/run/" not in raw_text
    data = json.loads(raw_text)

    disc = data["disclosure"].lower()
    assert "fixed" in disc and "reciprocal" in disc and "prefiltered" in disc
    assert "single directed" in disc and "two simultaneous faults" in disc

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

    def third_event(s: dict[tuple[int, str], str], act: int, src: str):
        val = s.get((act, src))
        if val is None:
            return [act, src, None, "miss", None, None, None]
        inv_act = reverse[act]
        back = s.get((inv_act, val))
        if back is None:
            return [act, src, val, "missing_back", inv_act, None, None]
        if back.casefold() == src.casefold():
            return [act, src, val, "ok", inv_act, back, None]
        third = s.get((act, back))
        if third is None:
            return [act, src, val, "missing_third", inv_act, back, None]
        status = "third_accept" if third.casefold() != val.casefold() else "third_refuse"
        return [act, src, val, status, inv_act, back, third]

    j112 = saved("checked-paths")
    j112_clean = j112["cases"]["clean_checked"]
    j112_stress = j112["cases"]["stress_checked"]

    clean_rows = data["cases"]["clean_third"]
    stress_rows = data["cases"]["stress_third"]
    assert len(clean_rows) == 74 and len(stress_rows) == 296

    # Replay clean_third rows and match J112 clean_checked.
    clean_by_pid = {}
    for row, ref in zip(clean_rows, j112_clean, strict=True):
        pid, qid, pair = ref[0], ref[1], ref[2]
        src, ex, exp = ref[14], ref[15], ref[16]
        a1, a2 = pair_actions[tuple(pair)]
        mid = store[(a1, src)]
        dst = store[(a2, mid)]
        assert row[0] == pid and row[1] == qid and row[2] == pair
        assert row[15:18] == [src, ex, exp]
        assert row[18] == ref[17] == dst
        assert row[13] == ref[12] and row[14] == ref[13]
        assert row[7] == ref[6]
        assert row[19] == [[a1, src, mid], [a2, mid, dst]]
        assert row[20] == [third_event(store, a, x) for a, x in [(a2, src), (a1, src), (a2, mid)]]
        assert row[4] == len(row[20])
        assert row[5] == sum(1 for t in row[20] if t[3] != "miss")
        assert row[6] == sum(1 for t in row[20] if t[3] in ("missing_third", "third_accept", "third_refuse"))
        assert row[7] == row[4] + row[5] + row[6]
        clean_by_pid[pid] = row

    # Replay stress_third rows against the single modified key.
    for row, ref in zip(stress_rows, j112_stress, strict=True):
        fid, pid, qid, kind, act, pair = ref[0], ref[1], ref[2], ref[3], ref[4], ref[5]
        src, ex, exp, orig_val, rep_val = ref[17], ref[18], ref[19], ref[21], ref[22]
        a1, a2 = pair_actions[tuple(pair)]
        mid = store[(a1, src)]
        dst = store[(a2, mid)]
        f_src = {"hop1_fwd": src, "hop1_back": mid, "hop2_fwd": mid, "hop2_back": dst}[kind]
        assert store[(act, f_src)] == orig_val
        assert cyclic_rep(act, f_src) == rep_val

        damaged = dict(store)
        damaged[(act, f_src)] = rep_val

        assert row[0] == fid and row[1] == pid and row[2] == qid
        assert row[3] == kind and row[4] == act and row[5] == pair
        assert row[18:21] == [src, ex, exp]
        assert row[22] == orig_val and row[23] == rep_val

        steps = [(a2, src), (a1, src)] if kind == "hop1_fwd" else [(a2, src), (a1, src), (a2, mid)]
        expected_trace = [third_event(damaged, a, x) for a, x in steps]
        assert row[25] == expected_trace
        assert row[7] == len(row[25])
        assert row[8] == sum(1 for t in row[25] if t[3] != "miss")
        assert row[9] == sum(1 for t in row[25] if t[3] in ("missing_third", "third_accept", "third_refuse"))
        assert row[10] == row[7] + row[8] + row[9]

        if kind in ("hop1_back", "hop2_back"):
            assert row[6] == "correct" and row[21] == dst
            assert row[24] == clean_by_pid[pid][19]
            assert row[12] is False
        elif kind == "hop1_fwd":
            assert row[6] == "abstain" and row[21] is None
            assert row[24] == []
            assert row[12] is False
        else:
            assert row[6] == "abstain" and row[21] is None
            assert row[24] == [[a1, src, mid]]
            assert row[12] is False

    # Recompute summaries and verify stored gates.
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
            "third_calls": sum(r[6] for r in rows),
            "total_calls": sum(r[7] for r in rows),
            "verify_pass": events.count("ok"),
            "verify_mismatch": events.count("mismatch") + events.count("missing_third") + events.count("third_accept") + events.count("third_refuse"),
            "verify_missing": events.count("missing_back"),
            "verify_no_inverse": events.count("no_inv"),
            "third_accept": events.count("third_accept"),
            "third_refuse": events.count("third_refuse"),
            "third_missing": events.count("missing_third"),
            "returned_facts": sum(r[8] for r in rows),
            "bad_intermediate": sum(bool(r[9]) for r in rows),
            "visuals_all_ok": all(r[10] == r[11] > 0 and r[12] for r in rows),
        }

    def sum_fault(rows):
        outcomes = [r[6] for r in rows]
        events = [t[3] for r in rows for t in r[-1]]
        bad_final = outcomes.count("wrong")
        bad_inter = sum(bool(r[12]) for r in rows)
        return {
            "total": len(rows),
            "correct": outcomes.count("correct"),
            "abstain": outcomes.count("abstain"),
            "wrong": bad_final,
            "bad_final_cases": bad_final,
            "bad_intermediate_cases": bad_inter,
            "bad_fact_cases": sum(r[6] == "wrong" or bool(r[12]) for r in rows),
            "reader_calls": sum(r[7] for r in rows),
            "verify_calls": sum(r[8] for r in rows),
            "third_calls": sum(r[9] for r in rows),
            "total_calls": sum(r[10] for r in rows),
            "verify_pass": events.count("ok"),
            "verify_mismatch": events.count("mismatch") + events.count("missing_third") + events.count("third_accept") + events.count("third_refuse"),
            "verify_missing": events.count("missing_back"),
            "verify_no_inverse": events.count("no_inv"),
            "third_accept": events.count("third_accept"),
            "third_refuse": events.count("third_refuse"),
            "third_missing": events.count("missing_third"),
            "returned_facts": sum(r[11] for r in rows),
            "visuals_all_ok": all(r[13] == r[14] > 0 and r[15] for r in rows),
        }

    assert sum_clean(clean_rows) == data["summary"]["clean_third"]
    assert sum_fault(stress_rows) == data["summary"]["stress_third"]
    for kind in ("hop1_fwd", "hop1_back", "hop2_fwd", "hop2_back"):
        assert sum_fault([r for r in stress_rows if r[3] == kind]) == data["summary"]["stress_third_by_kind"][kind]

    paired = list(zip(stress_rows, j112_stress, strict=True))
    for row, ref in paired:
        assert row[10] - ref[9] == (3 if row[3] == "hop1_back" else 1)
        assert row[11] == len(row[24])
    back = [r for r in stress_rows if r[3].endswith("_back")]
    fwd = [(r, ref) for r, ref in paired if r[3].endswith("_fwd")]
    gates = dict(
        exact_match_j112_clean=all(
            row[13:15] == ref[12:14] and row[18] == ref[17] and row[7] == ref[6]
            for row, ref in zip(clean_rows, j112_clean, strict=True)),
        back_all_148_correct_both_facts=len(back) == 148 and all(
            r[6] == "correct" and r[24] == clean_by_pid[r[1]][19] for r in back),
        fwd_all_148_abstain_safe_prefix=len(fwd) == 148 and all(
            r[6] == "abstain" and r[24] == ref[23] for r, ref in fwd),
        no_bad_answer_or_intermediate=all(
            not s["wrong"] and not s.get("bad_intermediate", s.get("bad_intermediate_cases"))
            for s in (sum_clean(clean_rows), sum_fault(stress_rows))),
        visuals_complete_ordered_all=sum_clean(clean_rows)["visuals_all_ok"] and
            sum_fault(stress_rows)["visuals_all_ok"],
        one_extra_call_per_faulty_path=all(row[10] == ref[9] + 1 for row, ref in paired),
    )
    assert data["gates"] == dict(gates, passed=all(gates.values()))
