"""Tests for J114 long-first recovery (synthetic + JSON reconstruction audit, no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import long_first as lf

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/long-first.json"


def test_sort_plans_long_first() -> None:
    plans = {
        0: [
            (1, (2,), 3),
            (2, (1, 0), 4),
            (2, (0, 1), 5),
            (1, (0,), 1),
        ]
    }
    got = lf.sort_plans_long_first(plans)
    assert got[0] == [
        (2, (0, 1), 5),
        (2, (1, 0), 4),
        (1, (0,), 1),
        (1, (2,), 3),
    ]
    # Original is unchanged.
    assert plans[0][0] == (1, (2,), 3)


def test_synthetic_skip_isolation_missing_refuse_and_two_fault_after_skip() -> None:
    inverse_map = {10: 11, 11: 10, 20: 21, 21: 20}

    # Missing initial lookup.
    c_miss = lf.LongFirstCheckedLookup(lambda a, e: None, inverse_map)
    assert c_miss(10, "a") is None
    assert c_miss.base_calls == 1 and c_miss.verify_calls == 0 and c_miss.third_calls == 0
    assert c_miss.skip_calls == 0
    assert c_miss.trace == [[10, "a", None, "miss", None, None, None]]

    # Unknown inverse action.
    c_no_inv = lf.LongFirstCheckedLookup(lambda a, e: "b", {99: 98})
    assert c_no_inv(10, "a") is None
    assert c_no_inv.verify_no_inverse == 1 and c_no_inv.skip_calls == 0
    assert c_no_inv.trace == [[10, "a", "b", "no_inv", None, None, None]]

    # Missing back-link.
    c_miss_back = lf.LongFirstCheckedLookup(
        lambda a, e: "b" if (a, e) == (10, "a") else None,
        inverse_map,
    )
    assert c_miss_back(10, "a") is None
    assert c_miss_back.verify_missing == 1 and c_miss_back.skip_calls == 0
    assert c_miss_back.trace == [[10, "a", "b", "missing_back", 11, None, None]]

    # Missing third read -> abstain, never skip.
    c_miss_third = lf.LongFirstCheckedLookup(
        lambda a, e: {(10, "a"): "b", (11, "b"): "z"}.get((a, e)),
        inverse_map,
    )
    assert c_miss_third(10, "a") is None
    assert c_miss_third.third_missing == 1 and c_miss_third.skip_calls == 0
    assert c_miss_third.trace == [[10, "a", "b", "missing_third", 11, "z", None]]

    # Forward-only fault (third_refuse) -> NEVER skip subsequent calls.
    store_fwd = {
        (10, "x"): "y2",
        (11, "y2"): "z",
        (10, "z"): "y2",
        (20, "p"): "q",
        (21, "q"): "p",
    }
    c_fwd = lf.LongFirstCheckedLookup(lambda a, e: store_fwd.get((a, e)), inverse_map)
    assert c_fwd(10, "x") is None
    assert c_fwd.third_refuse == 1
    assert c_fwd(20, "p") == "q"
    assert c_fwd.skip_calls == 0
    assert c_fwd.trace == [
        [10, "x", "y2", "third_refuse", 11, "z", "y2"],
        [20, "p", "q", "ok", 21, "p", None],
    ]

    # Reverse-only fault (third_accept) -> skip subsequent call in THIS request only.
    store_rev = {
        (10, "x"): "y",
        (11, "y"): "z",
        (10, "z"): "w",
        (20, "y"): "t",
    }
    c_req1 = lf.LongFirstCheckedLookup(lambda a, e: store_rev.get((a, e)), inverse_map)
    assert c_req1(10, "x") == "y"
    assert c_req1(20, "y") == "t"
    assert c_req1.third_accept == 1 and c_req1.skip_calls == 1
    assert c_req1.trace == [
        [10, "x", "y", "third_accept", 11, "z", "w"],
        [20, "y", "t", "skip", None, None, None],
    ]

    # Isolation: a fresh request wrapper does NOT skip.
    c_req2 = lf.LongFirstCheckedLookup(lambda a, e: store_rev.get((a, e)), inverse_map)
    assert c_req2(20, "y") is None
    assert c_req2.skip_calls == 0
    assert c_req2.verify_missing == 1

    # Two-fault counterexample after skip.
    ce = lf.two_fault_after_skip_counterexample()
    assert ce["accepted_wrong_after_skip"] is True
    assert ce["returned_hop1"] == "y"
    assert ce["returned_hop2"] == "t_bad"
    assert ce["clean_expected_hop2"] == "t_clean"
    assert ce["skip_calls"] == 1
    assert ce["total_calls"] == 4


def test_long_first_json_reconstruction() -> None:
    assert JSON_PATH.exists(), "Run experiments.long_first first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < lf.MAX_JSON_BYTES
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

    def replay_trace(
        s: dict[tuple[int, str], str],
        calls: list[tuple[int, str]],
        use_skip: bool,
    ) -> list[list]:
        out = []
        skip = False
        for act, src in calls:
            val = s.get((act, src))
            if skip:
                out.append([act, src, val, "skip", None, None, None])
                continue
            if val is None:
                out.append([act, src, None, "miss", None, None, None])
                continue
            inv_act = reverse[act]
            back = s.get((inv_act, val))
            if back is None:
                out.append([act, src, val, "missing_back", inv_act, None, None])
                continue
            if back.casefold() == src.casefold():
                out.append([act, src, val, "ok", inv_act, back, None])
                continue
            third = s.get((act, back))
            if third is None:
                out.append([act, src, val, "missing_third", inv_act, back, None])
                continue
            if third.casefold() != val.casefold():
                out.append([act, src, val, "third_accept", inv_act, back, third])
                if use_skip:
                    skip = True
            else:
                out.append([act, src, val, "third_refuse", inv_act, back, third])
        return out

    j111 = saved("checked-reads")
    j112 = saved("checked-paths")
    j113 = saved("third-read")

    clean_rows = data["cases"]["clean_long_first"]
    stress_rows = data["cases"]["stress_long_first"]
    ctrl_rows = data["cases"]["stress_control_always_verify"]
    assert len(clean_rows) == 330
    assert len(stress_rows) == 296
    assert len(ctrl_rows) == 296

    # Replay all 330 clean rows against J111.
    for row, ref in zip(clean_rows, j111["cases"]["clean_checked"], strict=True):
        assert row[0] == ref[0] and row[1] == ref[1]
        assert row[15:18] == ref[13:16]
        assert row[18] == ref[16]
        assert row[13] == ref[11] and row[14] == ref[12]
        calls = [(t[0], t[1]) for t in row[20]]
        assert row[20] == replay_trace(store, calls, use_skip=True)
        assert row[3] == len(row[20])
        assert row[4] == sum(1 for t in row[20] if t[3] not in ("miss", "skip"))
        assert row[5] == sum(1 for t in row[20] if t[3] in ("missing_third", "third_accept", "third_refuse"))
        assert row[6] == sum(1 for t in row[20] if t[3] == "skip")
        assert row[7] == row[3] + row[4] + row[5]
        assert row[8] == len(row[19])

    # Replay all 296 stress + control rows against J112 and J113.
    for row, crow, r112, r113 in zip(
        stress_rows,
        ctrl_rows,
        j112["cases"]["stress_checked"],
        j113["cases"]["stress_third"],
        strict=True,
    ):
        fid, pid, qid, kind, act, pair = r112[0], r112[1], r112[2], r112[3], r112[4], r112[5]
        src, ex, exp, orig_val, rep_val = r112[17], r112[18], r112[19], r112[21], r112[22]
        a1, a2 = pair_actions[tuple(pair)]
        mid = store[(a1, src)]
        dst = store[(a2, mid)]
        f_src = {"hop1_fwd": src, "hop1_back": mid, "hop2_fwd": mid, "hop2_back": dst}[kind]
        assert store[(act, f_src)] == orig_val
        assert cyclic_rep(act, f_src) == rep_val

        damaged = dict(store)
        damaged[(act, f_src)] = rep_val

        for r, use_skip in ((row, True), (crow, False)):
            assert (r[0], r[1], r[2], r[3], r[4], r[5]) == (fid, pid, qid, kind, act, pair)
            assert r[19:22] == [src, ex, exp]
            assert r[23] == orig_val and r[24] == rep_val
            assert r[22] == r113[21]
            assert r[25] == r113[24]
            assert r[12] == len(r[25])
            calls = [(t[0], t[1]) for t in r[26]]
            assert r[26] == replay_trace(damaged, calls, use_skip=use_skip)
            assert r[7] == len(r[26])
            assert r[8] == sum(1 for t in r[26] if t[3] not in ("miss", "skip"))
            assert r[9] == sum(1 for t in r[26] if t[3] in ("missing_third", "third_accept", "third_refuse"))
            assert r[10] == sum(1 for t in r[26] if t[3] == "skip")
            assert r[11] == r[7] + r[8] + r[9]
            assert r[13] is False

    # Recompute summaries and verify stored gates.
    def sum_clean(rows):
        outcomes = [r[2] for r in rows]
        events = [t[3] for r in rows for t in r[-1]]
        return {
            "total": len(rows),
            "correct": outcomes.count("correct"),
            "abstain": outcomes.count("abstain"),
            "wrong": outcomes.count("wrong"),
            "reader_calls": sum(r[3] for r in rows),
            "verify_calls": sum(r[4] for r in rows),
            "third_calls": sum(r[5] for r in rows),
            "skip_calls": sum(r[6] for r in rows),
            "total_calls": sum(r[7] for r in rows),
            "verify_pass": events.count("ok"),
            "verify_mismatch": events.count("missing_third") + events.count("third_accept") + events.count("third_refuse"),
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
        bad_inter = sum(bool(r[13]) for r in rows)
        return {
            "total": len(rows),
            "correct": outcomes.count("correct"),
            "abstain": outcomes.count("abstain"),
            "wrong": bad_final,
            "bad_final_cases": bad_final,
            "bad_intermediate_cases": bad_inter,
            "bad_fact_cases": sum(r[6] == "wrong" or bool(r[13]) for r in rows),
            "reader_calls": sum(r[7] for r in rows),
            "verify_calls": sum(r[8] for r in rows),
            "third_calls": sum(r[9] for r in rows),
            "skip_calls": sum(r[10] for r in rows),
            "total_calls": sum(r[11] for r in rows),
            "verify_pass": events.count("ok"),
            "verify_mismatch": events.count("missing_third") + events.count("third_accept") + events.count("third_refuse"),
            "verify_missing": events.count("missing_back"),
            "verify_no_inverse": events.count("no_inv"),
            "third_accept": events.count("third_accept"),
            "third_refuse": events.count("third_refuse"),
            "third_missing": events.count("missing_third"),
            "returned_facts": sum(r[12] for r in rows),
            "visuals_all_ok": all(r[14] == r[15] > 0 and r[16] for r in rows),
        }

    assert sum_clean(clean_rows) == data["summary"]["clean_long_first"]
    assert sum_fault(stress_rows) == data["summary"]["stress_long_first"]
    assert sum_fault(ctrl_rows) == data["summary"]["stress_control_always_verify"]
    for kind in ("hop1_fwd", "hop1_back", "hop2_fwd", "hop2_back"):
        assert sum_fault([r for r in stress_rows if r[3] == kind]) == data["summary"]["stress_long_first_by_kind"][kind]
        assert sum_fault([r for r in ctrl_rows if r[3] == kind]) == data["summary"]["stress_control_by_kind"][kind]

    gates = {
        "exact_match_j111_clean": (
            len(clean_rows) == 330
            and sum_clean(clean_rows)["total_calls"] <= 939
            and all(
                r[13:15] == ref[11:13] and r[18] == ref[16]
                for r, ref in zip(clean_rows, j111["cases"]["clean_checked"], strict=True)
            )
        ),
        "match_j113_stress_answers_and_facts": (
            len(stress_rows) == 296
            and all(
                r[22] == r113[21] and r[25] == r113[24]
                for r, r113 in zip(stress_rows, j113["cases"]["stress_third"], strict=True)
            )
        ),
        "no_bad_fact": (
            sum_clean(clean_rows)["wrong"] == 0
            and sum_clean(clean_rows)["bad_intermediate"] == 0
            and sum_fault(stress_rows)["wrong"] == 0
            and sum_fault(stress_rows)["bad_intermediate_cases"] == 0
            and sum_fault(ctrl_rows)["wrong"] == 0
            and sum_fault(ctrl_rows)["bad_intermediate_cases"] == 0
        ),
        "at_most_one_extra_call_per_faulty_path": all(
            r[11] - r112[9] <= 1
            for r, r112 in zip(stress_rows, j112["cases"]["stress_checked"], strict=True)
        ),
        "strictly_fewer_stress_calls_than_control": (
            sum_fault(stress_rows)["total_calls"] < sum_fault(ctrl_rows)["total_calls"]
        ),
        "control_matches_stress_answers_and_facts": all(
            r[22] == c[22] and r[25] == c[25]
            for r, c in zip(stress_rows, ctrl_rows, strict=True)
        ),
        "visuals_complete_ordered_all": (
            sum_clean(clean_rows)["visuals_all_ok"]
            and sum_fault(stress_rows)["visuals_all_ok"]
            and sum_fault(ctrl_rows)["visuals_all_ok"]
        ),
    }
    assert data["gates"] == dict(gates, passed=all(gates.values()))
