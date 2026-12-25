"""Unit tests and JSON replay checks for J128 pair_gain."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import pair_gain as p128
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "notes/results/pair-gain.json"
J126_JSON = ROOT / "notes/results/answer-stream.json"
J127_JSON = ROOT / "notes/results/answer-swap.json"


def _inv() -> dict[int, int]:
    return {0: 2, 2: 0, 1: 3, 3: 1}


def test_filter_keeps_strictly_better_pair() -> None:
    inv = _inv()
    by_key = {
        "a": np.array([1.0, 0.0], dtype=np.float64),
        "x": np.array([1.0, 0.0], dtype=np.float64),
        "b": np.array([0.0, 1.0], dtype=np.float64),
        "y": np.array([0.0, 1.0], dtype=np.float64),
    }
    store = {
        (0, "a"): "X", (2, "x"): "A",
        (0, "b"): "Y", (2, "y"): "B",
    }
    filt, acc, stats = p128.filter_store_pair_gain(store, inv, [0], by_key, {})
    assert filt == store
    assert acc == ["0:a->x", "0:b->y"]
    assert stats["pairs_checked"] == 1
    assert stats["pairs_rejected"] == 0


def test_filter_rejects_both_on_tie() -> None:
    inv = _inv()
    # All four vectors identical -> keep_sum == swap_sum -> strict check rejects both.
    v = np.array([1.0, 0.0], dtype=np.float64)
    by_key = {"a": v, "x": v, "b": v, "y": v}
    store = {
        (0, "a"): "X", (2, "x"): "A",
        (0, "b"): "Y", (2, "y"): "B",
    }
    filt, acc, stats = p128.filter_store_pair_gain(store, inv, [0], by_key, {})
    assert filt == {}
    assert acc == []
    assert stats["pairs_rejected"] == 1


def test_filter_rejects_both_on_reversal() -> None:
    inv = _inv()
    by_key = {
        "a": np.array([1.0, 0.0], dtype=np.float64),
        "x": np.array([1.0, 0.0], dtype=np.float64),
        "b": np.array([0.0, 1.0], dtype=np.float64),
        "y": np.array([0.0, 1.0], dtype=np.float64),
    }
    # Swapped store: a->Y, b->X.
    store = {
        (0, "a"): "Y", (2, "y"): "A",
        (0, "b"): "X", (2, "x"): "B",
    }
    filt, acc, stats = p128.filter_store_pair_gain(store, inv, [0], by_key, {})
    assert filt == {}
    assert acc == []
    assert stats["pairs_rejected"] == 1


def test_filter_order_invariance() -> None:
    inv = _inv()
    by_key = {
        "a": np.array([1.0, 0.0], dtype=np.float64),
        "x": np.array([1.0, 0.0], dtype=np.float64),
        "b": np.array([0.0, 1.0], dtype=np.float64),
        "y": np.array([0.0, 1.0], dtype=np.float64),
        "c": np.array([0.8, 0.6], dtype=np.float64),
        "z": np.array([0.8, 0.6], dtype=np.float64),
    }
    items = [
        ((0, "a"), "X"), ((2, "x"), "A"),
        ((0, "b"), "Y"), ((2, "y"), "B"),
        ((0, "c"), "Z"), ((2, "z"), "C"),
    ]
    f1, a1, s1 = p128.filter_store_pair_gain(dict(items), inv, [0], by_key, {})
    f2, a2, s2 = p128.filter_store_pair_gain(dict(reversed(items)), inv, [0], by_key, {})
    assert f1 == f2
    assert a1 == a2
    assert s1 == s2


def test_filter_simultaneous_removal() -> None:
    inv = _inv()
    # a~X, b~Y are swapped (a->Y, b->X), while c~Z is well-aligned with c->Z.
    # Pair (a,b) fails and marks both a and b rejected.
    # c has strictly better keep_sum against both (a->Y) and (b->X) so c stays.
    by_key = {
        "a": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "b": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "c": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }
    store = {
        (0, "a"): "Y", (2, "y"): "A",
        (0, "b"): "X", (2, "x"): "B",
        (0, "c"): "Z", (2, "z"): "C",
    }
    filt, acc, stats = p128.filter_store_pair_gain(store, inv, [0], by_key, {})
    assert acc == ["0:c->z"]
    assert filt == {(0, "c"): "Z", (2, "z"): "C"}
    assert stats["rejected_fwd_links"] == 2


def test_filter_missing_and_ambiguous_fail_closed() -> None:
    inv = _inv()
    v = np.array([1.0, 0.0], dtype=np.float64)
    w = np.array([0.0, 1.0], dtype=np.float64)
    by_key = {"a": v, "x": v, "b": w, "y": w}
    store = {
        (0, "a"): "X", (2, "x"): "A",
        (0, "b"): "Y", (2, "y"): "B",
    }
    # Missing vector on "b" fails closed for the entire pair involving "b".
    filt_m, acc_m, stats_m = p128.filter_store_pair_gain(
        store, inv, [0], {"a": v, "x": v, "y": w}, {}
    )
    assert filt_m == {} and acc_m == [] and stats_m["missing_or_ambig_links"] == 1
    # Collision on "a" fails closed for the entire pair involving "a".
    filt_c, acc_c, stats_c = p128.filter_store_pair_gain(
        store, inv, [0], by_key, {"a": ["A", "a"]}
    )
    assert filt_c == {} and acc_c == [] and stats_c["missing_or_ambig_links"] == 1


def test_json_replay_against_j127_j126_and_gates() -> None:
    doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    j126 = json.loads(J126_JSON.read_text(encoding="utf-8"))
    j127 = json.loads(J127_JSON.read_text(encoding="utf-8"))
    refs = json.loads(OUT_JSON.with_name("ordered-reads.json").read_text(encoding="utf-8"))[
        "cases"
    ]["both_adaptive"]

    assert OUT_JSON.stat().st_size <= 1_000_000
    assert doc["experiment"] == "J128-pair-gain"
    assert doc["metrics"]["clean_mismatches_vs_j126"] == 0
    assert doc["config"]["selected_completed"] == 190
    assert len(doc["swaps"]) == 190
    assert len(doc["swap_filtered_cases"]) == 190
    assert len(doc["clean_filtered_cases"]) == 330

    # Paired comparison with J127 clean_filtered_cases.
    j126_cols = j126["clean_schema"]
    completed = [
        dict(zip(j126_cols, row))
        for row in j126["clean_cases"]
        if dict(zip(j126_cols, row))["answer"] is not None
    ]
    assert len(completed) == 190
    j127_cf = {int(row[1]): row for row in j127["clean_filtered_cases"]}
    j128_cf = {int(row[1]): row for row in doc["clean_filtered_cases"]}

    gained = lost = both_ret = both_lost = 0
    for rec in completed:
        ri = int(rec["req_idx"])
        ok_128 = j128_cf[ri][2] is not None
        ok_127 = j127_cf[ri][2] is not None
        if ok_128 and not ok_127:
            gained += 1
        elif ok_127 and not ok_128:
            lost += 1
        elif ok_128 and ok_127:
            both_ret += 1
        else:
            both_lost += 1

    vs = doc["metrics"]["vs_j127"]
    assert vs["gained"] == gained
    assert vs["lost"] == lost
    assert vs["both_retained"] == both_ret
    assert vs["both_lost"] == both_lost
    assert vs["j128_retained_of_190"] == both_ret + gained
    assert vs["j127_retained_of_190"] == both_ret + lost
    assert vs["net_delta"] == gained - lost

    # Verify all-transpositions totals.
    at = doc["metrics"]["all_transpositions"]
    assert at["total_swaps"] == 1687
    assert at["false_opportunities"] == 3374

    # Verify clean_filtered and swap_filtered costs & wrong facts against refs.
    for arm in ("clean_filtered", "swap_filtered"):
        rows = doc[arm + "_cases"]
        summary = doc["metrics"][arm]
        assert sum(r[12] for r in rows) == summary["total_physical_calls"]
        assert sum(r[7] for r in rows) == summary["total_wrong_facts"]
        assert sum(r[6] for r in rows) == summary["wrong_answers"]
        assert all(r[9] for r in rows)
        for row in rows:
            _, i, answer, stage, _facts = row[:5]
            assert row[0] == refs[i][0]
            bad = answer is not None and nav.key(answer) != nav.key(refs[i][18])
            assert row[6] == bad
            assert row[8] == bool((bad or row[7] > 0) and stage is None)

    assert doc["passed"] == all(doc["gates"].values())


def test_exhaustive_swaps_from_audit_cosines():
    from itertools import combinations

    doc = json.loads(OUT_JSON.read_text())
    j127 = json.loads(J127_JSON.read_text())
    links = json.loads(OUT_JSON.with_name("coherent-store.json").read_text())["clean_links"]
    evidence = json.loads(OUT_JSON.with_name("outer-agreement.json").read_text())
    a, b, c, d = evidence["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}

    def identity(act, x, y):
        if act in (b, d):
            act, x, y = inverse[act], y, x
        return f"{act}:{nav.key(x)}->{nav.key(y)}"

    truth = {identity(r["outer_veto_action"], *r["pair"]) for r in evidence["records"]
             if r["outer_veto_action"] is not None}
    assert truth == {identity(r["action"], *r["pair"]) for r in links}
    clean, changes = set(), {}
    false, lost = [], []
    for act in (a, c):
        pairs = sorted(tuple(map(nav.key, r["pair"])) for r in links if r["action"] == act)
        scores = np.asarray(doc["audit_cosines"][str(act)])
        n = len(pairs)
        assert scores.shape == (n, n) and np.isfinite(scores).all()

        def accepted(cols):
            m = scores[:, cols]
            diag = m.diagonal()
            wins = diag[:, None] + diag[None, :] > m + m.T
            np.fill_diagonal(wins, True)
            return {identity(act, pairs[i][0], pairs[cols[i]][1])
                    for i in np.flatnonzero(wins.all(axis=1))}

        base = accepted(np.arange(n))
        clean.update(base)
        for i, j in combinations(range(n), 2):
            cols = np.arange(n)
            cols[i], cols[j] = j, i
            dirty = accepted(cols)
            old = frozenset(identity(act, *pairs[k]) for k in (i, j))
            changes[old] = (base - dirty, dirty - base)
            false.append(len(dirty - truth))
            lost.append(len(base - old - dirty))
    assert sorted(clean) == doc["clean_accepted_link_ids"]
    stats = doc["metrics"]["all_transpositions"]
    assert len(changes) == stats["total_swaps"] == 1687
    assert sum(false) == stats["false_links_retained"]
    assert sum(map(bool, false)) == stats["swaps_with_false_retained"]
    assert sum(lost) == stats["total_unrelated_losses"]
    assert sum(map(bool, lost)) == stats["swaps_with_unrelated_losses"]
    for s, ref, row in zip(doc["swaps"], j127["swaps"], doc["swap_filtered_cases"], strict=True):
        assert all(s[k] == ref[k] for k in ("qid", "req_idx", "action", "x", "y", "u", "v"))
        old = frozenset(identity(s["action"], s[x], s[y]) for x, y in ("xy", "uv"))
        removed, added = changes[old]
        assert sorted(removed) == s["removed_ids"] and sorted(added) == s["added_ids"]
        assert row[1] == s["req_idx"]
        assert all(identity(*f) in (clean - removed) | added for f in row[4])
    for row in doc["clean_filtered_cases"] + doc["swap_filtered_cases"]:
        assert row[7] == sum(identity(*f) not in truth for f in row[4])
    assert doc["gates"]["zero_false_links_on_1687_swaps"] == (sum(false) == 0)
