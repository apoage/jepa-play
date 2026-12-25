"""Unit and independent replay tests for J135 auto_choice (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import auto_choice as ac
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]


def _unit(v: list[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    return a / np.linalg.norm(a)


def test_leave_one_out_threshold_and_missing_ambiguous() -> None:
    by_key = {
        nav.key("a1"): _unit([1.0, 0.0, 0.0]),
        nav.key("a2"): _unit([0.9, 0.1, 0.0]),
        nav.key("b1"): _unit([0.0, 1.0, 0.0]),
        nav.key("b2"): _unit([0.95, 0.05, 0.0]),  # misclassified toward state 0
    }
    collisions = {nav.key("amb"): ["amb", "Amb"]}
    records = [
        {"word": "a1", "key": nav.key("a1"), "state_id": 0},
        {"word": "a2", "key": nav.key("a2"), "state_id": 0},
        {"word": "b1", "key": nav.key("b1"), "state_id": 1},
        {"word": "b2", "key": nav.key("b2"), "state_id": 1},
        {"word": "miss", "key": nav.key("miss"), "state_id": 0},
        {"word": "amb", "key": nav.key("amb"), "state_id": 1},
    ]
    rows, threshold, summary = ac.leave_one_out_local(records, by_key, collisions)
    assert len(rows) == 6
    assert summary["missing"] == 1
    assert summary["ambiguous"] == 1
    assert summary["wrong"] >= 1
    assert threshold > 0.0
    assert threshold == summary["max_error_gap"]


def test_strict_threshold_tie_missing_off_menu_and_reversal() -> None:
    centroids = {
        0: _unit([1.0, 0.0, 0.0]),
        1: _unit([0.0, 1.0, 0.0]),
        2: _unit([0.0, 0.0, 1.0]),
    }
    state_by_key = {nav.key("w0"): 0, nav.key("w1"): 1, nav.key("w2"): 2}
    by_key = {
        nav.key("exact_tie"): _unit([1.0, 1.0, 0.0]),
        nav.key("near0"): _unit([0.8, 0.6, 0.0]),  # gap = 0.2
        nav.key("near2"): _unit([0.0, 0.0, 1.0]),
    }
    collisions = {nav.key("dup"): ["dup", "Dup"]}

    # Missing
    assert ac.select_auto_choice(
        "nope", ("w0", "w1"), by_key=by_key, collisions=collisions,
        centroids=centroids, state_by_key=state_by_key, threshold=0.0,
    )["status"] == "missing_exemplar"

    # Ambiguous
    assert ac.select_auto_choice(
        "dup", ("w0", "w1"), by_key=by_key, collisions=collisions,
        centroids=centroids, state_by_key=state_by_key, threshold=0.0,
    )["status"] == "ambiguous_exemplar"

    # Tie
    assert ac.select_auto_choice(
        "exact_tie", ("w0", "w1"), by_key=by_key, collisions=collisions,
        centroids=centroids, state_by_key=state_by_key, threshold=0.0,
    )["status"] == "tie"

    # Strict threshold: gap == threshold must defer
    _scores, _winner, exact_gap, _tied = ac.score_vector(by_key[nav.key("near0")], centroids)
    assert ac.select_auto_choice(
        "near0", ("w0", "w1"), by_key=by_key, collisions=collisions,
        centroids=centroids, state_by_key=state_by_key, threshold=exact_gap,
    )["status"] == "below_threshold"

    # Off-menu winner (state 2 wins, menu is w0/w1)
    assert ac.select_auto_choice(
        "near2", ("w0", "w1"), by_key=by_key, collisions=collisions,
        centroids=centroids, state_by_key=state_by_key, threshold=0.0,
    )["status"] == "off_menu"

    # Reversal equivariance by spelling
    r1 = ac.select_auto_choice(
        "near0", ("w0", "w1"), by_key=by_key, collisions=collisions,
        centroids=centroids, state_by_key=state_by_key, threshold=0.0,
    )
    r2 = ac.select_auto_choice(
        "near0", ("w1", "w0"), by_key=by_key, collisions=collisions,
        centroids=centroids, state_by_key=state_by_key, threshold=0.0,
    )
    assert r1["selected_word"] == "w0"
    assert r2["selected_word"] == "w0"
    assert r1["selected_idx"] == 0
    assert r2["selected_idx"] == 1


def test_replay_auto_choice_json_against_j133_and_j107() -> None:
    report_path = ROOT / "notes/results/auto-choice.json"
    j133_path = ROOT / "notes/results/example-menu.json"
    j107_path = ROOT / "notes/results/blind-goals.json"
    raw = report_path.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < ac.MAX_JSON_BYTES
    assert "/home/" not in raw

    report = json.loads(raw)
    j133 = json.loads(j133_path.read_text(encoding="utf-8"))
    j107 = json.loads(j107_path.read_text(encoding="utf-8"))

    schema = j133["record_schema"]
    idx = {n: i for i, n in enumerate(schema)}
    nr_cb = [r for r in j133["no_reply_cases"] if r[idx["callback_asked"]]]
    coop_by_qid = {int(r[idx["qid"]]): {n: r[i] for n, i in idx.items()} for r in j133["cooperative_menu_cases"]}
    nr_by_qid = {int(r[idx["qid"]]): {n: r[i] for n, i in idx.items()} for r in nr_cb}

    j107_idx = {n: i for i, n in enumerate(j107["case_schema"])}
    ex_by_qid = {int(r[j107_idx["qid"]]): str(r[j107_idx["exemplar"]]) for r in j107["cases"]["primary_clean"]}

    preds = report["external_predictions"]
    assert len(preds) == 46
    assert len(nr_cb) == 46

    for p, nr_row in zip(preds, nr_cb, strict=True):
        assert int(p["qid"]) == int(nr_row[idx["qid"]])
        assert p["exemplar"] == ex_by_qid[int(p["qid"])]
        assert p["menu"] == list(nr_row[idx["menu"]])
        assert p["selected_word"] == p["reversed_word"]
    local = json.loads((ROOT / "notes/results/blind-reads.json").read_text())
    states = {nav.key(r[19]): r[23] for r in local["cases"]["primary_clean"][:240]}
    assert len(states) == len(report["local_loo"]) == 120
    assert {nav.key(r["word"]): r["state_id"] for r in report["local_loo"]} == states

    def rank(row):
        scores = row["scores"]
        assert set(scores) == {"0", "1", "2"}
        first, second, _ = sorted(scores, key=scores.get, reverse=True)
        assert abs(row["gap"] - (scores[first] - scores[second])) < 2e-8
        return int(first)

    errors = []
    for row in report["local_loo"]:
        assert rank(row) == row["pred_state"]
        assert row["correct"] == (row["state_id"] == row["pred_state"])
        if not row["correct"]:
            errors.append(row["gap"])
    threshold = max([0.0] + errors)
    assert report["local_summary"]["threshold"] == threshold
    assert report["local_summary"]["wrong"] == len(errors)
    exemplars = {nav.key(p["exemplar"]) for p in preds}
    assert len(exemplars) == report["exemplar_stats"]["distinct_exemplars"]
    assert report["exemplar_stats"]["repeated_requests"] == 46 - len(exemplars)
    assert not exemplars.intersection(states)
    assert report["gates"]["no_local_external_exemplar_overlap"]
    for p in preds:
        winner = rank(p)
        assert winner == p["winner_state"]
        offered = [states[nav.key(w)] for w in p["menu"]]
        chosen = offered.index(winner) if winner in offered and p["gap"] > threshold else None
        assert p["selected_idx"] == chosen
        assert p["selected_word"] == (None if chosen is None else p["menu"][chosen])
        assert p["always_first_idx"] == 0
        assert p["ungated_best_of_two_idx"] == max(range(2), key=lambda i: p["scores"][str(offered[i])])

    for arm, field in (("primary", "selected_idx"), ("control_always_first", "always_first_idx"),
                       ("control_ungated_best_of_two", "ungated_best_of_two_idx")):
        selected = [p for p in preds if p[field] is not None]
        hits = [p for p in selected if p[field] == coop_by_qid[p["qid"]]["selected_idx"]]
        recovered = {qid for qid, r in nr_by_qid.items()
                     if not r["answer_correct"] and coop_by_qid[qid]["answer_correct"]}
        assert report["metrics"][arm] == dict(
            total=46, automatic=len(selected), deferred=46-len(selected), correct=len(hits),
            wrong=len(selected)-len(hits), recoveries_total=len(recovered),
            recoveries_covered_correctly=sum(p["qid"] in recovered for p in hits))
    replayed = report["metrics"]["primary"]

    gates = report["gates"]
    assert gates["automatic_ge_23"] == (replayed["automatic"] >= 23)
    assert gates["recoveries_covered_ge_12"] == (replayed["recoveries_covered_correctly"] >= 12)
    assert gates["zero_wrong_choices"] == (replayed["wrong"] == 0)
    assert gates["exact_reversed_spelling_parity"] == (report["metrics"]["reversal_parity"] == 46)
    assert report["passed"] == all(gates.values())
