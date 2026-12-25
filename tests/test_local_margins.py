"""Unit and independent replay tests for J136 local_margins (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import local_margins as lm
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]


def test_compute_state_cutoffs_order_independent() -> None:
    rows = []
    # State 0: 40 gaps with 4th smallest = 0.04; state 1: 0.14; state 2: 0.24
    for i in range(40, 0, -1):
        rows.append({"state_id": 2, "gap": round(0.20 + 0.01 * i, 6)})
        rows.append({"state_id": 0, "gap": round(0.01 * i, 6)})
        rows.append({"state_id": 1, "gap": round(0.10 + 0.01 * i, 6)})
    cutoffs = lm.compute_state_cutoffs(rows, rank=4)
    assert cutoffs == {0: 0.04, 1: 0.14, 2: 0.24}


def test_synthetic_ties_missing_exact_cutoff_group_and_reversal() -> None:
    state_by_key = {nav.key("w0"): 0, nav.key("w1"): 1, nav.key("w2"): 2}
    cutoffs = {0: 0.10, 1: 0.20, 2: 0.30}

    # Missing scores / gap
    assert lm.select_local_margin_choice(
        ("w0", "w1"), scores=None, gap=0.5, state_by_key=state_by_key, cutoffs=cutoffs,
    )["status"] == "missing_scores"
    assert lm.select_local_margin_choice(
        ("w0", "w1"), scores={"0": 0.9, "1": 0.2, "2": 0.1}, gap=None,
        state_by_key=state_by_key, cutoffs=cutoffs,
    )["status"] == "missing_scores"
    # Missing one of the 3 states
    assert lm.select_local_margin_choice(
        ("w0", "w1"), scores={"0": 0.9, "1": 0.2}, gap=0.7,
        state_by_key=state_by_key, cutoffs=cutoffs,
    )["status"] == "missing_scores"

    # Tie between top two
    assert lm.select_local_margin_choice(
        ("w0", "w1"), scores={"0": 0.5, "1": 0.5, "2": 0.1}, gap=0.0,
        state_by_key=state_by_key, cutoffs=cutoffs,
    )["status"] == "tie"

    # Exact cutoff must defer
    assert lm.select_local_margin_choice(
        ("w0", "w1"), scores={"0": 0.6, "1": 0.5, "2": 0.1}, gap=0.10,
        state_by_key=state_by_key, cutoffs=cutoffs,
    )["status"] == "below_cutoff"

    # Group-specific cutoff: gap 0.15 passes state 0 (0.10) but fails state 1 (0.20)
    r0 = lm.select_local_margin_choice(
        ("w0", "w1"), scores={"0": 0.6, "1": 0.45, "2": 0.1}, gap=0.15,
        state_by_key=state_by_key, cutoffs=cutoffs,
    )
    assert r0["status"] == "auto" and r0["selected_word"] == "w0"
    r1 = lm.select_local_margin_choice(
        ("w0", "w1"), scores={"0": 0.45, "1": 0.6, "2": 0.1}, gap=0.15,
        state_by_key=state_by_key, cutoffs=cutoffs,
    )
    assert r1["status"] == "below_cutoff" and r1["selected_word"] is None

    # Reversal spelling parity
    r0_rev = lm.select_local_margin_choice(
        ("w1", "w0"), scores={"0": 0.6, "1": 0.45, "2": 0.1}, gap=0.15,
        state_by_key=state_by_key, cutoffs=cutoffs,
    )
    assert r0["selected_word"] == r0_rev["selected_word"] == "w0"
    assert r0["selected_idx"] == 0 and r0_rev["selected_idx"] == 1


def test_oracle_tied_error_boundary() -> None:
    preds = [
        {"qid": 1, "zero_selected_idx": 0, "gap": 0.30},  # correct, above boundary
        {"qid": 2, "zero_selected_idx": 0, "gap": 0.20},  # correct, tied with wrong -> excluded
        {"qid": 3, "zero_selected_idx": 1, "gap": 0.20},  # wrong, sets boundary at 0.20
        {"qid": 4, "zero_selected_idx": None, "gap": 0.50},  # deferred (off-menu), ignored
    ]
    coop = {
        1: {"selected_idx": 0, "answer_correct": True},
        2: {"selected_idx": 0, "answer_correct": True},
        3: {"selected_idx": 0, "answer_correct": True},
        4: {"selected_idx": 0, "answer_correct": True},
    }
    nr = {
        1: {"answer_correct": False},
        2: {"answer_correct": False},
        3: {"answer_correct": False},
        4: {"answer_correct": False},
    }
    oracle = lm.compute_oracle_global_cutoff(preds, coop, nr)
    assert oracle["min_zero_wrong_cutoff"] == 0.20
    assert oracle["max_zero_wrong_automatic"] == 1
    assert oracle["max_zero_wrong_recoveries"] == 1
    assert oracle["correct_tied_at_boundary_excluded"] == 1
    assert oracle["wrong_above_zero_count"] == 1
    assert oracle["both_coverage_targets_possible"] is False


def test_independent_replay_local_margins_json() -> None:
    report_path = ROOT / "notes/results/local-margins.json"
    j135_path = ROOT / "notes/results/auto-choice.json"
    j133_path = ROOT / "notes/results/example-menu.json"

    raw = report_path.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < lm.MAX_JSON_BYTES
    assert "/home/" not in raw

    report = json.loads(raw)
    j135 = json.loads(j135_path.read_text(encoding="utf-8"))
    j133 = json.loads(j133_path.read_text(encoding="utf-8"))

    # Independently rebuild local state mapping and per-state 4th-smallest gaps.
    states = {nav.key(r["word"]): int(r["state_id"]) for r in j135["local_loo"]}
    gaps_by_state: dict[int, list[float]] = {0: [], 1: [], 2: []}
    for r in j135["local_loo"]:
        gaps_by_state[int(r["state_id"])].append(float(r["gap"]))
    cutoffs = {sid: sorted(vals)[3] for sid, vals in gaps_by_state.items()}
    assert report["state_cutoffs"] == {str(k): round(v, 8) for k, v in cutoffs.items()}

    # Independently load J133 scoring reference.
    schema = j133["record_schema"]
    idx = {n: i for i, n in enumerate(schema)}
    nr_by_qid = {
        int(r[idx["qid"]]): {n: r[i] for n, i in idx.items()}
        for r in j133["no_reply_cases"]
        if r[idx["callback_asked"]]
    }
    coop_by_qid = {
        int(r[idx["qid"]]): {n: r[i] for n, i in idx.items()}
        for r in j133["cooperative_menu_cases"]
    }
    recovered = {
        qid for qid, r in nr_by_qid.items()
        if not r["answer_correct"] and coop_by_qid[qid]["answer_correct"]
    }
    assert len(recovered) == 24

    preds = report["predictions"]
    assert len(preds) == len(j135["external_predictions"]) == 46

    def _pick(scores: dict[str, float], gap: float, menu: list[str], cutoff_map: dict[int, float]) -> int | None:
        ordered = sorted(scores.items(), key=lambda kv: (-float(kv[1]), int(kv[0])))
        if ordered[0][1] == ordered[1][1]:
            return None
        winner = int(ordered[0][0])
        if not (float(gap) > cutoff_map[winner]):
            return None
        offered = [states[nav.key(w)] for w in menu]
        matches = [i for i, sid in enumerate(offered) if sid == winner]
        return matches[0] if len(matches) == 1 else None

    zero_map = {0: 0.0, 1: 0.0, 2: 0.0}
    for p, src in zip(preds, j135["external_predictions"], strict=True):
        assert p["qid"] == src["qid"]
        assert p["exemplar"] == src["exemplar"]
        assert p["menu"] == src["menu"]
        assert p["gap"] == src["gap"]
        assert p["winner_state"] == int(max(src["scores"], key=src["scores"].get))
        assert p["cutoff"] == cutoffs[p["winner_state"]]
        expected = _pick(src["scores"], src["gap"], src["menu"], cutoffs)
        expected_rev = _pick(src["scores"], src["gap"], [src["menu"][1], src["menu"][0]], cutoffs)
        expected_zero = _pick(src["scores"], src["gap"], src["menu"], zero_map)
        assert p["selected_idx"] == expected
        assert p["selected_word"] == (None if expected is None else src["menu"][expected])
        assert p["reversed_word"] == (None if expected_rev is None else [src["menu"][1], src["menu"][0]][expected_rev])
        assert p["zero_selected_idx"] == expected_zero

    # Independent counts for primary and J135 zero control.
    for arm, field in (("primary", "selected_idx"), ("control_j135_zero_threshold", "zero_selected_idx")):
        chosen = [p for p in preds if p[field] is not None]
        hits = [p for p in chosen if p[field] == coop_by_qid[p["qid"]]["selected_idx"]]
        assert report["metrics"][arm] == {
            "total": 46,
            "automatic": len(chosen),
            "deferred": 46 - len(chosen),
            "correct": len(hits),
            "wrong": len(chosen) - len(hits),
            "recoveries_total": len(recovered),
            "recoveries_covered_correctly": sum(p["qid"] in recovered for p in hits),
        }

    # Independent oracle check.
    wrong_gaps = [
        float(p["gap"]) for p in preds
        if p["zero_selected_idx"] is not None
        and p["zero_selected_idx"] != coop_by_qid[p["qid"]]["selected_idx"]
    ]
    min_c = max([0.0] + wrong_gaps)
    kept = [
        p for p in preds
        if p["zero_selected_idx"] is not None
        and p["zero_selected_idx"] == coop_by_qid[p["qid"]]["selected_idx"]
        and float(p["gap"]) > min_c
    ]
    assert report["post_hoc_oracle"]["min_zero_wrong_cutoff"] == round(min_c, 8)
    assert report["post_hoc_oracle"]["max_zero_wrong_automatic"] == len(kept)
    assert report["post_hoc_oracle"]["max_zero_wrong_recoveries"] == sum(p["qid"] in recovered for p in kept)

    # Gates.
    pm = report["metrics"]["primary"]
    exemplars = {nav.key(p["exemplar"]) for p in preds}
    assert len(exemplars) == 30
    assert not exemplars.intersection(states)
    gates = report["gates"]
    assert gates["automatic_ge_23"] == (pm["automatic"] >= 23)
    assert gates["recoveries_covered_ge_12"] == (pm["recoveries_covered_correctly"] >= 12)
    assert gates["zero_wrong_choices"] == (pm["wrong"] == 0)
    assert gates["exact_reversed_spelling_parity"] == (report["metrics"]["reversal_parity"] == 46)
    assert gates["no_local_external_exemplar_overlap"] is True
    assert report["passed"] == all(gates.values())

    assert set(nr_by_qid) == {p["qid"] for p in preds}
    for arm, field in (("primary", "selected_idx"), ("zero", "zero_selected_idx")):
        for state in cutoffs:
            rows = [p for p in preds if p["winner_state"] == state]
            chosen = [p for p in rows if p[field] is not None]
            good = sum(p[field] == coop_by_qid[p["qid"]]["selected_idx"] for p in chosen)
            assert report["metrics"]["per_state_" + arm][str(state)] == dict(
                automatic=len(chosen), deferred=len(rows)-len(chosen),
                correct=good, wrong=len(chosen)-good)
    chosen = [p for p in preds if p["selected_idx"] is not None]
    names = {nav.key(p["exemplar"]) for p in chosen}
    wrong = {nav.key(p["exemplar"]) for p in chosen
             if p["selected_idx"] != coop_by_qid[p["qid"]]["selected_idx"]}
    assert report["exemplar_stats"]["primary_safety"] == dict(
        distinct_exemplars=len(exemplars), chosen_exemplars=len(names),
        all_correct_exemplars=len(names-wrong), any_wrong_exemplars=len(wrong),
        deferred_only_exemplars=len(exemplars-names))
    oracle = report["post_hoc_oracle"]
    assert oracle["wrong_above_zero_count"] == len(wrong_gaps)
    assert oracle["correct_tied_at_boundary_excluded"] == sum(
        p["gap"] == min_c and p["zero_selected_idx"] == coop_by_qid[p["qid"]]["selected_idx"]
        for p in preds)
    assert oracle["both_coverage_targets_possible"] == (
        len(kept) >= 23 and sum(p["qid"] in recovered for p in kept) >= 12)
