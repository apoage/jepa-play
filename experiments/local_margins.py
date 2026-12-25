"""Can a local confidence floor prevent unsafe choices? (J136).

R5 selective automatic choice, round two after J135.
CPU replay only using frozen 8-decimal scores from J135 ``auto-choice.json``
and cooperative reference indices from J133 ``example-menu.json`` (scoring only).

Predeclared policy:
- For each inferred local state, take the 4th smallest saved J135 ``gap``
  among its 40 local leave-one-out cases (nearest-rank 10th percentile:
  ``ceil(0.10 * 40) = 4``, 0-based index 3).
- For an external callback, determine the winner solely from the saved
  3-centroid ``scores`` (must be finite, non-empty 3-state dict with a unique
  global best; ties/missing/invalid defer).
- Check that the winning state is uniquely represented by one of the two
  menu words via the J135 local word -> state mapping.
- Require saved ``gap`` strictly greater (``>``) than the winner group's
  cutoff. Exact ties at the cutoff defer.
- No J135 ``selected``/``status`` fields, qids, source, gold, labels, score
  summaries, or previous outcomes enter the policy.

All primary, reversed-menu, and control choices are frozen before scoring
against J133 ``cooperative_menu_cases``.

Post-hoc diagnostic (ONLY after scoring):
- Oracle maximum zero-wrong coverage for ANY single strict global gap cutoff
  ``>= 0`` on this fixture, retaining the same winner and menu rules,
  including tied error boundaries. Never fed back into the primary policy.

CLI:
  JAX_PLATFORMS=cpu .venv/bin/python -m experiments.local_margins
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
J135_JSON_PATH = ROOT / "notes/results/auto-choice.json"
J133_JSON_PATH = ROOT / "notes/results/example-menu.json"
OUT_JSON_PATH = ROOT / "notes/results/local-margins.json"
OUT_MD_PATH = ROOT / "notes/results/local-margins.md"
MAX_JSON_BYTES = 100_000

MIN_AUTOMATIC = 23
MIN_RECOVERIES_COVERED = 12
LOCAL_RANK_10PCT = 4  # 4th smallest out of 40 (1-indexed), nearest rank 10th percentile


def compute_state_cutoffs(
    local_loo_rows: list[dict[str, Any]],
    rank: int = LOCAL_RANK_10PCT,
) -> dict[int, float]:
    """Compute per-state gap cutoff as the ``rank``-th smallest saved gap.

    Uses only ``state_id`` and ``gap`` from local LOO rows.
    """
    gaps_by_state: dict[int, list[float]] = {}
    for row in local_loo_rows:
        sid = int(row["state_id"])
        gap = row.get("gap")
        if gap is None or not math.isfinite(float(gap)):
            continue
        gaps_by_state.setdefault(sid, []).append(float(gap))

    cutoffs: dict[int, float] = {}
    for sid in sorted(gaps_by_state):
        vals = sorted(gaps_by_state[sid])
        if len(vals) < rank:
            raise ValueError(f"State {sid} has only {len(vals)} gaps, need at least {rank}")
        cutoffs[sid] = vals[rank - 1]
    return cutoffs


def select_local_margin_choice(
    menu: tuple[str, str],
    *,
    scores: dict[str, float] | None,
    gap: float | None,
    state_by_key: dict[str, int],
    cutoffs: dict[int, float],
    expected_states: frozenset[int] = frozenset({0, 1, 2}),
) -> dict[str, Any]:
    """Pure policy: only sees menu spellings, saved 3-state scores/gap, local states, and cutoffs."""
    if scores is None or gap is None or not isinstance(scores, dict):
        return {"selected_idx": None, "selected_word": None, "status": "missing_scores", "winner_state": None, "cutoff": None}
    if not math.isfinite(float(gap)):
        return {"selected_idx": None, "selected_word": None, "status": "missing_scores", "winner_state": None, "cutoff": None}

    parsed_scores: dict[int, float] = {}
    for k, v in scores.items():
        if v is None or not math.isfinite(float(v)):
            return {"selected_idx": None, "selected_word": None, "status": "missing_scores", "winner_state": None, "cutoff": None}
        parsed_scores[int(k)] = float(v)

    if frozenset(parsed_scores.keys()) != expected_states:
        return {"selected_idx": None, "selected_word": None, "status": "missing_scores", "winner_state": None, "cutoff": None}

    ordered = sorted(parsed_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top_sid, top_score = ordered[0]
    _second_sid, second_score = ordered[1]
    if top_score == second_score:
        return {"selected_idx": None, "selected_word": None, "status": "tie", "winner_state": None, "cutoff": None}

    if top_sid not in cutoffs:
        return {"selected_idx": None, "selected_word": None, "status": "missing_cutoff", "winner_state": int(top_sid), "cutoff": None}

    cutoff = float(cutoffs[top_sid])
    if not (float(gap) > cutoff):
        return {"selected_idx": None, "selected_word": None, "status": "below_cutoff", "winner_state": int(top_sid), "cutoff": cutoff}

    menu_states: list[int | None] = []
    for word in menu:
        mk = nav.key(word)
        if mk not in state_by_key:
            menu_states.append(None)
        else:
            menu_states.append(int(state_by_key[mk]))

    matches = [i for i, sid in enumerate(menu_states) if sid == top_sid]
    if len(matches) != 1:
        status = "off_menu" if len(matches) == 0 else "ambiguous_menu"
        return {"selected_idx": None, "selected_word": None, "status": status, "winner_state": int(top_sid), "cutoff": cutoff}

    idx = matches[0]
    return {
        "selected_idx": idx,
        "selected_word": menu[idx],
        "status": "auto",
        "winner_state": int(top_sid),
        "cutoff": cutoff,
    }


def score_predictions(
    predictions: list[dict[str, Any]],
    sel_field: str,
    coop_by_qid: dict[int, dict[str, Any]],
    nr_by_qid: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Score frozen predictions against J133 cooperative reference."""
    auto_count = 0
    defer_count = 0
    correct_count = 0
    wrong_count = 0
    recoveries_total = 0
    recoveries_covered = 0

    for pred in predictions:
        qid = int(pred["qid"])
        coop = coop_by_qid[qid]
        nr = nr_by_qid[qid]
        is_recovery = bool(coop["answer_correct"]) and not bool(nr["answer_correct"])
        if is_recovery:
            recoveries_total += 1
        sel = pred[sel_field]
        if sel is None:
            defer_count += 1
        else:
            auto_count += 1
            if sel == coop["selected_idx"]:
                correct_count += 1
                if is_recovery:
                    recoveries_covered += 1
            else:
                wrong_count += 1

    return {
        "total": len(predictions),
        "automatic": auto_count,
        "deferred": defer_count,
        "correct": correct_count,
        "wrong": wrong_count,
        "recoveries_total": recoveries_total,
        "recoveries_covered_correctly": recoveries_covered,
    }


def compute_per_state_counts(
    predictions: list[dict[str, Any]],
    sel_field: str,
    coop_by_qid: dict[int, dict[str, Any]],
    local_states: list[int],
) -> dict[str, dict[str, int]]:
    """Per-winner-state automatic/deferred/correct/wrong counts."""
    counts: dict[str, dict[str, int]] = {
        str(sid): {"automatic": 0, "deferred": 0, "correct": 0, "wrong": 0}
        for sid in sorted(local_states)
    }
    for pred in predictions:
        ws = pred.get("winner_state")
        if ws is None:
            continue
        bucket = counts[str(int(ws))]
        sel = pred[sel_field]
        if sel is None:
            bucket["deferred"] += 1
        else:
            bucket["automatic"] += 1
            if sel == coop_by_qid[int(pred["qid"])]["selected_idx"]:
                bucket["correct"] += 1
            else:
                bucket["wrong"] += 1
    return counts


def compute_distinct_exemplar_safety(
    predictions: list[dict[str, Any]],
    sel_field: str,
    coop_by_qid: dict[int, dict[str, Any]],
) -> dict[str, int]:
    """Summarize distinct exemplars: chosen, all-correct, any-wrong, deferred-only."""
    by_ex: dict[str, list[bool]] = {}
    for pred in predictions:
        ex_key = nav.key(pred["exemplar"])
        by_ex.setdefault(ex_key, [])
        sel = pred[sel_field]
        if sel is not None:
            by_ex[ex_key].append(sel == coop_by_qid[int(pred["qid"])]["selected_idx"])

    chosen = 0
    all_correct = 0
    any_wrong = 0
    deferred_only = 0
    for outcomes in by_ex.values():
        if not outcomes:
            deferred_only += 1
        else:
            chosen += 1
            if all(outcomes):
                all_correct += 1
            else:
                any_wrong += 1

    return {
        "distinct_exemplars": len(by_ex),
        "chosen_exemplars": chosen,
        "all_correct_exemplars": all_correct,
        "any_wrong_exemplars": any_wrong,
        "deferred_only_exemplars": deferred_only,
    }


def compute_oracle_global_cutoff(
    predictions: list[dict[str, Any]],
    coop_by_qid: dict[int, dict[str, Any]],
    nr_by_qid: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Post-hoc diagnostic: max zero-wrong coverage for any strict global gap cutoff >= 0.

    Retains the exact same winner and menu rules (evaluated with zero cutoff).
    If any eligible choice is wrong, any strict cutoff ``c`` with zero wrong
    must satisfy ``c >= max_wrong_gap`` (so a correct choice tied at
    ``gap == max_wrong_gap`` is excluded).
    """
    wrong_gaps: list[float] = []
    eligible_correct: list[dict[str, Any]] = []
    for pred in predictions:
        if pred["zero_selected_idx"] is None:
            continue
        qid = int(pred["qid"])
        coop = coop_by_qid[qid]
        nr = nr_by_qid[qid]
        is_recovery = bool(coop["answer_correct"]) and not bool(nr["answer_correct"])
        gap = float(pred["gap"])
        if pred["zero_selected_idx"] == coop["selected_idx"]:
            eligible_correct.append({"qid": qid, "gap": gap, "is_recovery": is_recovery})
        else:
            wrong_gaps.append(gap)

    min_cutoff = max([0.0] + wrong_gaps)
    kept = [r for r in eligible_correct if r["gap"] > min_cutoff]
    tied_at_boundary = sum(1 for r in eligible_correct if r["gap"] == min_cutoff)
    recoveries_covered = sum(1 for r in kept if r["is_recovery"])
    both_targets_possible = (
        len(kept) >= MIN_AUTOMATIC and recoveries_covered >= MIN_RECOVERIES_COVERED
    )
    return {
        "min_zero_wrong_cutoff": round(min_cutoff, 8),
        "max_zero_wrong_automatic": len(kept),
        "max_zero_wrong_recoveries": recoveries_covered,
        "correct_tied_at_boundary_excluded": tied_at_boundary,
        "wrong_above_zero_count": len(wrong_gaps),
        "both_coverage_targets_possible": both_targets_possible,
    }


def run_local_margins(
    j135_path: Path = J135_JSON_PATH,
    j133_path: Path = J133_JSON_PATH,
) -> dict[str, Any]:
    j135 = json.loads(j135_path.read_text(encoding="utf-8"))
    j133 = json.loads(j133_path.read_text(encoding="utf-8"))

    # Build local word -> state_id map and per-state cutoffs from J135 local_loo.
    local_loo = j135["local_loo"]
    state_by_key: dict[str, int] = {}
    local_keys: set[str] = set()
    for row in local_loo:
        k = nav.key(row["word"])
        local_keys.add(k)
        state_by_key[k] = int(row["state_id"])

    cutoffs = compute_state_cutoffs(local_loo, rank=LOCAL_RANK_10PCT)
    local_states = sorted(cutoffs.keys())
    zero_cutoffs = {sid: 0.0 for sid in local_states}

    # Build minimal external inputs WITHOUT J135 selected/status fields, qids in policy,
    # source, gold, labels, score summaries, or previous outcomes.
    ext_rows = j135["external_predictions"]
    frozen_predictions: list[dict[str, Any]] = []
    reversal_matches = 0
    exemplar_keys: list[str] = []

    for row in ext_rows:
        exemplar = str(row["exemplar"])
        menu = (str(row["menu"][0]), str(row["menu"][1]))
        scores = row["scores"]
        gap = row["gap"]
        exemplar_keys.append(nav.key(exemplar))

        res = select_local_margin_choice(
            menu,
            scores=scores,
            gap=gap,
            state_by_key=state_by_key,
            cutoffs=cutoffs,
        )
        rev_res = select_local_margin_choice(
            (menu[1], menu[0]),
            scores=scores,
            gap=gap,
            state_by_key=state_by_key,
            cutoffs=cutoffs,
        )
        if res["selected_word"] == rev_res["selected_word"]:
            reversal_matches += 1

        zero_res = select_local_margin_choice(
            menu,
            scores=scores,
            gap=gap,
            state_by_key=state_by_key,
            cutoffs=zero_cutoffs,
        )

        frozen_predictions.append({
            "qid": int(row["qid"]),
            "exemplar": exemplar,
            "menu": list(menu),
            "winner_state": res["winner_state"],
            "gap": gap,
            "cutoff": res["cutoff"],
            "selected_idx": res["selected_idx"],
            "selected_word": res["selected_word"],
            "status": res["status"],
            "reversed_word": rev_res["selected_word"],
            "zero_selected_idx": zero_res["selected_idx"],
            "zero_selected_word": zero_res["selected_word"],
            "zero_status": zero_res["status"],
        })

    # Post-hoc scoring against J133 cooperative_menu_cases.
    schema = j133["record_schema"]
    idx_map = {name: i for i, name in enumerate(schema)}

    def _row_to_dict(r: list[Any]) -> dict[str, Any]:
        return {name: r[i] for name, i in idx_map.items()}

    nr_by_qid = {
        int(r[idx_map["qid"]]): _row_to_dict(r)
        for r in j133["no_reply_cases"]
        if r[idx_map["callback_asked"]]
    }
    coop_by_qid = {
        int(r[idx_map["qid"]]): _row_to_dict(r)
        for r in j133["cooperative_menu_cases"]
    }

    primary_metrics = score_predictions(frozen_predictions, "selected_idx", coop_by_qid, nr_by_qid)
    zero_metrics = score_predictions(frozen_predictions, "zero_selected_idx", coop_by_qid, nr_by_qid)
    per_state_primary = compute_per_state_counts(frozen_predictions, "selected_idx", coop_by_qid, local_states)
    per_state_zero = compute_per_state_counts(frozen_predictions, "zero_selected_idx", coop_by_qid, local_states)
    exemplar_safety = compute_distinct_exemplar_safety(frozen_predictions, "selected_idx", coop_by_qid)
    oracle = compute_oracle_global_cutoff(frozen_predictions, coop_by_qid, nr_by_qid)

    overlap = sorted(local_keys.intersection(exemplar_keys))
    unique_exemplars = len(set(exemplar_keys))

    gates = {
        "automatic_ge_23": primary_metrics["automatic"] >= MIN_AUTOMATIC,
        "recoveries_covered_ge_12": primary_metrics["recoveries_covered_correctly"] >= MIN_RECOVERIES_COVERED,
        "zero_wrong_choices": primary_metrics["wrong"] == 0,
        "exact_reversed_spelling_parity": reversal_matches == len(frozen_predictions),
        "no_local_external_exemplar_overlap": len(overlap) == 0,
    }
    passed = all(gates.values())

    return {
        "experiment": "J136-local-margins",
        "config": {
            "source_experiment": "J135-auto-choice",
            "j91_seeds": [23, 25, 31],
            "j133_shuffle_seed": 96,
            "cutoff_rule": "4th smallest saved J135 LOO gap per inferred state (nearest-rank 10th percentile of 40)",
            "decision_rule": "unique global best of 3 saved scores, uniquely represented in menu, saved gap > winner group cutoff",
            "local_states": local_states,
        },
        "state_cutoffs": {str(sid): round(val, 8) for sid, val in sorted(cutoffs.items())},
        "exemplar_stats": {
            "total_callbacks": len(frozen_predictions),
            "distinct_exemplars": unique_exemplars,
            "repeated_requests": len(frozen_predictions) - unique_exemplars,
            "local_external_overlap": overlap,
            "primary_safety": exemplar_safety,
        },
        "metrics": {
            "primary": primary_metrics,
            "control_j135_zero_threshold": zero_metrics,
            "per_state_primary": per_state_primary,
            "per_state_zero": per_state_zero,
            "reversal_parity": reversal_matches,
        },
        "post_hoc_oracle": oracle,
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Fixed development fixture (46 J133 logged callbacks, 30 distinct exemplars, 16 repeated).",
            "Cached 8-decimal rounded scores from J135 (J91 seeds 23/25/31, J133 shuffle 96).",
            "No live model execution, no training, and no generalization claims.",
            "Post-hoc oracle diagnostic is for analysis only and never fed back into the primary policy.",
        ],
        "predictions": frozen_predictions,
    }


def render_markdown(report: dict[str, Any]) -> str:
    m = report["metrics"]
    p = m["primary"]
    z = m["control_j135_zero_threshold"]
    o = report["post_hoc_oracle"]
    es = report["exemplar_stats"]
    ps = es["primary_safety"]

    lines = [
        "# J136 Local Margins Diagnostic",
        "",
        f"- **Passed:** `{report['passed']}`",
        f"- **Per-state cutoffs (4th smallest LOO gap of 40):** "
        + ", ".join(f"state `{k}` = `{v:.8f}`" for k, v in report["state_cutoffs"].items()),
        f"- **Distinct exemplars:** {es['distinct_exemplars']} / {es['total_callbacks']} callbacks ({es['repeated_requests']} repeated)",
        f"- **Distinct exemplar safety (primary):** {ps['chosen_exemplars']} chosen, "
        f"{ps['all_correct_exemplars']} all-correct, {ps['any_wrong_exemplars']} any-wrong, "
        f"{ps['deferred_only_exemplars']} deferred-only",
        f"- **Reversal spelling parity:** {m['reversal_parity']}/{p['total']}",
        f"- **Local/external overlap:** {len(es['local_external_overlap'])}",
        "",
        "## Results (46 J133 callbacks)",
        "",
        "| Policy | Automatic | Deferred | Correct | Wrong | Recoveries covered |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Primary (per-state 10th pct gap) | {p['automatic']} | {p['deferred']} | {p['correct']} | {p['wrong']} | {p['recoveries_covered_correctly']}/{p['recoveries_total']} |",
        f"| Control: J135 zero threshold | {z['automatic']} | {z['deferred']} | {z['correct']} | {z['wrong']} | {z['recoveries_covered_correctly']}/{z['recoveries_total']} |",
        "",
        "## Per-State Counts (Primary)",
        "",
        "| State | Cutoff | Automatic | Deferred | Correct | Wrong |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sid in sorted(report["state_cutoffs"], key=int):
        b = m["per_state_primary"][sid]
        lines.append(
            f"| {sid} | {report['state_cutoffs'][sid]:.8f} | {b['automatic']} | {b['deferred']} | {b['correct']} | {b['wrong']} |"
        )

    lines.extend([
        "",
        "## Post-Hoc Oracle Diagnostic (NOT used in primary policy)",
        "",
        f"- **Minimum strict global cutoff for zero wrong:** `{o['min_zero_wrong_cutoff']:.8f}`",
        f"- **Max zero-wrong automatic coverage:** {o['max_zero_wrong_automatic']}/46",
        f"- **Max zero-wrong recoveries covered:** {o['max_zero_wrong_recoveries']}/24",
        f"- **Correct choices tied at boundary (excluded):** {o['correct_tied_at_boundary_excluded']}",
        f"- **Both coverage targets (>=23/46 and >=12/24) possible:** `{o['both_coverage_targets_possible']}`",
        "",
        "## Gates",
        "",
    ])
    for k, v in report["gates"].items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend(["", "## Limitations", ""])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    report = run_local_margins()
    json_text = json.dumps(report, indent=2)
    json_bytes = len(json_text.encode("utf-8"))
    if json_bytes >= MAX_JSON_BYTES:
        raise RuntimeError(f"JSON output too large: {json_bytes} >= {MAX_JSON_BYTES}")
    OUT_JSON_PATH.write_text(json_text, encoding="utf-8")
    OUT_MD_PATH.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({
        "passed": report["passed"],
        "state_cutoffs": report["state_cutoffs"],
        "metrics": report["metrics"]["primary"],
        "control_j135_zero_threshold": report["metrics"]["control_j135_zero_threshold"],
        "post_hoc_oracle": report["post_hoc_oracle"],
        "gates": report["gates"],
        "json_bytes": json_bytes,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
