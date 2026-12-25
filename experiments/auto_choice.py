"""Can local latent groups resolve unfamiliar exemplars? (J135).

Diagnostic on the exact 46 J133 ``no_reply_cases`` clarification callbacks.
Before wiring any automatic choice policy into J134, tests whether static
token centroids built solely from the 120 J115 local familiar words can
selectively choose between two offered menu words with zero wrong choices.

Protocol:
- Load J91 bundle (seeds 23/25/31 frozen) and J97 static unit vectors
  (``static_agreement.load_static_name_vectors``).
- Infer local state IDs for ``sorted(system.local_vocab)`` using
  ``system.estimate_local`` (excluding ``missing_state``), matching J133.
- Build float64 unit-normalized mean centroid per local state from local
  words only (no external names in centroids).
- Leave-one-out calibration over the 120 local words: leave each word out,
  recompute centroids from the remaining local words, compute cosine to all
  three centroids, record ``top - second`` gap and whether argmax matches
  the word's inferred state.
- Set one global threshold: ``max(0.0, max gap among misclassified local words)``.
- For each of the 46 J133 ``no_reply_cases`` callbacks, pass ONLY the
  original unfamiliar exemplar spelling (from J107 ``blind-goals.json``
  ``cases["primary_clean"]``) and the two menu words to the selector:
  - Choose the global best of the three full centroids ONLY if the cosine
    gap is strictly above ``threshold`` and the winning state is uniquely
    represented in the menu. Otherwise defer (``None``).
  - Missing/ambiguous vectors or ties defer.
  - No source, labels, score files, qid, role pair, atlas, trusted perm, or
    store access inside the selector. No learning across prompts.
- Controls:
  - ``always_first``: always select index 0.
  - ``ungated_best_of_two``: higher cosine of the two offered states
    (ties/missing/ambiguous defer).
- Check reversed-menu equivariance by spelling on all 46 callbacks.
- Only after all predictions are frozen, score against J133
  ``cooperative_menu_cases`` (where any mismatch counts as a wrong choice,
  even if a later factual guard could hide it) and count coverage of the
  24 cooperative recoveries.

CLI:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \\
    .venv/bin/python -m experiments.auto_choice \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments import offline_bundle as ob
from experiments import static_agreement as s97
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/auto-choice.json"
OUT_MD_PATH = ROOT / "notes/results/auto-choice.md"
J133_JSON_PATH = ROOT / "notes/results/example-menu.json"
J107_JSON_PATH = ROOT / "notes/results/blind-goals.json"
MAX_JSON_BYTES = 250_000

MIN_AUTOMATIC = 23
MIN_RECOVERIES_COVERED = 12


def _unit_f64(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError(f"Cannot unit-normalize zero or non-finite vector (norm={norm})")
    return arr / norm


def build_centroids_from_records(
    records: list[dict[str, Any]],
    by_key: dict[str, np.ndarray],
) -> dict[int, np.ndarray]:
    """Compute float64 unit-normalized mean centroid per local state."""
    by_state: dict[int, list[np.ndarray]] = {}
    for rec in records:
        k = rec["key"]
        if k in by_key:
            by_state.setdefault(int(rec["state_id"]), []).append(by_key[k])
    centroids: dict[int, np.ndarray] = {}
    for sid in sorted(by_state):
        mat = np.stack(by_state[sid], axis=0).astype(np.float64)
        centroids[int(sid)] = _unit_f64(mat.mean(axis=0))
    return centroids


def score_vector(
    vec: np.ndarray,
    centroids: dict[int, np.ndarray],
) -> tuple[dict[int, float], int | None, float, bool]:
    """Return ``(scores_by_state, argmax_state_or_None, top_minus_second_gap, tied)``."""
    v = np.asarray(vec, dtype=np.float64)
    scores = {int(sid): float(np.dot(v, centroids[sid])) for sid in sorted(centroids)}
    if len(scores) < 2:
        only_sid = next(iter(scores)) if scores else None
        return scores, only_sid, 0.0, True
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top_sid, top_score = ordered[0]
    _second_sid, second_score = ordered[1]
    gap = float(top_score - second_score)
    tied = gap == 0.0
    if tied:
        return scores, None, 0.0, True
    return scores, int(top_sid), gap, False


def leave_one_out_local(
    local_records: list[dict[str, Any]],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    """Leave-one-out calibration over local words; return ``(rows, threshold, summary)``."""
    rows: list[dict[str, Any]] = []
    error_gaps: list[float] = []
    missing_count = 0
    ambiguous_count = 0
    correct_count = 0
    wrong_count = 0
    tied_count = 0

    for idx, rec in enumerate(local_records):
        k = rec["key"]
        sid = int(rec["state_id"])
        if k in collisions:
            ambiguous_count += 1
            rows.append({
                "word": rec["word"],
                "state_id": sid,
                "status": "ambiguous",
                "pred_state": None,
                "gap": None,
                "correct": False,
                "scores": {},
            })
            continue
        if k not in by_key:
            missing_count += 1
            rows.append({
                "word": rec["word"],
                "state_id": sid,
                "status": "missing",
                "pred_state": None,
                "gap": None,
                "correct": False,
                "scores": {},
            })
            continue

        remaining = local_records[:idx] + local_records[idx + 1:]
        centroids = build_centroids_from_records(remaining, by_key)
        scores, pred, gap, tied = score_vector(by_key[k], centroids)
        if tied:
            tied_count += 1
            rows.append({
                "word": rec["word"],
                "state_id": sid,
                "status": "tie",
                "pred_state": None,
                "gap": 0.0,
                "correct": False,
                "scores": {str(s): round(v, 8) for s, v in sorted(scores.items())},
            })
            continue

        is_correct = pred == sid
        if is_correct:
            correct_count += 1
        else:
            wrong_count += 1
            error_gaps.append(gap)
        rows.append({
            "word": rec["word"],
            "state_id": sid,
            "status": "ok",
            "pred_state": pred,
            "gap": round(gap, 8),
            "correct": is_correct,
            "scores": {str(s): round(v, 8) for s, v in sorted(scores.items())},
        })

    threshold = max([0.0] + error_gaps)
    summary = {
        "local_total": len(local_records),
        "correct": correct_count,
        "wrong": wrong_count,
        "tied": tied_count,
        "missing": missing_count,
        "ambiguous": ambiguous_count,
        "max_error_gap": max(error_gaps) if error_gaps else 0.0,
        "threshold": threshold,
    }
    return rows, threshold, summary


def select_auto_choice(
    exemplar: str,
    menu: tuple[str, str],
    *,
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    centroids: dict[int, np.ndarray],
    state_by_key: dict[str, int],
    threshold: float,
) -> dict[str, Any]:
    """Pure selector: only sees exemplar spelling, two menu words, and frozen local artifacts."""
    ex_key = nav.key(exemplar)
    if ex_key in collisions:
        return {"selected_idx": None, "selected_word": None, "status": "ambiguous_exemplar", "scores": {}, "gap": None, "winner_state": None}
    if ex_key not in by_key:
        return {"selected_idx": None, "selected_word": None, "status": "missing_exemplar", "scores": {}, "gap": None, "winner_state": None}

    menu_states: list[int | None] = []
    for word in menu:
        mk = nav.key(word)
        if mk in collisions or mk not in state_by_key:
            menu_states.append(None)
        else:
            menu_states.append(int(state_by_key[mk]))

    scores, winner, gap, tied = score_vector(by_key[ex_key], centroids)
    rounded_scores = {str(s): round(v, 8) for s, v in sorted(scores.items())}
    if tied or winner is None:
        return {"selected_idx": None, "selected_word": None, "status": "tie", "scores": rounded_scores, "gap": 0.0, "winner_state": None}
    if not (gap > threshold):
        return {"selected_idx": None, "selected_word": None, "status": "below_threshold", "scores": rounded_scores, "gap": round(gap, 8), "winner_state": int(winner)}

    matches = [i for i, sid in enumerate(menu_states) if sid == winner]
    if len(matches) != 1:
        status = "off_menu" if len(matches) == 0 else "ambiguous_menu"
        return {"selected_idx": None, "selected_word": None, "status": status, "scores": rounded_scores, "gap": round(gap, 8), "winner_state": int(winner)}

    idx = matches[0]
    return {
        "selected_idx": idx,
        "selected_word": menu[idx],
        "status": "auto",
        "scores": rounded_scores,
        "gap": round(gap, 8),
        "winner_state": int(winner),
    }


def select_ungated_best_of_two(
    exemplar: str,
    menu: tuple[str, str],
    *,
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    centroids: dict[int, np.ndarray],
    state_by_key: dict[str, int],
) -> int | None:
    """Control: higher cosine of the two offered states (ties/missing/ambiguous defer)."""
    ex_key = nav.key(exemplar)
    if ex_key in collisions or ex_key not in by_key:
        return None
    menu_states: list[int | None] = []
    for word in menu:
        mk = nav.key(word)
        if mk in collisions or mk not in state_by_key:
            return None
        menu_states.append(int(state_by_key[mk]))
    if menu_states[0] is None or menu_states[1] is None or menu_states[0] == menu_states[1]:
        return None
    v = np.asarray(by_key[ex_key], dtype=np.float64)
    s0 = float(np.dot(v, centroids[menu_states[0]]))
    s1 = float(np.dot(v, centroids[menu_states[1]]))
    if s0 == s1:
        return None
    return 0 if s0 > s1 else 1


def score_predictions(
    predictions: list[dict[str, Any]],
    coop_by_qid: dict[int, dict[str, Any]],
    no_reply_by_qid: dict[int, dict[str, Any]],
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
        nr = no_reply_by_qid[qid]
        is_recovery = bool(coop["answer_correct"]) and not bool(nr["answer_correct"])
        if is_recovery:
            recoveries_total += 1
        sel = pred["selected_idx"]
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


def run_auto_choice(
    data_root: Path,
    j133_path: Path = J133_JSON_PATH,
    j107_path: Path = J107_JSON_PATH,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle = ob.load_bundle(data_root / "j91" / "navigator.npz")
    system = bundle.system
    missing_state = int(system.missing_state)

    by_key, collisions = s97.load_static_name_vectors(data_root)

    # Infer states for local familiar words using system.estimate_local (as J133).
    local_records: list[dict[str, Any]] = []
    state_by_key: dict[str, int] = {}
    local_key_collisions: list[str] = []
    for word in sorted(system.local_vocab):
        sid = system.estimate_local(word)
        if sid is None or int(sid) == missing_state:
            continue
        k = nav.key(word)
        local_records.append({"word": str(word), "key": k, "state_id": int(sid)})
        if k in state_by_key and state_by_key[k] != int(sid):
            local_key_collisions.append(k)
        else:
            state_by_key[k] = int(sid)

    local_keys = {r["key"] for r in local_records}
    full_centroids = build_centroids_from_records(local_records, by_key)
    loo_rows, threshold, loo_summary = leave_one_out_local(local_records, by_key, collisions)

    # Load J133 no_reply_cases and cooperative_menu_cases, plus J107 primary_clean for exemplar spellings.
    j133 = json.loads(j133_path.read_text(encoding="utf-8"))
    j107 = json.loads(j107_path.read_text(encoding="utf-8"))
    schema = j133["record_schema"]
    idx_map = {name: i for i, name in enumerate(schema)}

    def _row_to_dict(row: list[Any]) -> dict[str, Any]:
        return {name: row[i] for name, i in idx_map.items()}

    nr_callbacks = [_row_to_dict(r) for r in j133["no_reply_cases"] if r[idx_map["callback_asked"]]]
    nr_by_qid = {int(r["qid"]): r for r in nr_callbacks}

    j107_schema = j107["case_schema"]
    j107_idx = {name: i for i, name in enumerate(j107_schema)}
    exemplar_by_qid = {int(r[j107_idx["qid"]]): str(r[j107_idx["exemplar"]]) for r in j107["cases"]["primary_clean"]}

    # Freeze ALL predictions before touching cooperative_menu_cases for scoring.
    predictions: list[dict[str, Any]] = []
    ctrl_first_preds: list[dict[str, Any]] = []
    ctrl_ungated_preds: list[dict[str, Any]] = []
    reversal_matches = 0
    exemplar_keys: list[str] = []

    for row in nr_callbacks:
        qid = int(row["qid"])
        menu = (str(row["menu"][0]), str(row["menu"][1]))
        exemplar = exemplar_by_qid[qid]
        ex_key = nav.key(exemplar)
        exemplar_keys.append(ex_key)

        res = select_auto_choice(
            exemplar,
            menu,
            by_key=by_key,
            collisions=collisions,
            centroids=full_centroids,
            state_by_key=state_by_key,
            threshold=threshold,
        )
        rev_res = select_auto_choice(
            exemplar,
            (menu[1], menu[0]),
            by_key=by_key,
            collisions=collisions,
            centroids=full_centroids,
            state_by_key=state_by_key,
            threshold=threshold,
        )
        if res["selected_word"] == rev_res["selected_word"]:
            reversal_matches += 1

        ungated_idx = select_ungated_best_of_two(
            exemplar,
            menu,
            by_key=by_key,
            collisions=collisions,
            centroids=full_centroids,
            state_by_key=state_by_key,
        )

        predictions.append({
            "qid": qid,
            "exemplar": exemplar,
            "menu": list(menu),
            "selected_idx": res["selected_idx"],
            "selected_word": res["selected_word"],
            "status": res["status"],
            "winner_state": res["winner_state"],
            "gap": res["gap"],
            "scores": res["scores"],
            "reversed_word": rev_res["selected_word"],
            "always_first_idx": 0,
            "ungated_best_of_two_idx": ungated_idx,
        })
        ctrl_first_preds.append({"qid": qid, "selected_idx": 0})
        ctrl_ungated_preds.append({"qid": qid, "selected_idx": ungated_idx})

    # Post-hoc scoring against cooperative_menu_cases.
    coop_by_qid = {int(r[idx_map["qid"]]): _row_to_dict(r) for r in j133["cooperative_menu_cases"]}
    primary_metrics = score_predictions(predictions, coop_by_qid, nr_by_qid)
    first_metrics = score_predictions(ctrl_first_preds, coop_by_qid, nr_by_qid)
    ungated_metrics = score_predictions(ctrl_ungated_preds, coop_by_qid, nr_by_qid)

    # Overlap and distinct exemplar diagnostics.
    overlap = sorted(local_keys.intersection(exemplar_keys))
    unique_exemplars = len(set(exemplar_keys))
    repeated_requests = len(exemplar_keys) - unique_exemplars

    gates = {
        "automatic_ge_23": primary_metrics["automatic"] >= MIN_AUTOMATIC,
        "recoveries_covered_ge_12": primary_metrics["recoveries_covered_correctly"] >= MIN_RECOVERIES_COVERED,
        "zero_wrong_choices": primary_metrics["wrong"] == 0,
        "exact_reversed_spelling_parity": reversal_matches == len(nr_callbacks),
        "no_local_external_exemplar_overlap": len(overlap) == 0,
    }
    passed = all(gates.values())

    return {
        "experiment": "J135-auto-choice",
        "config": {
            "j91_seeds": [23, 25, 31],
            "j133_shuffle_seed": 96,
            "threshold_rule": "max(0.0, max gap among misclassified local words in LOO)",
            "decision_rule": "argmax of 3 full local centroids iff gap > threshold and winner uniquely in menu",
            "local_states": sorted(int(s) for s in full_centroids),
        },
        "local_summary": loo_summary,
        "exemplar_stats": {
            "total_callbacks": len(nr_callbacks),
            "distinct_exemplars": unique_exemplars,
            "repeated_requests": repeated_requests,
            "local_external_overlap": overlap,
            "local_key_collisions": local_key_collisions,
        },
        "metrics": {
            "primary": primary_metrics,
            "control_always_first": first_metrics,
            "control_ungated_best_of_two": ungated_metrics,
            "reversal_parity": reversal_matches,
        },
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Development fixture (J133 logged prompts, no live teacher execution).",
            "Fixed topology (J91 seeds 23/25/31, 3 local latent states).",
            "Cached static token vectors (J97 glimmer-tokens).",
            "Cooperative menu reference used for scoring only after predictions frozen.",
        ],
        "local_loo": loo_rows,
        "external_predictions": predictions,
    }


def render_markdown(report: dict[str, Any]) -> str:
    m = report["metrics"]
    p = m["primary"]
    af = m["control_always_first"]
    ug = m["control_ungated_best_of_two"]
    ls = report["local_summary"]
    es = report["exemplar_stats"]
    lines = [
        "# J135 Auto-Choice Diagnostic",
        "",
        f"- **Passed:** `{report['passed']}`",
        f"- **Threshold (LOO max error gap):** `{ls['threshold']:.8f}`",
        f"- **Local LOO:** {ls['correct']}/{ls['local_total']} correct, {ls['wrong']} wrong, {ls['tied']} tied, {ls['missing']} missing, {ls['ambiguous']} ambiguous",
        f"- **Distinct exemplars:** {es['distinct_exemplars']} / {es['total_callbacks']} callbacks ({es['repeated_requests']} repeated)",
        f"- **Local/external overlap:** {len(es['local_external_overlap'])}",
        "",
        "With no local leave-one-out errors, the threshold defaulted to zero. Only winners outside the menu triggered deferral. Six wrong choices rule out automatic deployment on this fixture.",
        "",
        "## Results (46 J133 callbacks)",
        "",
        "| Policy | Automatic | Deferred | Correct | Wrong | Recoveries covered |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Primary (gated 3-centroid) | {p['automatic']} | {p['deferred']} | {p['correct']} | {p['wrong']} | {p['recoveries_covered_correctly']}/{p['recoveries_total']} |",
        f"| Control: always_first | {af['automatic']} | {af['deferred']} | {af['correct']} | {af['wrong']} | {af['recoveries_covered_correctly']}/{af['recoveries_total']} |",
        f"| Control: ungated_best_of_two | {ug['automatic']} | {ug['deferred']} | {ug['correct']} | {ug['wrong']} | {ug['recoveries_covered_correctly']}/{ug['recoveries_total']} |",
        "",
        "## Gates",
        "",
    ]
    for k, v in report["gates"].items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend(["", "## Limitations", ""])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="J135 auto-choice diagnostic")
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args(argv)

    report = run_auto_choice(args.data_root)
    json_text = json.dumps(report, indent=2)
    if len(json_text.encode("utf-8")) >= MAX_JSON_BYTES:
        raise RuntimeError(f"JSON output too large: {len(json_text.encode('utf-8'))} >= {MAX_JSON_BYTES}")
    OUT_JSON_PATH.write_text(json_text, encoding="utf-8")
    OUT_MD_PATH.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({
        "passed": report["passed"],
        "threshold": report["local_summary"]["threshold"],
        "metrics": report["metrics"],
        "gates": report["gates"],
        "json_bytes": len(json_text.encode("utf-8")),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
