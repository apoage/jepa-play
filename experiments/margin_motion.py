"""J170: Does movement of the answer margin identify silent mistakes?

Offline diagnostic ranking over existing J169 step-disagreement scores
(J08 InfoNCE seeds 0, 1, 2; full 9336 questions). No new model run or tuning.

Policy (sees ONLY the 4x2 float64 cosine scores per question):
  - Signed margin m_k = s_{k,0} - s_{k,1} for k in {0, 1, 2, 3} (steps K=1..4).
  - Risk = sum_{k=0}^{2} |m_{k+1} - m_k|.
  - Rank descending pooled across all seeds; flag top floor(0.15 * N).

Controls (same pooled budget floor(0.15 * N), same shuffle tie-break):
  - low_abs_final_margin: ascending |m_3|.
  - high_abs_final_margin: descending |m_3|.
  - shuffled: random.Random(170).shuffle(range(N)).

Offline fixed budget using whole pool, not deployable calibration.
Reused development set chosen after J169. No vectors, absolute paths, or secrets.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_J169 = ROOT / "notes" / "results" / "step-disagreement.json"
DEFAULT_J167 = ROOT / "notes" / "results" / "opposite-queries.json"
RESULT_JSON = ROOT / "notes" / "results" / "margin-motion.json"
RESULT_MD = ROOT / "notes" / "results" / "margin-motion.md"

SEEDS = (0, 1, 2)
EXPECTED_TOTAL_QUESTIONS = 9336
FLAG_FRACTION = 0.15
SHUFFLE_SEED = 170
PASS_MIN_ERROR_FLAG_RATE = 0.80
PASS_MIN_CORRECT_RETAIN_RATE = 0.90

METHODS = (
    "margin_motion",
    "low_abs_final_margin",
    "high_abs_final_margin",
    "shuffled",
)


def margin_motion_risk(step_scores):
    """Return total variation of the signed margin m_k = s_{k,0} - s_{k,1}.

    Accepts only a (4, 2) score array for one question, cast to float64.
    """
    s = np.asarray(step_scores, dtype=np.float64)
    if s.shape != (4, 2):
        raise ValueError(f"Expected (4, 2) step scores, got {s.shape}")
    margins = s[:, 0] - s[:, 1]
    return float(np.sum(np.abs(np.diff(margins))))


def abs_final_margin(step_scores):
    """Return |m_3| = |s_{3,0} - s_{3,1}| in float64."""
    s = np.asarray(step_scores, dtype=np.float64)
    if s.shape != (4, 2):
        raise ValueError(f"Expected (4, 2) step scores, got {s.shape}")
    return float(abs(s[3, 0] - s[3, 1]))


def choice_from_pair(pair_scores):
    """Pick argmax over two candidates (tie -> -1) in float64."""
    s0 = float(pair_scores[0])
    s1 = float(pair_scores[1])
    if s0 > s1:
        return 0
    if s1 > s0:
        return 1
    return -1


def shuffled_order(n, seed=SHUFFLE_SEED):
    """Return deterministic shuffled index order using random.Random(seed)."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order


def select_top_indices(values, budget, base_order, descending=True):
    """Select top `budget` indices by `values`, breaking ties via `base_order`."""
    if budget <= 0:
        return []
    if budget >= len(values):
        return sorted(base_order)
    if descending:
        ranked = sorted(base_order, key=lambda i: -values[i])
    else:
        ranked = sorted(base_order, key=lambda i: values[i])
    return sorted(ranked[:budget])


def flatten_j169(j169_report):
    """Flatten J169 records in canonical seed order (0, 1, 2)."""
    records = []
    seed_blocks = {int(b["seed"]): b for b in j169_report["seeds"]}
    for seed in SEEDS:
        if seed not in seed_blocks:
            raise ValueError(f"Missing seed {seed} in J169 report")
        for r in seed_blocks[seed]["records"]:
            if int(r["seed"]) != seed:
                raise ValueError(f"Record seed mismatch: {r['seed']} != {seed}")
            records.append(r)
    return records


def verify_j167_parity(j169_report, j167_report):
    """Check exact J167 coverage and K4 choice parity. Report numerical score differences separately."""
    j169_by_seed = {int(b["seed"]): b["records"] for b in j169_report["seeds"]}
    j167_by_seed = {int(b["seed"]): b["records"] for b in j167_report["seeds"]}
    coverage_ok = True
    parity_ok = True
    detail = {}
    total_q = 0

    for seed in SEEDS:
        if seed not in j169_by_seed or seed not in j167_by_seed:
            coverage_ok = False
            parity_ok = False
            detail[str(seed)] = {"missing": True}
            continue

        r169 = j169_by_seed[seed]
        r167 = j167_by_seed[seed]
        expected_q = 2 * len(r167)
        seed_cov = len(r169) == expected_q
        seed_par = seed_cov
        mismatches = 0
        max_abs_diff = 0.0

        if seed_cov:
            for si, rec167 in enumerate(r167):
                for qi in (0, 1):
                    idx = 2 * si + qi
                    rec169 = r169[idx]
                    if (
                        rec169["scene_index"] != si
                        or rec169["q_index"] != qi
                        or rec169["pair"] != rec167["pair"]
                        or rec169["wording"] != rec167["wording"]
                        or rec169["surface_order"] != rec167["surface_order"]
                        or rec169["axis"] != rec167["axis"]
                        or rec169["gold"] != rec167["gold"][qi]
                    ):
                        seed_par = False
                        mismatches += 1
                    c169 = rec169["choices"][3]
                    c167 = rec167["choices"]["independent"][qi]
                    if c169 != c167 or choice_from_pair(rec169["scores"][3]) != c169:
                        seed_par = False
                        mismatches += 1
                    diff = float(
                        np.max(
                            np.abs(
                                np.asarray(rec169["scores"][3], dtype=np.float64)
                                - np.asarray(rec167["scores"][qi], dtype=np.float64)
                            )
                        )
                    )
                    if diff > max_abs_diff:
                        max_abs_diff = diff

        total_q += len(r169)
        coverage_ok = coverage_ok and seed_cov
        parity_ok = parity_ok and seed_par
        detail[str(seed)] = {
            "n_questions": len(r169),
            "expected_questions": expected_q,
            "coverage_ok": seed_cov,
            "parity_ok": seed_par,
            "mismatches": mismatches,
            "max_abs_k4_diff": max_abs_diff,
        }

    coverage_ok = coverage_ok and (total_q == EXPECTED_TOTAL_QUESTIONS)
    return coverage_ok, parity_ok, detail


def compute_metrics(gold, c4, flagged, j169_flagged):
    """Compute summary metrics for a boolean mask."""
    n = len(gold)
    g = np.asarray(gold, dtype=np.int32)
    c = np.asarray(c4, dtype=np.int32)
    fl = np.asarray(flagged, dtype=np.bool_)
    jfl = np.asarray(j169_flagged, dtype=np.bool_)

    ok = c == g
    err = ~ok
    j169_silent = err & (~jfl)

    k4_correct = int(ok.sum())
    k4_errors = int(err.sum())
    errors_flagged = int((err & fl).sum())
    silent_errors = k4_errors - errors_flagged
    correct_flagged = int((ok & fl).sum())
    correct_retained = k4_correct - correct_flagged
    flagged_count = int(fl.sum())
    accepted_count = n - flagged_count
    j169_silent_total = int(j169_silent.sum())
    j169_silent_caught = int((j169_silent & fl).sum())

    return {
        "n_questions": n,
        "k4_correct": k4_correct,
        "k4_errors": k4_errors,
        "errors_flagged": errors_flagged,
        "silent_errors": silent_errors,
        "correct_flagged": correct_flagged,
        "correct_retained": correct_retained,
        "flagged_count": flagged_count,
        "accepted_count": accepted_count,
        "coverage": float(accepted_count / n) if n else None,
        "error_flag_rate": float(errors_flagged / k4_errors) if k4_errors else None,
        "correct_retain_rate": float(correct_retained / k4_correct) if k4_correct else None,
        "accepted_accuracy": float(correct_retained / accepted_count) if accepted_count else None,
        "j169_silent_errors_total": j169_silent_total,
        "j169_silent_errors_caught": j169_silent_caught,
    }


def _summarize_subset(mask, gold, c4, flags_by_method, j169_flagged):
    idx = np.asarray(mask, dtype=np.bool_)
    g = gold[idx]
    c = c4[idx]
    jfl = j169_flagged[idx]
    return {
        m: compute_metrics(g, c, flags_by_method[m][idx], jfl)
        for m in METHODS
    }


def run_analysis(j169_report, j167_report):
    coverage_ok, parity_ok, parity_detail = verify_j167_parity(j169_report, j167_report)
    records = flatten_j169(j169_report)
    n = len(records)
    budget = math.floor(FLAG_FRACTION * n)

    # Policy inputs: ONLY 4x2 cosine scores in float64.
    all_scores = np.asarray([r["scores"] for r in records], dtype=np.float64)
    risks = [margin_motion_risk(s) for s in all_scores]
    final_abs = [abs_final_margin(s) for s in all_scores]
    base_order = shuffled_order(n, seed=SHUFFLE_SEED)

    selected = {
        "margin_motion": select_top_indices(risks, budget, base_order, descending=True),
        "low_abs_final_margin": select_top_indices(final_abs, budget, base_order, descending=False),
        "high_abs_final_margin": select_top_indices(final_abs, budget, base_order, descending=True),
        "shuffled": sorted(base_order[:budget]),
    }

    flags_by_method = {}
    for m, idxs in selected.items():
        arr = np.zeros(n, dtype=np.bool_)
        arr[idxs] = True
        flags_by_method[m] = arr

    gold = np.asarray([r["gold"] for r in records], dtype=np.int32)
    c4 = np.asarray([r["choices"][3] for r in records], dtype=np.int32)
    seeds = np.asarray([r["seed"] for r in records], dtype=np.int32)
    wordings = np.asarray([r["wording"] for r in records], dtype=np.int32)
    j169_flagged = np.asarray([r["flagged"] for r in records], dtype=np.bool_)

    all_mask = np.ones(n, dtype=np.bool_)
    w4_mask = wordings == 4
    rest_mask = wordings != 4

    pooled = _summarize_subset(all_mask, gold, c4, flags_by_method, j169_flagged)
    pooled_slices = {
        "wording4": _summarize_subset(w4_mask, gold, c4, flags_by_method, j169_flagged),
        "rest": _summarize_subset(rest_mask, gold, c4, flags_by_method, j169_flagged),
    }

    per_seed = {}
    for s in SEEDS:
        sm = seeds == s
        per_seed[str(s)] = {
            "all": _summarize_subset(sm, gold, c4, flags_by_method, j169_flagged),
            "wording4": _summarize_subset(sm & w4_mask, gold, c4, flags_by_method, j169_flagged),
            "rest": _summarize_subset(sm & rest_mask, gold, c4, flags_by_method, j169_flagged),
        }

    mm_pooled = pooled["margin_motion"]
    err_rate_ok = (
        mm_pooled["error_flag_rate"] is not None
        and mm_pooled["error_flag_rate"] >= PASS_MIN_ERROR_FLAG_RATE
    )
    retain_per_seed_ok = all(
        per_seed[str(s)]["all"]["margin_motion"]["correct_retain_rate"] is not None
        and per_seed[str(s)]["all"]["margin_motion"]["correct_retain_rate"] >= PASS_MIN_CORRECT_RETAIN_RATE
        for s in SEEDS
    )
    gt_baselines = all(
        mm_pooled["errors_flagged"] > pooled[b]["errors_flagged"]
        for b in ("low_abs_final_margin", "high_abs_final_margin", "shuffled")
    )
    passed = bool(coverage_ok and parity_ok and err_rate_ok and retain_per_seed_ok and gt_baselines)

    return {
        "experiment": "J170-margin-motion",
        "config": {
            "arm": "infonce",
            "seeds": list(SEEDS),
            "steps": [1, 2, 3, 4],
            "flag_fraction": FLAG_FRACTION,
            "budget": budget,
            "n_questions": n,
            "shuffle_seed": SHUFFLE_SEED,
            "precision": "float64_from_saved_j169_scores",
            "risk_definition": "sum(|m_{k+1} - m_k|), m_k = s_{k,0} - s_{k,1}",
            "tie_break": "stable_sort_over_random_Random_170_shuffle",
            "policy_inputs": "4x2 cosine scores only; offline pooled fixed budget",
        },
        "parity": {
            "coverage_complete": coverage_ok,
            "parity_ok": parity_ok,
            "by_seed": parity_detail,
        },
        "gate": {
            "coverage_complete": coverage_ok,
            "parity_ok": parity_ok,
            "flag_ge_80pct_errors_pooled": err_rate_ok,
            "retain_ge_90pct_correct_each_seed": retain_per_seed_ok,
            "beats_all_three_baselines_pooled": gt_baselines,
            "passed": passed,
        },
        "pooled": pooled,
        "pooled_slices": pooled_slices,
        "per_seed": per_seed,
        "selected_indices": selected,
    }


def _fmt_pct(val):
    return "null" if val is None else f"{val * 100:.2f}%"


def render_markdown(report):
    g = report["gate"]
    cfg = report["config"]
    lines = [
        "# J170: Margin Motion Diagnostic Ranking",
        "",
        f"**Verdict:** `{'PASS' if g['passed'] else 'FAIL'}` (offline fixed-budget diagnostic; reused J169/J167 dev set).",
        "",
        "## Config",
        f"- Pool: J08 InfoNCE seeds `{cfg['seeds']}`, `N = {cfg['n_questions']}`, steps `{cfg['steps']}`.",
        f"- Budget: `floor({cfg['flag_fraction']} * {cfg['n_questions']}) = {cfg['budget']}` flagged per method.",
        f"- Risk: `{cfg['risk_definition']}` in `{cfg['precision']}`.",
        f"- Tie-break: `{cfg['tie_break']}` (`shuffle_seed={cfg['shuffle_seed']}`).",
        "",
        "## Gates",
        f"- `coverage_complete`: `{g['coverage_complete']}`",
        f"- `parity_ok`: `{g['parity_ok']}`",
        f"- `flag_ge_80pct_errors_pooled`: `{g['flag_ge_80pct_errors_pooled']}`",
        f"- `retain_ge_90pct_correct_each_seed`: `{g['retain_ge_90pct_correct_each_seed']}`",
        f"- `beats_all_three_baselines_pooled`: `{g['beats_all_three_baselines_pooled']}`",
        f"- `passed`: `{g['passed']}`",
        "",
        "## Pooled Summary (N=9336, K4 errors=1040)",
        "",
        "| Method | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc | J169 Silent Caught |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in METHODS:
        s = report["pooled"][m]
        lines.append(
            f"| `{m}` | {s['errors_flagged']} ({_fmt_pct(s['error_flag_rate'])}) "
            f"| {s['silent_errors']} | {s['correct_flagged']} "
            f"| {s['correct_retained']} ({_fmt_pct(s['correct_retain_rate'])}) "
            f"| {_fmt_pct(s['coverage'])} | {_fmt_pct(s['accepted_accuracy'])} "
            f"| {s['j169_silent_errors_caught']}/{s['j169_silent_errors_total']} |"
        )

    lines.extend(["", "## Pooled Slices: wording4 vs rest", ""])
    for sl in ("wording4", "rest"):
        lines.append(f"### `{sl}`")
        lines.append("| Method | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc | J169 Silent Caught |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in METHODS:
            s = report["pooled_slices"][sl][m]
            lines.append(
                f"| `{m}` | {s['errors_flagged']} ({_fmt_pct(s['error_flag_rate'])}) "
                f"| {s['silent_errors']} | {s['correct_flagged']} "
                f"| {s['correct_retained']} ({_fmt_pct(s['correct_retain_rate'])}) "
                f"| {_fmt_pct(s['coverage'])} | {_fmt_pct(s['accepted_accuracy'])} "
                f"| {s['j169_silent_errors_caught']}/{s['j169_silent_errors_total']} |"
            )
        lines.append("")

    lines.extend(["## Per-Seed Summary", ""])
    for seed in SEEDS:
        lines.append(f"### Seed {seed}")
        lines.append("| Method | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc | J169 Silent Caught |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in METHODS:
            s = report["per_seed"][str(seed)]["all"][m]
            lines.append(
                f"| `{m}` | {s['errors_flagged']} ({_fmt_pct(s['error_flag_rate'])}) "
                f"| {s['silent_errors']} | {s['correct_flagged']} "
                f"| {s['correct_retained']} ({_fmt_pct(s['correct_retain_rate'])}) "
                f"| {_fmt_pct(s['coverage'])} | {_fmt_pct(s['accepted_accuracy'])} "
                f"| {s['j169_silent_errors_caught']}/{s['j169_silent_errors_total']} |"
            )
        lines.append("")

    lines.extend([
        "## Caveats",
        "- Reused development set chosen after J169; offline fixed budget over the whole pool is not deployable calibration.",
        "- Pooled scale risk: different seeds can have different cosine margin scales, so a single pooled rank/threshold can over-flag one seed and under-flag another.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="J170 margin motion offline ranking.")
    parser.add_argument("--j169", type=Path, default=DEFAULT_J169)
    parser.add_argument("--j167", type=Path, default=DEFAULT_J167)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    j169_report = json.loads(args.j169.read_text(encoding="utf-8"))
    j167_report = json.loads(args.j167.read_text(encoding="utf-8"))

    report = run_analysis(j169_report, j167_report)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(report), encoding="utf-8")

    mm = report["pooled"]["margin_motion"]
    print(
        f"J170 margin-motion: passed={report['gate']['passed']} "
        f"errors_flagged={mm['errors_flagged']}/{mm['k4_errors']} "
        f"({mm['error_flag_rate'] * 100:.2f}%)"
    )


if __name__ == "__main__":
    main()
