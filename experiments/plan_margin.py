"""J184: Can predicted distance margins flag unreliable four-action choices?

Retrospective diagnostic on frozen J183 arrays (seeds 190, 191, 192; 512 starts each).
Reuses J183 payload validation, asserts primary and repeat JSON files are identical,
and replays the primary file without fitting or tuning.

Fixed cohort sorting (not online abstention): for each seed, keep 384 (75%) queries
and flag 128 (25%) using predicted distances only.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.plan_margin
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import action_plans as j183

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "notes" / "results" / "action-plans.json"
DEFAULT_REPEAT = ROOT / "notes" / "results" / "action-plans-repeat.json"
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"

SEEDS = j183.SEEDS
N_QUERIES = j183.TEST_TOTAL  # 512
N_PLANS = j183.NUM_PLANS  # 16
ACCEPT_COUNT = 384  # 75% of 512
FLAG_COUNT = N_QUERIES - ACCEPT_COUNT  # 128
COVERAGE = ACCEPT_COUNT / N_QUERIES  # 0.75
ENDPOINT_TOL = j183.ENDPOINT_TOL  # 0.10
TOL_SQ = ENDPOINT_TOL ** 2
GATE_MIN_ACCEPTED_SUCCESS = 365  # >= 365/384 (95.05%)
GATE_MIN_FAILURE_RECALL = 0.50  # >= 50% of original failures flagged


def protocol_config() -> dict[str, Any]:
    return {
        "experiment": "J184-plan-margin",
        "source_experiment": "J183-action-plans",
        "seeds": list(SEEDS),
        "queries_per_seed": N_QUERIES,
        "num_plans": N_PLANS,
        "accept_count": ACCEPT_COUNT,
        "flag_count": FLAG_COUNT,
        "coverage": COVERAGE,
        "endpoint_tol": ENDPOINT_TOL,
        "primary_confidence": "second_smallest_pred_l2_minus_smallest_pred_l2",
        "control_confidence": "negative_smallest_pred_l2",
        "tie_break": "ascending_original_row_index",
        "mode": "fixed_cohort_sorting_not_online_abstention",
        "gates": {
            "min_accepted_success_count": GATE_MIN_ACCEPTED_SUCCESS,
            "min_accepted_success_rate": GATE_MIN_ACCEPTED_SUCCESS / ACCEPT_COUNT,
            "min_failure_recall": GATE_MIN_FAILURE_RECALL,
            "strictly_fewer_accepted_failures_than_control": True,
        },
    }


def select_winner_and_runner_up(
    pred_sq: np.ndarray, candidate_order: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Select winner and runner-up plan IDs using candidate_order to break exact ties."""
    n = len(pred_sq)
    winners = np.empty(n, dtype=np.int32)
    runner_ups = np.empty(n, dtype=np.int32)
    for i in range(n):
        row = pred_sq[i]
        order = candidate_order[i]
        ordered = sorted((int(pid) for pid in order), key=lambda pid: float(row[pid]))
        winners[i] = ordered[0]
        runner_ups[i] = ordered[1]
    return winners, runner_ups


def compute_margin_and_winner_l2(pred_sq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute predicted L2 margin (2nd smallest - smallest) and smallest predicted L2.

    Applies sqrt BEFORE subtraction on predicted squared distances.
    """
    pred_sq = np.asarray(pred_sq, dtype=np.float64)
    if pred_sq.ndim != 2 or pred_sq.shape[1] < 2:
        raise ValueError("pred_sq must be 2D with at least 2 candidates")
    if not np.all(np.isfinite(pred_sq)) or np.any(pred_sq < 0):
        raise ValueError("pred_sq must be finite and non-negative")
    pred_l2 = np.sqrt(pred_sq)
    sorted_l2 = np.sort(pred_l2, axis=1)
    winner_l2 = sorted_l2[:, 0]
    margin = sorted_l2[:, 1] - sorted_l2[:, 0]
    return margin, winner_l2


def select_cohort(
    scores: np.ndarray, accept_count: int = ACCEPT_COUNT, descending: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return (accepted_indices, flagged_indices) sorted ascending by original row index.

    Equal scores are resolved by ascending original row index.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("scores must be 1D and finite")
    n = len(scores)
    if not (0 <= accept_count <= n):
        raise ValueError("accept_count out of range")
    keys = -scores if descending else scores
    order = np.argsort(keys, kind="mergesort")
    accepted = np.sort(order[:accept_count]).astype(np.int32)
    flagged = np.sort(order[accept_count:]).astype(np.int32)
    return accepted, flagged


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Kendall tau-b handling ties between two 1D arrays."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = len(x)
    if m < 2 or len(y) != m:
        raise ValueError("arrays must be same length >= 2")
    iu, ju = np.triu_indices(m, k=1)
    dx = np.sign(x[iu] - x[ju])
    dy = np.sign(y[iu] - y[ju])
    prod = dx * dy
    concordant = int(np.sum(prod > 0))
    discordant = int(np.sum(prod < 0))
    ties_x = int(np.sum(dx == 0))
    ties_y = int(np.sum(dy == 0))
    n0 = len(iu)
    denom = np.sqrt((n0 - ties_x) * (n0 - ties_y))
    if denom == 0.0:
        return 0.0
    return float((concordant - discordant) / denom)


def _cohort_metrics(
    ok: np.ndarray, accepted: np.ndarray, flagged: np.ndarray
) -> dict[str, Any]:
    acc_ok = int(np.sum(ok[accepted]))
    acc_fail = int(len(accepted) - acc_ok)
    flg_ok = int(np.sum(ok[flagged]))
    flg_fail = int(len(flagged) - flg_ok)
    tot_fail = acc_fail + flg_fail
    return {
        "accepted_count": int(len(accepted)),
        "flagged_count": int(len(flagged)),
        "accepted_successes": acc_ok,
        "accepted_failures": acc_fail,
        "accepted_success_rate": float(acc_ok / len(accepted)) if len(accepted) else 0.0,
        "flagged_successes_opportunity_cost": flg_ok,
        "flagged_failures": flg_fail,
        "failure_recall": float(flg_fail / tot_fail) if tot_fail else None,
    }


def analyze_seed(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Run J184 diagnostic on one validated J183 seed record."""
    j183_summary = j183.summarize_seed_replay(seed_rec)
    pred_sq = np.asarray(seed_rec["pred_sq_dists"], dtype=np.float64)
    true_sq = np.asarray(seed_rec["true_sq_dists"], dtype=np.float64)
    cand_order = np.asarray(seed_rec["candidate_order"], dtype=np.int32)
    idx = np.arange(N_QUERIES)

    # Prediction-only selection (no truth/hidden/simulator access)
    winners, runner_ups = select_winner_and_runner_up(pred_sq, cand_order)
    margin, winner_pred_l2 = compute_margin_and_winner_l2(pred_sq)
    margin_acc, margin_flg = select_cohort(margin, ACCEPT_COUNT, descending=True)
    ctrl_acc, ctrl_flg = select_cohort(winner_pred_l2, ACCEPT_COUNT, descending=False)

    # Verify J183 winner agreement
    j183_winners, _ = j183.select_plan_with_order(pred_sq, cand_order)
    if not np.array_equal(winners, j183_winners):
        raise ValueError(f"seed {seed_rec['seed']}: winner mismatch with J183")

    # Verify complete coverage and uniqueness
    if len(np.union1d(margin_acc, margin_flg)) != N_QUERIES:
        raise ValueError(f"seed {seed_rec['seed']}: incomplete margin coverage")
    if len(np.union1d(ctrl_acc, ctrl_flg)) != N_QUERIES:
        raise ValueError(f"seed {seed_rec['seed']}: incomplete control coverage")

    # Outcome evaluation (fixed tolerance 0.10 L2)
    winner_true_sq = true_sq[idx, winners]
    winner_true_l2 = np.sqrt(winner_true_sq)
    runner_up_true_sq = true_sq[idx, runner_ups]
    ok = winner_true_sq <= TOL_SQ
    hits = ok
    misses = ~ok

    total_ok = int(np.sum(hits))
    total_fail = int(np.sum(misses))
    if total_ok != j183_summary["methods"]["learned"]["success_count"]:
        raise ValueError(f"seed {seed_rec['seed']}: learned success count mismatch with J183")
    if j183_summary["methods"]["oracle"]["success_count"] != N_QUERIES:
        raise ValueError(f"seed {seed_rec['seed']}: oracle not perfect")

    m_stats = _cohort_metrics(ok, margin_acc, margin_flg)
    c_stats = _cohort_metrics(ok, ctrl_acc, ctrl_flg)

    # Analytical uniform random retention baseline at 75% coverage
    exp_acc_ok = COVERAGE * total_ok
    exp_acc_fail = COVERAGE * total_fail
    exp_flg_ok = (1.0 - COVERAGE) * total_ok
    exp_flg_fail = (1.0 - COVERAGE) * total_fail
    random_stats = {
        "accepted_count": ACCEPT_COUNT,
        "flagged_count": FLAG_COUNT,
        "accepted_successes": float(exp_acc_ok),
        "accepted_failures": float(exp_acc_fail),
        "accepted_success_rate": float(total_ok / N_QUERIES),
        "flagged_successes_opportunity_cost": float(exp_flg_ok),
        "flagged_failures": float(exp_flg_fail),
        "failure_recall": float(1.0 - COVERAGE) if total_fail else None,
    }

    # Paired overlap between margin and control policies
    m_mask = np.zeros(N_QUERIES, dtype=bool)
    c_mask = np.zeros(N_QUERIES, dtype=bool)
    m_mask[margin_acc] = True
    c_mask[ctrl_acc] = True
    overlap = {
        "accepted_both": int(np.sum(m_mask & c_mask)),
        "accepted_margin_only": int(np.sum(m_mask & ~c_mask)),
        "accepted_control_only": int(np.sum(~m_mask & c_mask)),
        "flagged_both": int(np.sum(~m_mask & ~c_mask)),
        "accepted_failures_both": int(np.sum(m_mask & c_mask & misses)),
        "accepted_failures_margin_only": int(np.sum(m_mask & ~c_mask & misses)),
        "accepted_failures_control_only": int(np.sum(~m_mask & c_mask & misses)),
    }

    # Ranking diagnostics
    taus = np.array([kendall_tau_b(pred_sq[i], true_sq[i]) for i in range(N_QUERIES)], dtype=np.float64)
    runner_up_ok = runner_up_true_sq <= TOL_SQ
    miss_runner_up_rescued = int(np.sum(misses & runner_up_ok))
    eq_counts = np.sum(true_sq <= TOL_SQ, axis=1)
    multi_mask = eq_counts > 1

    ranking = {
        "kendall_tau_b_all_mean": float(np.mean(taus)),
        "kendall_tau_b_hits_mean": float(np.mean(taus[hits])) if total_ok else None,
        "kendall_tau_b_misses_mean": float(np.mean(taus[misses])) if total_fail else None,
        "runner_up_rescued_count": miss_runner_up_rescued,
        "runner_up_rescued_fraction": float(miss_runner_up_rescued / total_fail) if total_fail else None,
        "winner_pred_l2_hits_mean": float(np.mean(winner_pred_l2[hits])) if total_ok else None,
        "winner_actual_l2_hits_mean": float(np.mean(winner_true_l2[hits])) if total_ok else None,
        "winner_pred_l2_misses_mean": float(np.mean(winner_pred_l2[misses])) if total_fail else None,
        "winner_actual_l2_misses_mean": float(np.mean(winner_true_l2[misses])) if total_fail else None,
        "margin_hits_mean": float(np.mean(margin[hits])) if total_ok else None,
        "margin_misses_mean": float(np.mean(margin[misses])) if total_fail else None,
        "multi_solution_count": int(np.sum(multi_mask)),
        "multi_solution_failures": int(np.sum(multi_mask & misses)),
    }

    gates = {
        "accepted_ge_95pct": bool(m_stats["accepted_successes"] >= GATE_MIN_ACCEPTED_SUCCESS),
        "failure_recall_ge_50pct": bool(
            total_fail > 0 and m_stats["failure_recall"] is not None and m_stats["failure_recall"] >= GATE_MIN_FAILURE_RECALL
        ),
        "fewer_failures_than_control": bool(m_stats["accepted_failures"] < c_stats["accepted_failures"]),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": int(seed_rec["seed"]),
        "full_coverage": {
            "total": N_QUERIES,
            "successes": total_ok,
            "failures": total_fail,
            "success_rate": float(total_ok / N_QUERIES),
        },
        "margin_policy": m_stats,
        "winner_dist_control": c_stats,
        "uniform_random_expected": random_stats,
        "overlap": overlap,
        "ranking": ranking,
        "gates": gates,
        "selected_indices": {
            "margin_accepted": margin_acc.tolist(),
            "margin_flagged": margin_flg.tolist(),
            "control_accepted": ctrl_acc.tolist(),
            "control_flagged": ctrl_flg.tolist(),
        },
    }


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate J183 payload and evaluate J184 across all three seeds."""
    j183.summarize_and_gate(payload)
    per_seed = [analyze_seed(rec) for rec in payload["seeds"]]

    tot_full = sum(s["full_coverage"]["total"] for s in per_seed)
    tot_ok = sum(s["full_coverage"]["successes"] for s in per_seed)
    tot_fail = sum(s["full_coverage"]["failures"] for s in per_seed)

    def pool_policy(key: str) -> dict[str, Any]:
        acc_n = sum(s[key]["accepted_count"] for s in per_seed)
        flg_n = sum(s[key]["flagged_count"] for s in per_seed)
        acc_ok = sum(s[key]["accepted_successes"] for s in per_seed)
        acc_fail = sum(s[key]["accepted_failures"] for s in per_seed)
        flg_ok = sum(s[key]["flagged_successes_opportunity_cost"] for s in per_seed)
        flg_fail = sum(s[key]["flagged_failures"] for s in per_seed)
        return {
            "accepted_count": acc_n,
            "flagged_count": flg_n,
            "accepted_successes": acc_ok,
            "accepted_failures": acc_fail,
            "accepted_success_rate": float(acc_ok / acc_n) if acc_n else 0.0,
            "flagged_successes_opportunity_cost": flg_ok,
            "flagged_failures": flg_fail,
            "failure_recall": float(flg_fail / tot_fail) if tot_fail else None,
        }

    pooled_overlap = {
        k: sum(s["overlap"][k] for s in per_seed)
        for k in per_seed[0]["overlap"]
    }
    tot_rescued = sum(s["ranking"]["runner_up_rescued_count"] for s in per_seed)
    tot_multi = sum(s["ranking"]["multi_solution_count"] for s in per_seed)
    tot_multi_fail = sum(s["ranking"]["multi_solution_failures"] for s in per_seed)

    pooled = {
        "full_coverage": {
            "total": tot_full,
            "successes": tot_ok,
            "failures": tot_fail,
            "success_rate": float(tot_ok / tot_full),
        },
        "margin_policy": pool_policy("margin_policy"),
        "winner_dist_control": pool_policy("winner_dist_control"),
        "uniform_random_expected": {
            "accepted_count": len(per_seed) * ACCEPT_COUNT,
            "flagged_count": len(per_seed) * FLAG_COUNT,
            "accepted_successes": float(COVERAGE * tot_ok),
            "accepted_failures": float(COVERAGE * tot_fail),
            "accepted_success_rate": float(tot_ok / tot_full),
            "flagged_successes_opportunity_cost": float((1.0 - COVERAGE) * tot_ok),
            "flagged_failures": float((1.0 - COVERAGE) * tot_fail),
            "failure_recall": float(1.0 - COVERAGE) if tot_fail else None,
        },
        "overlap": pooled_overlap,
        "runner_up_rescued_count": tot_rescued,
        "runner_up_rescued_fraction": float(tot_rescued / tot_fail) if tot_fail else None,
        "multi_solution_count": tot_multi,
        "multi_solution_failures": tot_multi_fail,
    }

    overall_pass = all(s["gates"]["passed"] for s in per_seed)
    return {
        "protocol": protocol_config(),
        "per_seed": per_seed,
        "pooled": pooled,
        "overall_pass": overall_pass,
    }


def load_and_verify_identical(primary_path: Path, repeat_path: Path) -> dict[str, Any]:
    raw_a = primary_path.read_text()
    raw_b = repeat_path.read_text()
    if raw_a != raw_b:
        raise ValueError("primary and repeat action-plans JSON files are not identical")
    payload = json.loads(raw_a)
    return payload


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# J184: Plan Margin Diagnostic",
        "",
        f"**Overall gate:** {'PASS' if result['overall_pass'] else 'FAIL'}",
        "",
        "Retrospective diagnostic on frozen J183 arrays (seeds 190, 191, 192; 512 starts each). "
        "Fixed cohort sorting (keep 384 / 75%, flag 128 / 25%), **not** online abstention. "
        "No fitting, no threshold tuning, no hidden target/simulator used for selection. "
        "Primary and repeat J183 JSON files verified identical; replayed once.",
        "",
        "## Per-Seed Cohort Results (75% coverage: 384 kept, 128 flagged)",
        "",
        "| Seed | Policy | Accepted OK | Accepted Fail | Flagged Fail | Opp. Cost (OK Flagged) | Failure Recall | Gate |",
        "|---:|:---|---:|---:|---:|---:|---:|:---:|",
    ]
    for s in result["per_seed"]:
        fc = s["full_coverage"]
        lines.append(
            f"| {s['seed']} | full (100%) | {fc['successes']}/{fc['total']} ({100*fc['success_rate']:.2f}%) | "
            f"{fc['failures']} | 0 | 0 | 0.0% | - |"
        )
        for label, key in (
            ("margin (sqrt L2 gap)", "margin_policy"),
            ("control (winner L2)", "winner_dist_control"),
        ):
            p = s[key]
            fr = f"{100*p['failure_recall']:.1f}%" if p["failure_recall"] is not None else "n/a"
            g = ("PASS" if s["gates"]["passed"] else "FAIL") if key == "margin_policy" else "-"
            lines.append(
                f"| {s['seed']} | {label} | {p['accepted_successes']}/384 ({100*p['accepted_success_rate']:.2f}%) | "
                f"{p['accepted_failures']} | {p['flagged_failures']} | "
                f"{p['flagged_successes_opportunity_cost']} | {fr} | {g} |"
            )
        r = s["uniform_random_expected"]
        fr = f"{100*r['failure_recall']:.1f}%" if r["failure_recall"] is not None else "n/a"
        lines.append(
            f"| {s['seed']} | uniform random (exp.) | {r['accepted_successes']:.2f}/384 ({100*r['accepted_success_rate']:.2f}%) | "
            f"{r['accepted_failures']:.2f} | {r['flagged_failures']:.2f} | "
            f"{r['flagged_successes_opportunity_cost']:.2f} | {fr} | - |"
        )

    po = result["pooled"]
    lines.extend([
        "",
        "## Pooled Results (3 seeds, 1536 queries; 1152 kept, 384 flagged)",
        "",
        "| Policy | Accepted OK | Accepted Fail | Flagged Fail | Opp. Cost (OK Flagged) | Failure Recall |",
        "|:---|---:|---:|---:|---:|---:|",
        f"| full (100%) | {po['full_coverage']['successes']}/{po['full_coverage']['total']} ({100*po['full_coverage']['success_rate']:.2f}%) | {po['full_coverage']['failures']} | 0 | 0 | 0.0% |",
    ])
    for label, key in (
        ("margin (sqrt L2 gap)", "margin_policy"),
        ("control (winner L2)", "winner_dist_control"),
    ):
        p = po[key]
        fr = f"{100*p['failure_recall']:.1f}%" if p["failure_recall"] is not None else "n/a"
        lines.append(
            f"| {label} | {p['accepted_successes']}/1152 ({100*p['accepted_success_rate']:.2f}%) | "
            f"{p['accepted_failures']} | {p['flagged_failures']} | "
            f"{p['flagged_successes_opportunity_cost']} | {fr} |"
        )
    r = po["uniform_random_expected"]
    fr = f"{100*r['failure_recall']:.1f}%" if r["failure_recall"] is not None else "n/a"
    lines.append(
        f"| uniform random (exp.) | {r['accepted_successes']:.2f}/1152 ({100*r['accepted_success_rate']:.2f}%) | "
        f"{r['accepted_failures']:.2f} | {r['flagged_failures']:.2f} | "
        f"{r['flagged_successes_opportunity_cost']:.2f} | {fr} |"
    )

    lines.extend([
        "",
        "## Paired Policy Overlap (Margin vs Winner-L2 Control)",
        "",
        "| Seed | Accepted Both | Margin Only | Control Only | Flagged Both | Acc. Fail Both | Acc. Fail Margin Only | Acc. Fail Control Only |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s in result["per_seed"]:
        ov = s["overlap"]
        lines.append(
            f"| {s['seed']} | {ov['accepted_both']} | {ov['accepted_margin_only']} | {ov['accepted_control_only']} | "
            f"{ov['flagged_both']} | {ov['accepted_failures_both']} | "
            f"{ov['accepted_failures_margin_only']} | {ov['accepted_failures_control_only']} |"
        )
    ov = po["overlap"]
    lines.append(
        f"| pooled | {ov['accepted_both']} | {ov['accepted_margin_only']} | {ov['accepted_control_only']} | "
        f"{ov['flagged_both']} | {ov['accepted_failures_both']} | "
        f"{ov['accepted_failures_margin_only']} | {ov['accepted_failures_control_only']} |"
    )

    lines.extend([
        "",
        "## Ranking Diagnostics (Oracle Diagnostic Only for Runner-Up Rescue)",
        "",
        "| Seed | Tau-b (Hits) | Tau-b (Misses) | Runner-Up Rescued | Pred L2 (Hits/Misses) | Actual L2 (Hits/Misses) | Multi-Sol Goals (Fails) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s in result["per_seed"]:
        rk = s["ranking"]
        tf = f"{rk['kendall_tau_b_misses_mean']:.3f}" if rk["kendall_tau_b_misses_mean"] is not None else "n/a"
        ru = (
            f"{rk['runner_up_rescued_count']}/{s['full_coverage']['failures']} ({100*rk['runner_up_rescued_fraction']:.1f}%)"
            if rk["runner_up_rescued_fraction"] is not None
            else "n/a"
        )
        pl_m = f"{rk['winner_pred_l2_misses_mean']:.4f}" if rk["winner_pred_l2_misses_mean"] is not None else "n/a"
        al_m = f"{rk['winner_actual_l2_misses_mean']:.4f}" if rk["winner_actual_l2_misses_mean"] is not None else "n/a"
        lines.append(
            f"| {s['seed']} | {rk['kendall_tau_b_hits_mean']:.3f} | {tf} | {ru} | "
            f"{rk['winner_pred_l2_hits_mean']:.4f} / {pl_m} | "
            f"{rk['winner_actual_l2_hits_mean']:.4f} / {al_m} | "
            f"{rk['multi_solution_count']} ({rk['multi_solution_failures']}) |"
        )

    lines.extend(["", "## Per-Seed Gate Breakdown", ""])
    for s in result["per_seed"]:
        g = s["gates"]
        lines.append(
            f"- Seed {s['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(accepted>=365={g['accepted_ge_95pct']}, "
            f"recall>=50%={g['failure_recall_ge_50pct']}, "
            f"fewer_failures_than_control={g['fewer_failures_than_control']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J184 plan margin diagnostic")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--repeat", type=Path, default=DEFAULT_REPEAT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    payload = load_and_verify_identical(args.input, args.repeat)
    result = evaluate_payload(payload)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "plan-margin.json"
    out_md = args.output_dir / "plan-margin.md"
    out_json.write_text(json.dumps(result, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(result))

    print(f"overall_pass={result['overall_pass']}")
    for s in result["per_seed"]:
        m = s["margin_policy"]
        c = s["winner_dist_control"]
        print(
            f"seed={s['seed']} "
            f"margin_ok={m['accepted_successes']}/384 margin_fail={m['accepted_failures']} "
            f"flagged_fail={m['flagged_failures']} ctrl_fail={c['accepted_failures']} "
            f"pass={s['gates']['passed']}"
        )


if __name__ == "__main__":
    main()
