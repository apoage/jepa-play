"""J224: Prospective missing-coordinate requests on three fresh planner fits.

Fits three new J222 seeds (241, 242, 243) sequentially under one local GPU
lease using J222 ``run_seed`` unchanged, then evaluates the unchanged J223
separation-gap rule via a pure policy that receives only predicted endpoints
in both projected pairs, the visible goal pair, and an indexed callback
returning the two-float missing goal pair on request.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.fresh_coordinate \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import missing_coordinate as j223
from experiments import partial_goal as j222

EXPERIMENT_NAME = "J224-fresh-coordinate"
SEEDS = (241, 242, 243)
VIEWS = j222.VIEWS  # ("x_only", "y_only")
COMPLEMENTARY_VIEW: dict[str, str] = j223.COMPLEMENTARY_VIEW
TEST_TOTAL = j222.TEST_TOTAL  # 512
NUM_PLANS = j222.NUM_PLANS  # 16
ENDPOINT_TOL = j222.ENDPOINT_TOL  # 0.10
TOL_SQ = j222.TOL_SQ  # 0.01

ASK_THRESHOLD = j223.ASK_THRESHOLD  # 0.04
MAX_ASK_RATE = j223.MAX_ASK_RATE  # 0.50
MAX_LOSS_VS_ALWAYS = j223.MAX_LOSS_VS_ALWAYS  # 0.02
MIN_GAIN_VS_UNIFORM = j223.MIN_GAIN_VS_UNIFORM  # 0.03
MIN_GAIN_VS_RESIDUAL = j223.MIN_GAIN_VS_RESIDUAL  # 0.01

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "views": list(VIEWS),
        "arm": j222.ARM,
        "state_dim": j222.STATE_DIM,
        "horizon": j222.HORIZON,
        "num_plans": NUM_PLANS,
        "endpoint_tol": ENDPOINT_TOL,
        "tol_sq": TOL_SQ,
        "train_sequences": j222.TRAIN_SEQUENCES,
        "train_per_plan": j222.TRAIN_PER_PLAN,
        "train_steps": j222.TRAIN_STEPS,
        "batch_sequences": j222.BATCH_SEQUENCES,
        "learning_rate": j222.LEARNING_RATE,
        "trainable_param_count": j222.TRAINABLE_PARAM_COUNT,
        "avg_start_step_zero_based": j222.AVG_START_STEP,
        "avg_end_step_zero_based_exclusive": j222.AVG_END_STEP,
        "avg_sample_count": j222.AVG_COUNT,
        "test_total": TEST_TOTAL,
        "test_per_plan": j222.TEST_PER_PLAN,
        "min_full_success": j222.MIN_FULL_SUCCESS,
        "ask_threshold": ASK_THRESHOLD,
        "max_ask_rate": MAX_ASK_RATE,
        "max_loss_vs_always": MAX_LOSS_VS_ALWAYS,
        "min_gain_vs_uniform": MIN_GAIN_VS_UNIFORM,
        "min_gain_vs_residual": MIN_GAIN_VS_RESIDUAL,
    }


def _pair_sq_dists(pred_pairs_row: np.ndarray, goal_pair: np.ndarray) -> np.ndarray:
    """Compute float64 squared distances from one (P, 2) prediction row and a (2,) goal pair."""
    p = np.asarray(pred_pairs_row, dtype=np.float64)
    g = np.asarray(goal_pair, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or g.shape != (2,):
        raise ValueError(f"invalid pair shapes: pred={p.shape}, goal={g.shape}")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(g))):
        raise ValueError("nonfinite pair values")
    return np.sum((p - g[None, :]) ** 2, axis=-1, dtype=np.float64)


def run_raw_pair_policy(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    fetch_goal_pair: Callable[[int], np.ndarray],
    threshold: float = ASK_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Pure single-case policy over raw projected pairs with indexed missing-pair reply.

    Receives ONLY:
      - ``pred_vis_pairs``: (N, P, 2) predicted endpoints in visible pair
      - ``pred_comp_pairs``: (N, P, 2) predicted endpoints in complementary pair
      - ``obs_vis_pairs``: (N, 2) visible goal pair
      - ``fetch_goal_pair``: callback taking row index ``i`` and returning TWO floats
        (the missing sin/cos goal pair only) when requested.

    Uses unchanged ``j223.decide_single_case`` on locally computed float64 visible
    squared distances. Computes complementary distances locally only if asking.
    """
    pv = np.asarray(pred_vis_pairs, dtype=np.float64)
    pc = np.asarray(pred_comp_pairs, dtype=np.float64)
    gv = np.asarray(obs_vis_pairs, dtype=np.float64)
    if pv.ndim != 3 or pv.shape[2] != 2 or pc.shape != pv.shape or gv.shape != (pv.shape[0], 2):
        raise ValueError(f"shape mismatch: pred_vis={pv.shape}, pred_comp={pc.shape}, obs_vis={gv.shape}")
    if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(pc)) and np.all(np.isfinite(gv))):
        raise ValueError("nonfinite inputs to run_raw_pair_policy")

    n = pv.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ask_mask = np.zeros(n, dtype=bool)
    sep_gaps = np.empty(n, dtype=np.float64)
    reads: list[int] = []

    for i in range(n):
        vis_sq_row = _pair_sq_dists(pv[i], gv[i])
        partial_choice, should_ask, sep_gap = j223.decide_single_case(vis_sq_row, threshold=threshold)
        sep_gaps[i] = sep_gap
        if should_ask:
            ask_mask[i] = True
            reads.append(i)
            comp_goal_pair = np.asarray(fetch_goal_pair(i), dtype=np.float64)
            if comp_goal_pair.shape != (2,) or not np.all(np.isfinite(comp_goal_pair)):
                raise ValueError(f"row {i}: invalid missing goal pair reply")
            comp_sq_row = _pair_sq_dists(pc[i], comp_goal_pair)
            choices[i] = int(np.argmin(vis_sq_row + comp_sq_row))
        else:
            choices[i] = partial_choice

    return choices, ask_mask, sep_gaps, reads


def evaluate_raw_view(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    obs_comp_pairs: np.ndarray,
    full_choices: np.ndarray,
    true_sq: np.ndarray,
    threshold: float = ASK_THRESHOLD,
) -> dict[str, Any]:
    """Run raw-pair policy with strict read-count enforcement and verify against J223 replay."""
    pv = np.asarray(pred_vis_pairs, dtype=np.float64)
    pc = np.asarray(pred_comp_pairs, dtype=np.float64)
    gv = np.asarray(obs_vis_pairs, dtype=np.float64)
    gc = np.asarray(obs_comp_pairs, dtype=np.float64)
    full_ch = np.asarray(full_choices, dtype=np.int32)
    truth = np.asarray(true_sq, dtype=np.float64)
    n = pv.shape[0]

    read_log: list[int] = []
    read_counts: dict[int, int] = {}

    def _fetch_goal_pair(idx: int) -> np.ndarray:
        if type(idx) is not int or idx < 0 or idx >= n:
            raise ValueError(f"invalid read index: {idx!r}")
        read_counts[idx] = read_counts.get(idx, 0) + 1
        if read_counts[idx] > 1:
            raise ValueError(f"duplicate missing-pair read for row {idx}")
        read_log.append(idx)
        pair = gc[idx].copy()
        if pair.shape != (2,):
            raise ValueError(f"missing goal pair must have shape (2,), got {pair.shape}")
        return pair

    pol_ch, ask_mask, sep_gaps, pol_reads = run_raw_pair_policy(
        pv, pc, gv, _fetch_goal_pair, threshold=threshold
    )

    requested = np.flatnonzero(ask_mask).tolist()
    if read_log != pol_reads:
        raise ValueError("raw-pair read log mismatch")
    if set(read_log) != set(requested) or len(read_log) != len(requested):
        raise ValueError("expected exactly one read per requested index and none otherwise")
    if any(c != 1 for c in read_counts.values()):
        raise ValueError("duplicate read detected")

    # Verify against J223 evaluate_view replay using squared distances computed from raw pairs
    vis_sq = np.sum((pv - gv[:, None, :]) ** 2, axis=-1, dtype=np.float64)
    comp_sq = np.sum((pc - gc[:, None, :]) ** 2, axis=-1, dtype=np.float64)
    j223_res = j223.evaluate_view(vis_sq, comp_sq, full_ch, truth, threshold=threshold)

    if j223_res["reads"] != pol_reads:
        raise ValueError("J223 replay reads mismatch")
    if j223_res["ask_mask"] != ask_mask.tolist():
        raise ValueError("J223 replay ask_mask mismatch")
    if not np.allclose(j223_res["sep_gaps"], sep_gaps, rtol=0.0, atol=1e-15):
        raise ValueError("J223 replay sep_gaps mismatch")
    if j223_res["policy"]["choices"] != pol_ch.tolist():
        raise ValueError("J223 replay choices mismatch")

    return j223_res


def _aggregate_paired_totals(seeds_out: list[dict[str, Any]]) -> dict[str, Any]:
    """Total counts and rates across paired views (not independent samples)."""
    cells = [sr["views"][v] for sr in seeds_out for v in VIEWS]
    total_cases = sum(c["total"] for c in cells)
    total_asks = sum(c["ask_count"] for c in cells)
    pol_ok = sum(c["policy"]["success_count"] for c in cells)
    never_ok = sum(c["never_ask"]["success_count"] for c in cells)
    always_ok = sum(c["always_ask"]["success_count"] for c in cells)
    full_ok = sum(c["full_64d"]["success_count"] for c in cells)
    res_ok = sum(c["residual_matched"]["success_count"] for c in cells)
    uniform_expected = sum(c["matched_uniform"]["expected_success_rate"] * c["total"] for c in cells)
    recoveries = sum(c["comparisons"]["recoveries_vs_never"] for c in cells)
    harms = sum(c["comparisons"]["harms_vs_never"] for c in cells)
    wrong_stops = sum(c["comparisons"]["wrong_stops_vs_always"] for c in cells)
    gains_vs_always = sum(c["comparisons"]["gains_vs_always"] for c in cells)

    return {
        "note": "Aggregated across paired x_only/y_only views (not independent).",
        "total_cells": len(cells),
        "total_cases": int(total_cases),
        "ask_count": int(total_asks),
        "ask_rate": float(total_asks / total_cases),
        "policy_success_count": int(pol_ok),
        "policy_success_rate": float(pol_ok / total_cases),
        "never_success_count": int(never_ok),
        "never_success_rate": float(never_ok / total_cases),
        "always_success_count": int(always_ok),
        "always_success_rate": float(always_ok / total_cases),
        "full_64d_success_count": int(full_ok),
        "full_64d_success_rate": float(full_ok / total_cases),
        "matched_uniform_expected_rate": float(uniform_expected / total_cases),
        "residual_success_count": int(res_ok),
        "residual_success_rate": float(res_ok / total_cases),
        "recoveries_vs_never": int(recoveries),
        "harms_vs_never": int(harms),
        "wrong_stops_vs_always": int(wrong_stops),
        "gains_vs_always": int(gains_vs_always),
        "gain_vs_never": float((pol_ok - never_ok) / total_cases),
        "loss_vs_always": float((always_ok - pol_ok) / total_cases),
        "gain_vs_uniform": float((pol_ok - uniform_expected) / total_cases),
        "gain_vs_residual": float((pol_ok - res_ok) / total_cases),
    }


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Independently validate seed records, raw-pair policy replay, controls, and gates."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("invalid experiment or protocol")
    seed_records = payload.get("seed_records")
    if not isinstance(seed_records, list) or tuple(int(r["seed"]) for r in seed_records) != SEEDS:
        raise ValueError(f"expected seed_records for seeds {SEEDS}")

    j222_evals = [j222.evaluate_seed_record(rec) for rec in seed_records]
    distinct_final = len({r["planner"]["final_fingerprint"] for r in seed_records}) == len(SEEDS)
    distinct_avg = len({r["planner"]["averaged_fingerprint"] for r in seed_records}) == len(SEEDS)
    all_split_ok = all(ev["split_passed"] for ev in j222_evals)
    all_oracle_ok = all(ev["oracle_perfect"] for ev in j222_evals)
    all_full_ge_95 = all(ev["full_ge_95"] for ev in j222_evals)
    structural_passed = bool(
        distinct_final and distinct_avg and all_split_ok and all_oracle_ok and all_full_ge_95
    )

    recomputed_results: list[dict[str, Any]] = []
    for rec in seed_records:
        seed = int(rec["seed"])
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        full_ch = np.asarray(rec["full"]["choices"], dtype=np.int32)
        views_out: dict[str, Any] = {}
        for view_name in VIEWS:
            comp_name = COMPLEMENTARY_VIEW[view_name]
            pv = np.asarray(rec["views"][view_name]["pred_pairs"], dtype=np.float64)
            pc = np.asarray(rec["views"][comp_name]["pred_pairs"], dtype=np.float64)
            gv = np.asarray(rec["views"][view_name]["obs_pairs"], dtype=np.float64)
            gc = np.asarray(rec["views"][comp_name]["obs_pairs"], dtype=np.float64)
            views_out[view_name] = evaluate_raw_view(pv, pc, gv, gc, full_ch, true_sq)
        recomputed_results.append({"seed": seed, "views": views_out})

    if "results" in payload and payload["results"] != recomputed_results:
        raise ValueError("stored results mismatch raw-pair replay")

    all_gates = [sr["views"][v]["gates"] for sr in recomputed_results for v in VIEWS]
    useful_passed = bool(structural_passed and all(g["useful_passed"] for g in all_gates))
    stronger_passed = bool(useful_passed and all(g["stronger_passed"] for g in all_gates))
    zero_wrong_stops = bool(all(g["zero_wrong_stops"] for g in all_gates))

    computed_summary = {
        "distinct_final_fingerprints": bool(distinct_final),
        "distinct_averaged_fingerprints": bool(distinct_avg),
        "all_split_passed": bool(all_split_ok),
        "all_oracle_perfect": bool(all_oracle_ok),
        "all_full_ge_95": bool(all_full_ge_95),
        "structural_passed": structural_passed,
        "useful_passed": useful_passed,
        "stronger_passed": stronger_passed,
        "zero_wrong_stops": zero_wrong_stops,
        "paired_totals": _aggregate_paired_totals(recomputed_results),
    }
    if "summary" in payload and payload["summary"] != computed_summary:
        raise ValueError("inconsistent summary in payload")
    return computed_summary


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    pt = s["paired_totals"]
    lines = [
        f"# {EXPERIMENT_NAME}: Prospective Missing-Coordinate Requests",
        "",
        f"- **Structural / full checks (`>=95%` full, distinct final/avg, split, oracle):** {'PASS' if s['structural_passed'] else 'FAIL'}",
        f"- **Useful gate:** {'PASS' if s['useful_passed'] else 'FAIL'}",
        f"- **Stronger gate (also beats residual by >=1pp each):** {'PASS' if s['stronger_passed'] else 'FAIL'}",
        f"- **Zero wrong stops (all cells):** {'YES' if s['zero_wrong_stops'] else 'NO'}",
        f"- **Distinct final / averaged fingerprints:** `{s['distinct_final_fingerprints']}` / `{s['distinct_averaged_fingerprints']}`",
        "",
        "## Protocol",
        f"- Three new planner fits via unchanged J222 `run_seed` for seeds `{list(SEEDS)}` sequentially under one local GPU lease (`{j222.TRAINABLE_PARAM_COUNT}` params, `{j222.TRAIN_STEPS}` Adam steps, tail average `1801..2000`).",
        f"- Both views `{list(VIEWS)}` separately, `{TEST_TOTAL}` starts each.",
        f"- Pure single-case policy receives only predicted endpoints in both projected pairs, visible goal pair, and indexed callback returning the two-float missing goal pair on request. Computes float64 squared distances locally and applies unchanged J223 `decide_single_case` (`sqrt(d2_second) - sqrt(d2_first) <= {ASK_THRESHOLD}`).",
        "- Exact read count enforced: one read per requested index, zero otherwise. Verified against J223 `evaluate_view` replay.",
        "- Scoring: exact plan on full 64D simulator `L2 <= 0.10` (`sq_dist <= 0.01`) including equivalents.",
        f"- Useful gate: structural/full checks AND each seed/view asks `<={100*MAX_ASK_RATE:.0f}%`, loses `<={100*MAX_LOSS_VS_ALWAYS:.0f}pp` vs always ask, gains `>={100*MIN_GAIN_VS_UNIFORM:.0f}pp` vs matched uniform.",
        f"- Stronger gate: useful AND gains `>={100*MIN_GAIN_VS_RESIDUAL:.0f}pp` vs matched-count residual control in every seed/view.",
        "",
        "## Per-Seed / Per-View Results",
        "",
        "| Seed | View | Ask | Policy | Never | Always | Full 64D | Uniform | Residual | Rec/Harm vs Never | Wrong Stops | vs Uniform | vs Residual | Useful | Stronger |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|",
    ]
    for sr in payload["results"]:
        seed = sr["seed"]
        for view_name in VIEWS:
            vr = sr["views"][view_name]
            c = vr["comparisons"]
            g = vr["gates"]
            lines.append(
                f"| {seed} | {view_name} | "
                f"{vr['ask_count']}/{vr['total']} ({100*vr['ask_rate']:.2f}%) | "
                f"{100*vr['policy']['success_rate']:.2f}% | "
                f"{100*vr['never_ask']['success_rate']:.2f}% | "
                f"{100*vr['always_ask']['success_rate']:.2f}% | "
                f"{100*vr['full_64d']['success_rate']:.2f}% | "
                f"{100*vr['matched_uniform']['expected_success_rate']:.2f}% | "
                f"{100*vr['residual_matched']['success_rate']:.2f}% | "
                f"+{c['recoveries_vs_never']}/-{c['harms_vs_never']} | "
                f"{c['wrong_stops_vs_always']} | "
                f"{100*c['gain_vs_uniform']:+.2f}pp | "
                f"{100*c['gain_vs_residual']:+.2f}pp | "
                f"{'PASS' if g['useful_passed'] else 'FAIL'} | "
                f"{'PASS' if g['stronger_passed'] else 'FAIL'} |"
            )

    lines.extend([
        "",
        "## Total Across Paired Views (not independent)",
        "",
        f"- Cases: `{pt['total_cases']}` across `{pt['total_cells']}` paired seed/view cells.",
        f"- Ask: `{pt['ask_count']}/{pt['total_cases']}` (`{100*pt['ask_rate']:.2f}%`)",
        f"- Policy: `{pt['policy_success_count']}/{pt['total_cases']}` (`{100*pt['policy_success_rate']:.2f}%`)",
        f"- Never: `{pt['never_success_count']}/{pt['total_cases']}` (`{100*pt['never_success_rate']:.2f}%`)",
        f"- Always: `{pt['always_success_count']}/{pt['total_cases']}` (`{100*pt['always_success_rate']:.2f}%`)",
        f"- Full 64D: `{pt['full_64d_success_count']}/{pt['total_cases']}` (`{100*pt['full_64d_success_rate']:.2f}%`)",
        f"- Matched uniform expected: `{100*pt['matched_uniform_expected_rate']:.2f}%` (policy `{100*pt['gain_vs_uniform']:+.2f}pp`)",
        f"- Residual matched: `{pt['residual_success_count']}/{pt['total_cases']}` (`{100*pt['residual_success_rate']:.2f}%`, policy `{100*pt['gain_vs_residual']:+.2f}pp`)",
        f"- Loss vs always: `{100*pt['loss_vs_always']:.2f}pp` | Recoveries/harms vs never: `+{pt['recoveries_vs_never']}/-{pt['harms_vs_never']}` | Wrong stops vs always: `{pt['wrong_stops_vs_always']}`",
        "",
        "## Limits",
        "- Handwritten fixed threshold rule over supplied 16-plan search and continuous goal projections; trusted raw-pair answers.",
        "- No claim of a learned query policy.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    seed_records = [j222.run_seed(seed) for seed in SEEDS]
    results: list[dict[str, Any]] = []
    for rec in seed_records:
        j222.evaluate_seed_record(rec)
        seed = int(rec["seed"])
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        full_ch = np.asarray(rec["full"]["choices"], dtype=np.int32)
        views_out: dict[str, Any] = {}
        for view_name in VIEWS:
            comp_name = COMPLEMENTARY_VIEW[view_name]
            pv = np.asarray(rec["views"][view_name]["pred_pairs"], dtype=np.float64)
            pc = np.asarray(rec["views"][comp_name]["pred_pairs"], dtype=np.float64)
            gv = np.asarray(rec["views"][view_name]["obs_pairs"], dtype=np.float64)
            gc = np.asarray(rec["views"][comp_name]["obs_pairs"], dtype=np.float64)
            views_out[view_name] = evaluate_raw_view(pv, pc, gv, gc, full_ch, true_sq)
        results.append({"seed": seed, "views": views_out})

    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "seed_records": seed_records,
        "results": results,
    }
    summary = evaluate_payload(payload)
    payload["summary"] = summary
    evaluate_payload(payload)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "fresh-coordinate.json"
    out_md = out_dir / "fresh-coordinate.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(payload), encoding="utf-8")

    print(
        f"{EXPERIMENT_NAME}: structural={'PASS' if summary['structural_passed'] else 'FAIL'} "
        f"useful={'PASS' if summary['useful_passed'] else 'FAIL'} "
        f"stronger={'PASS' if summary['stronger_passed'] else 'FAIL'} "
        f"zero_wrong_stops={'YES' if summary['zero_wrong_stops'] else 'NO'} -> {out_json}"
    )


if __name__ == "__main__":
    main()
