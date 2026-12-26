"""J223: Does partial-plan separation identify the need to ask?

Retrospective CPU diagnostic using J222 saved archives only (no training, no
GPU, no supplied situation list). Tests both archives separately (never pooled)
across seeds 238, 239, 240 and views x_only, y_only separately (512 starts each).

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.missing_coordinate [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import partial_goal as j222

EXPERIMENT_NAME = "J223-missing-coordinate"
ARCHIVE_NAMES = (
    ("primary", "partial-goal.json"),
    ("repeat", "partial-goal-repeat.json"),
)
SEEDS = j222.SEEDS  # (238, 239, 240)
VIEWS = j222.VIEWS  # ("x_only", "y_only")
COMPLEMENTARY_VIEW: dict[str, str] = {
    "x_only": "y_only",
    "y_only": "x_only",
}
TEST_TOTAL = j222.TEST_TOTAL  # 512
NUM_PLANS = j222.NUM_PLANS  # 16
ENDPOINT_TOL = j222.ENDPOINT_TOL  # 0.10
TOL_SQ = j222.TOL_SQ  # 0.01

ASK_THRESHOLD = 0.04  # Fixed: 40% of ENDPOINT_TOL (0.10)
MAX_ASK_RATE = 0.50
MAX_LOSS_VS_ALWAYS = 0.02
MIN_GAIN_VS_UNIFORM = 0.03
MIN_GAIN_VS_RESIDUAL = 0.01

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "archives": [name for _, name in ARCHIVE_NAMES],
        "seeds": list(SEEDS),
        "views": list(VIEWS),
        "test_total": TEST_TOTAL,
        "num_plans": NUM_PLANS,
        "endpoint_tol": ENDPOINT_TOL,
        "tol_sq": TOL_SQ,
        "ask_threshold": ASK_THRESHOLD,
        "max_ask_rate": MAX_ASK_RATE,
        "max_loss_vs_always": MAX_LOSS_VS_ALWAYS,
        "min_gain_vs_uniform": MIN_GAIN_VS_UNIFORM,
        "min_gain_vs_residual": MIN_GAIN_VS_RESIDUAL,
    }


def decide_single_case(vis_sq_row: np.ndarray, threshold: float = ASK_THRESHOLD) -> tuple[int, bool, float]:
    """Single-case decision seeing ONLY the 16 visible-pair predicted squared distances.

    Returns:
        partial_choice: argmin plan ID (tie smallest ID).
        should_ask: True iff sqrt(d2_second) - sqrt(d2_first) <= threshold.
        sep_gap: sqrt(d2_second) - sqrt(d2_first) in float64.
    """
    row = np.asarray(vis_sq_row, dtype=np.float64)
    if row.ndim != 1 or row.shape[0] < 2:
        raise ValueError(f"expected 1D row with >=2 plans, got {row.shape}")
    if not np.all(np.isfinite(row)) or np.any(row < 0.0):
        raise ValueError("nonfinite or negative squared distances in decide_single_case")
    partial_choice = int(np.argmin(row))
    sorted_sq = np.sort(row)
    sep_gap = float(np.sqrt(sorted_sq[1]) - np.sqrt(sorted_sq[0]))
    should_ask = bool(sep_gap <= threshold)
    return partial_choice, should_ask, sep_gap


def run_masked_policy(
    vis_sq_dists: np.ndarray,
    fetch_complementary: Callable[[int], np.ndarray],
    threshold: float = ASK_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Run the single-case separation policy with strictly masked complementary access.

    Calls ``fetch_complementary(i)`` ONLY for rows where ``should_ask`` is True.
    """
    vis = np.asarray(vis_sq_dists, dtype=np.float64)
    if vis.ndim != 2 or vis.shape[1] < 2:
        raise ValueError(f"expected 2D visible squared distances, got {vis.shape}")
    n = vis.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ask_mask = np.zeros(n, dtype=bool)
    sep_gaps = np.empty(n, dtype=np.float64)
    reads: list[int] = []

    for i in range(n):
        partial_choice, should_ask, sep_gap = decide_single_case(vis[i], threshold=threshold)
        sep_gaps[i] = sep_gap
        if should_ask:
            ask_mask[i] = True
            reads.append(i)
            comp_row = np.asarray(fetch_complementary(i), dtype=np.float64)
            if comp_row.shape != vis[i].shape or not np.all(np.isfinite(comp_row)) or np.any(comp_row < 0.0):
                raise ValueError(f"row {i}: invalid complementary squared distances")
            choices[i] = int(np.argmin(vis[i] + comp_row))
        else:
            choices[i] = partial_choice
    return choices, ask_mask, sep_gaps, reads


def residual_matched_mask(vis_sq_dists: np.ndarray, ask_count: int) -> np.ndarray:
    """Descriptive batch control: ask the ``ask_count`` rows with largest min residual.

    Ties are broken by earliest row index.
    """
    vis = np.asarray(vis_sq_dists, dtype=np.float64)
    n = vis.shape[0]
    if ask_count < 0 or ask_count > n:
        raise ValueError(f"invalid ask_count {ask_count} for n={n}")
    mask = np.zeros(n, dtype=bool)
    if ask_count == 0:
        return mask
    min_res = np.min(vis, axis=1)
    # Stable sort descending by min_res; earliest row wins ties.
    order = np.argsort(-min_res, kind="mergesort")
    mask[order[:ask_count]] = True
    return mask


def evaluate_view(
    vis_sq: np.ndarray,
    comp_sq: np.ndarray,
    full_choices: np.ndarray,
    true_sq: np.ndarray,
    threshold: float = ASK_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate policy and all controls on one (seed, view) cell."""
    vis = np.asarray(vis_sq, dtype=np.float64)
    comp = np.asarray(comp_sq, dtype=np.float64)
    full_ch = np.asarray(full_choices, dtype=np.int32)
    truth = np.asarray(true_sq, dtype=np.float64)
    n = vis.shape[0]
    rows = np.arange(n)

    read_log: list[int] = []

    def _fetch(idx: int) -> np.ndarray:
        read_log.append(idx)
        return comp[idx]

    pol_ch, ask_mask, sep_gaps, pol_reads = run_masked_policy(vis, _fetch, threshold=threshold)
    if read_log != pol_reads:
        raise ValueError("masked read log mismatch")
    if set(read_log) != set(np.flatnonzero(ask_mask).tolist()):
        raise ValueError("unrequested or missing complementary read detected")

    never_ch = np.argmin(vis, axis=1).astype(np.int32)
    always_ch = np.argmin(vis + comp, axis=1).astype(np.int32)

    ask_count = int(np.sum(ask_mask))
    ask_rate = float(ask_count / n)

    res_mask = residual_matched_mask(vis, ask_count)
    res_ch = np.where(res_mask, always_ch, never_ch).astype(np.int32)

    pol_ok = truth[rows, pol_ch] <= TOL_SQ
    never_ok = truth[rows, never_ch] <= TOL_SQ
    always_ok = truth[rows, always_ch] <= TOL_SQ
    full_ok = truth[rows, full_ch] <= TOL_SQ
    res_ok = truth[rows, res_ch] <= TOL_SQ

    pol_rate = float(np.mean(pol_ok))
    never_rate = float(np.mean(never_ok))
    always_rate = float(np.mean(always_ok))
    full_rate = float(np.mean(full_ok))
    res_rate = float(np.mean(res_ok))
    uniform_rate = float((1.0 - ask_rate) * never_rate + ask_rate * always_rate)

    recoveries_vs_never = int(np.sum(pol_ok & ~never_ok))
    harms_vs_never = int(np.sum(~pol_ok & never_ok))
    wrong_stops_vs_always = int(np.sum(~pol_ok & always_ok))
    gains_vs_always = int(np.sum(pol_ok & ~always_ok))

    gates = {
        "ask_le_50pct": bool(ask_rate <= MAX_ASK_RATE),
        "loss_vs_always_le_2pp": bool((always_rate - pol_rate) <= MAX_LOSS_VS_ALWAYS),
        "gain_vs_uniform_ge_3pp": bool((pol_rate - uniform_rate) >= MIN_GAIN_VS_UNIFORM),
        "gain_vs_residual_ge_1pp": bool((pol_rate - res_rate) >= MIN_GAIN_VS_RESIDUAL),
        "zero_wrong_stops": bool(wrong_stops_vs_always == 0),
    }
    gates["useful_passed"] = bool(
        gates["ask_le_50pct"] and gates["loss_vs_always_le_2pp"] and gates["gain_vs_uniform_ge_3pp"]
    )
    gates["stronger_passed"] = bool(gates["useful_passed"] and gates["gain_vs_residual_ge_1pp"])

    return {
        "ask_count": ask_count,
        "total": int(n),
        "ask_rate": ask_rate,
        "reads": pol_reads,
        "ask_mask": ask_mask.tolist(),
        "sep_gaps": sep_gaps.tolist(),
        "policy": {
            "choices": pol_ch.tolist(),
            "ok": pol_ok.tolist(),
            "success_count": int(np.sum(pol_ok)),
            "success_rate": pol_rate,
        },
        "never_ask": {
            "choices": never_ch.tolist(),
            "ok": never_ok.tolist(),
            "success_count": int(np.sum(never_ok)),
            "success_rate": never_rate,
        },
        "always_ask": {
            "choices": always_ch.tolist(),
            "ok": always_ok.tolist(),
            "success_count": int(np.sum(always_ok)),
            "success_rate": always_rate,
        },
        "full_64d": {
            "choices": full_ch.tolist(),
            "ok": full_ok.tolist(),
            "success_count": int(np.sum(full_ok)),
            "success_rate": full_rate,
        },
        "matched_uniform": {
            "expected_success_rate": uniform_rate,
        },
        "residual_matched": {
            "ask_mask": res_mask.tolist(),
            "choices": res_ch.tolist(),
            "ok": res_ok.tolist(),
            "success_count": int(np.sum(res_ok)),
            "success_rate": res_rate,
        },
        "comparisons": {
            "recoveries_vs_never": recoveries_vs_never,
            "harms_vs_never": harms_vs_never,
            "wrong_stops_vs_always": wrong_stops_vs_always,
            "gains_vs_always": gains_vs_always,
            "gain_vs_never": float(pol_rate - never_rate),
            "loss_vs_always": float(always_rate - pol_rate),
            "gain_vs_uniform": float(pol_rate - uniform_rate),
            "gain_vs_residual": float(pol_rate - res_rate),
            "gain_vs_full_64d": float(pol_rate - full_rate),
        },
        "gates": gates,
    }


def analyze_archive(archive_label: str, archive_filename: str, results_dir: Path) -> dict[str, Any]:
    """Load, validate via J222 replay, and analyze one J222 archive."""
    path = results_dir / archive_filename
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    j222.evaluate_payload(data)

    seeds_out: list[dict[str, Any]] = []
    for rec in data["seeds"]:
        seed = int(rec["seed"])
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        full_ch = np.asarray(rec["full"]["choices"], dtype=np.int32)
        views_out: dict[str, Any] = {}
        for view_name in VIEWS:
            comp_name = COMPLEMENTARY_VIEW[view_name]
            vis_sq = np.asarray(rec["views"][view_name]["observed"]["sq_dists"], dtype=np.float64)
            comp_sq = np.asarray(rec["views"][comp_name]["observed"]["sq_dists"], dtype=np.float64)
            views_out[view_name] = evaluate_view(vis_sq, comp_sq, full_ch, true_sq)
        seeds_out.append({"seed": seed, "views": views_out})

    all_gates = [s["views"][v]["gates"] for s in seeds_out for v in VIEWS]
    useful_passed = all(g["useful_passed"] for g in all_gates)
    stronger_passed = all(g["stronger_passed"] for g in all_gates)
    zero_wrong_stops = all(g["zero_wrong_stops"] for g in all_gates)

    return {
        "label": archive_label,
        "archive_name": archive_filename,
        "input_sha256": sha256,
        "seeds": seeds_out,
        "summary": {
            "useful_passed": bool(useful_passed),
            "stronger_passed": bool(stronger_passed),
            "zero_wrong_stops": bool(zero_wrong_stops),
        },
    }


def evaluate_payload(payload: dict[str, Any], results_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    """Independently validate and replay a J223 payload against the J222 archives."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("invalid experiment or protocol")
    archives = payload.get("archives")
    if not isinstance(archives, list) or len(archives) != len(ARCHIVE_NAMES):
        raise ValueError("expected both primary and repeat archives")
    recomputed_archives = [
        analyze_archive(label, fname, results_dir) for label, fname in ARCHIVE_NAMES
    ]
    for stored, rec in zip(archives, recomputed_archives):
        if stored != rec:
            raise ValueError(f"archive {rec['label']} payload mismatch")

    useful_passed = all(a["summary"]["useful_passed"] for a in recomputed_archives)
    stronger_passed = all(a["summary"]["stronger_passed"] for a in recomputed_archives)
    zero_wrong_stops = all(a["summary"]["zero_wrong_stops"] for a in recomputed_archives)
    computed_summary = {
        "useful_passed": bool(useful_passed),
        "stronger_passed": bool(stronger_passed),
        "zero_wrong_stops": bool(zero_wrong_stops),
    }
    if "summary" in payload and payload["summary"] != computed_summary:
        raise ValueError("inconsistent summary in payload")
    return computed_summary


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        f"# {EXPERIMENT_NAME}: Does partial-plan separation identify the need to ask?",
        "",
        f"- **Useful gate:** {'PASS' if s['useful_passed'] else 'FAIL'}",
        f"- **Stronger gate (also beats residual by >=1pp each):** {'PASS' if s['stronger_passed'] else 'FAIL'}",
        f"- **Zero wrong stops (all cells):** {'YES' if s['zero_wrong_stops'] else 'NO'}",
        "",
        "## Protocol",
        f"- Retrospective CPU diagnostic on J222 saved archives (`{ARCHIVE_NAMES[0][1]}` and `{ARCHIVE_NAMES[1][1]}`), evaluated separately (never pooled).",
        f"- Seeds `{list(SEEDS)}`, views `{list(VIEWS)}`, `{TEST_TOTAL}` starts each.",
        f"- Single-case rule: ask for the complementary goal pair iff `sqrt(d2_second) - sqrt(d2_first) <= {ASK_THRESHOLD}` (fixed, 40% of `{ENDPOINT_TOL}`).",
        "- Masked access via indexed callback; verified zero unrequested complementary reads.",
        "- Scoring: original full 64D simulator squared distance `<= 0.01` including equivalents.",
        f"- Useful gate: each seed/view/archive asks `<={100*MAX_ASK_RATE:.0f}%`, loses `<={100*MAX_LOSS_VS_ALWAYS:.0f}pp` vs always ask, gains `>={100*MIN_GAIN_VS_UNIFORM:.0f}pp` vs matched uniform.",
        f"- Stronger gate: useful AND gains `>={100*MIN_GAIN_VS_RESIDUAL:.0f}pp` vs matched-count residual control in every cell.",
        "",
        "## Results (per archive, seed, view)",
        "",
    ]
    for arch in payload["archives"]:
        lines.extend([
            f"### Archive: `{arch['label']}` (`{arch['archive_name']}`, sha256 `{arch['input_sha256'][:16]}...`)",
            f"- Useful: `{'PASS' if arch['summary']['useful_passed'] else 'FAIL'}` | Stronger: `{'PASS' if arch['summary']['stronger_passed'] else 'FAIL'}` | Zero wrong stops: `{'YES' if arch['summary']['zero_wrong_stops'] else 'NO'}`",
            "",
            "| Seed | View | Ask | Policy | Never | Always | Full 64D | Uniform | Residual | Rec/Harm vs Never | Wrong Stops | vs Uniform | vs Residual | Useful | Stronger |",
            "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|",
        ])
        for sr in arch["seeds"]:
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
        lines.append("")
    lines.extend([
        "## Limits",
        "- Handwritten fixed threshold rule over supplied 16-plan search and continuous goal projections.",
        "- No claim of a learned query policy or generalization to new worlds.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT_NAME)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)

    archives = [analyze_archive(label, fname, args.results_dir) for label, fname in ARCHIVE_NAMES]
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "archives": archives,
    }
    summary = evaluate_payload(payload, results_dir=args.results_dir)
    payload["summary"] = summary
    evaluate_payload(payload, results_dir=args.results_dir)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "missing-coordinate.json"
    out_md = out_dir / "missing-coordinate.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(payload), encoding="utf-8")

    print(
        f"{EXPERIMENT_NAME}: useful={'PASS' if summary['useful_passed'] else 'FAIL'} "
        f"stronger={'PASS' if summary['stronger_passed'] else 'FAIL'} "
        f"zero_wrong_stops={'YES' if summary['zero_wrong_stops'] else 'NO'} -> {out_json}"
    )


if __name__ == "__main__":
    main()
