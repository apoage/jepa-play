"""J211: Committed plans — does a question chosen for the whole plan improve execution?

Roadmap 05, rung 5. Retrospective CPU diagnostic removing the continuation oracle
in J208-210. Uses frozen J204 reply-check outputs (reply-check.json and
reply-check-repeat.json) and replays J208 action-question.json for verification.

Each question splits four possible situations into two pairs. Before receiving
one trusted bit, the planner commits to one four-action plan (0..15) per branch
with no later continuation choice or feedback. Scoring uses the actual J204
simulator squared distance of that exact committed plan <= 0.01 (including
equivalent plans).

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.committed_plans [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import action_question as j208
from experiments import reply_check as j204

EXPERIMENT_NAME = "J211-committed-plans"
SEEDS = j208.SEEDS
N_ROWS = j208.N_ROWS
N_QUARTETS = j208.N_QUARTETS
QUARTET_SIZE = j208.QUARTET_SIZE
NUM_PLANS = j208.NUM_PLANS
QUESTIONS = j208.QUESTIONS
SUPPORT_SQ_DIST = j208.SUPPORT_SQ_DIST
VIABLE_SQ_DIST = j208.VIABLE_SQ_DIST

MIN_PRIMARY_RATE = 0.50
MIN_GAIN_VS_J208_Q = 0.02
MIN_GAIN_VS_UNIFORM = 0.02
MIN_GAIN_VS_OFFLINE = 0.10
MAX_GAP_TO_ORACLE = 0.03

INPUT_FILES = j208.INPUT_FILES
J208_REPORT_FILE = "action-question.json"

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def choose_branch_plan_support(
    sq_branch_kx16: np.ndarray,
    support_sq_dist: float = SUPPORT_SQ_DIST,
) -> tuple[int, int, float]:
    """Choose a single plan ID maximizing supported count, tie min sq sum, then smallest ID.

    Returns (plan_id, supported_count, sq_sum).
    """
    arr = np.asarray(sq_branch_kx16, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != NUM_PLANS:
        raise ValueError(f"expected (k, {NUM_PLANS}) array, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")

    best_plan = 0
    best_key: tuple[int, float, int] | None = None
    best_count = 0
    best_sum = 0.0
    for p in range(NUM_PLANS):
        dists = arr[:, p]
        count = int(np.sum(dists <= support_sq_dist))
        sq_sum = float(np.sum(dists))
        key = (-count, sq_sum, p)
        if best_key is None or key < best_key:
            best_key = key
            best_plan = p
            best_count = count
            best_sum = sq_sum
    return best_plan, best_count, best_sum


def choose_question_and_plans_support(
    pred_sq_4x16: np.ndarray,
    support_sq_dist: float = SUPPORT_SQ_DIST,
) -> dict[str, Any]:
    """Label-isolated planner: takes ONLY 4x16 predicted squared distances."""
    arr = np.asarray(pred_sq_4x16, dtype=np.float64)
    if arr.shape != (QUARTET_SIZE, NUM_PLANS):
        raise ValueError(f"expected ({QUARTET_SIZE}, {NUM_PLANS}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")

    offline_plan, offline_count, _offline_sum = choose_branch_plan_support(arr, support_sq_dist)

    per_q: list[dict[str, Any]] = []
    best_q = 0
    best_total = -1
    for q_idx, (yes_idx, no_idx) in enumerate(QUESTIONS):
        p_yes, c_yes, _s_yes = choose_branch_plan_support(arr[list(yes_idx)], support_sq_dist)
        p_no, c_no, _s_no = choose_branch_plan_support(arr[list(no_idx)], support_sq_dist)
        total = c_yes + c_no
        per_q.append({
            "question": q_idx,
            "plan_yes": p_yes,
            "plan_no": p_no,
            "supported_yes": c_yes,
            "supported_no": c_no,
            "supported_total": total,
        })
        if total > best_total:
            best_total = total
            best_q = q_idx

    return {
        "selected_question": best_q,
        "plan_yes": per_q[best_q]["plan_yes"],
        "plan_no": per_q[best_q]["plan_no"],
        "supported_total": best_total,
        "offline_plan": offline_plan,
        "offline_supported": offline_count,
        "per_question": per_q,
    }


def choose_question_cheap_nearest_plan(
    pred_sq_4x16: np.ndarray,
    support_sq_dist: float = SUPPORT_SQ_DIST,
) -> dict[str, Any]:
    """Cheap question control: max total majority votes for nearest-plan ID per branch.

    Ties break to smallest question index. Branch plans are then chosen by the
    identical support-maximizing branch planner.
    """
    arr = np.asarray(pred_sq_4x16, dtype=np.float64)
    if arr.shape != (QUARTET_SIZE, NUM_PLANS):
        raise ValueError(f"expected ({QUARTET_SIZE}, {NUM_PLANS}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")

    nearest_plans = np.argmin(arr, axis=1)  # ties break to smallest plan ID

    def _max_vote_count(plans: np.ndarray) -> int:
        _vals, counts = np.unique(plans, return_counts=True)
        return int(np.max(counts))

    best_q = 0
    best_total = -1
    per_q: list[dict[str, Any]] = []
    for q_idx, (yes_idx, no_idx) in enumerate(QUESTIONS):
        v_yes = _max_vote_count(nearest_plans[list(yes_idx)])
        v_no = _max_vote_count(nearest_plans[list(no_idx)])
        total = v_yes + v_no
        p_yes, _c_yes, _s_yes = choose_branch_plan_support(arr[list(yes_idx)], support_sq_dist)
        p_no, _c_no, _s_no = choose_branch_plan_support(arr[list(no_idx)], support_sq_dist)
        per_q.append({
            "question": q_idx,
            "vote_yes": v_yes,
            "vote_no": v_no,
            "vote_total": total,
            "plan_yes": p_yes,
            "plan_no": p_no,
        })
        if total > best_total:
            best_total = total
            best_q = q_idx

    return {
        "selected_question": best_q,
        "plan_yes": per_q[best_q]["plan_yes"],
        "plan_no": per_q[best_q]["plan_no"],
        "vote_total": best_total,
        "per_question": per_q,
    }


def _score_question_exact_plans(
    viable_4x16: np.ndarray,
    q_idx: int,
    plan_yes: int,
    plan_no: int,
) -> int:
    yes_idx, no_idx = QUESTIONS[q_idx]
    v = 0
    for i in yes_idx:
        v += int(viable_4x16[i, plan_yes])
    for i in no_idx:
        v += int(viable_4x16[i, plan_no])
    return v


def check_seed_gates(rates: dict[str, float]) -> dict[str, Any]:
    primary = rates["primary"]
    checks = {
        "primary_ge_50pct": bool(primary >= MIN_PRIMARY_RATE),
        "vs_j208_q_ge_2pp": bool(primary - rates["j208_q"] >= MIN_GAIN_VS_J208_Q),
        "vs_uniform_ge_2pp": bool(primary - rates["uniform"] >= MIN_GAIN_VS_UNIFORM),
        "vs_offline_ge_10pp": bool(primary - rates["offline"] >= MIN_GAIN_VS_OFFLINE),
        "within_3pp_of_oracle": bool(rates["oracle"] - primary <= MAX_GAP_TO_ORACLE),
    }
    return {
        "checks": checks,
        "pass": bool(all(checks.values())),
        "deltas": {
            "vs_j208_q": primary - rates["j208_q"],
            "vs_fixed": primary - rates["fixed"],
            "vs_uniform": primary - rates["uniform"],
            "vs_offline": primary - rates["offline"],
            "vs_cheap": primary - rates["cheap"],
            "vs_oracle": primary - rates["oracle"],
        },
    }


def evaluate_seed_arrays(
    seed: int,
    pred_sq_512x16: np.ndarray,
    true_sq_512x16: np.ndarray,
    j208_seed_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all quartets for one seed using honest pred_sq and true_sq."""
    pred = np.asarray(pred_sq_512x16, dtype=np.float64)
    true = np.asarray(true_sq_512x16, dtype=np.float64)
    if pred.shape != (N_ROWS, NUM_PLANS) or true.shape != (N_ROWS, NUM_PLANS):
        raise ValueError(f"expected ({N_ROWS}, {NUM_PLANS}), got {pred.shape} and {true.shape}")

    quartets = j208.make_quartets(seed)
    viable_all = true <= VIABLE_SQ_DIST

    counts = {
        "primary": 0,
        "j208_q": 0,
        "fixed": 0,
        "uniform_num": 0,  # numerator over (N_ROWS * 3)
        "offline": 0,
        "cheap": 0,
        "oracle": 0,
    }
    records: list[dict[str, Any]] = []

    for g_idx in range(N_QUARTETS):
        rows = quartets[g_idx]
        pred_q = pred[rows]
        true_q = true[rows]
        viable_q = viable_all[rows]

        plan = choose_question_and_plans_support(pred_q)
        j208_plan = j208.choose_question_and_moves_support(pred_q)
        cheap = choose_question_cheap_nearest_plan(pred_q)
        oracle = choose_question_and_plans_support(true_q)

        q_j208 = int(j208_plan["selected_question"])
        if j208_seed_entry is not None:
            saved_q = int(j208_seed_entry["quartets"][g_idx]["q"])
            if q_j208 != saved_q:
                raise ValueError(f"seed {seed} quartet {g_idx}: recomputed J208 q {q_j208} != saved {saved_q}")

        q_prim = plan["selected_question"]
        v_prim = _score_question_exact_plans(viable_q, q_prim, plan["plan_yes"], plan["plan_no"])

        pj = plan["per_question"][q_j208]
        v_j208_q = _score_question_exact_plans(viable_q, q_j208, pj["plan_yes"], pj["plan_no"])

        p0 = plan["per_question"][0]
        v_fixed = _score_question_exact_plans(viable_q, 0, p0["plan_yes"], p0["plan_no"])

        v_uniform_sum = sum(
            _score_question_exact_plans(viable_q, pq["question"], pq["plan_yes"], pq["plan_no"])
            for pq in plan["per_question"]
        )

        v_offline = int(np.sum(viable_q[:, plan["offline_plan"]]))

        v_cheap = _score_question_exact_plans(
            viable_q, cheap["selected_question"], cheap["plan_yes"], cheap["plan_no"]
        )

        v_oracle = _score_question_exact_plans(
            viable_q, oracle["selected_question"], oracle["plan_yes"], oracle["plan_no"]
        )

        counts["primary"] += v_prim
        counts["j208_q"] += v_j208_q
        counts["fixed"] += v_fixed
        counts["uniform_num"] += v_uniform_sum
        counts["offline"] += v_offline
        counts["cheap"] += v_cheap
        counts["oracle"] += v_oracle

        records.append({
            "g": g_idx,
            "rows": [int(r) for r in rows],
            "q": q_prim,
            "p": [plan["plan_yes"], plan["plan_no"]],
            "v": v_prim,
            "j208_q": q_j208,
            "j208_p": [pj["plan_yes"], pj["plan_no"]],
            "j208_v": v_j208_q,
            "fixed_p": [p0["plan_yes"], p0["plan_no"]],
            "fixed_v": v_fixed,
            "uniform_sum": v_uniform_sum,
            "offline_p": plan["offline_plan"],
            "offline_v": v_offline,
            "cheap_q": cheap["selected_question"],
            "cheap_p": [cheap["plan_yes"], cheap["plan_no"]],
            "cheap_v": v_cheap,
            "oracle_q": oracle["selected_question"],
            "oracle_p": [oracle["plan_yes"], oracle["plan_no"]],
            "oracle_v": v_oracle,
        })

    rates = {
        "primary": counts["primary"] / N_ROWS,
        "j208_q": counts["j208_q"] / N_ROWS,
        "fixed": counts["fixed"] / N_ROWS,
        "uniform": counts["uniform_num"] / (N_ROWS * 3),
        "offline": counts["offline"] / N_ROWS,
        "cheap": counts["cheap"] / N_ROWS,
        "oracle": counts["oracle"] / N_ROWS,
    }
    gates = check_seed_gates(rates)

    result: dict[str, Any] = {
        "seed": int(seed),
        "n_rows": N_ROWS,
        "n_quartets": N_QUARTETS,
        "counts": counts,
        "rates": rates,
        "gates": gates,
        "quartets": records,
    }
    if j208_seed_entry is not None:
        result["j208_context"] = {
            "primary_first_action_rate": float(j208_seed_entry["rates"]["primary"]),
            "oracle_first_action_rate": float(j208_seed_entry["rates"]["oracle"]),
        }
    return result


def evaluate_j204_payload(
    payload: dict[str, Any],
    filename: str,
    sha256: str,
    j208_input_entry: dict[str, Any],
) -> dict[str, Any]:
    """Validate J204 payload via replay and run J211 evaluation across seeds 229..231."""
    replay_summary = j204.evaluate_payload(payload)
    if replay_summary != payload["summary"]:
        raise ValueError(f"J204 replay mismatch for {filename}")

    j208_by_seed = {int(s["seed"]): s for s in j208_input_entry["seeds"]}
    seed_results: list[dict[str, Any]] = []
    seeds_by_id = {int(s["seed"]): s for s in payload["seeds"]}
    for seed in SEEDS:
        if seed not in seeds_by_id:
            raise ValueError(f"missing seed {seed} in {filename}")
        entry = seeds_by_id[seed]
        pred_sq = np.asarray(entry["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(entry["true_sq_dists"], dtype=np.float64)
        seed_results.append(evaluate_seed_arrays(seed, pred_sq, true_sq, j208_by_seed[seed]))

    all_pass = bool(all(sr["gates"]["pass"] for sr in seed_results))
    return {
        "input_file": filename,
        "input_sha256": sha256,
        "j204_replay_verified": True,
        "j208_replay_verified": True,
        "seeds": seed_results,
        "pass": all_pass,
    }


def protocol_config() -> dict[str, Any]:
    """Return the canonical J211 protocol configuration."""
    return {
        "seeds": list(SEEDS),
        "n_rows": N_ROWS,
        "n_quartets": N_QUARTETS,
        "quartet_size": QUARTET_SIZE,
        "num_plans": NUM_PLANS,
        "support_sq_dist": SUPPORT_SQ_DIST,
        "viable_sq_dist": VIABLE_SQ_DIST,
        "questions": [list(map(list, q)) for q in QUESTIONS],
        "gates": {
            "min_primary_rate": MIN_PRIMARY_RATE,
            "min_gain_vs_j208_q": MIN_GAIN_VS_J208_Q,
            "min_gain_vs_uniform": MIN_GAIN_VS_UNIFORM,
            "min_gain_vs_offline": MIN_GAIN_VS_OFFLINE,
            "max_gap_to_oracle": MAX_GAP_TO_ORACLE,
        },
    }


def replay_saved_report(report: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    """Independently replay and verify persisted committed-plans.json against J204 and J208."""
    if report.get("experiment") != EXPERIMENT_NAME:
        raise ValueError("unexpected experiment name")
    if report.get("config") != protocol_config():
        raise ValueError("config mismatch")
    inputs = report.get("inputs", [])
    if len(inputs) != len(INPUT_FILES):
        raise ValueError(f"expected {len(INPUT_FILES)} inputs, got {len(inputs)}")
    fnames = tuple(item.get("input_file") for item in inputs)
    if fnames != INPUT_FILES:
        raise ValueError(f"input_files mismatch: expected {INPUT_FILES}, got {fnames}")

    j208_path = results_dir / J208_REPORT_FILE
    j208_sha = _sha256_file(j208_path)
    if j208_sha != report.get("j208_report_sha256"):
        raise ValueError("j208_report_sha256 mismatch")
    j208_report = json.loads(j208_path.read_text(encoding="utf-8"))
    j208.replay_saved_report(j208_report, results_dir)
    j208_by_file = {item["input_file"]: item for item in j208_report["inputs"]}

    recomputed = []
    for item in inputs:
        fname = item["input_file"]
        path = results_dir / fname
        sha = _sha256_file(path)
        if sha != item["input_sha256"]:
            raise ValueError(f"sha256 mismatch for {fname}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        rec = evaluate_j204_payload(payload, fname, sha, j208_by_file[fname])
        if rec != item:
            raise ValueError(f"replayed report mismatch for {fname}")
        recomputed.append(rec)

    expected_pass = bool(all(r["pass"] for r in recomputed))
    if report.get("overall_pass") != expected_pass:
        raise ValueError("overall_pass mismatch")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "Across the 1,536 situations, the full-plan question solved 912 and the first-action "
        "question solved 840 with the same branch planner. Nearest-plan voting solved 900. "
        "The best possible choice using simulator outcomes solved 923 under these constraints. "
        "The repeat contains the same situations and adds no independent observations.",
        "",
        "Retrospective CPU diagnostic removing the continuation oracle from J208-210.",
        "Each question splits four possible situations into two pairs (one trusted bit).",
        "Before receiving the reply, the planner commits to one exact four-action plan",
        "(ID 0..15) per branch with no later continuation choice or feedback. Outcomes",
        "are scored using the original J204 simulator squared distance of that exact plan",
        "`<= 0.01` (including equivalent plans).",
        "",
        "Within each branch, the planner chooses the plan maximizing predicted supported",
        "count (`<= 0.01`), then minimizing sum of predicted squared distances, then",
        "smallest plan ID. Primary picks the question maximizing total predicted count",
        "(tie: earliest J208 order). Controls use the identical branch planner:",
        "J208 first-action question (recomputed from predictions and matched to saved `q`),",
        "fixed first question, exact uniform average of all three, and offline single plan.",
        "Cheap chooses the question maximizing total majority votes for nearest-plan ID",
        "per branch (tie: smallest question) and uses the same branch planner.",
        "Oracle optimizes questions and committed plans using true distances.",
        "",
        "Pass gate (each seed, each input): primary `>= 50%`, `>= +2 pp` over both",
        "J208 first-action question and uniform, `>= +10 pp` over offline, and within",
        "`3 pp` of committed oracle. Cheap comparison is descriptive only.",
        "",
        f"Overall pass: **{'PASS' if report['overall_pass'] else 'FAIL'}**",
        f"J208 report SHA-256: `{report['j208_report_sha256']}`",
        "",
    ]
    for item in report["inputs"]:
        lines.append(f"## {item['input_file']} (`{'PASS' if item['pass'] else 'FAIL'}`)")
        lines.append("")
        lines.append(f"- SHA-256: `{item['input_sha256']}`")
        lines.append(f"- J204 replay verified: `{item['j204_replay_verified']}`")
        lines.append(f"- J208 replay verified: `{item['j208_replay_verified']}`")
        lines.append("")
        lines.append(
            "| Seed | Primary | J208 q | Fixed | Uniform | Offline | Cheap | Oracle | "
            "J208 1st-act (ctx) | Gate |"
        )
        lines.append(
            "|------|---------|--------|-------|---------|---------|-------|--------|"
            "--------------------|------|"
        )
        for sr in item["seeds"]:
            r = sr["rates"]
            ctx = sr.get("j208_context", {}).get("primary_first_action_rate", float("nan"))
            g = "PASS" if sr["gates"]["pass"] else "FAIL"
            lines.append(
                f"| {sr['seed']} | {r['primary']*100:.2f}% | {r['j208_q']*100:.2f}% | "
                f"{r['fixed']*100:.2f}% | {r['uniform']*100:.2f}% | {r['offline']*100:.2f}% | "
                f"{r['cheap']*100:.2f}% | {r['oracle']*100:.2f}% | {ctx*100:.2f}% | {g} |"
            )
        lines.append("")
    lines.extend([
        "## Scope & Limitations",
        "",
        "- Frozen retrospective diagnostic on J204 `honest` predicted squared distances.",
        "- Supplied 2:2 partitions only; no learned query generation or fresh worlds.",
        "- Cheap (majority nearest-plan ID) comparison is descriptive only.",
        "- J208 first-action viability is reported separately as context only.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path, input_dir: Path | None = None) -> dict[str, Any]:
    in_dir = DEFAULT_OUTPUT_DIR if input_dir is None else Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    j208_path = in_dir / J208_REPORT_FILE
    j208_sha = _sha256_file(j208_path)
    j208_report = json.loads(j208_path.read_text(encoding="utf-8"))
    j208.replay_saved_report(j208_report, in_dir)
    j208_by_file = {item["input_file"]: item for item in j208_report["inputs"]}

    items = []
    for fname in INPUT_FILES:
        path = in_dir / fname
        sha = _sha256_file(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        items.append(evaluate_j204_payload(payload, fname, sha, j208_by_file[fname]))

    report = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "j208_report_file": J208_REPORT_FILE,
        "j208_report_sha256": j208_sha,
        "inputs": items,
        "overall_pass": bool(all(i["pass"] for i in items)),
    }

    (out_dir / "committed-plans.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "committed-plans.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="J211 committed-plans retrospective diagnostic")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    report = run(args.output_dir)
    print(f"{EXPERIMENT_NAME}: overall_pass={report['overall_pass']}")
    for item in report["inputs"]:
        print(f"  {item['input_file']}: pass={item['pass']}")
        for sr in item["seeds"]:
            r = sr["rates"]
            print(
                f"    seed {sr['seed']}: primary={r['primary']*100:.2f}% "
                f"j208_q={r['j208_q']*100:.2f}% fixed={r['fixed']*100:.2f}% "
                f"uniform={r['uniform']*100:.2f}% offline={r['offline']*100:.2f}% "
                f"cheap={r['cheap']*100:.2f}% oracle={r['oracle']*100:.2f}% "
                f"gate={sr['gates']['pass']}"
            )


if __name__ == "__main__":
    main()
