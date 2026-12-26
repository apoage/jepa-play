"""J210: Question budget — when does the planner spend a scarce question?

Roadmap 05, rung 5. Frozen retrospective CPU diagnostic using J208
action-question.json and J204 reply-check outputs (reply-check.json and
reply-check-repeat.json).

All allocation arms freeze J208's primary question, branch moves, and offline
move. Each arm selects a budget of 64 out of 128 quartets to ask before seeing
any replies, with exact analytical expectation under uniform random selection
within the cutoff tie block.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.question_budget [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import action_question as j208

EXPERIMENT_NAME = "J210-question-budget"
SEEDS = j208.SEEDS
N_ROWS = j208.N_ROWS
N_QUARTETS = j208.N_QUARTETS
QUARTET_SIZE = j208.QUARTET_SIZE
NUM_PLANS = j208.NUM_PLANS
BUDGET = 64
SUPPORT_SQ_DIST = j208.SUPPORT_SQ_DIST
VIABLE_SQ_DIST = j208.VIABLE_SQ_DIST

MIN_GAIN_VS_UNIFORM = 0.05
MIN_GAIN_VS_OFFLINE = 0.10
MAX_GAP_TO_ORACLE = 0.02
MIN_GAIN_VS_CHEAP = 0.01
BUDGET_TOL = 1e-12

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


def allocation_weights(scores: np.ndarray, budget: int = BUDGET) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute inclusion probabilities summing to budget under tie-block uniform selection.

    Higher scores are selected first. Groups strictly above the cutoff score get
    weight 1.0, strictly below get 0.0, and the tie block shares the remaining
    budget uniformly.
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"expected 1D scores, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite allocation scores")
    n = len(arr)
    if not (0 <= budget <= n):
        raise ValueError(f"budget {budget} out of range [0, {n}]")

    if budget == 0:
        return np.zeros(n, dtype=np.float64), {
            "cutoff": None,
            "n_above": 0,
            "n_tie": 0,
            "n_below": n,
            "tie_prob": 0.0,
        }
    if budget == n:
        return np.ones(n, dtype=np.float64), {
            "cutoff": float(np.min(arr)) if n > 0 else None,
            "n_above": n,
            "n_tie": 0,
            "n_below": 0,
            "tie_prob": 1.0,
        }

    sorted_desc = np.sort(arr)[::-1]
    cutoff = float(sorted_desc[budget - 1])
    above = arr > cutoff
    tie = arr == cutoff
    below = arr < cutoff

    n_above = int(np.sum(above))
    n_tie = int(np.sum(tie))
    n_below = int(np.sum(below))
    remaining = budget - n_above
    tie_prob = float(remaining / n_tie) if n_tie > 0 else 0.0

    weights = np.zeros(n, dtype=np.float64)
    weights[above] = 1.0
    weights[tie] = tie_prob

    if abs(float(np.sum(weights)) - float(budget)) > BUDGET_TOL:
        raise ValueError(f"weights sum {float(np.sum(weights))} != budget {budget}")

    meta = {
        "cutoff": cutoff,
        "n_above": n_above,
        "n_tie": n_tie,
        "n_below": n_below,
        "tie_prob": tie_prob,
    }
    return weights, meta


def score_group_primary(pred_sq_4x16: np.ndarray, support_sq_dist: float = SUPPORT_SQ_DIST) -> int:
    """Label-isolated primary score: predicted supported rows gained (J208 primary - offline)."""
    plan = j208.choose_question_and_moves_support(pred_sq_4x16, support_sq_dist=support_sq_dist)
    return int(plan["supported_total"] - plan["offline_supported"])


def score_group_cheap(pred_sq_4x16: np.ndarray) -> int:
    """Label-isolated cheap score: nearest-plan first-move vote disagreement.

    Returns min(count voting plus, count voting minus), where nearest plan uses argmin
    (ties break to smaller plan index, minus first).
    """
    arr = np.asarray(pred_sq_4x16, dtype=np.float64)
    if arr.shape != (QUARTET_SIZE, NUM_PLANS):
        raise ValueError(f"expected ({QUARTET_SIZE}, {NUM_PLANS}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")
    nearest_plans = np.argmin(arr, axis=1)
    n_plus = int(np.sum(nearest_plans >= 8))
    n_minus = QUARTET_SIZE - n_plus
    return min(n_plus, n_minus)


def score_group_residual(pred_sq_4x16: np.ndarray) -> float:
    """Label-isolated residual score: largest across rows of nearest predicted squared distance."""
    arr = np.asarray(pred_sq_4x16, dtype=np.float64)
    if arr.shape != (QUARTET_SIZE, NUM_PLANS):
        raise ValueError(f"expected ({QUARTET_SIZE}, {NUM_PLANS}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")
    return float(np.max(np.min(arr, axis=1)))


def _score_distribution(scores: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "n_unique": int(len(np.unique(arr))),
    }


def _expected_viable(weights: np.ndarray, ask_v: np.ndarray, offline_v: np.ndarray) -> float:
    return float(np.sum(weights * ask_v + (1.0 - weights) * offline_v))


def check_seed_gates(rates: dict[str, float], weight_sums: dict[str, float]) -> dict[str, Any]:
    primary = rates["primary"]
    budget_ok = all(abs(weight_sums[k] - BUDGET) <= BUDGET_TOL for k in ("primary", "cheap", "residual", "uniform", "oracle"))
    checks = {
        "exact_budget": bool(budget_ok),
        "vs_uniform_ge_5pp": bool(primary - rates["uniform"] >= MIN_GAIN_VS_UNIFORM),
        "vs_offline_ge_10pp": bool(primary - rates["offline"] >= MIN_GAIN_VS_OFFLINE),
        "within_2pp_of_oracle": bool(rates["oracle"] - primary <= MAX_GAP_TO_ORACLE),
    }
    beyond_cheap = bool(primary - rates["cheap"] >= MIN_GAIN_VS_CHEAP)
    deltas = {
        "vs_uniform": float(primary - rates["uniform"]),
        "vs_offline": float(primary - rates["offline"]),
        "vs_oracle": float(primary - rates["oracle"]),
        "vs_cheap": float(primary - rates["cheap"]),
        "vs_residual": float(primary - rates["residual"]),
        "vs_always_ask": float(primary - rates["always_ask"]),
    }
    return {
        "checks": checks,
        "pass": bool(all(checks.values())),
        "beyond_cheap": beyond_cheap,
        "deltas": deltas,
    }


def evaluate_seed_arrays(
    seed: int,
    pred_sq_512x16: np.ndarray,
    true_sq_512x16: np.ndarray,
    j208_seed: dict[str, Any],
    budget: int = BUDGET,
) -> dict[str, Any]:
    """Evaluate all allocation arms for one seed using frozen J208 decisions."""
    pred = np.asarray(pred_sq_512x16, dtype=np.float64)
    true = np.asarray(true_sq_512x16, dtype=np.float64)
    if pred.shape != (N_ROWS, NUM_PLANS) or true.shape != (N_ROWS, NUM_PLANS):
        raise ValueError(f"expected ({N_ROWS}, {NUM_PLANS}), got {pred.shape} and {true.shape}")

    quartets = j208.make_quartets(seed)
    j208_quartets = j208_seed["quartets"]
    if len(j208_quartets) != N_QUARTETS:
        raise ValueError(f"expected {N_QUARTETS} J208 quartets, got {len(j208_quartets)}")

    scores_primary = np.zeros(N_QUARTETS, dtype=np.float64)
    scores_cheap = np.zeros(N_QUARTETS, dtype=np.float64)
    scores_residual = np.zeros(N_QUARTETS, dtype=np.float64)
    ask_v = np.zeros(N_QUARTETS, dtype=np.float64)
    offline_v = np.zeros(N_QUARTETS, dtype=np.float64)

    for g_idx in range(N_QUARTETS):
        rows = quartets[g_idx]
        jq = j208_quartets[g_idx]
        if jq["g"] != g_idx or jq["rows"] != [int(r) for r in rows]:
            raise ValueError(f"quartet mismatch at seed {seed} group {g_idx}")
        pred_q = pred[rows]
        scores_primary[g_idx] = float(score_group_primary(pred_q))
        scores_cheap[g_idx] = float(score_group_cheap(pred_q))
        scores_residual[g_idx] = score_group_residual(pred_q)
        ask_v[g_idx] = float(jq["v"])
        offline_v[g_idx] = float(jq["offline_v"])

    actual_gain = ask_v - offline_v

    w_primary, meta_primary = allocation_weights(scores_primary, budget)
    w_cheap, meta_cheap = allocation_weights(scores_cheap, budget)
    w_residual, meta_residual = allocation_weights(scores_residual, budget)
    w_uniform = np.full(N_QUARTETS, float(budget) / float(N_QUARTETS), dtype=np.float64)
    w_oracle, meta_oracle = allocation_weights(actual_gain, budget)
    w_always = np.ones(N_QUARTETS, dtype=np.float64)
    w_offline = np.zeros(N_QUARTETS, dtype=np.float64)

    expected_counts = {
        "primary": _expected_viable(w_primary, ask_v, offline_v),
        "cheap": _expected_viable(w_cheap, ask_v, offline_v),
        "residual": _expected_viable(w_residual, ask_v, offline_v),
        "uniform": _expected_viable(w_uniform, ask_v, offline_v),
        "oracle": _expected_viable(w_oracle, ask_v, offline_v),
        "always_ask": _expected_viable(w_always, ask_v, offline_v),
        "offline": _expected_viable(w_offline, ask_v, offline_v),
    }

    # Verify always_ask and offline reproduce J208 exactly
    if expected_counts["always_ask"] != float(j208_seed["counts"]["primary"]):
        raise ValueError(f"always_ask mismatch for seed {seed}")
    if expected_counts["offline"] != float(j208_seed["counts"]["offline"]):
        raise ValueError(f"offline mismatch for seed {seed}")

    rates = {k: v / float(N_ROWS) for k, v in expected_counts.items()}
    weight_sums = {
        "primary": float(np.sum(w_primary)),
        "cheap": float(np.sum(w_cheap)),
        "residual": float(np.sum(w_residual)),
        "uniform": float(np.sum(w_uniform)),
        "oracle": float(np.sum(w_oracle)),
    }

    gates = check_seed_gates(rates, weight_sums)

    groups = []
    for g_idx in range(N_QUARTETS):
        groups.append({
            "g": g_idx,
            "offline_v": int(offline_v[g_idx]),
            "ask_v": int(ask_v[g_idx]),
            "actual_gain": int(actual_gain[g_idx]),
            "scores": {
                "primary": int(scores_primary[g_idx]),
                "cheap": int(scores_cheap[g_idx]),
                "residual": float(scores_residual[g_idx]),
                "oracle": int(actual_gain[g_idx]),
            },
            "weights": {
                "primary": float(w_primary[g_idx]),
                "cheap": float(w_cheap[g_idx]),
                "residual": float(w_residual[g_idx]),
                "uniform": float(w_uniform[g_idx]),
                "oracle": float(w_oracle[g_idx]),
            },
        })

    return {
        "seed": int(seed),
        "n_rows": N_ROWS,
        "n_quartets": N_QUARTETS,
        "budget": int(budget),
        "weight_sums": weight_sums,
        "expected_counts": expected_counts,
        "rates": rates,
        "tie_blocks": {
            "primary": meta_primary,
            "cheap": meta_cheap,
            "residual": meta_residual,
            "oracle": meta_oracle,
        },
        "score_distributions": {
            "primary": _score_distribution(scores_primary),
            "cheap": _score_distribution(scores_cheap),
            "residual": _score_distribution(scores_residual),
            "oracle": _score_distribution(actual_gain),
        },
        "gates": gates,
        "groups": groups,
    }


def protocol_config() -> dict[str, Any]:
    """Return the canonical J210 protocol configuration."""
    return {
        "seeds": list(SEEDS),
        "n_rows": N_ROWS,
        "n_quartets": N_QUARTETS,
        "quartet_size": QUARTET_SIZE,
        "budget": BUDGET,
        "support_sq_dist": SUPPORT_SQ_DIST,
        "viable_sq_dist": VIABLE_SQ_DIST,
        "questions": [list(map(list, q)) for q in j208.QUESTIONS],
        "gates": {
            "min_gain_vs_uniform": MIN_GAIN_VS_UNIFORM,
            "min_gain_vs_offline": MIN_GAIN_VS_OFFLINE,
            "max_gap_to_oracle": MAX_GAP_TO_ORACLE,
            "min_gain_vs_cheap": MIN_GAIN_VS_CHEAP,
        },
    }


def evaluate_input(
    payload: dict[str, Any],
    j208_item: dict[str, Any],
    filename: str,
    sha256: str,
) -> dict[str, Any]:
    """Evaluate one J204 input file using its verified J208 result."""
    seeds_by_id = {int(s["seed"]): s for s in payload["seeds"]}
    j208_by_id = {int(s["seed"]): s for s in j208_item["seeds"]}

    seed_results = []
    for seed in SEEDS:
        if seed not in seeds_by_id or seed not in j208_by_id:
            raise ValueError(f"missing seed {seed} in {filename}")
        entry = seeds_by_id[seed]
        pred_sq = np.asarray(entry["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(entry["true_sq_dists"], dtype=np.float64)
        seed_results.append(evaluate_seed_arrays(seed, pred_sq, true_sq, j208_by_id[seed]))

    all_pass = bool(all(sr["gates"]["pass"] for sr in seed_results))
    beyond_cheap = bool(all(sr["gates"]["beyond_cheap"] for sr in seed_results))
    return {
        "input_file": filename,
        "input_sha256": sha256,
        "j204_replay_verified": True,
        "j208_replay_verified": True,
        "seeds": seed_results,
        "pass": all_pass,
        "beyond_cheap": beyond_cheap,
    }


def replay_saved_report(report: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    """Independently replay and verify persisted question-budget.json against J208 & J204."""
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
        rec = evaluate_input(payload, j208_by_file[fname], fname, sha)
        if rec != item:
            raise ValueError(f"replayed report mismatch for {fname}")
        recomputed.append(rec)

    expected_pass = bool(all(r["pass"] for r in recomputed))
    expected_beyond = bool(all(r["beyond_cheap"] for r in recomputed))
    if report.get("overall_pass") != expected_pass:
        raise ValueError("overall_pass mismatch")
    if report.get("beyond_cheap") != expected_beyond:
        raise ValueError("beyond_cheap mismatch")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "Each group contains four situations. Primary prioritizes groups where a trusted bit "
        "would increase the number with a predicted path to the goal. Cheap ranks by "
        "disagreement among nearest plans about the first move. Residual ranks by the worst "
        "of the four nearest distances. Uniform spends the same budget at random.",
        "",
        "Offline asks no questions. Ask uses a question in every group. Oracle uses the "
        "true gains to allocate the same 64 questions. Rates count expected viable first "
        "moves out of 512 situations per seed. The two inputs repeat the same cases.",
        "",
        "Frozen retrospective CPU diagnostic allocating a scarce question budget (64 of 128",
        "quartets) with shared frozen J208 decisions (`q`, `m`, and `offline_m`).",
        "Expected viable counts are computed analytically under uniform random selection",
        "within the cutoff tie block.",
        "",
        f"Overall useful allocation pass: **{'PASS' if report['overall_pass'] else 'FAIL'}**",
        "",
        f"Stronger claim beyond cheap (>= +1pp each seed & input): **{'PASS' if report['beyond_cheap'] else 'FAIL'}**",
        "",
        "Gates per seed and input (budget = 64):",
        "- `primary >= uniform + 5pp`",
        "- `primary >= offline + 10pp`",
        "- `oracle - primary <= 2pp`",
        "- Exact budget (`sum(w) == 64`) and J208 replay verified",
        "",
    ]
    for item in report["inputs"]:
        lines.append(f"## {item['input_file']} (`{'PASS' if item['pass'] else 'FAIL'}`, beyond_cheap=`{item['beyond_cheap']}`)")
        lines.append("")
        lines.append(f"- SHA-256: `{item['input_sha256']}`")
        lines.append(f"- J204 replay verified: `{item['j204_replay_verified']}`")
        lines.append(f"- J208 replay verified: `{item['j208_replay_verified']}`")
        lines.append("")
        lines.append("| Seed | Primary | Cheap | Residual | Uniform | Offline | Ask | Oracle | Prim-Unif | Prim-Off | Orac-Prim | Prim-Cheap | Gate |")
        lines.append("|------|---------|-------|----------|---------|---------|-----|--------|-----------|----------|-----------|------------|------|")
        for sr in item["seeds"]:
            r = sr["rates"]
            d = sr["gates"]["deltas"]
            g = "PASS" if sr["gates"]["pass"] else "FAIL"
            lines.append(
                f"| {sr['seed']} | {r['primary']*100:.2f}% | {r['cheap']*100:.2f}% | "
                f"{r['residual']*100:.2f}% | {r['uniform']*100:.2f}% | {r['offline']*100:.2f}% | "
                f"{r['always_ask']*100:.2f}% | {r['oracle']*100:.2f}% | "
                f"{d['vs_uniform']*100:+.2f}pp | {d['vs_offline']*100:+.2f}pp | "
                f"{-d['vs_oracle']*100:z.2f}pp | {d['vs_cheap']*100:+.2f}pp | {g} |"
            )
        lines.append("")
        lines.append("Tie blocks at cutoff (budget = 64):")
        lines.append("")
        lines.append("| Seed | Arm | Cutoff | Above | Tie | Below | Tie Prob |")
        lines.append("|------|-----|--------|-------|-----|-------|----------|")
        for sr in item["seeds"]:
            for arm in ("primary", "cheap", "residual", "oracle"):
                tb = sr["tie_blocks"][arm]
                lines.append(
                    f"| {sr['seed']} | {arm} | {tb['cutoff']:.6g} | {tb['n_above']} | "
                    f"{tb['n_tie']} | {tb['n_below']} | {tb['tie_prob']:.4f} |"
                )
        lines.append("")
    lines.extend([
        "## Scope & Limitations",
        "",
        "- Frozen retrospective CPU diagnostic on synthetic J204/J208 outputs; no online deployment.",
        "- No full-plan execution, learned query generation, or policy changes.",
        "- Continuation oracle (first action viable iff min true squared distance <= 0.01).",
        "- Allocation oracle sees actual gain of the same frozen decisions only for scoring.",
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
        items.append(evaluate_input(payload, j208_by_file[fname], fname, sha))

    report = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "j208_report_sha256": j208_sha,
        "inputs": items,
        "overall_pass": bool(all(i["pass"] for i in items)),
        "beyond_cheap": bool(all(i["beyond_cheap"] for i in items)),
    }

    (out_dir / "question-budget.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "question-budget.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="J210 question-budget retrospective diagnostic")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    report = run(args.output_dir)
    print(f"{EXPERIMENT_NAME}: overall_pass={report['overall_pass']} beyond_cheap={report['beyond_cheap']}")
    for item in report["inputs"]:
        print(f"  {item['input_file']}: pass={item['pass']} beyond_cheap={item['beyond_cheap']}")
        for sr in item["seeds"]:
            r = sr["rates"]
            d = sr["gates"]["deltas"]
            print(
                f"    seed {sr['seed']}: primary={r['primary']*100:.2f}% "
                f"cheap={r['cheap']*100:.2f}% residual={r['residual']*100:.2f}% "
                f"uniform={r['uniform']*100:.2f}% offline={r['offline']*100:.2f}% "
                f"oracle={r['oracle']*100:.2f}% "
                f"(vs_u={d['vs_uniform']*100:+.2f}pp vs_o={d['vs_offline']*100:+.2f}pp "
                f"gap={-d['vs_oracle']*100:z.2f}pp vs_c={d['vs_cheap']*100:+.2f}pp) "
                f"gate={sr['gates']['pass']}"
            )


if __name__ == "__main__":
    main()
