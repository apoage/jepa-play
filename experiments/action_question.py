"""J208: Action-question — can predicted outcomes guide a useful one-bit question?

Roadmap 05, rung 5. CPU retrospective diagnostic using frozen J204 reply-check
outputs (reply-check.json and reply-check-repeat.json).

Three one-bit questions split each quartet of 4 situations 2:2, revealing equal
information about identity, but may differ in usefulness for choosing the first
action (minus: plans 0..7, plus: plans 8..15).

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.action_question [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import reply_check as j204

EXPERIMENT_NAME = "J208-action-question"
SEEDS = (229, 230, 231)
N_ROWS = 512
N_QUARTETS = 128
QUARTET_SIZE = 4
NUM_PLANS = 16
MOVE_PLANS = (slice(0, 8), slice(8, 16))  # 0: minus (0..7), 1: plus (8..15)
MOVE_NAMES = ("minus", "plus")
QUESTIONS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((0, 1), (2, 3)),  # q=0: 01 vs 23
    ((0, 2), (1, 3)),  # q=1: 02 vs 13
    ((0, 3), (1, 2)),  # q=2: 03 vs 12
)
SUPPORT_SQ_DIST = 0.01  # L2 <= 0.10
VIABLE_SQ_DIST = 0.01   # L2 <= 0.10

MIN_PRIMARY_RATE = 0.75
MIN_GAIN_VS_FIXED = 0.05
MIN_GAIN_VS_UNIFORM = 0.05
MIN_GAIN_VS_OFFLINE = 0.10
MAX_GAP_TO_ORACLE = 0.05

INPUT_FILES = ("reply-check.json", "reply-check-repeat.json")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_quartets(seed: int) -> np.ndarray:
    """Return (128, 4) permutation of 0..511 using default_rng(seed*1000+40)."""
    rng = np.random.default_rng(int(seed) * 1000 + 40)
    return rng.permutation(N_ROWS).reshape(N_QUARTETS, QUARTET_SIZE)


def _best_sq_by_move(sq_dists: np.ndarray) -> np.ndarray:
    """Given (k, 16) squared distances, return (k, 2) min sq dist per move."""
    arr = np.asarray(sq_dists, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != NUM_PLANS:
        raise ValueError(f"expected (k, {NUM_PLANS}) array, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")
    m0 = np.min(arr[:, MOVE_PLANS[0]], axis=1)
    m1 = np.min(arr[:, MOVE_PLANS[1]], axis=1)
    return np.stack([m0, m1], axis=1)


def choose_branch_move_support(
    best_sq_branch: np.ndarray,
    support_sq_dist: float = SUPPORT_SQ_DIST,
) -> tuple[int, int, float]:
    """Choose move maximizing supported count, tie smaller sum of min sq dist, then minus (0).

    Returns (move_id, supported_count, min_sq_sum).
    """
    best_move = 0
    best_key: tuple[int, float, int] | None = None
    best_count = 0
    best_sum = 0.0
    for m in (0, 1):
        dists = best_sq_branch[:, m]
        count = int(np.sum(dists <= support_sq_dist))
        sq_sum = float(np.sum(dists))
        # Maximize count, minimize sq_sum, minimize move_id (0=minus before 1=plus)
        key = (-count, sq_sum, m)
        if best_key is None or key < best_key:
            best_key = key
            best_move = m
            best_count = count
            best_sum = sq_sum
    return best_move, best_count, best_sum


def choose_question_and_moves_support(
    pred_sq_4x16: np.ndarray,
    support_sq_dist: float = SUPPORT_SQ_DIST,
) -> dict[str, Any]:
    """Label-isolated planner: takes ONLY 4x16 predicted squared distances."""
    arr = np.asarray(pred_sq_4x16, dtype=np.float64)
    if arr.shape != (QUARTET_SIZE, NUM_PLANS):
        raise ValueError(f"expected ({QUARTET_SIZE}, {NUM_PLANS}), got {arr.shape}")
    best_sq = _best_sq_by_move(arr)

    offline_move, offline_count, offline_sum = choose_branch_move_support(best_sq, support_sq_dist)

    per_q: list[dict[str, Any]] = []
    best_q = 0
    best_total = -1
    for q_idx, (yes_idx, no_idx) in enumerate(QUESTIONS):
        m_yes, c_yes, s_yes = choose_branch_move_support(best_sq[list(yes_idx)], support_sq_dist)
        m_no, c_no, s_no = choose_branch_move_support(best_sq[list(no_idx)], support_sq_dist)
        total = c_yes + c_no
        per_q.append({
            "question": q_idx,
            "move_yes": m_yes,
            "move_no": m_no,
            "supported_yes": c_yes,
            "supported_no": c_no,
            "supported_total": total,
        })
        if total > best_total:
            best_total = total
            best_q = q_idx

    return {
        "selected_question": best_q,
        "move_yes": per_q[best_q]["move_yes"],
        "move_no": per_q[best_q]["move_no"],
        "supported_total": best_total,
        "offline_move": offline_move,
        "offline_supported": offline_count,
        "per_question": per_q,
    }


def choose_question_and_moves_cheap(pred_sq_4x16: np.ndarray) -> dict[str, Any]:
    """Cheap control: nearest plan's first move as sole support, majority tie minus, q tie first."""
    arr = np.asarray(pred_sq_4x16, dtype=np.float64)
    if arr.shape != (QUARTET_SIZE, NUM_PLANS):
        raise ValueError(f"expected ({QUARTET_SIZE}, {NUM_PLANS}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")
    nearest_plans = np.argmin(arr, axis=1)  # ties break to smaller index (minus first)
    nearest_moves = (nearest_plans >= 8).astype(np.int32)

    def _majority(moves: np.ndarray) -> tuple[int, int]:
        c0 = int(np.sum(moves == 0))
        c1 = int(np.sum(moves == 1))
        if c0 >= c1:
            return 0, c0
        return 1, c1

    best_q = 0
    best_total = -1
    per_q: list[dict[str, Any]] = []
    for q_idx, (yes_idx, no_idx) in enumerate(QUESTIONS):
        m_yes, c_yes = _majority(nearest_moves[list(yes_idx)])
        m_no, c_no = _majority(nearest_moves[list(no_idx)])
        total = c_yes + c_no
        per_q.append({
            "question": q_idx,
            "move_yes": m_yes,
            "move_no": m_no,
            "count_yes": c_yes,
            "count_no": c_no,
            "count_total": total,
        })
        if total > best_total:
            best_total = total
            best_q = q_idx

    return {
        "selected_question": best_q,
        "move_yes": per_q[best_q]["move_yes"],
        "move_no": per_q[best_q]["move_no"],
        "count_total": best_total,
        "per_question": per_q,
    }


def _score_question_viability(
    viable_4x2: np.ndarray,
    q_idx: int,
    move_yes: int,
    move_no: int,
) -> int:
    yes_idx, no_idx = QUESTIONS[q_idx]
    v = 0
    for i in yes_idx:
        v += int(viable_4x2[i, move_yes])
    for i in no_idx:
        v += int(viable_4x2[i, move_no])
    return v


def evaluate_seed_arrays(
    seed: int,
    pred_sq_512x16: np.ndarray,
    true_sq_512x16: np.ndarray,
) -> dict[str, Any]:
    """Evaluate all quartets for one seed using ONLY honest pred_sq and true_sq."""
    pred = np.asarray(pred_sq_512x16, dtype=np.float64)
    true = np.asarray(true_sq_512x16, dtype=np.float64)
    if pred.shape != (N_ROWS, NUM_PLANS) or true.shape != (N_ROWS, NUM_PLANS):
        raise ValueError(f"expected ({N_ROWS}, {NUM_PLANS}), got {pred.shape} and {true.shape}")

    quartets = make_quartets(seed)
    true_best_sq = _best_sq_by_move(true)
    viable_all = true_best_sq <= VIABLE_SQ_DIST

    counts = {
        "primary": 0,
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

        plan = choose_question_and_moves_support(pred_q)
        cheap = choose_question_and_moves_cheap(pred_q)
        oracle = choose_question_and_moves_support(true_q)

        q_prim = plan["selected_question"]
        v_prim = _score_question_viability(viable_q, q_prim, plan["move_yes"], plan["move_no"])

        p0 = plan["per_question"][0]
        v_fixed = _score_question_viability(viable_q, 0, p0["move_yes"], p0["move_no"])

        v_uniform_sum = sum(
            _score_question_viability(viable_q, pq["question"], pq["move_yes"], pq["move_no"])
            for pq in plan["per_question"]
        )

        v_offline = int(np.sum(viable_q[:, plan["offline_move"]]))

        v_cheap = _score_question_viability(
            viable_q, cheap["selected_question"], cheap["move_yes"], cheap["move_no"]
        )

        v_oracle = _score_question_viability(
            viable_q, oracle["selected_question"], oracle["move_yes"], oracle["move_no"]
        )

        counts["primary"] += v_prim
        counts["fixed"] += v_fixed
        counts["uniform_num"] += v_uniform_sum
        counts["offline"] += v_offline
        counts["cheap"] += v_cheap
        counts["oracle"] += v_oracle

        records.append({
            "g": g_idx,
            "rows": [int(r) for r in rows],
            "q": q_prim,
            "m": [plan["move_yes"], plan["move_no"]],
            "v": v_prim,
            "fixed_v": v_fixed,
            "uniform_sum": v_uniform_sum,
            "offline_m": plan["offline_move"],
            "offline_v": v_offline,
            "cheap_q": cheap["selected_question"],
            "cheap_m": [cheap["move_yes"], cheap["move_no"]],
            "cheap_v": v_cheap,
            "oracle_q": oracle["selected_question"],
            "oracle_m": [oracle["move_yes"], oracle["move_no"]],
            "oracle_v": v_oracle,
        })

    rates = {
        "primary": counts["primary"] / N_ROWS,
        "fixed": counts["fixed"] / N_ROWS,
        "uniform": counts["uniform_num"] / (N_ROWS * 3),
        "offline": counts["offline"] / N_ROWS,
        "cheap": counts["cheap"] / N_ROWS,
        "oracle": counts["oracle"] / N_ROWS,
    }
    gates = check_seed_gates(rates)
    return {
        "seed": int(seed),
        "n_rows": N_ROWS,
        "n_quartets": N_QUARTETS,
        "counts": counts,
        "rates": rates,
        "gates": gates,
        "quartets": records,
    }


def check_seed_gates(rates: dict[str, float]) -> dict[str, Any]:
    primary = rates["primary"]
    checks = {
        "primary_ge_75pct": bool(primary >= MIN_PRIMARY_RATE),
        "vs_fixed_ge_5pp": bool(primary - rates["fixed"] >= MIN_GAIN_VS_FIXED),
        "vs_uniform_ge_5pp": bool(primary - rates["uniform"] >= MIN_GAIN_VS_UNIFORM),
        "vs_offline_ge_10pp": bool(primary - rates["offline"] >= MIN_GAIN_VS_OFFLINE),
        "within_5pp_of_oracle": bool(rates["oracle"] - primary <= MAX_GAP_TO_ORACLE),
    }
    return {
        "checks": checks,
        "pass": bool(all(checks.values())),
        "deltas": {
            "vs_fixed": primary - rates["fixed"],
            "vs_uniform": primary - rates["uniform"],
            "vs_offline": primary - rates["offline"],
            "vs_oracle": primary - rates["oracle"],
            "vs_cheap": primary - rates["cheap"],
        },
    }


def evaluate_j204_payload(payload: dict[str, Any], filename: str, sha256: str) -> dict[str, Any]:
    """Validate J204 payload via replay and run J208 evaluation across seeds 229..231."""
    replay_summary = j204.evaluate_payload(payload)
    if replay_summary != payload["summary"]:
        raise ValueError(f"J204 replay mismatch for {filename}")

    seed_results: list[dict[str, Any]] = []
    seeds_by_id = {int(s["seed"]): s for s in payload["seeds"]}
    for seed in SEEDS:
        if seed not in seeds_by_id:
            raise ValueError(f"missing seed {seed} in {filename}")
        entry = seeds_by_id[seed]
        pred_sq = np.asarray(entry["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(entry["true_sq_dists"], dtype=np.float64)
        seed_results.append(evaluate_seed_arrays(seed, pred_sq, true_sq))

    all_pass = bool(all(sr["gates"]["pass"] for sr in seed_results))
    return {
        "input_file": filename,
        "input_sha256": sha256,
        "j204_replay_verified": True,
        "seeds": seed_results,
        "pass": all_pass,
    }


def protocol_config() -> dict[str, Any]:
    """Return the canonical J208 protocol configuration."""
    return {
        "seeds": list(SEEDS),
        "n_rows": N_ROWS,
        "n_quartets": N_QUARTETS,
        "quartet_size": QUARTET_SIZE,
        "support_sq_dist": SUPPORT_SQ_DIST,
        "viable_sq_dist": VIABLE_SQ_DIST,
        "questions": [list(map(list, q)) for q in QUESTIONS],
        "move_names": list(MOVE_NAMES),
        "gates": {
            "min_primary_rate": MIN_PRIMARY_RATE,
            "min_gain_vs_fixed": MIN_GAIN_VS_FIXED,
            "min_gain_vs_uniform": MIN_GAIN_VS_UNIFORM,
            "min_gain_vs_offline": MIN_GAIN_VS_OFFLINE,
            "max_gap_to_oracle": MAX_GAP_TO_ORACLE,
        },
    }


def replay_saved_report(report: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    """Independently replay and verify persisted action-question.json against J204 inputs."""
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

    recomputed = []
    for item in inputs:
        fname = item["input_file"]
        path = results_dir / fname
        sha = _sha256_file(path)
        if sha != item["input_sha256"]:
            raise ValueError(f"sha256 mismatch for {fname}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        rec = evaluate_j204_payload(payload, fname, sha)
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
        "Each question splits four possible situations into two pairs. The rule commits to",
        "one first move per answer before receiving a trusted bit. It chooses the split",
        "covering the most situations with a predicted plan within 0.10 of the goal.",
        "When moves tie it prefers the smaller sum of best squared distances, then minus.",
        "Tied questions go to the first split.",
        "",
        "Fixed uses the first split. Uniform averages all three splits. Offline gets no bit.",
        "Cheap votes using only each situation’s nearest plan and breaks move ties toward minus.",
        "Oracle chooses using simulator distances. The repeat uses the same queries.",
        "",
        "Each seed needs at least 75% viable first moves, gains of at least five percentage",
        "points over fixed and uniform, ten over offline, and a gap of at most five to oracle.",
        "",
        "CPU retrospective diagnostic using frozen J204 `honest` predicted squared distances",
        "(including rows the planner would abstain on). Seeds 229..231, 128 quartets of 4 per seed",
        "(`default_rng(seed*1000+40).permutation(512).reshape(128,4)`). Continuation oracle",
        "scoring first action only (viable iff min true squared distance in move <= 0.01).",
        "",
        f"Overall pass: **{'PASS' if report['overall_pass'] else 'FAIL'}**",
        "",
    ]
    for item in report["inputs"]:
        lines.append(f"## {item['input_file']} (`{'PASS' if item['pass'] else 'FAIL'}`)")
        lines.append("")
        lines.append(f"- SHA-256: `{item['input_sha256']}`")
        lines.append(f"- J204 replay verified: `{item['j204_replay_verified']}`")
        lines.append("")
        lines.append("| Seed | Primary | Fixed | Uniform | Offline | Cheap | Oracle | Gate |")
        lines.append("|------|---------|-------|---------|---------|-------|--------|------|")
        for sr in item["seeds"]:
            r = sr["rates"]
            g = "PASS" if sr["gates"]["pass"] else "FAIL"
            lines.append(
                f"| {sr['seed']} | {r['primary']*100:.2f}% | {r['fixed']*100:.2f}% | "
                f"{r['uniform']*100:.2f}% | {r['offline']*100:.2f}% | {r['cheap']*100:.2f}% | "
                f"{r['oracle']*100:.2f}% | {g} |"
            )
        lines.append("")
    lines.extend([
        "## Scope & Limitations",
        "",
        "- Only synthetic mixtures and supplied 2:2 questions; no learned query generation.",
        "- Cheap (majority nearest-plan first move) comparison is descriptive only.",
        "- Continuation oracle (not full-plan execution). No deployment claim.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path, input_dir: Path | None = None) -> dict[str, Any]:
    in_dir = DEFAULT_OUTPUT_DIR if input_dir is None else Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for fname in INPUT_FILES:
        path = in_dir / fname
        sha = _sha256_file(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        items.append(evaluate_j204_payload(payload, fname, sha))

    report = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "inputs": items,
        "overall_pass": bool(all(i["pass"] for i in items)),
    }

    (out_dir / "action-question.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "action-question.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="J208 action-question retrospective diagnostic")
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
                f"fixed={r['fixed']*100:.2f}% uniform={r['uniform']*100:.2f}% "
                f"offline={r['offline']*100:.2f}% cheap={r['cheap']*100:.2f}% "
                f"oracle={r['oracle']*100:.2f}% gate={sr['gates']['pass']}"
            )


if __name__ == "__main__":
    main()
