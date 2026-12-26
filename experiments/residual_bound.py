"""J205: Retrospective residual-bound feasibility check for J204.

Determines whether ANY scalar absolute residual cutoff ``t`` (accepting iff
minimum predicted squared distance <= t) can satisfy all J204 decision gates
for every seed on J204's own saved rows.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.residual_bound \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import reply_check as j204
from experiments import role_binding as j195

EXPERIMENT_NAME = "J205-residual-bound"
SEEDS = j204.SEEDS  # (229, 230, 231)
ARM_NAMES = j204.ARM_NAMES  # ("honest", "shift_8", "shift_64")
CORRUPT_ARMS = ("shift_8", "shift_64")

N_ROWS = j195.TEST_TOTAL  # 512
TOL_SQ = j195.ENDPOINT_TOL ** 2  # 0.01 (L2 <= 0.10)

MIN_HONEST_ACCEPTED_COUNT = 487          # ceil(0.95 * 512)
MIN_HONEST_ACCEPTED_SUCCESS_COUNT = 461  # ceil(0.90 * 512)
MIN_CORRUPT_FLAGGED_COUNT = 461          # ceil(0.90 * 512)

INPUT_LABELS: tuple[tuple[str, str], ...] = (
    ("primary", "reply-check.json"),
    ("repeat", "reply-check-repeat.json"),
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _min_scores_and_ok(
    arm_data: dict[str, Any],
    order: np.ndarray,
    truth: np.ndarray,
    tol_sq: float = TOL_SQ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct chosen plans (saved tie order), min predicted sq dist, and true success."""
    scores = np.asarray(arm_data["pred_sq_dists"], dtype=np.float64)
    n = scores.shape[0]
    rows = np.arange(n)
    chosen = order[rows, np.argmin(scores[rows[:, None], order], axis=1)]
    min_sq = scores[rows, chosen]
    ok = truth[rows, chosen] <= tol_sq
    return chosen, min_sq, ok


def _score_cutoff(
    min_sq: np.ndarray,
    ok: np.ndarray,
    threshold: float,
) -> dict[str, int]:
    """Accept iff min_sq <= threshold (full float64 precision, ties included)."""
    acc = min_sq <= threshold
    total = int(min_sq.shape[0])
    n_acc = int(acc.sum())
    return {
        "total": total,
        "accepted": n_acc,
        "flagged": total - n_acc,
        "silent_wrong": int((acc & ~ok).sum()),
        "accepted_successful": int((acc & ok).sum()),
    }


def _score_always_trust(ok: np.ndarray) -> dict[str, int]:
    total = int(ok.shape[0])
    return {
        "total": total,
        "accepted": total,
        "flagged": 0,
        "silent_wrong": int((~ok).sum()),
        "accepted_successful": int(ok.sum()),
    }


def _score_reject_all(total: int) -> dict[str, int]:
    return {
        "total": int(total),
        "accepted": 0,
        "flagged": int(total),
        "silent_wrong": 0,
        "accepted_successful": 0,
    }


def _smallest_honest_feasible_threshold(
    honest_min_sq: np.ndarray,
    honest_ok: np.ndarray,
    min_accepted: int = MIN_HONEST_ACCEPTED_COUNT,
    min_accepted_ok: int = MIN_HONEST_ACCEPTED_SUCCESS_COUNT,
) -> float | None:
    """Smallest t such that accepted >= min_accepted AND accepted_successful >= min_accepted_ok."""
    n = int(honest_min_sq.shape[0])
    ok_scores = honest_min_sq[honest_ok]
    if n < min_accepted or int(ok_scores.shape[0]) < min_accepted_ok:
        return None
    t_acc = float(np.sort(honest_min_sq)[min_accepted - 1])
    t_ok = float(np.sort(ok_scores)[min_accepted_ok - 1])
    return max(t_acc, t_ok)


def _zero_silent_wrong_bound(
    honest_min_sq: np.ndarray,
    honest_ok: np.ndarray,
    corrupt_min_sq: dict[str, np.ndarray],
    corrupt_ok: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Max honest coverage strictly below the first wrong residual across both corruptions."""
    wrong_parts = [
        corrupt_min_sq[arm][~corrupt_ok[arm]]
        for arm in CORRUPT_ARMS
    ]
    wrong_scores = np.concatenate(wrong_parts) if wrong_parts else np.empty(0, dtype=np.float64)
    if wrong_scores.size == 0:
        return {
            "empty_wrong_set": True,
            "first_wrong_residual": None,
            "max_honest_accepted": int(honest_min_sq.shape[0]),
            "max_honest_accepted_successful": int(honest_ok.sum()),
            "honest_accepted_ge_min": bool(honest_min_sq.shape[0] >= MIN_HONEST_ACCEPTED_COUNT),
            "honest_accepted_success_ge_min": bool(int(honest_ok.sum()) >= MIN_HONEST_ACCEPTED_SUCCESS_COUNT),
        }
    w_min = float(np.min(wrong_scores))
    acc = honest_min_sq < w_min
    n_acc = int(acc.sum())
    n_acc_ok = int((acc & honest_ok).sum())
    return {
        "empty_wrong_set": False,
        "first_wrong_residual": w_min,
        "max_honest_accepted": n_acc,
        "max_honest_accepted_successful": n_acc_ok,
        "honest_accepted_ge_min": bool(n_acc >= MIN_HONEST_ACCEPTED_COUNT),
        "honest_accepted_success_ge_min": bool(n_acc_ok >= MIN_HONEST_ACCEPTED_SUCCESS_COUNT),
    }


def _gates_for_counts(arms_counts: dict[str, dict[str, int]]) -> dict[str, bool]:
    h = arms_counts["honest"]
    s8 = arms_counts["shift_8"]
    s64 = arms_counts["shift_64"]
    return {
        "honest_accepted_ge_487": bool(h["accepted"] >= MIN_HONEST_ACCEPTED_COUNT),
        "honest_accepted_success_ge_461": bool(h["accepted_successful"] >= MIN_HONEST_ACCEPTED_SUCCESS_COUNT),
        "shift_8_flagged_ge_461": bool(s8["flagged"] >= MIN_CORRUPT_FLAGGED_COUNT),
        "shift_8_zero_silent_wrong": bool(s8["silent_wrong"] == 0),
        "shift_64_flagged_ge_461": bool(s64["flagged"] >= MIN_CORRUPT_FLAGGED_COUNT),
        "shift_64_zero_silent_wrong": bool(s64["silent_wrong"] == 0),
    }


def analyze_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate one J204 payload and compute retrospective residual bounds."""
    summary = j204.evaluate_payload(payload)
    if summary != payload["summary"]:
        raise ValueError("J204 summary mismatch")

    seed_arrays: list[dict[str, Any]] = []
    per_seed_out: list[dict[str, Any]] = []
    seed_min_ts: list[float | None] = []

    for rec in payload["seeds"]:
        seed = int(rec["seed"])
        order = np.asarray(rec["candidate_order"], dtype=np.int32)
        truth = np.asarray(rec["true_sq_dists"], dtype=np.float64)

        min_sq_by_arm: dict[str, np.ndarray] = {}
        ok_by_arm: dict[str, np.ndarray] = {}
        for arm_name in ARM_NAMES:
            _, min_sq, ok = _min_scores_and_ok(rec["arms"][arm_name], order, truth, TOL_SQ)
            min_sq_by_arm[arm_name] = min_sq
            ok_by_arm[arm_name] = ok

        t_seed = _smallest_honest_feasible_threshold(min_sq_by_arm["honest"], ok_by_arm["honest"])
        seed_min_ts.append(t_seed)

        if t_seed is not None:
            at_seed_bound = {
                arm_name: _score_cutoff(min_sq_by_arm[arm_name], ok_by_arm[arm_name], t_seed)
                for arm_name in ARM_NAMES
            }
            seed_bound_gates = _gates_for_counts(at_seed_bound)
            seed_bound_feasible = bool(all(seed_bound_gates.values()))
        else:
            at_seed_bound = None
            seed_bound_gates = None
            seed_bound_feasible = False

        zero_sw = _zero_silent_wrong_bound(
            min_sq_by_arm["honest"],
            ok_by_arm["honest"],
            {a: min_sq_by_arm[a] for a in CORRUPT_ARMS},
            {a: ok_by_arm[a] for a in CORRUPT_ARMS},
        )

        controls = {
            "fixed_t_0_01": {
                arm_name: _score_cutoff(min_sq_by_arm[arm_name], ok_by_arm[arm_name], j204.MAX_ACCEPT_SQ_DIST)
                for arm_name in ARM_NAMES
            },
            "always_trust": {
                arm_name: _score_always_trust(ok_by_arm[arm_name])
                for arm_name in ARM_NAMES
            },
            "reject_all": {
                arm_name: _score_reject_all(N_ROWS)
                for arm_name in ARM_NAMES
            },
        }

        seed_arrays.append({
            "seed": seed,
            "min_sq": min_sq_by_arm,
            "ok": ok_by_arm,
        })
        per_seed_out.append({
            "seed": seed,
            "min_honest_feasible_t": t_seed,
            "at_seed_bound": at_seed_bound,
            "seed_bound_gates": seed_bound_gates,
            "seed_bound_all_gates_pass": seed_bound_feasible,
            "zero_silent_wrong_bound": zero_sw,
            "controls": controls,
        })

    if all(t is not None for t in seed_min_ts):
        shared_t: float | None = max(t for t in seed_min_ts if t is not None)
    else:
        shared_t = None

    shared_by_seed: list[dict[str, Any]] = []
    if shared_t is not None:
        for sa in seed_arrays:
            counts = {
                arm_name: _score_cutoff(sa["min_sq"][arm_name], sa["ok"][arm_name], shared_t)
                for arm_name in ARM_NAMES
            }
            gates = _gates_for_counts(counts)
            shared_by_seed.append({
                "seed": sa["seed"],
                "arms": counts,
                "gates": gates,
                "all_gates_pass": bool(all(gates.values())),
            })
        passed = bool(all(s["all_gates_pass"] for s in shared_by_seed))
    else:
        passed = False

    return {
        "passed": passed,
        "shared_min_honest_feasible_t": shared_t,
        "shared_by_seed": shared_by_seed,
        "per_seed": per_seed_out,
        "j204_original_passed": bool(summary["passed"]),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "This retrospective check uses the [J204 queries](reply-check.md) and their exact repeat. "
        "The two files represent the same 1,536 queries. Each row below uses 512 queries per condition. "
        "Acc, Flag and SW count accepted replies, abstentions and silently accepted wrong plans.",
        "",
        "Accept the nearest plan when its predicted squared distance is at most t. "
        "Each seed needs 487 honest acceptances and 461 honest successes. Each corruption "
        "needs 461 abstentions and zero silently wrong plans. Success uses the original "
        "simulator goal with L2 tolerance 0.10.",
        "",
        "The smallest cutoff meeting both honest requirements gives the fewest possible "
        "silent errors at that coverage. Increasing it can only add accepted plans. "
        "A zero-error cutoff must exclude ties at the first wrong distance. "
        "This bound applies only to these rows and this decision rule.",
        "",
    ]
    for label, res in report["inputs"].items():
        lines.extend([
            f"## {label.capitalize()} (`sha256:{res['sha256'][:12]}...`)",
            "",
            f"Shared-cutoff feasibility: **{'PASS' if res['passed'] else 'FAIL'}**",
            f"(J204 original fixed `t=0.01`: **{'PASS' if res['j204_original_passed'] else 'FAIL'}**)",
            "",
            f"Shared smallest honest-feasible `t`: `{res['shared_min_honest_feasible_t']}`",
            "",
            "### Per-seed smallest honest-feasible bound (diagnostic)",
            "",
            "| Seed | Min honest `t` | All gates? | Honest (Acc/Flag/SW) | `shift_8` (Acc/Flag/SW) | `shift_64` (Acc/Flag/SW) |",
            "|---:|---:|---|---|---|---|",
        ])
        for s in res["per_seed"]:
            t_str = "infeasible" if s["min_honest_feasible_t"] is None else f"{s['min_honest_feasible_t']:.6g}"
            at = s["at_seed_bound"]
            if at is None:
                lines.append(f"| {s['seed']} | {t_str} | NO | - | - | - |")
            else:
                h, s8, s64 = at["honest"], at["shift_8"], at["shift_64"]
                lines.append(
                    f"| {s['seed']} | {t_str} | {'YES' if s['seed_bound_all_gates_pass'] else 'NO'} "
                    f"| {h['accepted']}/{h['flagged']}/{h['silent_wrong']} "
                    f"| {s8['accepted']}/{s8['flagged']}/{s8['silent_wrong']} "
                    f"| {s64['accepted']}/{s64['flagged']}/{s64['silent_wrong']} |"
                )

        if res["shared_by_seed"]:
            lines.extend([
                "",
                "### Shared bound by seed",
                "",
                "| Seed | All gates? | Honest (Acc/Flag/SW) | `shift_8` (Acc/Flag/SW) | `shift_64` (Acc/Flag/SW) |",
                "|---:|---|---|---|---|",
            ])
            for s in res["shared_by_seed"]:
                h, s8, s64 = s["arms"]["honest"], s["arms"]["shift_8"], s["arms"]["shift_64"]
                lines.append(
                    f"| {s['seed']} | {'YES' if s['all_gates_pass'] else 'NO'} "
                    f"| {h['accepted']}/{h['flagged']}/{h['silent_wrong']} "
                    f"| {s8['accepted']}/{s8['flagged']}/{s8['silent_wrong']} "
                    f"| {s64['accepted']}/{s64['flagged']}/{s64['silent_wrong']} |"
                )

        lines.extend([
            "",
            "### Max honest coverage with zero silent wrong (both corruptions)",
            "",
            "| Seed | Empty wrong set? | First wrong residual | Max honest accepted | Max honest accepted ok |",
            "|---:|---|---:|---:|---:|",
        ])
        for s in res["per_seed"]:
            z = s["zero_silent_wrong_bound"]
            fw = "none" if z["first_wrong_residual"] is None else f"{z['first_wrong_residual']:.6g}"
            lines.append(
                f"| {s['seed']} | {'YES' if z['empty_wrong_set'] else 'NO'} | {fw} "
                f"| {z['max_honest_accepted']}/{N_ROWS} | {z['max_honest_accepted_successful']}/{N_ROWS} |"
            )
        lines.append("")

    return "\n".join(lines)


def run(results_dir: Path = DEFAULT_RESULTS_DIR, output_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    inputs_out: dict[str, Any] = {}
    for label, filename in INPUT_LABELS:
        raw = (results_dir / filename).read_bytes()
        payload = json.loads(raw.decode("utf-8"))
        analysis = analyze_payload(payload)
        analysis["sha256"] = _sha256_bytes(raw)
        analysis["label"] = label
        inputs_out[label] = analysis

    report = {
        "experiment": EXPERIMENT_NAME,
        "rules": {
            "n_rows": N_ROWS,
            "tol_sq": TOL_SQ,
            "min_honest_accepted_count": MIN_HONEST_ACCEPTED_COUNT,
            "min_honest_accepted_success_count": MIN_HONEST_ACCEPTED_SUCCESS_COUNT,
            "min_corrupt_flagged_count": MIN_CORRUPT_FLAGGED_COUNT,
        },
        "inputs": inputs_out,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "residual-bound.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "residual-bound.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="J205 retrospective residual bound for J204.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    run(results_dir=DEFAULT_RESULTS_DIR, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
