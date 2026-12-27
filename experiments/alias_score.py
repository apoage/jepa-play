"""J440-alias-score: Independent replay, cosine diagnostic, and gate scoring.

Validates exact grid coverage of ``alias_run`` JSONL output, replays every
episode through unmodified ``experiments.memory_world.MemoryEnv`` (symbolic
topology is identical across conditions) and ``experiments.memory_eval._check_evidence``,
computes strict nearest-cosine diagnostics before (384-d) and after (32-d)
random projection, and evaluates the J440 decision gates.

CLI:
    python -m experiments.alias_score --rows PATH.jsonl --inputs PATH.npy --out PATH.json --held-out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments.memory_eval import (
    ANSWER_MODES,
    DELAYS,
    GOALS,
    ORDERS,
    _check_evidence,
)
from experiments.memory_script import MEM_REPLY_SLOT
from experiments.memory_world import MODES, MemoryEnv, make_world

EXPERIMENT_ID: str = "J440-alias-score"
POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
VARIANTS: Tuple[str, ...] = ("control", "aligned")
CONDITIONS: Tuple[str, ...] = ("original", "exact", "alias", "swapped")
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(439000, 439016))
PROJECTION_SEED: int = 438000
RAW_SHAPE: Tuple[int, int, int, int] = (16, 2, 2, 384)
PROJ_DIM: int = 32

# Decision gate thresholds.
GATE_COSINE_MIN: float = 0.90
GATE_EXACT_OVERALL_MIN: float = 0.95
GATE_ALIAS_OVERALL_MIN: float = 0.90
GATE_ALIAS_MODE_MIN: float = 0.85
GATE_SWAPPED_ADVANTAGE_PP_MIN: float = 40.0


def load_raw_inputs(path: Path | str) -> np.ndarray:
    """Load and validate raw FP32 unit teacher embeddings of shape (16, 2, 2, 384)."""
    p = Path(path)
    arr = np.load(p, allow_pickle=False)
    if arr.dtype != np.float32:
        raise ValueError(f"Expected float32 inputs, got {arr.dtype}")
    if arr.shape != RAW_SHAPE:
        raise ValueError(f"Expected shape {RAW_SHAPE}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Inputs contain non-finite values (NaN or Inf)")
    norms = np.linalg.norm(arr, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError(
            f"Inputs must be unit-normalized; norm range [{norms.min():.6f}, {norms.max():.6f}]"
        )
    return arr


def project_embeddings(raw: np.ndarray, *, seed: int = PROJECTION_SEED) -> np.ndarray:
    """Project (..., 384) embeddings to (..., 32) using fixed Gaussian matrix, L2-normalized."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((RAW_SHAPE[-1], PROJ_DIM)).astype(np.float32)
    proj = np.asarray(raw @ mat, dtype=np.float32)
    norms = np.linalg.norm(proj, axis=-1, keepdims=True)
    if np.any(norms == 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("Projected embeddings contain zero or non-finite norms")
    return (proj / norms).astype(np.float32)


def cosine_diagnostic(vecs: np.ndarray) -> Dict[str, Any]:
    """Strict nearest-cosine check for synonym vs canonical target vs distractor.

    ``vecs`` has shape ``(16, 2, 2, D)`` indexed as ``(pair, entity, 0=canonical/1=synonym, dim)``.
    Ties count as wrong.
    """
    if vecs.ndim != 4 or vecs.shape[:3] != RAW_SHAPE[:3]:
        raise ValueError(f"Expected shape (16, 2, 2, D), got {vecs.shape}")
    correct = 0
    ties = 0
    total = 0
    margins: List[float] = []
    wrong_cases: List[Dict[str, Any]] = []

    for pair_idx in range(vecs.shape[0]):
        for ent_idx in range(vecs.shape[1]):
            syn = vecs[pair_idx, ent_idx, 1]
            canon_target = vecs[pair_idx, ent_idx, 0]
            canon_dist = vecs[pair_idx, 1 - ent_idx, 0]

            norm_syn = float(np.linalg.norm(syn))
            norm_t = float(np.linalg.norm(canon_target))
            norm_d = float(np.linalg.norm(canon_dist))
            cos_t = float(np.dot(syn, canon_target) / (norm_syn * norm_t))
            cos_d = float(np.dot(syn, canon_dist) / (norm_syn * norm_d))
            margin = cos_t - cos_d
            margins.append(margin)
            total += 1

            if cos_t > cos_d:
                correct += 1
            else:
                if cos_t == cos_d:
                    ties += 1
                wrong_cases.append(
                    {
                        "pair": pair_idx,
                        "entity": ent_idx,
                        "cos_target": cos_t,
                        "cos_distractor": cos_d,
                        "tie": bool(cos_t == cos_d),
                    }
                )

    return {
        "dim": int(vecs.shape[-1]),
        "correct": correct,
        "total": total,
        "ties": ties,
        "accuracy": float(correct / total) if total else 0.0,
        "min_margin": float(min(margins)) if margins else 0.0,
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "wrong_cases": wrong_cases,
    }


def _row_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (
        str(row["policy"]),
        str(row["variant"]),
        str(row["condition"]),
        int(row["seed"]),
        int(row["delay"]),
        int(row["order"]),
        int(row["goal"]),
        str(row["mode"]),
    )


def _expected_keys(
    *,
    policies: Sequence[str],
    variants: Sequence[str],
    conditions: Sequence[str],
    seeds: Sequence[int],
    delays: Sequence[int],
    orders: Sequence[int],
    goals: Sequence[int],
    modes: Sequence[str],
) -> set[Tuple[Any, ...]]:
    return {
        (str(p), str(v), str(c), int(s), int(d), int(o), int(g), str(m))
        for p in policies
        for v in variants
        for c in conditions
        for s in seeds
        for d in delays
        for o in orders
        for g in goals
        for m in modes
    }


def replay_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Replay one row through unmodified MemoryEnv and _check_evidence."""
    for field in ("seed", "delay", "order", "goal", "reads", "scans", "invalid"):
        if type(row[field]) is not int:
            raise ValueError(f"invalid integer {field}")
    for field in ("at_goal", "success", "unsupported_answer"):
        if type(row[field]) is not bool:
            raise ValueError(f"invalid flag {field}")
    for field in ("actions", "outcomes"):
        if any(type(x) is not int or x not in range(7) for x in row[field]):
            raise ValueError(f"invalid trace {field}")
    seed = int(row["seed"])
    delay = int(row["delay"])
    order = int(row["order"])
    goal = int(row["goal"])
    mode = str(row["mode"])
    actions = [int(a) for a in row["actions"]]

    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    env.reset()

    outcomes: List[int] = []
    replies: List[bool] = []
    nodes_after: List[int] = []
    done = False

    for idx, action in enumerate(actions):
        if done:
            raise ValueError(
                f"Episode terminated early at step {idx} before end of actions (len={len(actions)})"
            )
        obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))
        replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
        nodes_after.append(int(env._cursor_node))

    if not done:
        raise ValueError(f"Episode did not terminate after {len(actions)} actions")

    terminated_by = str(env._terminated_by)
    success, unsupported_answer, error_reason = _check_evidence(
        mode=mode,
        order=order,
        goal=goal,
        actions=actions,
        outcomes=outcomes,
        replies=replies,
        nodes_after=nodes_after,
        terminated_by=terminated_by,
        reads=int(env.reads),
        scans=int(env.scans),
        invalid=int(env.invalid),
        at_goal=bool(env.at_goal),
    )

    mismatches: List[str] = []
    if outcomes != [int(o) for o in row["outcomes"]]:
        mismatches.append("outcomes")
    if int(env.reads) != int(row["reads"]):
        mismatches.append(f"reads({env.reads}!={row['reads']})")
    if int(env.scans) != int(row["scans"]):
        mismatches.append(f"scans({env.scans}!={row['scans']})")
    if int(env.invalid) != int(row["invalid"]):
        mismatches.append(f"invalid({env.invalid}!={row['invalid']})")
    if bool(env.at_goal) != bool(row["at_goal"]):
        mismatches.append(f"at_goal({env.at_goal}!={row['at_goal']})")
    if terminated_by != str(row["terminated_by"]):
        mismatches.append(f"terminated_by({terminated_by}!={row['terminated_by']})")
    if bool(success) != bool(row["success"]):
        mismatches.append(f"success({success}!={row['success']})")
    if bool(unsupported_answer) != bool(row["unsupported_answer"]):
        mismatches.append(
            f"unsupported_answer({unsupported_answer}!={row['unsupported_answer']})"
        )
    if error_reason != row.get("error_reason"):
        mismatches.append(f"error_reason({error_reason!r}!={row.get('error_reason')!r})")

    if mismatches:
        raise ValueError(
            f"Replay mismatch for {_row_key(row)}: {', '.join(mismatches)}"
        )

    return {
        "policy": str(row["policy"]),
        "variant": str(row["variant"]),
        "condition": str(row["condition"]),
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "success": bool(success),
        "unsupported_answer": bool(unsupported_answer),
        "error_reason": error_reason,
    }


def _summarize_bucket(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    total = len(items)
    succ = sum(1 for x in items if x["success"])
    unsup = sum(1 for x in items if x["unsupported_answer"])
    ans_items = [x for x in items if x["mode"] in ANSWER_MODES]
    ans_total = len(ans_items)
    ans_succ = sum(1 for x in ans_items if x["success"])
    return {
        "episodes": total,
        "success": succ,
        "success_rate": float(succ / total) if total else 0.0,
        "unsupported_answers": unsup,
        "answerable_episodes": ans_total,
        "answerable_success": ans_succ,
        "answerable_success_rate": float(ans_succ / ans_total) if ans_total else 0.0,
    }


def score_rows(
    rows: Sequence[Mapping[str, Any]],
    raw_inputs: np.ndarray,
    *,
    policies: Sequence[str] = POLICIES,
    variants: Sequence[str] = VARIANTS,
    conditions: Sequence[str] = CONDITIONS,
    seeds: Sequence[int] = HELD_OUT_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Sequence[str] = MODES,
) -> Dict[str, Any]:
    """Validate grid, replay all rows, compute cosine diagnostics and J440 gates."""
    proj_inputs = project_embeddings(raw_inputs)
    cos_384 = cosine_diagnostic(raw_inputs)
    cos_32 = cosine_diagnostic(proj_inputs)
    front_end_inconclusive = cos_32["accuracy"] < GATE_COSINE_MIN

    expected = _expected_keys(
        policies=policies,
        variants=variants,
        conditions=conditions,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
    )
    seen: set[Tuple[Any, ...]] = set()
    replayed: List[Dict[str, Any]] = []

    for row in rows:
        key = _row_key(row)
        if key in seen:
            raise ValueError(f"Duplicate row key: {key}")
        if key not in expected:
            raise ValueError(f"Unexpected row key outside grid: {key}")
        seen.add(key)
        replayed.append(replay_row(row))

    missing = expected - seen
    if missing:
        sample = sorted(missing)[:3]
        raise ValueError(f"Missing {len(missing)} grid rows, e.g. {sample}")

    # Group by (policy, variant, condition).
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for rec in replayed:
        gkey = (rec["policy"], rec["variant"], rec["condition"])
        grouped.setdefault(gkey, []).append(rec)

    summary: Dict[str, Any] = {}
    for policy in policies:
        summary[policy] = {}
        for variant in variants:
            summary[policy][variant] = {}
            for cond in conditions:
                items = grouped.get((policy, variant, cond), [])
                by_mode: Dict[str, Dict[str, Any]] = {}
                for m in modes:
                    by_mode[m] = _summarize_bucket([x for x in items if x["mode"] == m])
                by_seed: Dict[str, Dict[str, Any]] = {}
                for s in seeds:
                    by_seed[str(s)] = _summarize_bucket([x for x in items if x["seed"] == s])
                summary[policy][variant][cond] = {
                    "overall": _summarize_bucket(items),
                    "by_mode": by_mode,
                    "by_seed": by_seed,
                }

    # Evaluate gates for each aligned fit.
    gates: Dict[str, Any] = {}
    all_aligned_pass = True
    for policy in policies:
        if "aligned" not in summary.get(policy, {}):
            continue
        aligned = summary[policy]["aligned"]
        exact_rate = aligned["exact"]["overall"]["success_rate"]
        alias_rate = aligned["alias"]["overall"]["success_rate"]
        alias_unsup = aligned["alias"]["overall"]["unsupported_answers"]
        alias_mode_min = min(
            aligned["alias"]["by_mode"][m]["success_rate"] for m in modes
        )
        alias_ans_rate = aligned["alias"]["overall"]["answerable_success_rate"]
        swapped_ans_rate = aligned["swapped"]["overall"]["answerable_success_rate"]
        swapped_adv_pp = (alias_ans_rate - swapped_ans_rate) * 100.0

        passed_exact = exact_rate >= GATE_EXACT_OVERALL_MIN
        passed_alias = alias_rate >= GATE_ALIAS_OVERALL_MIN
        passed_alias_mode = alias_mode_min >= GATE_ALIAS_MODE_MIN
        passed_unsup = alias_unsup == 0
        passed_swapped = swapped_adv_pp >= GATE_SWAPPED_ADVANTAGE_PP_MIN
        passed_all = (
            (not front_end_inconclusive)
            and passed_exact
            and passed_alias
            and passed_alias_mode
            and passed_unsup
            and passed_swapped
        )
        if not passed_all:
            all_aligned_pass = False

        gates[policy] = {
            "exact_overall_rate": exact_rate,
            "alias_overall_rate": alias_rate,
            "alias_min_mode_rate": alias_mode_min,
            "alias_unsupported_answers": alias_unsup,
            "alias_answerable_rate": alias_ans_rate,
            "swapped_answerable_rate": swapped_ans_rate,
            "swapped_advantage_pp": swapped_adv_pp,
            "passed_exact_overall": passed_exact,
            "passed_alias_overall": passed_alias,
            "passed_alias_each_mode": passed_alias_mode,
            "passed_zero_unsupported_alias": passed_unsup,
            "passed_swapped_advantage": passed_swapped,
            "passed_all": passed_all,
        }

    if front_end_inconclusive:
        diagnosis = "front_end_inconclusive"
    elif all_aligned_pass:
        diagnosis = "passed"
    else:
        diagnosis = "controller_failed_inspect_exact_match"

    return {
        "experiment_id": EXPERIMENT_ID,
        "rows_validated": len(replayed),
        "cosine_384": cos_384,
        "cosine_32": cos_32,
        "front_end_inconclusive": front_end_inconclusive,
        "diagnosis": diagnosis,
        "all_aligned_pass": all_aligned_pass and (not front_end_inconclusive),
        "gates": gates,
        "summary": summary,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.alias_score",
        description=f"{EXPERIMENT_ID} replay, cosine diagnostic, and gate scorer.",
    )
    parser.add_argument("--rows", type=Path, required=True, help="JSONL rows from alias_run.")
    parser.add_argument("--inputs", type=Path, required=True, help="Raw FP32 (16,2,2,384) .npy.")
    parser.add_argument("--out", type=Path, required=True, help="New output JSON path.")
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Validate exact held-out grid (seeds 439000..439015, rotated_2901..2903).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output path already exists: {args.out}")
    raw_inputs = load_raw_inputs(args.inputs)
    rows = _load_jsonl(args.rows)
    report = score_rows(rows, raw_inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(
        f"scored {report['rows_validated']} rows; "
        f"cos384={report['cosine_384']['accuracy']:.3f} "
        f"cos32={report['cosine_32']['accuracy']:.3f} "
        f"diagnosis={report['diagnosis']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
