"""J730-alias-gate: Independent strict scorer for dual 2902 synonym transfer.

Validates exact 768-row coverage for each model subdir (``original``, ``single``,
``zero``), checks for raw-vector leakage and malformed/duplicate/omitted rows,
computes direct nearest-cosine diagnostics on the projected (16, 2, 2, 32)
embeddings for both preview orders, and evaluates the J730 decision gates
separately by ``goal_timing`` and ``delay``.

Does not import the new runner.

CLI:
    python -m experiments.alias_dual_score --root DIR --projected PATH.npy --out PATH.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments.alias_inputs import NUM_PAIRS, PROJ_DIM, SEED_BASE, UNIT_TOL

EXPERIMENT_ID: str = "J730-alias-gate"
MODELS: Tuple[str, ...] = ("original", "single", "zero")
CONDITIONS: Tuple[str, ...] = ("exact", "alias", "swapped")
GOAL_TIMINGS: Tuple[str, ...] = ("early", "late")
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
SEEDS: Tuple[int, ...] = tuple(range(SEED_BASE, SEED_BASE + NUM_PAIRS))
EXPECTED_ROWS_PER_MODEL: int = (
    len(SEEDS) * len(CONDITIONS) * len(GOAL_TIMINGS) * len(DELAYS) * len(ORDERS) * len(GOALS)
)  # 768

# J730 decision gate thresholds.
GATE_ALIAS_GROUPS_MIN: int = 14
GATE_EXACT_GROUPS_MIN: int = 15
GATE_ADVANTAGE_GROUPS_MIN: int = 6

_RAW_VEC_KEY_HINTS: Tuple[str, ...] = ("vec", "embedding", "latent", "hidden", "raw_obs")
_REQUIRED_KEYS: Tuple[str, ...] = (
    "model",
    "condition",
    "goal_timing",
    "seed",
    "delay",
    "order",
    "goal",
    "at_goal",
    "unsupported_answer",
    "terminated_by",
    "reads",
    "invalid",
    "digest",
)


def load_projected(path: str | Path) -> np.ndarray:
    """Load and validate projected FP32 unit vectors of shape (16, 2, 2, 32)."""
    arr = np.load(Path(path), allow_pickle=False)
    if arr.dtype != np.float32:
        raise ValueError(f"projected must be float32, got {arr.dtype}")
    expected_shape = (NUM_PAIRS, 2, 2, PROJ_DIM)
    if arr.shape != expected_shape:
        raise ValueError(f"projected must have shape {expected_shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("projected contains NaN or Inf")
    norms = np.linalg.norm(arr, axis=-1)
    if not np.allclose(norms, 1.0, atol=UNIT_TOL):
        raise ValueError(
            f"projected vectors must be unit length (tol={UNIT_TOL}), "
            f"got min={norms.min():.6f} max={norms.max():.6f}"
        )
    return arr


def direct_cosine_diagnostic(projected: np.ndarray) -> Dict[str, Any]:
    """Strict nearest-cosine check on canonical vs alias vectors, both orders.

    For each seed pair ``i`` in 0..15, ``order`` in (0, 1), and ``goal`` in (0, 1),
    compares ``syn = projected[i, goal, 1]`` against the two canonical preview
    vectors. Strict inequality (``cos_target > cos_distractor``); ties fail.
    A pair group passes iff all 4 ``(order, goal)`` combinations pass.
    """
    expected_shape = (NUM_PAIRS, 2, 2, PROJ_DIM)
    if projected.shape != expected_shape:
        raise ValueError(f"projected must have shape {expected_shape}, got {projected.shape}")

    group_passes = 0
    total_episodes = 0
    correct_episodes = 0
    ties = 0
    margins: List[float] = []
    wrong_groups: List[int] = []

    for pair_idx in range(NUM_PAIRS):
        canon = (projected[pair_idx, 0, 0], projected[pair_idx, 1, 0])
        syn = (projected[pair_idx, 0, 1], projected[pair_idx, 1, 1])
        group_ok = True
        for order in ORDERS:
            p_vecs = (canon[0], canon[1]) if order == 0 else (canon[1], canon[0])
            for goal in GOALS:
                target_idx = goal if order == 0 else 1 - goal
                dist_idx = 1 - target_idx
                q = syn[goal]
                t = p_vecs[target_idx]
                d = p_vecs[dist_idx]
                cos_t = float(np.dot(q, t) / (np.linalg.norm(q) * np.linalg.norm(t)))
                cos_d = float(np.dot(q, d) / (np.linalg.norm(q) * np.linalg.norm(d)))
                margins.append(cos_t - cos_d)
                total_episodes += 1
                if cos_t > cos_d:
                    correct_episodes += 1
                else:
                    group_ok = False
                    if cos_t == cos_d:
                        ties += 1
        if group_ok:
            group_passes += 1
        else:
            wrong_groups.append(SEED_BASE + pair_idx)

    return {
        "strict_groups": group_passes,
        "total_groups": NUM_PAIRS,
        "correct_episodes": correct_episodes,
        "total_episodes": total_episodes,
        "ties": ties,
        "min_margin": float(min(margins)) if margins else 0.0,
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "wrong_seeds": wrong_groups,
    }


def _row_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (
        str(row["model"]),
        str(row["condition"]),
        str(row["goal_timing"]),
        int(row["seed"]),
        int(row["delay"]),
        int(row["order"]),
        int(row["goal"]),
    )


def _expected_keys_for_model(model: str) -> set[Tuple[Any, ...]]:
    return {
        (model, cond, timing, seed, delay, order, goal)
        for cond in CONDITIONS
        for timing in GOAL_TIMINGS
        for seed in SEEDS
        for delay in DELAYS
        for order in ORDERS
        for goal in GOALS
    }


def _check_no_raw_vectors(row: Mapping[str, Any], *, model: str, idx: int) -> None:
    for key, val in row.items():
        key_l = str(key).lower()
        if any(hint in key_l for hint in _RAW_VEC_KEY_HINTS):
            if isinstance(val, (list, dict)):
                raise ValueError(f"Raw vector leakage detected in {model} row {idx} key {key!r}")
        if isinstance(val, list) and len(val) >= 8:
            if all(isinstance(x, float) for x in val):
                raise ValueError(
                    f"Raw float vector leakage detected in {model} row {idx} key {key!r}"
                )


def _validate_row(row: Mapping[str, Any], *, expected_model: str, idx: int) -> Dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(f"{expected_model} row {idx} must be a JSON object")
    for req in _REQUIRED_KEYS:
        if req not in row:
            raise ValueError(f"{expected_model} row {idx} missing required field {req!r}")
    _check_no_raw_vectors(row, model=expected_model, idx=idx)

    if str(row["model"]) != expected_model:
        raise ValueError(
            f"{expected_model} row {idx} has model={row['model']!r}, expected {expected_model!r}"
        )
    if str(row["condition"]) not in CONDITIONS:
        raise ValueError(f"{expected_model} row {idx} invalid condition {row['condition']!r}")
    if str(row["goal_timing"]) not in GOAL_TIMINGS:
        raise ValueError(f"{expected_model} row {idx} invalid goal_timing {row['goal_timing']!r}")
    for int_field in ("seed", "delay", "order", "goal", "reads", "invalid"):
        if type(row[int_field]) is not int:
            raise ValueError(f"{expected_model} row {idx} field {int_field!r} must be int")
    for bool_field in ("at_goal", "unsupported_answer"):
        if type(row[bool_field]) is not bool:
            raise ValueError(f"{expected_model} row {idx} field {bool_field!r} must be bool")
    if not isinstance(row["digest"], str) or not row["digest"].strip():
        raise ValueError(f"{expected_model} row {idx} field 'digest' must be non-empty str")
    if not isinstance(row["terminated_by"], str):
        raise ValueError(f"{expected_model} row {idx} field 'terminated_by' must be str")

    return {
        "model": expected_model,
        "condition": str(row["condition"]),
        "goal_timing": str(row["goal_timing"]),
        "seed": int(row["seed"]),
        "delay": int(row["delay"]),
        "order": int(row["order"]),
        "goal": int(row["goal"]),
        "at_goal": bool(row["at_goal"]),
        "unsupported_answer": bool(row["unsupported_answer"]),
        "terminated_by": str(row["terminated_by"]).upper(),
        "reads": int(row["reads"]),
        "invalid": int(row["invalid"]),
        "digest": str(row["digest"]),
    }


def _load_model_rows(rows_path: Path, *, model: str) -> List[Dict[str, Any]]:
    if not rows_path.is_file():
        raise FileNotFoundError(f"Missing rows file for {model}: {rows_path}")
    validated: List[Dict[str, Any]] = []
    expected = _expected_keys_for_model(model)
    seen: set[Tuple[Any, ...]] = set()

    with rows_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {rows_path}:{line_no}: {exc}") from exc
            rec = _validate_row(raw, expected_model=model, idx=line_no)
            key = _row_key(rec)
            if key in seen:
                raise ValueError(f"Duplicate row key for {model}: {key}")
            if key not in expected:
                raise ValueError(f"Unexpected row key for {model}: {key}")
            seen.add(key)
            validated.append(rec)

    missing = expected - seen
    if missing:
        sample = sorted(missing)[:3]
        raise ValueError(f"Missing {len(missing)} rows for {model}, e.g. {sample}")
    if len(validated) != EXPECTED_ROWS_PER_MODEL:
        raise ValueError(
            f"Expected {EXPECTED_ROWS_PER_MODEL} rows for {model}, got {len(validated)}"
        )
    return validated


def _strict_groups(items: Sequence[Mapping[str, Any]]) -> Tuple[int, List[int]]:
    by_seed: Dict[int, List[bool]] = {}
    for rec in items:
        by_seed.setdefault(int(rec["seed"]), []).append(bool(rec["at_goal"]))
    passed = 0
    failed_seeds: List[int] = []
    for seed in SEEDS:
        flags = by_seed.get(seed, [])
        if len(flags) == 4 and all(flags):
            passed += 1
        else:
            failed_seeds.append(seed)
    return passed, failed_seeds


def _bucket_stats(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    groups_ok, failed_seeds = _strict_groups(items)
    return {
        "episodes": len(items),
        "at_goal_count": sum(1 for x in items if x["at_goal"]),
        "strict_groups": groups_ok,
        "total_groups": NUM_PAIRS,
        "failed_seeds": failed_seeds,
        "unsupported": sum(1 for x in items if x["unsupported_answer"]),
        "timeouts": sum(1 for x in items if x["terminated_by"] == "TIMEOUT"),
        "invalid": sum(x["invalid"] for x in items),
        "reads": sum(x["reads"] for x in items),
    }


def score_root(root: str | Path, projected: np.ndarray) -> Dict[str, Any]:
    """Validate all three model subdirs, compute cosine diagnostic, and evaluate gates."""
    root_path = Path(root)
    cos = direct_cosine_diagnostic(projected)

    by_model_rows: Dict[str, List[Dict[str, Any]]] = {}
    digests: Dict[str, str] = {}
    for model in MODELS:
        rows = _load_model_rows(root_path / model / "rows.jsonl", model=model)
        by_model_rows[model] = rows
        unique_digests = sorted({r["digest"] for r in rows})
        if len(unique_digests) != 1:
            raise ValueError(f"{model} changed checkpoint digest during replay")
        digests[model] = unique_digests[0]

    summary: Dict[str, Any] = {}
    for model in MODELS:
        summary[model] = {}
        for timing in GOAL_TIMINGS:
            summary[model][timing] = {}
            for delay in DELAYS:
                d_key = str(delay)
                summary[model][timing][d_key] = {}
                for cond in CONDITIONS:
                    bucket = [
                        r
                        for r in by_model_rows[model]
                        if r["goal_timing"] == timing
                        and r["delay"] == delay
                        and r["condition"] == cond
                    ]
                    summary[model][timing][d_key][cond] = _bucket_stats(bucket)

    gates_late: Dict[str, Any] = {}
    no_exact_losses: Dict[str, bool] = {}
    for timing in GOAL_TIMINGS:
        for delay in DELAYS:
            d_key = str(delay)
            def exact_hits(model):
                return {(r["seed"], r["order"], r["goal"]) for r in by_model_rows[model]
                        if r["condition"] == "exact" and r["goal_timing"] == timing
                        and r["delay"] == delay and r["at_goal"]}
            no_exact_losses[f"{timing}_delay{delay}"] = exact_hits("original") <= exact_hits("single")

    all_late_pass = True
    for delay in DELAYS:
        d_key = str(delay)
        s_alias = summary["single"]["late"][d_key]["alias"]
        s_exact = summary["single"]["late"][d_key]["exact"]
        s_swap = summary["single"]["late"][d_key]["swapped"]
        z_alias = summary["zero"]["late"][d_key]["alias"]
        o_alias = summary["original"]["late"][d_key]["alias"]

        all_single_late = [
            summary["single"]["late"][d_key][c] for c in CONDITIONS
        ]
        unsupported = sum(b["unsupported"] for b in all_single_late)
        timeouts = sum(b["timeouts"] for b in all_single_late)
        invalid = sum(b["invalid"] for b in all_single_late)
        reads = sum(b["reads"] for b in all_single_late)

        adv_swapped = s_alias["strict_groups"] - s_swap["strict_groups"]
        adv_zero = s_alias["strict_groups"] - z_alias["strict_groups"]

        passed_alias = s_alias["strict_groups"] >= GATE_ALIAS_GROUPS_MIN
        passed_exact = s_exact["strict_groups"] >= GATE_EXACT_GROUPS_MIN
        passed_swapped = adv_swapped >= GATE_ADVANTAGE_GROUPS_MIN
        passed_zero = adv_zero >= GATE_ADVANTAGE_GROUPS_MIN
        passed_clean = (
            unsupported == 0 and timeouts == 0 and invalid == 0 and reads == 0
        )
        passed_no_exact_loss = no_exact_losses[f"late_delay{delay}"]

        passed_delay = (
            passed_alias
            and passed_exact
            and passed_swapped
            and passed_zero
            and passed_clean
            and passed_no_exact_loss
        )
        if not passed_delay:
            all_late_pass = False

        gates_late[d_key] = {
            "alias_groups": s_alias["strict_groups"],
            "exact_groups": s_exact["strict_groups"],
            "swapped_groups": s_swap["strict_groups"],
            "zero_alias_groups": z_alias["strict_groups"],
            "original_alias_groups": o_alias["strict_groups"],
            "advantage_vs_swapped": adv_swapped,
            "advantage_vs_zero": adv_zero,
            "unsupported": unsupported,
            "timeouts": timeouts,
            "invalid": invalid,
            "reads": reads,
            "passed_alias_min": passed_alias,
            "passed_exact_min": passed_exact,
            "passed_swapped_advantage": passed_swapped,
            "passed_zero_advantage": passed_zero,
            "passed_zero_clean": passed_clean,
            "passed_no_exact_loss_vs_original": passed_no_exact_loss,
            "beats_direct_cosine": s_alias["strict_groups"] > cos["strict_groups"],
            "beats_original": s_alias["strict_groups"] > o_alias["strict_groups"],
            "passed_all": passed_delay,
        }

    all_no_exact_losses = all(no_exact_losses.values())
    early_clean = all(
        not (r["unsupported_answer"] or r["reads"] or r["invalid"] or r["terminated_by"] == "TIMEOUT")
        for r in by_model_rows["single"] if r["goal_timing"] == "early"
    )
    early_floor = all(
        cell["alias"]["strict_groups"] >= GATE_ALIAS_GROUPS_MIN
        and cell["exact"]["strict_groups"] >= GATE_EXACT_GROUPS_MIN
        for cell in summary["single"]["early"].values()
    )
    passed_overall = all_late_pass and all_no_exact_losses and early_clean and early_floor
    reasoning_advantage = all(
        gates_late[str(d)]["beats_direct_cosine"]
        and gates_late[str(d)]["beats_original"]
        for d in DELAYS
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "claim_scope": "familiar_16_alias_pairs_only",
        "rows_per_model": EXPECTED_ROWS_PER_MODEL,
        "digests": digests,
        "direct_cosine": cos,
        "no_exact_losses_vs_original": no_exact_losses,
        "gates_late": gates_late,
        "reasoning_advantage": reasoning_advantage,
        "passed_overall": passed_overall,
        "early_clean": early_clean,
        "early_floor": early_floor,
        "summary": summary,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.alias_dual_score",
        description=f"{EXPERIMENT_ID} independent strict scorer.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory containing original/, single/, zero/ subdirs with rows.jsonl.",
    )
    parser.add_argument(
        "--projected",
        type=Path,
        required=True,
        help="Projected FP32 (16, 2, 2, 32) unit-vector .npy file.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output JSON path (must not exist).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output path already exists: {args.out}")
    projected = load_projected(args.projected)
    report = score_root(args.root, projected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(
        f"scored {report['rows_per_model']}x{len(MODELS)} rows; "
        f"cos={report['direct_cosine']['strict_groups']}/{NUM_PAIRS}; "
        f"passed_overall={report['passed_overall']}; "
        f"reasoning_advantage={report['reasoning_advantage']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
