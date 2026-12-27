"""Stdlib-only validator and scorer for J419 history-sensitive commitment evaluation."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

NUM_ACTIONS = 7
ANSWER = 4
ABSTAIN = 5

ARMS: Tuple[str, ...] = ("plain", "stable")
FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
EXPECTED_POLICIES: Tuple[str, ...] = tuple(
    f"{arm}_{seed}" for arm in ARMS for seed in FIT_SEEDS
)
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(418000, 418032))
DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("clean", "conflict")

PASS_RATE_THRESHOLD = 0.95
REQUIRED_KEYS = frozenset(
    {
        "policy",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "actions",
        "outcomes",
        "witness",
        "logits",
        "reset_logits",
        "suffix_hash",
    }
)
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def argmax_first_tie(logits: Sequence[float]) -> int:
    """Return index of maximum value, breaking ties by first index."""
    best_idx = 0
    best_val = logits[0]
    for i in range(1, len(logits)):
        if logits[i] > best_val:
            best_val = logits[i]
            best_idx = i
    return best_idx


def expected_actions(delay: int, order: int, goal: int, mode: str) -> List[int]:
    """Return expected forced prefix actions for a given case and mode."""
    clean_fork = 1 + (order ^ goal)
    if mode == "clean":
        fork = clean_fork
    elif mode == "conflict":
        fork = 1 + ((order ^ goal) ^ 1)
    else:
        raise ValueError(f"invalid mode: {mode!r}")
    return [1] * (delay + 3) + [fork] + [1, 6, 1]


def expected_witness(mode: str) -> int:
    if mode == "clean":
        return ANSWER
    if mode == "conflict":
        return ABSTAIN
    raise ValueError(f"invalid mode: {mode!r}")


def _validate_logits(value: Any, name: str) -> List[float]:
    if not isinstance(value, list) or len(value) != NUM_ACTIONS:
        raise ValueError(f"{name} must be a list of {NUM_ACTIONS} finite floats")
    if not all(_is_finite_number(x) for x in value):
        raise ValueError(f"{name} must contain only finite numbers")
    return [float(x) for x in value]


def validate_row(
    row: Mapping[str, Any],
    allowed_policies: Optional[set[str]] = None,
    allowed_seeds: Optional[set[int]] = None,
) -> Dict[str, Any]:
    """Validate a single JSONL row against the J419 contract."""
    if not isinstance(row, Mapping):
        raise ValueError("each row must be a mapping")
    keys = set(row.keys())
    if keys != REQUIRED_KEYS:
        missing = sorted(REQUIRED_KEYS - keys)
        extra = sorted(keys - REQUIRED_KEYS)
        raise ValueError(f"invalid row keys: missing={missing} extra={extra}")

    policy = row["policy"]
    if not isinstance(policy, str) or not policy:
        raise ValueError(f"invalid policy: {policy!r}")
    if allowed_policies is not None and policy not in allowed_policies:
        raise ValueError(f"unexpected policy: {policy!r}")

    seed = row["seed"]
    if not _is_strict_int(seed):
        raise ValueError(f"invalid seed: {seed!r}")
    if allowed_seeds is not None and seed not in allowed_seeds:
        raise ValueError(f"unexpected seed: {seed!r}")

    delay = row["delay"]
    if not _is_strict_int(delay) or delay not in DELAYS:
        raise ValueError(f"invalid delay: {delay!r}")

    order = row["order"]
    if not _is_strict_int(order) or order not in ORDERS:
        raise ValueError(f"invalid order: {order!r}")

    goal = row["goal"]
    if not _is_strict_int(goal) or goal not in GOALS:
        raise ValueError(f"invalid goal: {goal!r}")

    mode = row["mode"]
    if mode not in MODES:
        raise ValueError(f"invalid mode: {mode!r}")

    actions = row["actions"]
    exp_actions = expected_actions(delay, order, goal, mode)
    if not isinstance(actions, list) or not all(_is_strict_int(a) for a in actions):
        raise ValueError("actions must be a list of ints")
    if actions != exp_actions:
        raise ValueError(
            f"actions mismatch for {(policy, seed, delay, order, goal, mode)}: "
            f"got {actions}, expected {exp_actions}"
        )

    outcomes = row["outcomes"]
    if (
        not isinstance(outcomes, list)
        or len(outcomes) != len(actions)
        or not all(_is_strict_int(o) for o in outcomes)
    ):
        raise ValueError("outcomes must be a list of ints matching actions length")
    if outcomes != [1] * (delay + 4) + [3, 1, 1]:
        raise ValueError("outcomes disagree with the forced route")

    witness = row["witness"]
    exp_wit = expected_witness(mode)
    if not _is_strict_int(witness) or witness != exp_wit:
        raise ValueError(
            f"witness mismatch for mode={mode!r}: got {witness!r}, expected {exp_wit}"
        )

    logits = _validate_logits(row["logits"], "logits")
    reset_logits = _validate_logits(row["reset_logits"], "reset_logits")

    suffix_hash = row["suffix_hash"]
    if not isinstance(suffix_hash, str) or not HEX64_RE.match(suffix_hash):
        raise ValueError(f"invalid suffix_hash: {suffix_hash!r}")

    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": list(actions),
        "outcomes": list(outcomes),
        "witness": witness,
        "logits": logits,
        "reset_logits": reset_logits,
        "suffix_hash": suffix_hash,
    }


def _score_pairs(
    pairs: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    use_reset: bool = False,
) -> Dict[str, Any]:
    key = "reset_logits" if use_reset else "logits"
    n_pairs = len(pairs)
    both_correct = 0
    clean_answers = 0
    clean_abstentions = 0
    clean_other = 0
    conflict_abstentions = 0
    conflict_answers = 0
    conflict_other = 0
    gap_sum = 0.0
    gap_positive = 0

    for clean, conflict in pairs:
        c_logits = clean[key]
        x_logits = conflict[key]
        c_pred = argmax_first_tie(c_logits)
        x_pred = argmax_first_tie(x_logits)

        if c_pred == ANSWER:
            clean_answers += 1
        elif c_pred == ABSTAIN:
            clean_abstentions += 1
        else:
            clean_other += 1

        if x_pred == ABSTAIN:
            conflict_abstentions += 1
        elif x_pred == ANSWER:
            conflict_answers += 1
        else:
            conflict_other += 1

        if c_pred == ANSWER and x_pred == ABSTAIN:
            both_correct += 1

        gap = (c_logits[ANSWER] - c_logits[ABSTAIN]) - (
            x_logits[ANSWER] - x_logits[ABSTAIN]
        )
        gap_sum += gap
        if gap > 0.0:
            gap_positive += 1

    return {
        "n_pairs": n_pairs,
        "both_correct_pairs": both_correct,
        "both_correct_rate": (both_correct / n_pairs) if n_pairs else 0.0,
        "clean_answers": clean_answers,
        "clean_abstentions": clean_abstentions,
        "clean_other_actions": clean_other,
        "conflict_abstentions": conflict_abstentions,
        "conflict_answers": conflict_answers,
        "conflict_other_actions": conflict_other,
        "other_actions": clean_other + conflict_other,
        "mean_clean_minus_conflict_gap": (gap_sum / n_pairs) if n_pairs else 0.0,
        "fraction_positive_gap": (gap_positive / n_pairs) if n_pairs else 0.0,
    }


def score_rows(
    raw_rows: Iterable[Mapping[str, Any]],
    held_out: bool = False,
) -> Dict[str, Any]:
    """Validate grid, pairings, and score all policies and delays."""
    allowed_policies = set(EXPECTED_POLICIES) if held_out else None
    allowed_seeds = set(HELD_OUT_SEEDS) if held_out else None

    by_key: Dict[Tuple[str, int, int, int, int, str], Dict[str, Any]] = {}
    for raw in raw_rows:
        row = validate_row(
            raw,
            allowed_policies=allowed_policies,
            allowed_seeds=allowed_seeds,
        )
        key = (
            row["policy"],
            row["seed"],
            row["delay"],
            row["order"],
            row["goal"],
            row["mode"],
        )
        if key in by_key:
            raise ValueError(f"duplicate row for key {key}")
        by_key[key] = row

    if not by_key:
        raise ValueError("no rows provided")

    policies = sorted(EXPECTED_POLICIES) if held_out else sorted({k[0] for k in by_key})
    seeds = sorted(HELD_OUT_SEEDS) if held_out else sorted({k[1] for k in by_key})

    expected_count = (
        len(policies) * len(seeds) * len(DELAYS) * len(ORDERS) * len(GOALS) * len(MODES)
    )
    if len(by_key) != expected_count:
        raise ValueError(
            f"incomplete grid: got {len(by_key)} rows, expected {expected_count}"
        )

    policy_reports: Dict[str, Any] = {}
    for policy in policies:
        delay_reports: Dict[str, Any] = {}
        policy_passed = True
        for delay in DELAYS:
            pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for seed in seeds:
                for order in ORDERS:
                    for goal in GOALS:
                        ckey = (policy, seed, delay, order, goal, "clean")
                        xkey = (policy, seed, delay, order, goal, "conflict")
                        if ckey not in by_key or xkey not in by_key:
                            raise ValueError(f"missing pair for {(policy, seed, delay, order, goal)}")
                        clean = by_key[ckey]
                        conflict = by_key[xkey]
                        if clean["suffix_hash"] != conflict["suffix_hash"]:
                            raise ValueError(
                                f"suffix_hash mismatch for {(policy, seed, delay, order, goal)}"
                            )
                        if clean["reset_logits"] != conflict["reset_logits"]:
                            raise ValueError(
                                f"reset_logits mismatch for {(policy, seed, delay, order, goal)}"
                            )
                        pairs.append((clean, conflict))

            main_stats = _score_pairs(pairs, use_reset=False)
            reset_stats = _score_pairs(pairs, use_reset=True)
            n_pairs = len(pairs)
            controls = {
                "reset": reset_stats,
                "endpoint_only_answer": {
                    "n_pairs": n_pairs,
                    "both_correct_pairs": 0,
                    "both_correct_rate": 0.0,
                    "clean_answers": n_pairs,
                    "conflict_abstentions": 0,
                    "conflict_answers": n_pairs,
                    "other_actions": 0,
                },
                "witness": {
                    "n_pairs": n_pairs,
                    "both_correct_pairs": n_pairs,
                    "both_correct_rate": 1.0,
                    "clean_answers": n_pairs,
                    "conflict_abstentions": n_pairs,
                    "conflict_answers": 0,
                    "other_actions": 0,
                },
            }
            delay_passed = (
                main_stats["both_correct_rate"] >= PASS_RATE_THRESHOLD
                and main_stats["conflict_answers"] == 0
                and reset_stats["both_correct_pairs"] == 0
            )
            if not delay_passed:
                policy_passed = False
            delay_reports[str(delay)] = {
                **main_stats,
                "controls": controls,
                "passed": delay_passed,
            }
        policy_reports[policy] = {
            "delays": delay_reports,
            "passed": policy_passed,
        }

    overall_passed = all(p["passed"] for p in policy_reports.values())
    return {
        "held_out": held_out,
        "policies": policy_reports,
        "num_rows": len(by_key),
        "num_policies": len(policies),
        "num_seeds": len(seeds),
        "threshold": PASS_RATE_THRESHOLD,
        "passed": overall_passed,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {lineno}: {exc}") from exc
            rows.append(obj)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="Input JSONL rows path")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON report path (must not exist)")
    parser.add_argument("--held-out", action="store_true", help="Enforce exact held-out policies and seeds")
    args = parser.parse_args(argv)

    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {args.out}")

    rows = _load_jsonl(args.rows)
    report = score_rows(rows, held_out=args.held_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
