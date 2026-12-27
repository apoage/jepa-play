"""Compare paired canonical and displaced start-marker episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


EXPERIMENT_ID: str = "J594-shifted-score"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TEST_SEEDS: Tuple[int, ...] = tuple(range(594000, 594032))
CONDITIONS: Tuple[str, ...] = ("canonical", "shifted")
DELAYS: Tuple[int, ...] = (1, 3)
THRESHOLD_BY_DELAY: Dict[int, int] = {1: 29, 3: 26}
MIN_LATE_FORK: int = 120
MAX_SHIFTED_LATE_LOSS: int = 3
FORK_TOTAL: int = 128

from experiments.branch_env import INSPECT_0, INSPECT_1

def _get_live_contract() -> Any:
    from experiments import live_contract

    return live_contract


def _get_contrast_score() -> Any:
    from experiments import contrast_score

    return contrast_score


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing episodes file: {path}")
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}")
            records.append(rec)
    if not records:
        raise ValueError(f"Empty episodes file: {path}")
    return records


def _is_late_fork_correct_record(rec: Mapping[str, Any], *, delay: int) -> bool:
    fork_step = int(delay) + 3
    actions = rec.get("actions", ())
    if len(actions) <= fork_step:
        return False
    if any(int(a) != INSPECT_0 for a in actions[:fork_step]):
        return False
    expected_action = INSPECT_0 if (int(rec["order"]) ^ int(rec["goal"])) == 0 else INSPECT_1
    return int(actions[fork_step]) == expected_action


def paired_late_fork_transitions(
    canonical_records: Iterable[Mapping[str, Any]],
    shifted_records: Iterable[Mapping[str, Any]],
    *,
    delay: int,
) -> Dict[str, int]:
    """Compute paired late-fork transitions indexed by ``(policy, seed, order, goal, delay)``."""
    target_delay = int(delay)

    def _index(records: Iterable[Mapping[str, Any]], label: str) -> Dict[Tuple[str, int, int, int, int], Mapping[str, Any]]:
        indexed: Dict[Tuple[str, int, int, int, int], Mapping[str, Any]] = {}
        for rec in records:
            if rec.get("variant") != "late" or int(rec.get("delay", -1)) != target_delay:
                continue
            key = (
                str(rec["policy"]),
                int(rec["seed"]),
                int(rec["order"]),
                int(rec["goal"]),
                target_delay,
            )
            if key in indexed:
                raise ValueError(f"Duplicate {label} late record for key {key}")
            indexed[key] = rec
        return indexed

    canon_idx = _index(canonical_records, "canonical")
    shift_idx = _index(shifted_records, "shifted")

    canon_keys = set(canon_idx.keys())
    shift_keys = set(shift_idx.keys())
    if canon_keys != shift_keys:
        missing = sorted(canon_keys - shift_keys)
        extra = sorted(shift_keys - canon_keys)
        raise ValueError(
            f"Paired late record mismatch for delay={target_delay} "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )

    both_correct = 0
    both_wrong = 0
    lost = 0
    recovered = 0
    for key in sorted(canon_keys):
        c_ok = _is_late_fork_correct_record(canon_idx[key], delay=target_delay)
        s_ok = _is_late_fork_correct_record(shift_idx[key], delay=target_delay)
        if c_ok and s_ok:
            both_correct += 1
        elif c_ok and not s_ok:
            lost += 1
        elif not c_ok and s_ok:
            recovered += 1
        else:
            both_wrong += 1

    return {
        "total": len(canon_keys),
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "lost": lost,
        "recovered": recovered,
        "net_change": recovered - lost,
    }


def score_root(
    root: Path | str,
    *,
    seeds: Sequence[int] = TEST_SEEDS,
    policies: Sequence[str] = EXPECTED_POLICIES,
    threshold_by_delay: Mapping[int, int] = THRESHOLD_BY_DELAY,
    min_late_fork: int = MIN_LATE_FORK,
    max_shifted_late_loss: int = MAX_SHIFTED_LATE_LOSS,
) -> Dict[str, Any]:
    """Validate and score ``canonical`` and ``shifted`` episodes under ``root``."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Root directory does not exist: {root_path}")

    live_contract = _get_live_contract()
    contrast_score = _get_contrast_score()

    policy_list = sorted(str(p) for p in policies)
    seed_list = [int(s) for s in seeds]
    expected_policies = set(policy_list)

    cond_records: Dict[str, List[Dict[str, Any]]] = {}
    for cond in CONDITIONS:
        records = _load_jsonl(root_path / cond / "episodes.jsonl")
        actual_policies = {str(r["policy"]) for r in records}
        if actual_policies != expected_policies:
            missing = sorted(expected_policies - actual_policies)
            extra = sorted(actual_policies - expected_policies)
            raise ValueError(
                f"Policy set mismatch for condition={cond!r} "
                f"(missing={missing}, extra={extra})"
            )
        cond_records[cond] = records

    results: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    fork_correct: Dict[str, Dict[str, Dict[str, int]]] = {}
    for cond in CONDITIONS:
        records = cond_records[cond]
        score_d1 = live_contract.score(
            records,
            seeds=seed_list,
            policies=policy_list,
            threshold=int(threshold_by_delay[1]),
        )
        score_d3 = live_contract.score(
            records,
            seeds=seed_list,
            policies=policy_list,
            threshold=int(threshold_by_delay[3]),
        )
        merged: Dict[str, Dict[str, Dict[str, Any]]] = {}
        fork_by_policy: Dict[str, Dict[str, int]] = {}
        for policy in policy_list:
            merged[policy] = {
                "1": score_d1["results"][policy]["1"],
                "3": score_d3["results"][policy]["3"],
            }
            p_recs = [r for r in records if str(r["policy"]) == policy]
            fork_by_policy[policy] = {
                str(d): int(contrast_score.late_fork_correct(p_recs, delay=d))
                for d in DELAYS
            }
        results[cond] = merged
        fork_correct[cond] = fork_by_policy

    paired_transitions: Dict[str, Dict[str, Dict[str, int]]] = {}
    late_loss: Dict[str, Dict[str, int]] = {}
    checks: Dict[str, Dict[str, Dict[str, bool]]] = {}
    all_passed = True

    for policy in policy_list:
        paired_transitions[policy] = {}
        late_loss[policy] = {}
        checks[policy] = {}
        c_recs = [r for r in cond_records["canonical"] if str(r["policy"]) == policy]
        s_recs = [r for r in cond_records["shifted"] if str(r["policy"]) == policy]
        for delay in DELAYS:
            d_key = str(delay)
            trans = paired_late_fork_transitions(c_recs, s_recs, delay=delay)
            paired_transitions[policy][d_key] = trans

            c_early = results["canonical"][policy][d_key]["early"]
            c_late = results["canonical"][policy][d_key]["late"]
            c_never = results["canonical"][policy][d_key]["never"]
            s_early = results["shifted"][policy][d_key]["early"]
            s_late = results["shifted"][policy][d_key]["late"]
            s_never = results["shifted"][policy][d_key]["never"]

            loss = int(c_late["successes"]) - int(s_late["successes"])
            late_loss[policy][d_key] = loss

            c_fork = fork_correct["canonical"][policy][d_key]
            s_fork = fork_correct["shifted"][policy][d_key]

            cell_checks = {
                "canonical_early_ok": bool(c_early["passed"]),
                "canonical_late_ok": bool(c_late["passed"]),
                "canonical_never_ok": bool(c_never["passed"]),
                "shifted_early_ok": bool(s_early["passed"]),
                "shifted_late_ok": bool(s_late["passed"]),
                "shifted_never_ok": bool(s_never["passed"]),
                "canonical_fork_ok": c_fork >= int(min_late_fork),
                "shifted_fork_ok": s_fork >= int(min_late_fork),
                "shifted_late_loss_ok": loss <= int(max_shifted_late_loss),
            }
            cell_passed = all(cell_checks.values())
            cell_checks["passed"] = cell_passed
            checks[policy][d_key] = cell_checks
            if not cell_passed:
                all_passed = False

    return {
        "experiment_id": EXPERIMENT_ID,
        "root": str(root_path),
        "policies": policy_list,
        "seeds": len(seed_list),
        "thresholds": {str(k): int(v) for k, v in threshold_by_delay.items()},
        "min_late_fork": int(min_late_fork),
        "max_shifted_late_loss": int(max_shifted_late_loss),
        "results": results,
        "fork_correct": fork_correct,
        "paired_late_fork_transitions": paired_transitions,
        "shifted_late_loss": late_loss,
        "checks": checks,
        "passed": all_passed,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.shifted_score",
        description=f"{EXPERIMENT_ID} displaced start-marker evaluation and scoring.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score canonical and shifted episodes and print JSON.")
    p_score.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Root directory containing {canonical,shifted}/episodes.jsonl.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "score":
        report = score_root(args.root)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
