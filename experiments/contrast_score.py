"""J578-contrast-score: Authoritative scorer for fixed recurrent contrast evaluation.

Validates ``OUT/{arm}/episodes.jsonl`` for arms ``normal``, ``reverse``, ``erased``
using ``experiments.live_contract.score`` (called twice: threshold=29 for d1 and
threshold=26 for d3), enforces strict ``never`` and timeout vetoes, computes late
fork correctness over all 128 late episodes per policy/delay, checks gain thresholds
(>=15 groups above erased and reverse), and prints a JSON report.

CLI:
    python -m experiments.contrast_score --root OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J578-contrast-score"
ARMS: Tuple[str, ...] = ("normal", "reverse", "erased")
TEST_SEEDS: Tuple[int, ...] = tuple(range(576000, 576032))
DELAYS: Tuple[int, ...] = (1, 3)
THRESHOLD_BY_DELAY: Dict[int, int] = {1: 29, 3: 26}
MIN_GAIN: int = 15
MIN_NORMAL_FORK: int = 120
MAX_REVERSE_FORK: int = 8
FORK_TOTAL: int = 128


def _get_live_contract() -> Any:
    """Lazy import of ``experiments.live_contract``."""
    from experiments import live_contract

    return live_contract


def _get_actions() -> Tuple[int, int]:
    """Lazy import of ``INSPECT_0`` and ``INSPECT_1``."""
    from experiments.branch_env import INSPECT_0, INSPECT_1

    return INSPECT_0, INSPECT_1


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


def late_fork_correct(records: Iterable[Mapping[str, Any]], *, delay: int) -> int:
    """Count late episodes with full ``INSPECT_0`` prefix and correct fork action.

    For a late episode at ``delay``, the fork decision occurs at zero-based step
    ``fork_step = delay + 3``. It is counted as correct iff:
      - ``len(actions) > fork_step``
      - ``actions[:fork_step] == [INSPECT_0] * fork_step``
      - ``actions[fork_step] == INSPECT_(order ^ goal)``
    """
    inspect_0, inspect_1 = _get_actions()
    fork_step = int(delay) + 3
    correct = 0
    for rec in records:
        if rec.get("variant") != "late" or int(rec.get("delay", -1)) != int(delay):
            continue
        actions = rec.get("actions", ())
        if len(actions) <= fork_step:
            continue
        if any(int(a) != inspect_0 for a in actions[:fork_step]):
            continue
        expected_action = inspect_0 if (int(rec["order"]) ^ int(rec["goal"])) == 0 else inspect_1
        if int(actions[fork_step]) == expected_action:
            correct += 1
    return correct


def score_root(
    root: Path | str,
    *,
    seeds: Sequence[int] = TEST_SEEDS,
    policies: Optional[Sequence[str]] = None,
    arms: Sequence[str] = ARMS,
    threshold_by_delay: Mapping[int, int] = THRESHOLD_BY_DELAY,
    min_gain: int = MIN_GAIN,
    min_normal_fork: int = MIN_NORMAL_FORK,
    max_reverse_fork: int = MAX_REVERSE_FORK,
) -> Dict[str, Any]:
    """Validate and score all arms under ``root`` and return the gate decision."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Root directory does not exist: {root_path}")

    live_contract = _get_live_contract()

    arm_records: Dict[str, List[Dict[str, Any]]] = {}
    for arm in arms:
        arm_records[arm] = _load_jsonl(root_path / arm / "episodes.jsonl")

    if policies is None:
        from experiments.contrast_live import EXPECTED_POLICIES

        policy_list = list(EXPECTED_POLICIES)
    else:
        policy_list = sorted(str(p) for p in policies)

    # Ensure every arm has the exact same policy set before scoring.
    expected_policies = set(policy_list)
    for arm in arms:
        actual = {str(r["policy"]) for r in arm_records[arm]}
        if actual != expected_policies:
            missing = sorted(expected_policies - actual)
            extra = sorted(actual - expected_policies)
            raise ValueError(
                f"Policy set mismatch for arm={arm!r} (missing={missing}, extra={extra})"
            )

    arm_scores: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    fork_correct: Dict[str, Dict[str, Dict[str, int]]] = {}
    normal_passed_by_delay: Dict[str, bool] = {}

    for arm in arms:
        records = arm_records[arm]
        # Call live_contract.score twice: once for d1 (threshold=29), once for d3 (threshold=26).
        score_d1 = live_contract.score(
            records,
            seeds=seeds,
            policies=policy_list,
            threshold=int(threshold_by_delay[1]),
        )
        score_d3 = live_contract.score(
            records,
            seeds=seeds,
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
                str(d): late_fork_correct(p_recs, delay=d) for d in DELAYS
            }
        arm_scores[arm] = merged
        fork_correct[arm] = fork_by_policy

        if arm == "normal":
            normal_passed_by_delay = {
                "1": bool(score_d1["passed_by_delay"]["1"]),
                "3": bool(score_d3["passed_by_delay"]["3"]),
            }

    # Evaluate per-policy, per-delay gates.
    gains: Dict[str, Dict[str, Dict[str, int]]] = {}
    checks_by_policy: Dict[str, Dict[str, Dict[str, bool]]] = {}
    downstream_failures: List[Dict[str, Any]] = []
    all_passed = True

    for policy in policy_list:
        gains[policy] = {}
        checks_by_policy[policy] = {}
        for delay in DELAYS:
            d_key = str(delay)
            norm_early = arm_scores["normal"][policy][d_key]["early"]
            norm_late = arm_scores["normal"][policy][d_key]["late"]
            norm_never = arm_scores["normal"][policy][d_key]["never"]
            erased_late = arm_scores["erased"][policy][d_key]["late"]
            reverse_late = arm_scores["reverse"][policy][d_key]["late"]

            gain_erased = int(norm_late["successes"]) - int(erased_late["successes"])
            gain_reverse = int(norm_late["successes"]) - int(reverse_late["successes"])
            gains[policy][d_key] = {
                "vs_erased": gain_erased,
                "vs_reverse": gain_reverse,
            }

            nf = fork_correct["normal"][policy][d_key]
            rf = fork_correct["reverse"][policy][d_key]

            normal_early_ok = bool(norm_early["passed"])
            normal_late_ok = bool(norm_late["passed"])
            normal_never_ok = bool(norm_never["passed"])
            gain_erased_ok = gain_erased >= min_gain
            gain_reverse_ok = gain_reverse >= min_gain
            normal_fork_ok = nf >= min_normal_fork
            reverse_fork_ok = rf <= max_reverse_fork

            cell_passed = (
                normal_early_ok
                and normal_late_ok
                and normal_never_ok
                and gain_erased_ok
                and gain_reverse_ok
                and normal_fork_ok
                and reverse_fork_ok
            )
            if not cell_passed:
                all_passed = False

            checks_by_policy[policy][d_key] = {
                "normal_early_ok": normal_early_ok,
                "normal_late_ok": normal_late_ok,
                "normal_never_ok": normal_never_ok,
                "gain_erased_ok": gain_erased_ok,
                "gain_reverse_ok": gain_reverse_ok,
                "normal_fork_ok": normal_fork_ok,
                "reverse_fork_ok": reverse_fork_ok,
                "passed": cell_passed,
            }

            if normal_fork_ok and reverse_fork_ok and not normal_late_ok:
                downstream_failures.append(
                    {
                        "policy": policy,
                        "delay": delay,
                        "normal_fork": nf,
                        "reverse_fork": rf,
                        "late_successes": int(norm_late["successes"]),
                        "late_unsupported": int(norm_late["unsupported"]),
                        "late_timeouts": int(norm_late["timeouts"]),
                    }
                )

    return {
        "experiment_id": EXPERIMENT_ID,
        "root": str(root_path),
        "policies": policy_list,
        "seeds": len(seeds),
        "thresholds": {str(k): int(v) for k, v in threshold_by_delay.items()},
        "normal_passed_by_delay": normal_passed_by_delay,
        "results": arm_scores,
        "fork_correct": fork_correct,
        "gains": gains,
        "checks": checks_by_policy,
        "downstream_failures": downstream_failures,
        "passed": all_passed,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.contrast_score",
        description=f"{EXPERIMENT_ID} fixed recurrent contrast scorer.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Root directory containing normal/, reverse/, erased/ episodes.jsonl.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    report = score_root(args.root)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
