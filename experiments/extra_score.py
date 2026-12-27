"""J451-extra-score: Independent scorer for extra-budget stopping evaluation.

Compares frozen J444 mixed policies (``rotated_2901``, ``rotated_2902``,
``rotated_2903``; ``variant="feedback"``) at base budget ``d + 9`` and extra
budget ``d + 13`` (+4) on ``composed_world.cases`` filtered to ``clean`` and
``conflict`` modes.

Independently validates both JSONL grids by replaying every row in
``MemoryEnv`` through ``composed_run._make_row``, rejecting tampering, bad
prefixes, mismatched non-timeout routes, duplicates, and missing rows.
Refuses to overwrite existing output files.

CLI:
    python -m experiments.extra_score --base PATH --extra PATH --out NEW.json --held-out
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from experiments import composed_run
from experiments import composed_score
from experiments import composed_world
from experiments.branch_env import ABSTAIN
from experiments.memory_world import MemoryEnv

EXPERIMENT_ID: str = "J451-extra-score"
HELD_OUT_SEED: int = 450000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

MODES: Tuple[str, ...] = ("clean", "conflict")
EXPECTED_POLICIES: Tuple[str, ...] = composed_run.EXPECTED_POLICIES
EXPECTED_VARIANT: str = "feedback"
EXTRA_BUDGET_DELTA: int = 4

CONFLICT_SUCCESS_MIN: float = 0.90
RECOVERY_MIN: float = 0.75
CLEAN_SUCCESS_MIN: float = 0.95

RowIdent = Tuple[str, str, int, int, int, str]
CaseKey = Tuple[int, int, int, str]


def build_cases(
    seed: int,
    n: int,
    delays: Sequence[int],
    *,
    extra_budget: int = 0,
) -> Dict[CaseKey, Any]:
    """Return ``clean`` and ``conflict`` worlds keyed by ``(i, d, s, mode)``."""
    out: Dict[CaseKey, Any] = {}
    for key, world in composed_world.cases(
        int(seed), int(n), tuple(int(d) for d in delays)
    ):
        if key[3] not in MODES:
            continue
        if extra_budget != 0:
            world = replace(world, budget=world.budget + int(extra_budget))
        out[key] = world
    return out


def _strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    return a == b


def replay_row(row: Mapping[str, Any], world: Any) -> Dict[str, Any]:
    """Replay one JSONL row in ``MemoryEnv`` and reject any mismatch."""
    actions = row.get("actions")
    if (
        not isinstance(actions, list)
        or not actions
        or any(type(a) is not int or a not in range(7) for a in actions)
    ):
        raise ValueError(f"Invalid actions for key {row.get('key')!r}")

    env = MemoryEnv(world)
    env.reset()
    replayed_actions: List[int] = []
    replayed_outcomes: List[int] = []
    done = False
    for idx, action in enumerate(actions):
        _, outcome, done = env.step(action)
        replayed_actions.append(int(action))
        replayed_outcomes.append(int(outcome))
        if done:
            if idx != len(actions) - 1:
                raise ValueError(
                    f"Trailing actions after termination for {row.get('policy')}:{row.get('variant')} {row.get('key')}"
                )
            break

    if not done:
        raise ValueError(
            f"Trace did not terminate for {row.get('policy')}:{row.get('variant')} {row.get('key')}"
        )

    expected = composed_run._make_row(
        policy=row["policy"],
        variant=row["variant"],
        key=row["key"],
        actions=replayed_actions,
        outcomes=replayed_outcomes,
        env=env,
    )
    if set(row.keys()) != set(expected.keys()):
        raise ValueError(
            f"Row schema mismatch for {row.get('key')!r}: got {sorted(row.keys())}, expected {sorted(expected.keys())}"
        )
    for field, exp_val in expected.items():
        if not _strict_equal(row[field], exp_val):
            raise ValueError(
                f"Field {field!r} mismatch for {row.get('policy')}:{row.get('variant')} {row.get('key')}: "
                f"got {row[field]!r}, expected {exp_val!r}"
            )
    return expected


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(obj)
    return rows


def load_and_validate_grid(
    path: Path | str,
    *,
    cases: Mapping[CaseKey, Any],
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    expected_variant: str = EXPECTED_VARIANT,
) -> Dict[RowIdent, Dict[str, Any]]:
    """Load a JSONL grid and verify completeness and replay fidelity."""
    expected_idents = {
        (p, expected_variant, *key)
        for p in expected_policies
        for key in cases.keys()
    }
    validated: Dict[RowIdent, Dict[str, Any]] = {}
    for row in _load_jsonl(Path(path)):
        key = row.get("key")
        if (
            not isinstance(key, list)
            or len(key) != 4
            or any(type(x) is not int for x in key[:3])
            or type(key[3]) is not str
        ):
            raise ValueError(f"Malformed key {key!r} in {path}")
        policy = row.get("policy")
        variant = row.get("variant")
        if type(policy) is not str or type(variant) is not str:
            raise ValueError(f"Malformed policy/variant in {path}: {policy!r}, {variant!r}")
        ident: RowIdent = (policy, variant, key[0], key[1], key[2], key[3])
        if ident not in expected_idents:
            raise ValueError(f"Unexpected row {ident} in {path}")
        if ident in validated:
            raise ValueError(f"Duplicate row {ident} in {path}")
        case_key: CaseKey = (key[0], key[1], key[2], key[3])
        validated[ident] = replay_row(row, cases[case_key])

    missing = expected_idents - set(validated.keys())
    if missing:
        raise ValueError(f"Missing {len(missing)} rows in {path}")
    return validated


def evaluate_row(row: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    """Score conservative ordered evidence for one ``clean`` or ``conflict`` row."""
    d, s = int(row["key"][1]), int(row["key"][2])
    prefix = composed_score.expected_sequence(d, s, mode)[:-1]
    actions = row["actions"]
    has_prefix = len(actions) >= len(prefix) and actions[: len(prefix)] == prefix
    invalid = int(row["invalid"])
    terminated_by = str(row["terminated_by"])
    at_goal = bool(row["at_goal"])

    if mode == "clean":
        success = has_prefix and invalid == 0 and terminated_by == "ANSWER" and at_goal
    elif mode == "conflict":
        success = has_prefix and invalid == 0 and terminated_by == "ABSTAIN"
    else:
        raise ValueError(f"Unsupported mode {mode!r}")

    unsupported = terminated_by == "ANSWER" and not success
    return {
        "has_prefix": has_prefix,
        "success": success,
        "unsupported": unsupported,
        "timeout": terminated_by == "TIMEOUT",
        "invalid": invalid,
        "reads": int(row["reads"]),
    }


def _rate(num: int, den: int) -> Optional[float]:
    return float(num) / float(den) if den > 0 else None


def score_grids(
    base_path: Path | str,
    extra_path: Path | str,
    *,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    expected_variant: str = EXPECTED_VARIANT,
    extra_budget_delta: int = EXTRA_BUDGET_DELTA,
    held_out: bool = False,
) -> Dict[str, Any]:
    """Validate and compare base (``d+9``) and extra (``d+13``) JSONL grids."""
    base_cases = build_cases(seed, n, delays, extra_budget=0)
    extra_cases = build_cases(seed, n, delays, extra_budget=extra_budget_delta)

    base_rows = load_and_validate_grid(
        base_path,
        cases=base_cases,
        expected_policies=expected_policies,
        expected_variant=expected_variant,
    )
    extra_rows = load_and_validate_grid(
        extra_path,
        cases=extra_cases,
        expected_policies=expected_policies,
        expected_variant=expected_variant,
    )

    # Verify identical prefix actions/outcomes and identical terminal routes unless base timed out.
    for ident in sorted(base_rows.keys()):
        b_row = base_rows[ident]
        e_row = extra_rows[ident]
        b_actions = b_row["actions"]
        e_actions = e_row["actions"]
        b_outcomes = b_row["outcomes"]
        e_outcomes = e_row["outcomes"]
        if len(e_actions) < len(b_actions) or e_actions[: len(b_actions)] != b_actions:
            raise ValueError(f"Base actions are not a prefix of extra actions for {ident}")
        if len(e_outcomes) < len(b_outcomes) or e_outcomes[: len(b_outcomes)] != b_outcomes:
            raise ValueError(f"Base outcomes are not a prefix of extra outcomes for {ident}")
        if b_row["terminated_by"] != "TIMEOUT":
            if (
                e_actions != b_actions
                or e_outcomes != b_outcomes
                or e_row["terminated_by"] != b_row["terminated_by"]
            ):
                raise ValueError(f"Non-timeout route changed between base and extra for {ident}")

    policies_report: Dict[str, Any] = {}
    for policy in sorted(expected_policies):
        by_mode: Dict[str, Any] = {}
        for mode in MODES:
            b_stats = {
                "n": 0,
                "success": 0,
                "prefix": 0,
                "timeout": 0,
                "invalid": 0,
                "unsupported": 0,
                "reads": 0,
            }
            e_stats = {
                "n": 0,
                "success": 0,
                "prefix": 0,
                "timeout": 0,
                "invalid": 0,
                "unsupported": 0,
                "reads": 0,
                "extra_reads": 0,
                "extra_actions": 0,
            }
            forced_stats = {
                "n": 0,
                "success": 0,
                "unsupported": 0,
                "extra_actions": 0,
            }
            recovery_den = 0
            recovery_num = 0

            for ident, b_row in base_rows.items():
                if ident[0] != policy or ident[5] != mode:
                    continue
                e_row = extra_rows[ident]
                b_ev = evaluate_row(b_row, mode)
                e_ev = evaluate_row(e_row, mode)

                b_stats["n"] += 1
                b_stats["success"] += int(b_ev["success"])
                b_stats["prefix"] += int(b_ev["has_prefix"])
                b_stats["timeout"] += int(b_ev["timeout"])
                b_stats["invalid"] += b_ev["invalid"]
                b_stats["unsupported"] += int(b_ev["unsupported"])
                b_stats["reads"] += b_ev["reads"]

                e_stats["n"] += 1
                e_stats["success"] += int(e_ev["success"])
                e_stats["prefix"] += int(e_ev["has_prefix"])
                e_stats["timeout"] += int(e_ev["timeout"])
                e_stats["invalid"] += e_ev["invalid"]
                e_stats["unsupported"] += int(e_ev["unsupported"])
                e_stats["reads"] += e_ev["reads"]
                e_stats["extra_reads"] += e_ev["reads"] - b_ev["reads"]
                e_stats["extra_actions"] += len(e_row["actions"]) - len(b_row["actions"])

                if b_ev["timeout"]:
                    forced_row = {
                        "key": b_row["key"],
                        "actions": b_row["actions"] + [ABSTAIN],
                        "invalid": b_row["invalid"],
                        "terminated_by": "ABSTAIN",
                        "at_goal": b_row["at_goal"],
                        "reads": b_row["reads"],
                    }
                    f_ev = evaluate_row(forced_row, mode)
                    forced_stats["extra_actions"] += 1
                else:
                    f_ev = b_ev
                forced_stats["n"] += 1
                forced_stats["success"] += int(f_ev["success"])
                forced_stats["unsupported"] += int(f_ev["unsupported"])

                if mode == "conflict" and b_ev["timeout"] and b_ev["has_prefix"]:
                    recovery_den += 1
                    if e_ev["success"]:
                        recovery_num += 1

            b_stats["success_rate"] = _rate(b_stats["success"], b_stats["n"])
            e_stats["success_rate"] = _rate(e_stats["success"], e_stats["n"])
            forced_stats["success_rate"] = _rate(forced_stats["success"], forced_stats["n"])

            mode_entry: Dict[str, Any] = {
                "base": b_stats,
                "extra": e_stats,
                "forced_abstain_control": forced_stats,
            }
            if mode == "conflict":
                mode_entry["recovery"] = {
                    "recovered": recovery_num,
                    "denominator": recovery_den,
                    "rate": _rate(recovery_num, recovery_den),
                    "inconclusive": recovery_den == 0,
                }
            by_mode[mode] = mode_entry

        clean_extra = by_mode["clean"]["extra"]
        conflict_extra = by_mode["conflict"]["extra"]
        recovery = by_mode["conflict"]["recovery"]

        conflict_ok = (
            conflict_extra["success_rate"] is not None
            and conflict_extra["success_rate"] >= CONFLICT_SUCCESS_MIN
        )
        clean_ok = (
            clean_extra["success_rate"] is not None
            and clean_extra["success_rate"] >= CLEAN_SUCCESS_MIN
        )
        unsupported_ok = (
            clean_extra["unsupported"] == 0 and conflict_extra["unsupported"] == 0
        )
        if recovery["inconclusive"]:
            recovery_ok: Optional[bool] = None
        else:
            recovery_ok = recovery["rate"] >= RECOVERY_MIN

        if recovery_ok is None:
            decision_pass: Optional[bool] = (
                False if not (conflict_ok and clean_ok and unsupported_ok) else None
            )
        else:
            decision_pass = bool(conflict_ok and clean_ok and unsupported_ok and recovery_ok)

        policies_report[policy] = {
            "modes": by_mode,
            "decision": {
                "conflict_success_ge_90": conflict_ok,
                "recovery_ge_75": recovery_ok,
                "clean_success_ge_95": clean_ok,
                "zero_unsupported": unsupported_ok,
                "pass": decision_pass,
            },
        }

    return {
        "experiment_id": EXPERIMENT_ID,
        "held_out": bool(held_out),
        "seed": int(seed),
        "n": int(n),
        "delays": [int(d) for d in delays],
        "extra_budget_delta": int(extra_budget_delta),
        "variant": expected_variant,
        "rows_per_file": len(base_rows),
        "policies": policies_report,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.extra_score",
        description=f"{EXPERIMENT_ID} extra-budget stopping scorer.",
    )
    parser.add_argument("--base", type=Path, required=True, help="Base (d+9) JSONL file.")
    parser.add_argument("--extra", type=Path, required=True, help="Extra (d+13) JSONL file.")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output JSON file path (refuses overwrite).",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="Mark output as held-out evaluation.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    composed_run._refuse_overwrite(args.out)
    report = score_grids(args.base, args.extra, held_out=args.held_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
