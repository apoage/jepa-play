#!/usr/bin/env python3
"""J350-probe-score: Standalone stdlib verifier and scorer for J348/J349 probe pairs.

Run as a script:
    python3 experiments/probe_score.py OUT
Or as a module:
    python3 -m experiments.probe_score OUT

No neural imports (stdlib only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

EXPERIMENT_ID: str = "J350-probe-score"

DEFAULT_SEEDS: Tuple[int, ...] = tuple(348000 + 2 * i for i in range(128))
FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
OBSERVED_POLICIES: Tuple[str, ...] = tuple(f"observed-{s}" for s in FIT_SEEDS)
SHUFFLED_POLICIES: Tuple[str, ...] = tuple(f"shuffled-{s}" for s in FIT_SEEDS)
RESET_POLICIES: Tuple[str, ...] = tuple(f"reset-{s}" for s in FIT_SEEDS)
BASELINE_POLICIES: Tuple[str, ...] = ("script", "repeat")
EXPECTED_POLICIES: Tuple[str, ...] = (
    OBSERVED_POLICIES + SHUFFLED_POLICIES + RESET_POLICIES + BASELINE_POLICIES
)
EXPECTED_FINGERPRINT_KEYS: Tuple[str, ...] = OBSERVED_POLICIES + SHUFFLED_POLICIES

INSPECT_0: int = 1
INSPECT_1: int = 2
ALLOWED_ACTIONS: Tuple[int, ...] = tuple(range(7))
BITS: Tuple[int, int] = (0, 1)
CASES_PER_GROUP: int = 16

TRACE_KEYS: frozenset[str] = frozenset(
    {
        "policy",
        "seed",
        "order1",
        "goal1",
        "order2",
        "goal2",
        "actions",
        "packets",
        "margins",
    }
)
META_KEYS: frozenset[str] = frozenset(
    {
        "fingerprints_before",
        "fingerprints_after",
        "seeds",
        "policies",
        "total_traces",
    }
)

GATE_MIN_GROUPS: int = 116
GATE_MIN_SIDE_RATE: float = 0.90
GATE_MIN_MARGIN_GROUPS: int = 26


class VerificationError(ValueError):
    """Raised when traces.jsonl or meta.json violates the J350 contract."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def expected_packet(order: int, goal: int, action: int) -> int:
    """Reconstruct packet bit from parity rule: winning side = order ^ goal."""
    winning_side = order ^ goal
    if action == INSPECT_0:
        return 1 if winning_side == 0 else 0
    if action == INSPECT_1:
        return 1 if winning_side == 1 else 0
    return 0


def expected_action(order: int, goal: int) -> int:
    """Winning probe action for a stage: 1 if (order ^ goal) == 0 else 2."""
    return INSPECT_0 + (order ^ goal)


def _validate_meta(
    meta: Any,
    expected_seeds: Optional[Sequence[int]],
    expected_policies: Sequence[str],
    expected_fp_keys: Sequence[str],
) -> Tuple[List[int], List[str]]:
    if not isinstance(meta, dict):
        raise VerificationError("meta.json must be a JSON object")
    keys = set(meta.keys())
    if keys != META_KEYS:
        missing = sorted(META_KEYS - keys)
        extra = sorted(keys - META_KEYS)
        raise VerificationError(
            f"meta.json keys mismatch: missing={missing}, extra={extra}"
        )

    for fp_name in ("fingerprints_before", "fingerprints_after"):
        fp = meta[fp_name]
        if not isinstance(fp, dict):
            raise VerificationError(f"{fp_name} must be a dict")
        if set(fp.keys()) != set(expected_fp_keys):
            missing = sorted(set(expected_fp_keys) - set(fp.keys()))
            extra = sorted(set(fp.keys()) - set(expected_fp_keys))
            raise VerificationError(
                f"{fp_name} keys mismatch: missing={missing}, extra={extra}"
            )
        for k, v in fp.items():
            if not isinstance(v, str) or not v.strip():
                raise VerificationError(
                    f"{fp_name}[{k!r}] must be a non-empty string"
                )

    if meta["fingerprints_before"] != meta["fingerprints_after"]:
        raise VerificationError(
            "fingerprints_before and fingerprints_after do not match"
        )

    seeds = meta["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise VerificationError("meta.json 'seeds' must be a non-empty list")
    for s in seeds:
        if not _is_strict_int(s) or s < 0:
            raise VerificationError(f"Invalid seed in meta.json: {s!r}")
    if len(set(seeds)) != len(seeds):
        raise VerificationError("Duplicate seeds in meta.json")
    if expected_seeds is not None and list(seeds) != list(expected_seeds):
        raise VerificationError(
            f"meta.json seeds do not match expected seeds "
            f"(got {len(seeds)}, expected {len(expected_seeds)})"
        )

    policies = meta["policies"]
    if not isinstance(policies, list) or not policies:
        raise VerificationError("meta.json 'policies' must be a non-empty list")
    for p in policies:
        if not isinstance(p, str):
            raise VerificationError(f"Invalid policy in meta.json: {p!r}")
    if len(set(policies)) != len(policies):
        raise VerificationError("Duplicate policies in meta.json")
    if set(policies) != set(expected_policies):
        missing = sorted(set(expected_policies) - set(policies))
        extra = sorted(set(policies) - set(expected_policies))
        raise VerificationError(
            f"meta.json policies mismatch: missing={missing}, extra={extra}"
        )

    total_traces = meta["total_traces"]
    expected_total = len(seeds) * CASES_PER_GROUP * len(policies)
    if not _is_strict_int(total_traces) or total_traces != expected_total:
        raise VerificationError(
            f"meta.json total_traces={total_traces!r} != expected {expected_total}"
        )

    return list(seeds), list(policies)


def _validate_and_load_traces(
    traces_path: Path,
    seeds: Sequence[int],
    policies: Sequence[str],
) -> List[Dict[str, Any]]:
    seed_set: Set[int] = set(seeds)
    policy_set: Set[str] = set(policies)
    seen_keys: Set[Tuple[str, int, int, int, int, int]] = set()
    records: List[Dict[str, Any]] = []

    with traces_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise VerificationError(
                    f"traces.jsonl line {line_no}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(rec, dict):
                raise VerificationError(
                    f"traces.jsonl line {line_no}: record must be a JSON object"
                )
            if set(rec.keys()) != TRACE_KEYS:
                missing = sorted(TRACE_KEYS - set(rec.keys()))
                extra = sorted(set(rec.keys()) - TRACE_KEYS)
                raise VerificationError(
                    f"traces.jsonl line {line_no}: keys mismatch "
                    f"missing={missing}, extra={extra}"
                )

            policy = rec["policy"]
            if not isinstance(policy, str) or policy not in policy_set:
                raise VerificationError(
                    f"traces.jsonl line {line_no}: unknown policy {policy!r}"
                )

            seed = rec["seed"]
            if not _is_strict_int(seed) or seed not in seed_set:
                raise VerificationError(
                    f"traces.jsonl line {line_no}: unexpected seed {seed!r}"
                )

            bits: List[int] = []
            for bit_name in ("order1", "goal1", "order2", "goal2"):
                b = rec[bit_name]
                if not _is_strict_int(b) or b not in BITS:
                    raise VerificationError(
                        f"traces.jsonl line {line_no}: {bit_name} must be 0 or 1, got {b!r}"
                    )
                bits.append(b)
            order1, goal1, order2, goal2 = bits

            case_key = (policy, seed, order1, goal1, order2, goal2)
            if case_key in seen_keys:
                raise VerificationError(
                    f"traces.jsonl line {line_no}: duplicate record {case_key}"
                )
            seen_keys.add(case_key)

            actions = rec["actions"]
            packets = rec["packets"]
            margins = rec["margins"]

            if not isinstance(actions, list) or len(actions) not in (1, 2):
                raise VerificationError(
                    f"traces.jsonl line {line_no}: actions must be list of len 1 or 2"
                )
            for a in actions:
                if not _is_strict_int(a) or a not in ALLOWED_ACTIONS:
                    raise VerificationError(
                        f"traces.jsonl line {line_no}: invalid action {a!r}"
                    )

            if not isinstance(packets, list) or len(packets) != len(actions):
                raise VerificationError(
                    f"traces.jsonl line {line_no}: packets must match actions length"
                )
            for p in packets:
                if not _is_strict_int(p) or p not in BITS:
                    raise VerificationError(
                        f"traces.jsonl line {line_no}: invalid packet {p!r}"
                    )

            # Parity reconstruction
            p0 = expected_packet(order1, goal1, actions[0])
            if packets[0] != p0:
                raise VerificationError(
                    f"traces.jsonl line {line_no}: packet[0]={packets[0]} != expected {p0}"
                )

            # Termination rule: length 1 iff first miss else 2
            if p0 == 0 and len(actions) != 1:
                raise VerificationError(
                    f"traces.jsonl line {line_no}: first miss must terminate at length 1"
                )
            if p0 == 1 and len(actions) != 2:
                raise VerificationError(
                    f"traces.jsonl line {line_no}: first hit must continue to length 2"
                )

            if len(actions) == 2:
                p1 = expected_packet(order2, goal2, actions[1])
                if packets[1] != p1:
                    raise VerificationError(
                        f"traces.jsonl line {line_no}: packet[1]={packets[1]} != expected {p1}"
                    )

            # Margins rule
            if policy in BASELINE_POLICIES:
                if margins is not None:
                    raise VerificationError(
                        f"traces.jsonl line {line_no}: script/repeat margins must be null"
                    )
            else:
                if not isinstance(margins, list) or len(margins) != len(actions):
                    raise VerificationError(
                        f"traces.jsonl line {line_no}: margins must be list matching actions length"
                    )
                for m in margins:
                    if not _is_finite_number(m):
                        raise VerificationError(
                            f"traces.jsonl line {line_no}: margin must be finite number, got {m!r}"
                        )

            records.append(rec)

    expected_total = len(seeds) * CASES_PER_GROUP * len(policies)
    if len(records) != expected_total:
        raise VerificationError(
            f"traces.jsonl coverage mismatch: got {len(records)}, expected {expected_total}"
        )

    return records


def _check_behavioral_invariants(
    records: Sequence[Dict[str, Any]],
    fit_seeds: Sequence[int] = FIT_SEEDS,
) -> None:
    by_key: Dict[Tuple[str, int, int, int, int, int], Dict[str, Any]] = {}
    first_actions_by_prefix: Dict[Tuple[str, int, int, int], Set[int]] = {}
    reset_second_by_suffix: Dict[Tuple[str, int, int, int], Set[int]] = {}

    for rec in records:
        p = rec["policy"]
        s = rec["seed"]
        o1, g1, o2, g2 = rec["order1"], rec["goal1"], rec["order2"], rec["goal2"]
        actions = rec["actions"]
        packets = rec["packets"]
        by_key[(p, s, o1, g1, o2, g2)] = rec

        # Equal first actions under hidden second changes
        prefix_key = (p, s, o1, g1)
        first_actions_by_prefix.setdefault(prefix_key, set()).add(actions[0])

        # Script behavior
        if p == "script":
            exp1 = expected_action(o1, g1)
            exp2 = expected_action(o2, g2)
            if actions != [exp1, exp2] or packets != [1, 1]:
                raise VerificationError(
                    f"script violation for seed={s} ({o1},{g1},{o2},{g2}): "
                    f"actions={actions}, packets={packets}"
                )

        # Repeat behavior
        if p == "repeat":
            exp1 = expected_action(o1, g1)
            if actions != [exp1, exp1] or packets[0] != 1:
                raise VerificationError(
                    f"repeat violation for seed={s} ({o1},{g1},{o2},{g2}): "
                    f"actions={actions}, packets={packets}"
                )

        # Reset second choices independent of first factors among survivors
        if p.startswith("reset-") and len(actions) == 2:
            suffix_key = (p, s, o2, g2)
            reset_second_by_suffix.setdefault(suffix_key, set()).add(actions[1])

    for prefix_key, acts in first_actions_by_prefix.items():
        if len(acts) != 1:
            raise VerificationError(
                f"First action depends on hidden second factors for {prefix_key}: {sorted(acts)}"
            )

    for suffix_key, acts in reset_second_by_suffix.items():
        if len(acts) != 1:
            raise VerificationError(
                f"Reset second action depends on first factors among survivors for {suffix_key}: {sorted(acts)}"
            )

    # Reset first action must equal observed first action
    for fs in fit_seeds:
        obs_p = f"observed-{fs}"
        rst_p = f"reset-{fs}"
        for (p, s, o1, g1, o2, g2), rec in by_key.items():
            if p != obs_p:
                continue
            rst_rec = by_key.get((rst_p, s, o1, g1, o2, g2))
            if rst_rec is None:
                continue
            if rst_rec["actions"][0] != rec["actions"][0]:
                raise VerificationError(
                    f"Reset first action mismatch for fit={fs}, seed={s} "
                    f"({o1},{g1},{o2},{g2}): reset={rst_rec['actions'][0]}, "
                    f"observed={rec['actions'][0]}"
                )


def _compute_policy_metrics(
    policy: str,
    records: Sequence[Dict[str, Any]],
    num_groups: int,
) -> Dict[str, Any]:
    group_ok: Dict[int, int] = {}
    same_side_total = 0
    same_side_ok = 0
    changed_side_total = 0
    changed_side_ok = 0
    first_ok = 0
    second_ok = 0
    second_cond_total = 0
    second_cond_ok = 0
    second_wrong_repeating_first = 0
    repeat_count = 0
    changed_count = 0
    invalid_actions = 0
    non_probe_actions = 0
    total_calls = 0
    total_cases = len(records)

    for rec in records:
        s = rec["seed"]
        o1, g1, o2, g2 = rec["order1"], rec["goal1"], rec["order2"], rec["goal2"]
        actions = rec["actions"]
        packets = rec["packets"]
        total_calls += len(actions)

        for a in actions:
            if a not in ALLOWED_ACTIONS:
                invalid_actions += 1
            if a not in (INSPECT_0, INSPECT_1):
                non_probe_actions += 1

        side1 = o1 ^ g1
        side2 = o2 ^ g2
        is_same = side1 == side2
        both_ok = len(packets) == 2 and packets[0] == 1 and packets[1] == 1

        if both_ok:
            group_ok[s] = group_ok.get(s, 0) + 1

        if is_same:
            same_side_total += 1
            if both_ok:
                same_side_ok += 1
        else:
            changed_side_total += 1
            if both_ok:
                changed_side_ok += 1

        if packets[0] == 1:
            first_ok += 1
            second_cond_total += 1
            if actions[1] == actions[0]:
                repeat_count += 1
            else:
                changed_count += 1
            if packets[1] == 1:
                second_ok += 1
                second_cond_ok += 1
            elif actions[1] == actions[0]:
                second_wrong_repeating_first += 1

    groups_passed = sum(1 for v in group_ok.values() if v == CASES_PER_GROUP)

    return {
        "policy": policy,
        "groups_passed": groups_passed,
        "groups_total": num_groups,
        "total_cases": total_cases,
        "same_side_successes": same_side_ok,
        "same_side_total": same_side_total,
        "same_side_rate": same_side_ok / same_side_total if same_side_total else 0.0,
        "changed_side_successes": changed_side_ok,
        "changed_side_total": changed_side_total,
        "changed_side_rate": (
            changed_side_ok / changed_side_total if changed_side_total else 0.0
        ),
        "first_successes": first_ok,
        "first_total": total_cases,
        "first_rate": first_ok / total_cases if total_cases else 0.0,
        "second_successes": second_ok,
        "second_total": total_cases,
        "second_rate": second_ok / total_cases if total_cases else 0.0,
        "second_conditional_successes": second_cond_ok,
        "second_conditional_total": second_cond_total,
        "second_conditional_rate": (
            second_cond_ok / second_cond_total if second_cond_total else 0.0
        ),
        "second_wrong_repeating_first": second_wrong_repeating_first,
        "repeat_count": repeat_count,
        "changed_count": changed_count,
        "invalid_actions": invalid_actions,
        "non_probe_actions": non_probe_actions,
        "total_calls": total_calls,
    }


def score_dir(
    out_dir: str | Path,
    *,
    seeds: Optional[Sequence[int]] = DEFAULT_SEEDS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    min_groups: int = GATE_MIN_GROUPS,
    min_side_rate: float = GATE_MIN_SIDE_RATE,
    min_margin_groups: int = GATE_MIN_MARGIN_GROUPS,
) -> Dict[str, Any]:
    """Verify and score an OUT directory containing meta.json and traces.jsonl."""
    if not len(fit_seeds) or len(set(fit_seeds)) != len(fit_seeds):
        raise VerificationError("fit_seeds must be nonempty and unique")
    out_path = Path(out_dir)
    meta_path = out_path / "meta.json"
    traces_path = out_path / "traces.jsonl"

    if not meta_path.is_file():
        raise VerificationError(f"Missing {meta_path}")
    if not traces_path.is_file():
        raise VerificationError(f"Missing {traces_path}")

    with meta_path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    obs_policies = tuple(f"observed-{s}" for s in fit_seeds)
    shf_policies = tuple(f"shuffled-{s}" for s in fit_seeds)
    rst_policies = tuple(f"reset-{s}" for s in fit_seeds)
    expected_policies = obs_policies + shf_policies + rst_policies + BASELINE_POLICIES
    expected_fp_keys = obs_policies + shf_policies

    verified_seeds, verified_policies = _validate_meta(
        meta, seeds, expected_policies, expected_fp_keys
    )
    records = _validate_and_load_traces(traces_path, verified_seeds, verified_policies)
    _check_behavioral_invariants(records, fit_seeds=fit_seeds)

    by_policy: Dict[str, List[Dict[str, Any]]] = {p: [] for p in verified_policies}
    for rec in records:
        by_policy[rec["policy"]].append(rec)

    num_groups = len(verified_seeds)
    metrics: Dict[str, Dict[str, Any]] = {
        p: _compute_policy_metrics(p, by_policy[p], num_groups)
        for p in expected_policies
    }

    repeat_groups = metrics["repeat"]["groups_passed"]
    script_groups = metrics["script"]["groups_passed"]

    observed_min_groups = all(
        metrics[p]["groups_passed"] >= min_groups for p in obs_policies
    )
    observed_changed_side_rate = all(
        metrics[p]["changed_side_rate"] >= min_side_rate for p in obs_policies
    )
    observed_same_side_rate = all(
        metrics[p]["same_side_rate"] >= min_side_rate for p in obs_policies
    )
    observed_beats_repeat = all(
        metrics[p]["groups_passed"] - repeat_groups >= min_margin_groups
        for p in obs_policies
    )
    observed_beats_shuffled = all(
        metrics[f"observed-{s}"]["groups_passed"]
        - metrics[f"shuffled-{s}"]["groups_passed"]
        >= min_margin_groups
        for s in fit_seeds
    )
    reset_min_groups = all(
        metrics[p]["groups_passed"] >= min_groups for p in rst_policies
    )
    script_perfect = script_groups == num_groups
    repeat_zero = repeat_groups == 0

    gates = {
        "observed_min_groups": observed_min_groups,
        "observed_changed_side_rate": observed_changed_side_rate,
        "observed_same_side_rate": observed_same_side_rate,
        "observed_beats_repeat": observed_beats_repeat,
        "observed_beats_shuffled": observed_beats_shuffled,
        "reset_min_groups": reset_min_groups,
        "script_perfect": script_perfect,
        "repeat_zero": repeat_zero,
    }
    overall_pass = all(gates.values())
    if overall_pass:
        decision = "pass"
    elif not reset_min_groups:
        decision = "reset_failed_unresolved"
    elif not (
        observed_min_groups
        and observed_changed_side_rate
        and observed_same_side_rate
        and observed_beats_repeat
        and observed_beats_shuffled
    ):
        decision = "fail_with_reset_success"
    else:
        decision = "baseline_failed"

    return {
        "experiment_id": EXPERIMENT_ID,
        "out_dir": str(out_path),
        "num_seeds": num_groups,
        "total_traces": len(records),
        "fingerprints_before": meta["fingerprints_before"],
        "fingerprints_after": meta["fingerprints_after"],
        "metrics": metrics,
        "gates": gates,
        "overall_pass": overall_pass,
        "decision": decision,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify and score J348/J349 probe pairs")
    parser.add_argument("out_dir", help="Directory containing meta.json and traces.jsonl")
    args = parser.parse_args(argv)
    report = score_dir(args.out_dir)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
