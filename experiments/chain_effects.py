"""Paired scoring and verification for J388 observed traces and J389 interventions."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

PHASES = ("root", "second_preview", "delay", "fork", "terminal")
INTERVENTION_VARIANTS = ("short1", "short2", "both")
ALL_VARIANTS = ("original", "short1", "short2", "both")
REQUIRED_ROW_FIELDS = ("arm", "key", "variant", "first_error")
REQUIRED_ERROR_FIELDS = ("episode", "t", "phase", "expected", "actual")

DEFAULT_ARMS = ("carry_2901", "carry_2902", "carry_2903")
DEFAULT_DOMINANCE_THRESHOLD = 0.60
DEFAULT_MARGIN_THRESHOLD = 0.20
DEFAULT_MIN_ELIGIBLE_E2 = 20


def effective_delays(d1: int, d2: int, variant: str) -> tuple[int, int]:
    """Return effective (d1, d2) after applying a distractor-removal variant."""
    if variant == "original":
        return d1, d2
    if variant == "short1":
        return d1 - 1, d2
    if variant == "short2":
        return d1, d2 - 1
    if variant == "both":
        return d1 - 1, d2 - 1
    raise ValueError(f"Unknown variant: {variant!r}")


def phase_for_step(t: int, d: int) -> str:
    """Map zero-based step index t within an episode of delay d to its phase."""
    if t == 0:
        return "root"
    if t == 1:
        return "second_preview"
    if 2 <= t <= d + 1:
        return "delay"
    if t == d + 2:
        return "fork"
    if t == d + 3:
        return "terminal"
    raise ValueError(f"Step t={t} out of range for delay d={d}")


def expected_action(t: int, d: int, side: int, missing: int) -> int:
    """Expert action at step t for episode parameters (d, side, missing)."""
    if 0 <= t <= d + 1:
        return 1
    if t == d + 2:
        return 1 + side
    if t == d + 3:
        return 4 + missing
    raise ValueError(f"Step t={t} out of range for delay d={d}")


def _resolve_rows_path(path: Path) -> Path:
    if path.is_dir():
        return path / "rows.jsonl.gz"
    return path


def load_rows_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows from a gzipped file (or directory containing rows.jsonl.gz)."""
    resolved = _resolve_rows_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Rows file not found: {resolved}")
    rows: list[dict[str, Any]] = []
    with gzip.open(resolved, "rt", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{resolved}:{line_no}: expected JSON object")
            rows.append(obj)
    return rows


def _validate_key(key: Any, context: str) -> tuple[int, int, int, int, int, int, int]:
    if not isinstance(key, list) or len(key) != 7 or not all(isinstance(x, int) and not isinstance(x, bool) for x in key):
        raise ValueError(f"{context}: key must be a 7-element list of ints, got {key!r}")
    i, d1, d2, s1, m1, s2, m2 = key
    if d1 < 1 or d2 < 1:
        raise ValueError(f"{context}: invalid delays (d1={d1}, d2={d2})")
    if s1 not in (0, 1) or s2 not in (0, 1):
        raise ValueError(f"{context}: invalid sides (s1={s1}, s2={s2})")
    if m1 not in (0, 1) or m2 not in (0, 1):
        raise ValueError(f"{context}: invalid missing flags (m1={m1}, m2={m2})")
    return (i, d1, d2, s1, m1, s2, m2)


def _validate_first_error(
    first_error: Any,
    key: tuple[int, int, int, int, int, int, int],
    variant: str,
    context: str,
) -> dict[str, Any] | None:
    if first_error is None:
        return None
    if not isinstance(first_error, dict):
        raise ValueError(f"{context}: first_error must be null or object, got {type(first_error).__name__}")
    missing = set(REQUIRED_ERROR_FIELDS) - set(first_error.keys())
    if missing:
        raise ValueError(f"{context}: first_error missing fields {sorted(missing)}")
    extra = set(first_error.keys()) - set(REQUIRED_ERROR_FIELDS)
    if extra:
        raise ValueError(f"{context}: first_error has unexpected fields {sorted(extra)}")

    episode = first_error["episode"]
    t = first_error["t"]
    phase = first_error["phase"]
    expected = first_error["expected"]
    actual = first_error["actual"]

    if type(episode) is not int or episode not in (1, 2):
        raise ValueError(f"{context}: episode must be 1 or 2, got {episode!r}")
    if not isinstance(t, int) or isinstance(t, bool) or t < 0:
        raise ValueError(f"{context}: t must be a non-negative int, got {t!r}")
    if not isinstance(expected, int) or isinstance(expected, bool):
        raise ValueError(f"{context}: expected must be int, got {expected!r}")
    if type(actual) is not int or actual not in range(7):
        raise ValueError(f"{context}: actual must be an action ID in [0,6], got {actual!r}")
    if expected == actual:
        raise ValueError(f"{context}: first_error has expected == actual ({expected})")

    _, d1, d2, s1, m1, s2, m2 = key
    eff_d1, eff_d2 = effective_delays(d1, d2, variant)
    ep_d = eff_d1 if episode == 1 else eff_d2
    ep_s = s1 if episode == 1 else s2
    ep_m = m1 if episode == 1 else m2

    expected_phase = phase_for_step(t, ep_d)
    if phase != expected_phase:
        raise ValueError(
            f"{context}: phase mismatch for episode={episode}, t={t}, d={ep_d}: "
            f"got {phase!r}, expected {expected_phase!r}"
        )
    exp_act = expected_action(t, ep_d, ep_s, ep_m)
    if expected != exp_act:
        raise ValueError(
            f"{context}: expected action mismatch for episode={episode}, t={t}, d={ep_d}: "
            f"got {expected}, expected {exp_act}"
        )
    return {
        "episode": episode,
        "t": t,
        "phase": phase,
        "expected": expected,
        "actual": actual,
    }


def validate_and_index_rows(
    rows: list[dict[str, Any]],
    *,
    source_name: str,
    allow_interventions: bool,
    allowed_arms: tuple[str, ...] | None = None,
) -> dict[tuple[str, tuple[int, ...], str], dict[str, Any]]:
    """Validate row schema, duplicates, and grids; return index by (arm, key, variant)."""
    indexed: dict[tuple[str, tuple[int, ...], str], dict[str, Any]] = {}
    for idx, row in enumerate(rows):
        ctx = f"{source_name}[{idx}]"
        missing = set(REQUIRED_ROW_FIELDS) - set(row.keys())
        if missing:
            raise ValueError(f"{ctx}: missing required fields {sorted(missing)}")
        arm = row["arm"]
        if not isinstance(arm, str) or not arm:
            raise ValueError(f"{ctx}: arm must be a non-empty string, got {arm!r}")
        if allowed_arms is not None and arm not in allowed_arms:
            raise ValueError(f"{ctx}: unexpected arm {arm!r} (allowed: {allowed_arms})")
        variant = row["variant"]
        if allow_interventions:
            if variant not in ALL_VARIANTS:
                raise ValueError(f"{ctx}: invalid variant {variant!r}")
        else:
            if variant != "original":
                raise ValueError(f"{ctx}: observed rows must have variant 'original', got {variant!r}")

        key = _validate_key(row["key"], ctx)
        if variant in INTERVENTION_VARIANTS and (key[1], key[2]) != (3, 3):
            raise ValueError(f"{ctx}: intervention variant {variant!r} allowed only for original (3,3) keys, got {(key[1], key[2])}")

        first_error = _validate_first_error(row["first_error"], key, variant, ctx)
        rid = (arm, key, variant)
        if rid in indexed:
            raise ValueError(f"{ctx}: duplicate row for {rid}")
        indexed[rid] = {
            "arm": arm,
            "key": list(key),
            "variant": variant,
            "first_error": first_error,
        }
    return indexed


def _rate(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return num / den


def _classify_phase_dominance(
    phase_counts: dict[str, int],
    n_failed: int,
    threshold: float,
) -> tuple[str | None, str]:
    if n_failed == 0:
        return None, "no_failures"
    dominant = None
    for phase in PHASES:
        if phase_counts.get(phase, 0) / n_failed >= threshold:
            dominant = phase
            break
    if dominant == "fork":
        return dominant, "memory"
    if dominant is not None:
        return dominant, "phase_control"
    return None, "mixed_or_inconclusive"


def _classify_e2_cause(
    n_eligible: int,
    short1_repaired: int,
    short2_repaired: int,
    *,
    min_eligible: int,
    repair_threshold: float,
    margin_threshold: float,
) -> str:
    if n_eligible < min_eligible:
        return "insufficient_evidence"
    r1 = short1_repaired / n_eligible
    r2 = short2_repaired / n_eligible
    if r1 >= repair_threshold and (short1_repaired - short2_repaired) / n_eligible >= margin_threshold:
        return "first_history_sensitivity"
    if r2 >= repair_threshold and (short2_repaired - short1_repaired) / n_eligible >= margin_threshold:
        return "local_e2_delay"
    return "mixed_or_inconclusive"


def score_paired_rows(
    observed_rows: list[dict[str, Any]],
    intervention_rows: list[dict[str, Any]],
    *,
    dominance_threshold: float = DEFAULT_DOMINANCE_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    min_eligible_e2: int = DEFAULT_MIN_ELIGIBLE_E2,
    allowed_arms: tuple[str, ...] | None = DEFAULT_ARMS,
) -> dict[str, Any]:
    """Verify exact original-row match and compute paired Gate B summary."""
    obs_idx = validate_and_index_rows(
        observed_rows,
        source_name="observed",
        allow_interventions=False,
        allowed_arms=allowed_arms,
    )
    int_idx = validate_and_index_rows(
        intervention_rows,
        source_name="intervention",
        allow_interventions=True,
        allowed_arms=allowed_arms,
    )

    int_orig = {rid: row for rid, row in int_idx.items() if rid[2] == "original"}
    obs_keys = set(obs_idx.keys())
    int_orig_keys = set(int_orig.keys())

    if obs_keys != int_orig_keys:
        only_obs = sorted(obs_keys - int_orig_keys)
        only_int = sorted(int_orig_keys - obs_keys)
        raise ValueError(
            f"Original row key mismatch between observed and intervention: "
            f"only_in_observed={len(only_obs)} (sample {only_obs[:3]}), "
            f"only_in_intervention={len(only_int)} (sample {only_int[:3]})"
        )

    for rid in sorted(obs_keys):
        o_row = obs_idx[rid]
        i_row = int_orig[rid]
        for field in REQUIRED_ROW_FIELDS:
            if o_row[field] != i_row[field]:
                raise ValueError(
                    f"Original row mismatch for {rid} on field {field!r}: "
                    f"observed={o_row[field]!r} vs intervention={i_row[field]!r}"
                )

    arms = sorted({rid[0] for rid in obs_keys})
    keys_33_by_arm: dict[str, list[tuple[int, ...]]] = {arm: [] for arm in arms}
    for arm, key, _ in sorted(obs_keys):
        if (key[1], key[2]) == (3, 3):
            keys_33_by_arm[arm].append(key)

    required = obs_keys | {(arm, key, variant) for arm in arms
                           for key in keys_33_by_arm[arm] for variant in INTERVENTION_VARIANTS}
    if set(int_idx) != required:
        raise ValueError("unpaired or missing intervention row")

    per_arm: dict[str, Any] = {}
    for arm in arms:
        keys_33 = keys_33_by_arm[arm]
        n_total = len(keys_33)
        phase_pooled: Counter[str] = Counter()
        phase_e1: Counter[str] = Counter()
        phase_e2: Counter[str] = Counter()
        n_failed = 0
        n_correct = 0
        e2_eligible_keys: list[tuple[int, ...]] = []
        failed_keys: list[tuple[int, ...]] = []
        correct_keys: list[tuple[int, ...]] = []

        for key in keys_33:
            err = obs_idx[(arm, key, "original")]["first_error"]
            if err is None:
                n_correct += 1
                correct_keys.append(key)
            else:
                n_failed += 1
                failed_keys.append(key)
                phase_pooled[err["phase"]] += 1
                if err["episode"] == 1:
                    phase_e1[err["phase"]] += 1
                else:
                    phase_e2[err["phase"]] += 1
                    e2_eligible_keys.append(key)

        phase_pooled_dict = {p: int(phase_pooled.get(p, 0)) for p in PHASES}
        phase_e1_dict = {p: int(phase_e1.get(p, 0)) for p in PHASES}
        phase_e2_dict = {p: int(phase_e2.get(p, 0)) for p in PHASES}
        dominant_phase, focus_hint = _classify_phase_dominance(
            phase_pooled_dict, n_failed, dominance_threshold
        )

        variants_report: dict[str, Any] = {}
        for var in INTERVENTION_VARIANTS:
            overall_repaired = sum(
                1 for key in failed_keys if int_idx[(arm, key, var)]["first_error"] is None
            )
            overall_regressed = sum(
                1 for key in correct_keys if int_idx[(arm, key, var)]["first_error"] is not None
            )
            e2_repaired = sum(
                1 for key in e2_eligible_keys if int_idx[(arm, key, var)]["first_error"] is None
            )
            variants_report[var] = {
                "overall": {
                    "repaired": overall_repaired,
                    "failed_denominator": n_failed,
                    "repair_rate": _rate(overall_repaired, n_failed),
                    "regressed": overall_regressed,
                    "correct_denominator": n_correct,
                    "regression_rate": _rate(overall_regressed, n_correct),
                },
                "eligible_e2": {
                    "repaired": e2_repaired,
                    "denominator": len(e2_eligible_keys),
                    "repair_rate": _rate(e2_repaired, len(e2_eligible_keys)),
                },
            }

        e2_cause = _classify_e2_cause(
            len(e2_eligible_keys),
            variants_report["short1"]["eligible_e2"]["repaired"],
            variants_report["short2"]["eligible_e2"]["repaired"],
            min_eligible=min_eligible_e2,
            repair_threshold=dominance_threshold,
            margin_threshold=margin_threshold,
        )

        per_arm[arm] = {
            "n_33_total": n_total,
            "n_33_correct": n_correct,
            "n_33_failed": n_failed,
            "n_33_eligible_e2": len(e2_eligible_keys),
            "phase_counts_pooled": phase_pooled_dict,
            "phase_rates_pooled": {p: _rate(phase_pooled_dict[p], n_failed) for p in PHASES},
            "phase_counts_e1": phase_e1_dict,
            "phase_counts_e2": phase_e2_dict,
            "dominant_phase": dominant_phase,
            "focus_hint": focus_hint,
            "e2_cause_classification": e2_cause,
            "variants": variants_report,
        }

    return {
        "schema": "j390_chain_effects_v1",
        "config": {
            "dominance_threshold": dominance_threshold,
            "margin_threshold": margin_threshold,
            "min_eligible_e2": min_eligible_e2,
            "allowed_arms": list(allowed_arms) if allowed_arms is not None else None,
        },
        "arms": per_arm,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score paired J388 observed and J389 intervention rows.")
    parser.add_argument("--observed", type=Path, required=True, help="Path to observed rows.jsonl.gz or its directory.")
    parser.add_argument("--intervention", type=Path, required=True, help="Path to intervention rows.jsonl.gz or its directory.")
    parser.add_argument("--out", type=Path, required=True, help="New output directory (must not exist).")
    parser.add_argument("--min-eligible-e2", type=int, default=DEFAULT_MIN_ELIGIBLE_E2)
    parser.add_argument("--dominance-threshold", type=float, default=DEFAULT_DOMINANCE_THRESHOLD)
    parser.add_argument("--margin-threshold", type=float, default=DEFAULT_MARGIN_THRESHOLD)
    parser.add_argument(
        "--allow-any-arm",
        action="store_true",
        help="Allow arm names outside the default carry_2901..2903 set (useful for small tests).",
    )
    args = parser.parse_args(argv)

    if args.out.exists():
        raise FileExistsError(f"Output directory already exists (no overwrite): {args.out}")

    observed_rows = load_rows_jsonl_gz(args.observed)
    intervention_rows = load_rows_jsonl_gz(args.intervention)
    if not args.allow_any_arm:
        expected = {(arm, i, d, e, *bits) for arm in DEFAULT_ARMS for i in range(32)
                    for d, e in ((2, 1), (3, 3)) for bits in itertools.product(range(2), repeat=4)}
        if {(r["arm"], *r["key"]) for r in observed_rows} != expected:
            raise ValueError("incomplete observed grid")
    summary = score_paired_rows(
        observed_rows,
        intervention_rows,
        dominance_threshold=args.dominance_threshold,
        margin_threshold=args.margin_threshold,
        min_eligible_e2=args.min_eligible_e2,
        allowed_arms=None if args.allow_any_arm else DEFAULT_ARMS,
    )

    args.out.mkdir(parents=True, exist_ok=False)
    out_path = args.out / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
