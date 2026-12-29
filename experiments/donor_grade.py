"""Fail-closed teacher answer grader for frozen v2 donor checks.

Standard-library only. Built on top of ``experiments.donor_inputs`` without
modifying the harness. Handles only the answer/control gate; numerical,
lexical, and provenance gates are handled separately.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from experiments import donor_inputs

VERSION = "v2"
MIN_PAIR_ACCURACY = 0.90
MIN_CONTROL_MARGIN = 0.20
_VALID_ANSWERS = frozenset({"YES", "NO"})
_REQUIRED_KEYS = frozenset({"item_id", "answer"})


def _validate_responses(
    responses: Iterable[dict[str, Any]],
    expected_ids: list[str],
) -> list[dict[str, str | None]]:
    """Validate exact item coverage and literal YES/NO/null answers."""
    if isinstance(responses, (str, bytes, dict)):
        raise ValueError("responses must be a sequence of response dicts")

    expected_set = set(expected_ids)
    seen: set[str] = set()
    normalized: list[dict[str, str | None]] = []

    for idx, resp in enumerate(responses):
        if not isinstance(resp, dict):
            raise ValueError(f"Response at index {idx} must be a dict")
        if set(resp.keys()) != _REQUIRED_KEYS:
            raise ValueError(
                f"Response at index {idx} must contain exactly keys "
                f"{sorted(_REQUIRED_KEYS)}, got {sorted(resp.keys())}"
            )
        item_id = resp["item_id"]
        if not isinstance(item_id, str):
            raise ValueError(f"item_id at index {idx} must be a str")
        if item_id in seen:
            raise ValueError(f"Duplicate response for item_id {item_id!r}")
        if item_id not in expected_set:
            raise ValueError(f"Unexpected item_id {item_id!r}")
        seen.add(item_id)

        answer = resp["answer"]
        if answer is None:
            norm_answer: str | None = None
        elif isinstance(answer, str) and answer in _VALID_ANSWERS:
            norm_answer = answer
        else:
            raise ValueError(
                f"Invalid literal answer for item_id {item_id!r}: {answer!r}; "
                "expected 'YES', 'NO', or None"
            )
        normalized.append({"item_id": item_id, "answer": norm_answer})

    missing = [item_id for item_id in expected_ids if item_id not in seen]
    if missing:
        raise ValueError(
            f"Missing responses for {len(missing)} item(s), e.g. {missing[0]!r}"
        )

    return normalized


def grade(
    responses: Iterable[dict[str, Any]],
    *,
    split: str = "eval",
) -> dict[str, Any]:
    """Grade anonymous teacher responses against frozen v2 donor rows.

    Returns a JSON-serializable dict with ``passed`` (bool), counts,
    per-stratum gate checks, and fixed + calibration-developed cue-only controls.
    """
    if split not in donor_inputs.SPLIT_SEEDS:
        raise ValueError(
            f"Unknown split {split!r}; expected one of {sorted(donor_inputs.SPLIT_SEEDS)}"
        )

    cal_rows = donor_inputs.build_v2_rows(
        "calibration", seed=donor_inputs.SPLIT_SEEDS["calibration"]
    )
    target_rows = donor_inputs.build_v2_rows(
        split, seed=donor_inputs.SPLIT_SEEDS[split]
    )
    _prompts, eval_rows = donor_inputs.split_inputs(
        target_rows, shuffle_seed=donor_inputs.SHUFFLE_SEED
    )

    expected_ids = [r["item_id"] for r in eval_rows]
    normalized = _validate_responses(responses, expected_ids)

    summary = donor_inputs.score_anonymous(eval_rows, normalized)
    controls = donor_inputs.evaluate_controls(cal_rows, target_rows)

    per_stratum: dict[str, dict[str, Any]] = {}
    for stratum in sorted(summary["per_stratum"]):
        s_stats = summary["per_stratum"][stratum]
        pair_acc = float(s_stats["pair_accuracy"])

        yes_acc = float(controls["always_YES"]["per_stratum"][stratum]["pair_accuracy"])
        no_acc = float(controls["always_NO"]["per_stratum"][stratum]["pair_accuracy"])
        cue_acc = float(controls["cue_only"]["per_stratum"][stratum]["pair_accuracy"])

        margin_yes = pair_acc - yes_acc
        margin_no = pair_acc - no_acc
        margin_cue = pair_acc - cue_acc
        min_margin = min(margin_yes, margin_no, margin_cue)

        stratum_passed = bool(
            pair_acc >= MIN_PAIR_ACCURACY and min_margin >= MIN_CONTROL_MARGIN
        )
        per_stratum[stratum] = {
            "n_rows": int(s_stats["n_rows"]),
            "n_pairs": int(s_stats["n_pairs"]),
            "n_invalid": int(s_stats["n_invalid"]),
            "individual_accuracy": float(s_stats["individual_accuracy"]),
            "pair_accuracy": pair_acc,
            "control_pair_accuracy": {
                "always_YES": yes_acc,
                "always_NO": no_acc,
                "cue_only": cue_acc,
            },
            "margin_over_controls": {
                "always_YES": margin_yes,
                "always_NO": margin_no,
                "cue_only": margin_cue,
            },
            "min_control_margin": min_margin,
            "passed": stratum_passed,
        }

    min_stratum_margin = (
        min(v["min_control_margin"] for v in per_stratum.values())
        if per_stratum
        else 0.0
    )
    passed = bool(per_stratum and all(v["passed"] for v in per_stratum.values()))

    return {
        "passed": passed,
        "split": split,
        "version": VERSION,
        "shuffle_seed": int(donor_inputs.SHUFFLE_SEED),
        "split_seeds": {k: int(v) for k, v in donor_inputs.SPLIT_SEEDS.items()},
        "thresholds": {
            "min_pair_accuracy": MIN_PAIR_ACCURACY,
            "min_control_margin": MIN_CONTROL_MARGIN,
        },
        "counts": {
            "n_rows": int(summary["n_rows"]),
            "n_pairs": int(summary["n_pairs"]),
            "n_valid": int(summary["n_valid"]),
            "n_invalid": int(summary["n_invalid"]),
            "individual_correct": int(summary["individual_correct"]),
            "pair_correct": int(summary["pair_correct"]),
        },
        "individual_accuracy": float(summary["individual_accuracy"]),
        "pair_accuracy": float(summary["pair_accuracy"]),
        "min_stratum_pair_accuracy": float(summary["min_stratum_pair_accuracy"]),
        "min_stratum_control_margin": float(min_stratum_margin),
        "per_stratum": per_stratum,
        "controls": controls,
    }
