"""Synthetic CPU unit tests for experiments.donor_grade."""

from __future__ import annotations

import json

import pytest

from experiments import donor_grade, donor_inputs


def _perfect_responses(split: str = "eval") -> list[dict]:
    rows = donor_inputs.build_v2_rows(split, seed=donor_inputs.SPLIT_SEEDS[split])
    _prompts, eval_rows = donor_inputs.split_inputs(
        rows, shuffle_seed=donor_inputs.SHUFFLE_SEED
    )
    return [{"item_id": r["item_id"], "answer": r["expected"]} for r in eval_rows]


def test_perfect_eval_passes_and_is_json_serializable():
    res = donor_grade.grade(_perfect_responses("eval"), split="eval")
    assert res["passed"] is True
    assert res["split"] == "eval"
    assert res["version"] == "v2"
    assert res["shuffle_seed"] == 833
    assert res["counts"]["n_invalid"] == 0
    assert res["pair_accuracy"] == 1.0
    assert res["min_stratum_pair_accuracy"] == 1.0
    assert res["min_stratum_control_margin"] >= 0.20
    assert "always_YES" in res["controls"]
    assert "always_NO" in res["controls"]
    assert "cue_only" in res["controls"]
    json.dumps(res)


def test_perfect_calibration_passes():
    res = donor_grade.grade(_perfect_responses("calibration"), split="calibration")
    assert res["passed"] is True
    assert res["split"] == "calibration"
    assert res["counts"]["n_invalid"] == 0


def test_null_answers_counted_invalid_and_fail_gate():
    responses = _perfect_responses("eval")
    # Set enough items to None to drop pair accuracy below 0.90 in one stratum.
    rows = donor_inputs.build_v2_rows("eval", seed=donor_inputs.SPLIT_SEEDS["eval"])
    _prompts, eval_rows = donor_inputs.split_inputs(
        rows, shuffle_seed=donor_inputs.SHUFFLE_SEED
    )
    target_stratum = eval_rows[0]["stratum"]
    seen_pairs: set[str] = set()
    invalidated = 0
    for resp, row in zip(responses, eval_rows):
        if row["stratum"] == target_stratum and row["pair"] not in seen_pairs:
            resp["answer"] = None
            seen_pairs.add(row["pair"])
            invalidated += 1
            if invalidated == 4:
                break

    res = donor_grade.grade(responses, split="eval")
    assert res["counts"]["n_invalid"] == 4
    assert res["per_stratum"][target_stratum]["n_invalid"] == 4
    assert res["per_stratum"][target_stratum]["pair_accuracy"] < 0.90
    assert res["per_stratum"][target_stratum]["passed"] is False
    assert res["passed"] is False


def test_single_invalid_null_still_passes_if_above_threshold():
    responses = _perfect_responses("eval")
    responses[0]["answer"] = None
    res = donor_grade.grade(responses, split="eval")
    assert res["counts"]["n_invalid"] == 1
    assert res["passed"] is True


def test_missing_duplicate_unexpected_item_fail_closed():
    responses = _perfect_responses("eval")
    with pytest.raises(ValueError, match="Missing responses"):
        donor_grade.grade(responses[:-1], split="eval")

    dup = list(responses)
    dup.append(dict(responses[0]))
    with pytest.raises(ValueError, match="Duplicate response"):
        donor_grade.grade(dup, split="eval")

    extra = list(responses)
    extra[-1] = {"item_id": "item_9999", "answer": "YES"}
    with pytest.raises(ValueError, match="Unexpected item_id"):
        donor_grade.grade(extra, split="eval")


def test_non_literal_answer_and_extra_keys_fail_closed():
    for bad in ("yes", "NO ", " YES", "MAYBE", "", 1, True):
        responses = _perfect_responses("eval")
        responses[0]["answer"] = bad
        with pytest.raises(ValueError, match="Invalid literal answer"):
            donor_grade.grade(responses, split="eval")

    responses = _perfect_responses("eval")
    responses[0]["expected"] = "YES"
    with pytest.raises(ValueError, match="exactly keys"):
        donor_grade.grade(responses, split="eval")


def test_unknown_split_fails_closed():
    with pytest.raises(ValueError, match="Unknown split"):
        donor_grade.grade([], split="test")
