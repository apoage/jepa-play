"""CPU synthetic unit tests for experiments/donor_inputs.py."""

from __future__ import annotations

import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import donor_check, donor_inputs


def test_v2_replaces_only_target_phrase_and_preserves_v1() -> None:
    cal_v1 = donor_inputs.build_v1_rows("calibration")
    cal_v2 = donor_inputs.build_v2_rows("calibration")
    assert cal_v1 == cal_v2

    ev_v1 = donor_inputs.build_v1_rows("eval")
    ev_v2 = donor_inputs.build_v2_rows("eval")
    assert len(ev_v1) == len(ev_v2)

    replaced = 0
    for r1, r2 in zip(ev_v1, ev_v2):
        assert r1["expected"] == r2["expected"]
        assert r1["pair"] == r2["pair"]
        assert r1["stratum"] == r2["stratum"]
        if donor_inputs.V2_OLD_PHRASE in r1["prompt"]:
            replaced += 1
            assert donor_inputs.V2_NEW_PHRASE in r2["prompt"]
            assert donor_inputs.V2_OLD_PHRASE not in r2["prompt"]
            assert r1["prompt"].replace(donor_inputs.V2_OLD_PHRASE, donor_inputs.V2_NEW_PHRASE) == r2["prompt"]
            assert "sounded" not in r2["lexical_items"]
            assert "rang" in r2["lexical_items"]
        else:
            assert r1 == r2
    assert replaced > 0

    # v1 remains intact
    assert any(donor_inputs.V2_OLD_PHRASE in r["prompt"] for r in donor_check.rows("eval"))


def test_split_inputs_deterministic_and_anonymous() -> None:
    ev_v2 = donor_inputs.build_v2_rows("eval")
    p1, e1 = donor_inputs.split_inputs(ev_v2)
    p2, e2 = donor_inputs.split_inputs(ev_v2)
    assert p1 == p2
    assert e1 == e2
    assert len(p1) == len(ev_v2)

    for prompt_row, eval_row in zip(p1, e1):
        assert set(prompt_row.keys()) == {"item_id", "prompt"}
        assert prompt_row["item_id"] == eval_row["item_id"]
        assert eval_row["pair"] not in prompt_row["prompt"]
        assert eval_row["stratum"] not in prompt_row["prompt"]

    # Deterministic shuffle changes order relative to raw rows
    assert [r["prompt"] for r in p1] != [r["prompt"] for r in ev_v2]

    # Offline scoring round-trip
    oracle_responses = [
        {"item_id": r["item_id"], "answer": r["expected"]} for r in e1
    ]
    summary = donor_inputs.score_anonymous(e1, oracle_responses)
    assert summary["pair_accuracy"] == 1.0
    assert summary["gate_pass"] is True


def test_score_anonymous_fails_closed() -> None:
    ev_v2 = donor_inputs.build_v2_rows("eval")
    _, e = donor_inputs.split_inputs(ev_v2)
    oracle = [{"item_id": r["item_id"], "answer": r["expected"]} for r in e]

    with pytest.raises(ValueError, match="Missing"):
        donor_inputs.score_anonymous(e, oracle[:-1])

    with pytest.raises(ValueError, match="Duplicate"):
        donor_inputs.score_anonymous(e, oracle + [oracle[0]])

    with pytest.raises(ValueError, match="Unexpected"):
        bad = list(oracle[:-1]) + [{"item_id": "item_9999", "answer": "YES"}]
        donor_inputs.score_anonymous(e, bad)


def test_native_token_disjointness_raw_and_leading_space() -> None:
    cal = donor_inputs.build_v2_rows("calibration")
    ev = donor_inputs.build_v2_rows("eval")

    # Clean tokenizer passes
    report = donor_inputs.assert_lexical_disjointness(cal, ev, donor_check.default_tokenize)
    assert report["disjoint"] is True
    assert report["raw_overlap"] == []
    assert report["leading_space_overlap"] == []

    # Tokenizer that collides only on leading-space form must fail closed
    def leading_space_collider(text: str) -> list[str]:
        if text.startswith(" "):
            return ["SHARED_SP"]
        return donor_check.default_tokenize(text)

    bad_report = donor_inputs.check_lexical_disjointness(cal, ev, leading_space_collider)
    assert bad_report["disjoint"] is False
    assert bad_report["raw_overlap"] == []
    assert bad_report["leading_space_overlap"] == ["SHARED_SP"]

    with pytest.raises(ValueError, match="overlap"):
        donor_inputs.assert_lexical_disjointness(cal, ev, leading_space_collider)

    # Tokenizer that collides on raw form must fail closed
    def raw_collider(text: str) -> list[str]:
        if not text.startswith(" "):
            return ["SHARED_RAW"]
        return [f"sp_{tok}" for tok in donor_check.default_tokenize(text)]

    with pytest.raises(ValueError, match="overlap"):
        donor_inputs.assert_lexical_disjointness(cal, ev, raw_collider)


def test_controls_per_stratum_and_limitations() -> None:
    bundle = donor_inputs.prepare_bundle(version="v2")
    controls = bundle["controls"]
    for name in ("always_YES", "always_NO", "cue_only"):
        assert controls[name]["individual_accuracy"] == 0.5
        assert controls[name]["pair_accuracy"] == 0.0
        for stratum in ("depth=3", "depth=4"):
            assert stratum in controls[name]["per_stratum"]
            assert controls[name]["per_stratum"][stratum]["pair_accuracy"] == 0.0
    assert bundle["limitations"]
