"""Unit tests for J96 ungrouped directed pair action recovery."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments import ungrouped_pairs as u96
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/ungrouped-pairs.json"


def test_synthetic_paired_and_singleton_ties() -> None:
    local_means = {1: 0.6, 2: 0.2}  # midpoint = 0.4
    pairs = [
        ("Alpha", "Betax"),   # hub Alpha, score 0.0 (tie)
        ("Alpha", "Gamma"),   # hub Alpha, score 0.0 (tie)
        ("Delta", "DeltX"),   # singleton, LCP 4/5 = 0.8 > 0.4
        ("Theta", "ThXXX"),   # singleton, LCP 2/5 = 0.4 == midpoint (tie)
        ("Omega", "OmegX"),   # hub Omega, LCP 4/5 = 0.8 (high -> 1)
        ("Omega", "Zeta"),    # hub Omega, LCP 0.0 (low -> 2)
    ]
    decisions = u96.select_actions(pairs, local_means)
    assert [d["action"] for d in decisions] == [None, None, 1, None, 1, 2]
    assert [d["group_kind"] for d in decisions] == [
        "paired", "paired", "singleton", "singleton", "paired", "paired"
    ]
    assert u96.verify_order_invariance(pairs, local_means, decisions)
    assert u96.reverse_assignments(decisions, local_means) == [None, None, 2, None, 2, 1]


def test_malformed_and_duplicate_inputs_rejected() -> None:
    local_means = {1: 0.6, 2: 0.2}

    with pytest.raises(ValueError, match="local_means"):
        u96.select_actions([("a", "b")], {1: 0.5})
    with pytest.raises(ValueError, match="Ambiguous local means"):
        u96.select_actions([("a", "b")], {1: 0.5, 2: 0.5})
    with pytest.raises(ValueError, match="Invalid local mean"):
        u96.select_actions([("a", "b")], {1: float("nan"), 2: 0.2})

    with pytest.raises(ValueError, match="non-empty"):
        u96.select_actions([], local_means)
    with pytest.raises(ValueError, match="Malformed pair"):
        u96.select_actions([("only_one",)], local_means)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Non-string"):
        u96.select_actions([("a", 123)], local_means)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Empty normalized"):
        u96.select_actions([("a", "   ")], local_means)
    with pytest.raises(ValueError, match="Duplicate normalized"):
        u96.select_actions([("France", "Paris"), ("france", "paris")], local_means)
    with pytest.raises(ValueError, match="Unsupported hub degree 3"):
        u96.select_actions([("A", "B"), ("A", "C"), ("A", "D")], local_means)


def test_saved_json_reconstructs_decisions_counts_and_gates() -> None:
    assert JSON_PATH.exists(), "Run experiments.ungrouped_pairs first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < u96.MAX_JSON_BYTES
    data = json.loads(raw.decode("utf-8"))

    records = data["records"]
    assert len(records) == 89

    # Check counts 43 cap and 46 adj, unique normalized directed pairs by role.
    cap_sigs = {
        (nav.key(r["pair"][0]), nav.key(r["pair"][1]))
        for r in records if r["audit_role"] == "cap"
    }
    adj_sigs = {
        (nav.key(r["pair"][0]), nav.key(r["pair"][1]))
        for r in records if r["audit_role"] == "adj"
    }
    assert len(cap_sigs) == 43
    assert len(adj_sigs) == 46
    assert cap_sigs.isdisjoint(adj_sigs)

    # Re-run selector and controls from saved pairs and local_means.
    local_means = {int(k): float(v) for k, v in data["local_means"]["by_action"].items()}
    pairs = [(str(r["pair"][0]), str(r["pair"][1])) for r in records]
    primary_dec = u96.select_actions(pairs, local_means)
    midpoint_dec = u96.select_independent_midpoint(pairs, local_means)
    reversed_act = u96.reverse_assignments(primary_dec, local_means)
    assert u96.verify_order_invariance(pairs, local_means, primary_dec) == data["invariance_ok"]

    for r, pd, md, ra in zip(records, primary_dec, midpoint_dec, reversed_act, strict=True):
        assert r["score"] == pytest.approx(pd["score"])
        assert r["group_kind"] == pd["group_kind"]
        assert r["primary_action"] == pd["action"]
        assert r["primary_reason"] == pd["reason"]
        assert r["midpoint_action"] == md["action"]
        assert r["reversed_action"] == ra

    # Reconstruct summary counts for primary arm.
    ps = data["summary"]["primary"]
    assert ps["total"] == 89
    assert ps["correct"] == sum(1 for r in records if r["primary_action"] == r["audit_expected_action"])
    assert ps["abstain"] == sum(1 for r in records if r["primary_action"] is None)
    assert ps["wrong"] == sum(
        1 for r in records
        if r["primary_action"] is not None and r["primary_action"] != r["audit_expected_action"]
    )

    # Reconstruct gates.
    ms = data["summary"]["majority_oracle"]
    expected_gates = {
        "primary_ge_80_correct": ps["correct"] >= 80,
        "primary_zero_wrong": ps["wrong"] == 0,
        "primary_beats_majority": ps["correct"] > ms["correct"],
        "order_invariant": data["invariance_ok"],
    }
    expected_gates["passed"] = all(expected_gates.values())
    assert data["gates"] == expected_gates
