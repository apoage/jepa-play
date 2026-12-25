"""Unit tests for J97 static agreement veto."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import static_agreement as s97
from experiments import ungrouped_pairs as u96
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/static-agreement.json"
J96_JSON_PATH = ROOT / "notes/results/ungrouped-pairs.json"


def test_synthetic_centroid_tie_and_veto() -> None:
    local_means = {1: 0.2, 2: 0.6}  # midpoint = 0.4
    by_key = {
        nav.key("LocA"): np.array([1.0, 0.0], dtype=np.float64),
        nav.key("LocB"): np.array([0.0, 1.0], dtype=np.float64),
        nav.key("Agree2"): np.array([0.1, 0.99498743710662], dtype=np.float64),
        nav.key("Disagree"): np.array([0.99498743710662, 0.1], dtype=np.float64),
        nav.key("Tied"): np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], dtype=np.float64),
    }
    collisions = {nav.key("Ambig"): ["Ambig", "ambig"]}

    centroids, cov = s97.build_local_centroids(
        {1: [("s1", "LocA")], 2: [("s2", "LocB")]},
        by_key,
        collisions,
    )
    assert cov["full_local_coverage"] is True
    assert set(centroids.keys()) == {1, 2}

    pairs = [
        ("HubA", "Agree2"),     # singleton, LCP 0.0 -> J96=1, static=2 -> veto_disagree
        ("HubB", "Disagree"),   # singleton, LCP 0.0 -> J96=1, static=1 -> veto_agree
        ("HubC", "Tied"),       # singleton, tie -> veto_static_tie
        ("HubD", "Missing"),    # singleton, missing -> veto_static_missing_vector
        ("HubE", "Ambig"),      # singleton, ambiguous -> veto_static_ambiguous_key
        ("HubP", "HubPX"),      # paired, high -> J96=2 (preserved)
        ("HubP", "Other"),      # paired, low -> J96=1 (preserved)
    ]
    j96_dec, veto_dec, static_alone = s97.select_with_static_veto(
        pairs, local_means, centroids, by_key, collisions
    )
    assert [d["action"] for d in j96_dec] == [1, 1, 1, 1, 1, 2, 1]
    assert [d["action"] for d in veto_dec] == [None, 1, None, None, None, 2, 1]
    assert [d["reason"] for d in veto_dec[:5]] == [
        "veto_disagree",
        "veto_agree",
        "veto_static_tie",
        "veto_static_missing_vector",
        "veto_static_ambiguous_key",
    ]
    assert [d["action"] for d in static_alone] == [2, 1, None, None, None, 2, 1]
    assert s97.verify_order_invariance(
        pairs, local_means, centroids, by_key, collisions, veto_dec, static_alone
    )


def test_saved_json_reconstructs_decisions_and_gates() -> None:
    assert JSON_PATH.exists(), "Run experiments.static_agreement first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < s97.MAX_JSON_BYTES
    data = json.loads(raw.decode("utf-8"))

    records = data["records"]
    assert len(records) == 89

    earlier = json.loads(J96_JSON_PATH.read_text())["records"]
    assert len({tuple(r["pair"]) for r in records}) == 89
    singles = [r for r in records if r["group_kind"] == "singleton"]
    assert data["singletons"] == singles and len(singles) == 13
    for r, old in zip(records, earlier, strict=True):
        for key in ("pair", "group_kind", "score", "audit_role", "audit_expected_action"):
            assert r[key] == old[key]
        assert r["j96_action"] == old["primary_action"]
        assert r["j96_reason"] == old["primary_reason"]
        _check_actions(r)

    assert data["invariance_ok"] is True
    for key, size in (("local", 80), ("external", 89)):
        cov = data["coverage"][key]
        full = (cov[key + "_total"] == cov[key + "_found"] == size
                and not cov[key + "_missing"] and not cov[key + "_ambiguous"])
        assert full and cov[f"full_{key}_coverage"] is full

    for arm, field in (("primary_veto", "veto_action"), ("j96_control", "j96_action"),
                       ("static_alone_control", "static_alone_action")):
        def tally(rows):
            correct = sum(r[field] == r["audit_expected_action"] for r in rows)
            abstain = sum(r[field] is None for r in rows)
            return dict(total=len(rows), correct=correct, abstain=abstain,
                        wrong=len(rows) - correct - abstain)

        counts = tally(records)
        for group, attr, labels in (("by_group", "group_kind", ("paired", "singleton")),
                                    ("by_role", "audit_role", ("cap", "adj"))):
            counts[group] = {k: tally([r for r in records if r[attr] == k]) for k in labels}
        assert counts == {k: v for k, v in data["summary"][arm].items() if k != "mistakes"}

    primary = data["summary"]["primary_veto"]
    gates = dict(primary_ge_80_correct=primary["correct"] >= 80,
                 primary_zero_wrong=primary["wrong"] == 0, order_invariant=True,
                 full_local_coverage=True, full_external_coverage=True,
                 j96_control_reproduced=True)
    assert data["gates"] == dict(gates, passed=all(gates.values()))

    row = singles[0]
    a, b = row["static_sims"].items()
    with pytest.raises(AssertionError):
        _check_actions(dict(row, static_sims={a[0]: b[1], b[0]: a[1]}))


def _check_actions(row):
    lexical = row["j96_action"]
    static = lexical
    if row["group_kind"] == "singleton":
        sims = row["static_sims"]
        assert set(sims) == {"1", "2"}
        static = None
        if np.isfinite(list(sims.values())).all() and sims["1"] != sims["2"]:
            static = int(max(sims, key=sims.get))
        assert row["static_action"] == static
    assert row["static_alone_action"] == static
    assert row["veto_action"] == (static if static == lexical else None)
