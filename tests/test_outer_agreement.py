"""Unit tests for J98 outer-agreement post-hoc rule."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from experiments import outer_agreement as o98
from experiments import static_agreement as s97
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/outer-agreement.json"
J97_JSON_PATH = ROOT / "notes/results/static-agreement.json"


def test_synthetic_outer_boundaries_and_ties() -> None:
    low_mean = 0.25
    high_mean = 0.75
    local_means = {1: low_mean, 2: high_mean}

    assert o98.classify_outer_score(0.249999, low_mean, high_mean) == (True, "outer_below_low")
    assert o98.classify_outer_score(0.25, low_mean, high_mean) == (False, "outer_boundary_or_between")
    assert o98.classify_outer_score(0.5, low_mean, high_mean) == (False, "outer_boundary_or_between")
    assert o98.classify_outer_score(0.75, low_mean, high_mean) == (False, "outer_boundary_or_between")
    assert o98.classify_outer_score(0.750001, low_mean, high_mean) == (True, "outer_above_high")
    assert o98.classify_outer_score(math.nan, low_mean, high_mean) == (False, "outer_nonfinite_score")

    by_key = {
        nav.key("LocLow"): np.array([1.0, 0.0], dtype=np.float64),
        nav.key("LocHigh"): np.array([0.0, 1.0], dtype=np.float64),
        nav.key("AgreeLow"): np.array([0.99, 0.14106735979665894], dtype=np.float64),
        nav.key("AgreeHigh"): np.array([0.14106735979665894, 0.99], dtype=np.float64),
        nav.key("DisagreeLow"): np.array([0.14106735979665894, 0.99], dtype=np.float64),
        nav.key("Tied"): np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], dtype=np.float64),
    }
    collisions: dict[str, list[str]] = {}
    centroids, cov = s97.build_local_centroids(
        {1: [("s1", "LocLow")], 2: [("s2", "LocHigh")]},
        by_key,
        collisions,
    )
    assert cov["full_local_coverage"] is True

    # Build singleton pairs with distinct sources and exact LCP scores:
    # - ("zzzz", "AgreeLow"): 0/8 = 0.0 < 0.25 (outer below, agree -> 1)
    # - ("yyyy", "DisagreeLow"): 0/11 = 0.0 < 0.25 (outer below, disagree -> outer_veto=None, outer_only=1)
    # - ("xxxx", "Tied"): 0/4 = 0.0 < 0.25 (outer below, tie -> outer_veto=None, outer_only=1)
    # - ("abcd", "abc1"): 3/4 = 0.75 == high_mean (boundary -> abstain both)
    # - ("efgh", "ef23"): 2/4 = 0.50 between (between -> abstain both)
    # - ("ijkl", "i456"): 1/4 = 0.25 == low_mean (boundary -> abstain both)
    # - ("mnop", "mnopx"): 4/5 = 0.80 > 0.75 (outer above, missing static -> outer_veto=None, outer_only=2)
    # - paired hub ("hubp", "hubpx") / ("hubp", "other"): preserved verbatim.
    pairs = [
        ("zzzz", "AgreeLow"),
        ("yyyy", "DisagreeLow"),
        ("xxxx", "Tied"),
        ("abcd", "abc1"),
        ("efgh", "ef23"),
        ("ijkl", "i456"),
        ("mnop", "mnopx"),
        ("hubp", "hubpx"),
        ("hubp", "other"),
    ]
    _j97, outer_veto, outer_only = o98.select_with_outer_rule(
        pairs, local_means, centroids, by_key, collisions
    )
    assert [d["action"] for d in outer_veto] == [1, None, None, None, None, None, None, 2, 1]
    assert [d["action"] for d in outer_only] == [1, 1, 1, None, None, None, 2, 2, 1]
    assert [d["is_outer"] for d in outer_veto[:7]] == [True, True, True, False, False, False, True]
    assert outer_veto[3]["outer_reason"] == "outer_boundary_or_between"
    assert outer_veto[4]["outer_reason"] == "outer_boundary_or_between"
    assert outer_veto[5]["outer_reason"] == "outer_boundary_or_between"
    assert o98.verify_order_invariance(
        pairs, local_means, centroids, by_key, collisions, outer_veto, outer_only
    )


def test_saved_json_reconstructs_decisions_and_gates() -> None:
    assert JSON_PATH.exists(), "Run experiments.outer_agreement first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < o98.MAX_JSON_BYTES
    data = json.loads(raw.decode("utf-8"))

    records = data["records"]
    assert len(records) == 89
    assert len({tuple(r["pair"]) for r in records}) == 89

    j97_saved = json.loads(J97_JSON_PATH.read_text(encoding="utf-8"))["records"]
    low_mean = data["local_means"]["low_mean"]
    high_mean = data["local_means"]["high_mean"]

    singles = [r for r in records if r["group_kind"] == "singleton"]
    assert data["singletons"] == singles and len(singles) == 13

    for r, old in zip(records, j97_saved, strict=True):
        for key in ("pair", "group_kind", "score", "audit_role", "audit_expected_action"):
            assert r[key] == old[key]
        assert r["j97_veto_action"] == old["veto_action"]
        assert r["j97_veto_reason"] == old["veto_reason"]

        if r["group_kind"] != "singleton":
            assert r["is_outer"] is None
            assert r["outer_veto_action"] == old["veto_action"]
            assert r["outer_only_action"] == old["j96_action"]
        else:
            is_outer = r["score"] < low_mean or r["score"] > high_mean
            assert r["is_outer"] is is_outer
            expected_ov = old["veto_action"] if is_outer else None
            expected_oo = old["j96_action"] if is_outer else None
            assert r["outer_veto_action"] == expected_ov
            assert r["outer_only_action"] == expected_oo

    diffs = [r for r in records if r["outer_veto_action"] != r["outer_only_action"]]
    assert len(diffs) == len(data["diffs_vs_outer_only"])
    for r, d in zip(diffs, data["diffs_vs_outer_only"], strict=True):
        assert d["pair"] == r["pair"]
        assert d["outer_veto_action"] == r["outer_veto_action"]
        assert d["outer_only_action"] == r["outer_only_action"]

    assert data["invariance_ok"] is True
    for key, size in (("local", 80), ("external", 89)):
        cov = data["coverage"][key]
        full = (
            cov[key + "_total"] == cov[key + "_found"] == size
            and not cov[key + "_missing"]
            and not cov[key + "_ambiguous"]
        )
        assert full and cov[f"full_{key}_coverage"] is full

    for arm, field in (
        ("primary_outer_veto", "outer_veto_action"),
        ("j97_veto_control", "j97_veto_action"),
        ("outer_only_control", "outer_only_action"),
    ):
        def tally(rows):
            correct = sum(r[field] == r["audit_expected_action"] for r in rows)
            abstain = sum(r[field] is None for r in rows)
            return dict(
                total=len(rows),
                correct=correct,
                abstain=abstain,
                wrong=len(rows) - correct - abstain,
            )

        counts = tally(records)
        for group, attr, labels in (
            ("by_group", "group_kind", ("paired", "singleton")),
            ("by_role", "audit_role", ("cap", "adj")),
        ):
            counts[group] = {k: tally([r for r in records if r[attr] == k]) for k in labels}
        assert counts == {k: v for k, v in data["summary"][arm].items() if k != "mistakes"}

    primary = data["summary"]["primary_outer_veto"]
    gates = dict(
        primary_ge_80_correct=primary["correct"] >= 80,
        primary_zero_wrong=primary["wrong"] == 0,
        order_invariant=True,
        full_local_coverage=True,
        full_external_coverage=True,
        j97_control_reproduced=True,
    )
    assert data["gates"] == dict(gates, passed=all(gates.values()))
