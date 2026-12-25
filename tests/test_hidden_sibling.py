"""Unit tests for J99 hidden-sibling counterfactual stress test."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments import hidden_sibling as h99
from experiments import outer_agreement as o98
from experiments import static_agreement as s97
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/hidden-sibling.json"
J98_JSON_PATH = ROOT / "notes/results/outer-agreement.json"


def test_synthetic_mask_isolation_and_invariance() -> None:
    local_means = {1: 0.25, 2: 0.75}
    by_key = {
        nav.key("LocLow"): np.array([1.0, 0.0], dtype=np.float64),
        nav.key("LocHigh"): np.array([0.0, 1.0], dtype=np.float64),
        nav.key("FarLow"): np.array([0.99, 0.14106735979665894], dtype=np.float64),
        nav.key("NearHigh"): np.array([0.14106735979665894, 0.99], dtype=np.float64),
        nav.key("OtherLow"): np.array([0.98, 0.198997487421324], dtype=np.float64),
        nav.key("OtherHigh"): np.array([0.198997487421324, 0.98], dtype=np.float64),
    }
    collisions: dict[str, list[str]] = {}
    centroids, cov = s97.build_local_centroids(
        {1: [("s1", "LocLow")], 2: [("s2", "LocHigh")]},
        by_key,
        collisions,
    )
    assert cov["full_local_coverage"] is True

    # Two paired sources: ("hubA", ...) and ("hubB", ...), plus one natural singleton.
    pairs = [
        ("hubA", "FarLow"),
        ("hubA", "NearHigh"),
        ("hubB", "OtherLow"),
        ("hubB", "OtherHigh"),
        ("solo", "FarLow"),
    ]
    clean_j97, clean_ov, clean_oo = o98.select_with_outer_rule(
        pairs, local_means, centroids, by_key, collisions
    )
    targets, stable, inv_ok = h99.run_masked_trials(
        pairs, local_means, centroids, by_key, collisions, clean_j97, clean_ov, clean_oo
    )
    assert len(targets) == 4
    assert stable is True
    assert inv_ok is True
    for t in targets:
        assert t["group_kind"] == "singleton"
        assert t["unaffected_stable"] is True
        assert t["order_invariant"] is True
        assert t["removed_pair"] != t["retained_pair"]


def _recompute_static_choice(static_sims: dict[str, float]) -> tuple[int | None, str]:
    items = [(int(k), float(v)) for k, v in static_sims.items()]
    assert len(items) == 2
    if not all(math.isfinite(v) for _, v in items):
        return None, "static_nonfinite"
    (a1, s1), (a2, s2) = items
    if s1 > s2:
        return a1, "static_match"
    if s2 > s1:
        return a2, "static_match"
    return None, "static_tie"


def _recompute_lcp_choice(score: float, low_act: int, low_mean: float, high_act: int, high_mean: float) -> int | None:
    if not math.isfinite(score):
        return None
    d_low = abs(score - low_mean)
    d_high = abs(score - high_mean)
    if d_low < d_high:
        return low_act
    if d_high < d_low:
        return high_act
    return None


def test_saved_json_reconstructs_all_76_cases_and_gates() -> None:
    assert JSON_PATH.exists(), "Run experiments.hidden_sibling first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < h99.MAX_JSON_BYTES
    data = json.loads(raw.decode("utf-8"))

    j98 = json.loads(J98_JSON_PATH.read_text(encoding="utf-8"))
    j98_recs = j98["records"]
    j98_by_pair = {tuple(r["pair"]): r for r in j98_recs}

    # Independently derive the 76 target identities from J98 saved JSON.
    by_src: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in j98_recs:
        p = (r["pair"][0], r["pair"][1])
        by_src[nav.key(p[0])].append(p)
    expected_pairs: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    for src_key, plist in by_src.items():
        if len(plist) == 2:
            expected_pairs.add((plist[0], plist[1]))
            expected_pairs.add((plist[1], plist[0]))
    assert len(expected_pairs) == 76

    targets = data["targets"]
    assert len(targets) == 76
    actual_pairs = {(tuple(t["removed_pair"]), tuple(t["retained_pair"])) for t in targets}
    assert actual_pairs == expected_pairs

    lm = data["local_means"]
    low_act = int(lm["low_action"])
    low_mean = float(lm["low_mean"])
    high_act = int(lm["high_action"])
    high_mean = float(lm["high_mean"])

    for t in targets:
        ret_key = tuple(t["retained_pair"])
        clean_r = j98_by_pair[ret_key]
        assert t["group_kind"] == "singleton"
        assert t["score"] == clean_r["score"]
        assert t["audit_role"] == clean_r["audit_role"]
        assert t["audit_expected_action"] == clean_r["audit_expected_action"]
        assert t["clean_j98_action"] == clean_r["outer_veto_action"]
        assert t["clean_j98_reason"] == clean_r["outer_veto_reason"]
        assert t["unaffected_stable"] is True
        assert t["order_invariant"] is True

        # Recompute static choice from recorded cosine similarities.
        static_act, _static_reason = _recompute_static_choice(t["static_sims"])
        assert t["static_action"] == static_act

        # Recompute LCP choice, J97 veto, outer region, outer_veto, and outer_only.
        lcp_act = _recompute_lcp_choice(t["score"], low_act, low_mean, high_act, high_mean)
        j97_veto_act = lcp_act if (lcp_act is not None and lcp_act == static_act) else None
        assert t["masked_j97_veto_action"] == j97_veto_act

        is_outer = t["score"] < low_mean or t["score"] > high_mean
        assert t["is_outer"] is is_outer
        assert t["masked_outer_veto_action"] == (j97_veto_act if is_outer else None)
        assert t["masked_outer_only_action"] == (lcp_act if is_outer else None)

    # Recompute decision changes vs clean J98.
    expected_changes = [t for t in targets if t["masked_outer_veto_action"] != t["clean_j98_action"]]
    assert len(data["decision_changes"]) == len(expected_changes)
    for t, c in zip(expected_changes, data["decision_changes"], strict=True):
        assert c["retained_pair"] == t["retained_pair"]
        assert c["removed_pair"] == t["removed_pair"]
        assert c["masked_outer_veto_action"] == t["masked_outer_veto_action"]
        assert c["clean_j98_action"] == t["clean_j98_action"]

    # Recompute summaries for all four arms.
    for arm, field in (
        ("primary_masked_outer_veto", "masked_outer_veto_action"),
        ("masked_j97_veto_control", "masked_j97_veto_action"),
        ("masked_outer_only_control", "masked_outer_only_action"),
        ("clean_j98_control", "clean_j98_action"),
    ):
        def tally(rows):
            correct = sum(r[field] == r["audit_expected_action"] for r in rows)
            abstain = sum(r[field] is None for r in rows)
            return dict(
                total=len(rows),
                correct=correct,
                wrong=len(rows) - correct - abstain,
                abstain=abstain,
            )

        counts = tally(targets)
        counts["by_role"] = {
            role: tally([r for r in targets if r["audit_role"] == role])
            for role in ("cap", "adj")
        }
        assert counts == {k: v for k, v in data["summary"][arm].items() if k != "mistakes"}

    # Recompute gates.
    primary = data["summary"]["primary_masked_outer_veto"]
    gates = {
        "target_count_76": len(targets) == 76,
        "primary_ge_50_correct": primary["correct"] >= 50,
        "primary_zero_wrong": primary["wrong"] == 0,
        "all_unaffected_stable": data["all_unaffected_stable"] is True,
        "order_invariant": data["invariance_ok"] is True,
        "full_local_coverage": data["coverage"]["local"]["full_local_coverage"] is True,
        "full_external_coverage": data["coverage"]["external"]["full_external_coverage"] is True,
        "j98_control_reproduced": True,
    }
    assert data["gates"] == dict(gates, passed=all(gates.values()))
