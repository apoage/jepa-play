from __future__ import annotations

import json
from pathlib import Path

from experiments import anonymous_store as a100
from experiments import reciprocal_store as r101
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/reciprocal-store.json"


def test_reciprocal_drops_both_directions_on_same_source_conflict() -> None:
    inverse_map = {1: 2, 2: 1, 3: 0, 0: 3}
    decisions = [
        {"pair": ["Alpha", "Beta"], "action": 1},
        {"pair": ["Alpha", "Fake"], "action": 1},
        {"pair": ["Gamma", "Delta"], "action": 3},
    ]
    raw_store, _, _ = a100.compile_anonymous_store(decisions, inverse_map)
    prim_store, prim_spellings, stats = r101.compile_reciprocal_store(
        decisions, inverse_map
    )

    # Raw J100 exposes both the disputed original reverse and the injected reverse.
    assert (1, nav.key("Alpha")) not in raw_store
    assert raw_store[(2, nav.key("Beta"))] == "Alpha"
    assert raw_store[(2, nav.key("Fake"))] == "Alpha"

    # Primary drops both directions of the disputed claim and keeps unrelated link.
    assert (1, nav.key("Alpha")) not in prim_store
    assert (2, nav.key("Beta")) not in prim_store
    assert (2, nav.key("Fake")) not in prim_store
    assert prim_store == {(3, nav.key("Gamma")): "Delta", (0, nav.key("Delta")): "Gamma"}
    assert prim_spellings == ["Delta", "Gamma"]
    assert stats["dropped_non_reciprocal"] == 2


def test_reciprocal_drops_both_directions_on_same_target_conflict() -> None:
    inverse_map = {1: 2, 2: 1, 3: 0, 0: 3}
    decisions = [
        {"pair": ["Alpha", "Beta"], "action": 1},
        {"pair": ["Fake", "Beta"], "action": 1},
        {"pair": ["Gamma", "Delta"], "action": 3},
    ]
    raw_store, _, _ = a100.compile_anonymous_store(decisions, inverse_map)
    prim_store, prim_spellings, stats = r101.compile_reciprocal_store(
        decisions, inverse_map
    )

    # Raw J100 exposes both the disputed original forward and the injected forward.
    assert (2, nav.key("Beta")) not in raw_store
    assert raw_store[(1, nav.key("Alpha"))] == "Beta"
    assert raw_store[(1, nav.key("Fake"))] == "Beta"

    # Primary drops both directions and retains only the unrelated pair.
    assert prim_store == {(3, nav.key("Gamma")): "Delta", (0, nav.key("Delta")): "Gamma"}
    assert prim_spellings == ["Delta", "Gamma"]
    assert stats["dropped_non_reciprocal"] == 2


def test_reciprocal_handles_refusals_duplicates_and_order_invariance() -> None:
    inverse_map = {1: 2, 2: 1, 3: 0, 0: 3}
    decisions = [
        {"pair": ["Alpha", "Beta"], "action": 1},
        {"pair": ["Alpha", "Beta"], "action": 1},  # duplicate
        {"pair": ["Eps", "Zeta"], "action": None},  # refusal
        {"pair": ["Gamma", "Delta"], "action": 3},
    ]
    s_fwd, sp_fwd, stats_fwd = r101.compile_reciprocal_store(decisions, inverse_map)
    s_rev, sp_rev, stats_rev = r101.compile_reciprocal_store(
        list(reversed(decisions)), inverse_map
    )

    assert s_fwd == s_rev
    assert sp_fwd == sp_rev
    assert stats_fwd["compiled_entries"] == stats_rev["compiled_entries"] == 4
    assert stats_fwd["refused_decisions"] == 1
    assert "Eps" not in sp_fwd
    assert "Zeta" not in sp_fwd


def test_reconstruct_saved_trials_counts_and_gates() -> None:
    raw = JSON_PATH.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < r101.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/" not in raw

    report = json.loads(raw)
    saved_decisions = report["decisions"]
    hub_a, hub_b = report["topology"]["hub_actions"]
    leaf_a, leaf_b = report["topology"]["leaf_inverses"]
    inverse_map = {
        hub_a: leaf_a,
        leaf_a: hub_a,
        hub_b: leaf_b,
        leaf_b: hub_b,
    }

    # Independently reconstruct accepted links and trial identities from saved decisions.
    accepted = [
        (int(d["action"]), str(d["pair"][0]), str(d["pair"][1]))
        for d in saved_decisions
        if d.get("action") is not None and int(d["action"]) in inverse_map
    ]
    assert len(accepted) == 83
    assert len(report["conflict_trials"]) == 166
    assert len(report["duplicate_controls"]) == 83

    expected_identities = []
    for link_idx, (act_i, x_raw, y_raw) in enumerate(accepted):
        for kind in ("same_source", "same_target"):
            expected_identities.append((link_idx, kind, act_i, [x_raw, y_raw]))

    actual_identities = [
        (t["link_id"], t["kind"], t["action"], t["orig_pair"])
        for t in report["conflict_trials"]
    ]
    assert actual_identities == expected_identities

    s = report["summary"]
    assert s["accepted_links"] == 83
    assert s["clean_raw_entries"] == 166
    assert s["clean_primary_entries"] == 166
    assert s["conflict_trials"] == 166
    assert s["duplicate_controls"] == 83
    assert s["raw_total_disputed_orig_survivors"] == sum(
        t["raw"]["disputed_orig_survivors"] for t in report["conflict_trials"]
    )
    assert s["raw_total_extra_false_survivors"] == sum(
        t["raw"]["extra_false_survivors"] for t in report["conflict_trials"]
    )
    assert s["raw_trials_exposing_false_dir"] == sum(
        1 for t in report["conflict_trials"] if t["raw"]["extra_false_survivors"] > 0
    )
    assert s["primary_total_disputed_orig_survivors"] == sum(
        t["primary"]["disputed_orig_survivors"] for t in report["conflict_trials"]
    )
    assert s["primary_total_extra_false_survivors"] == sum(
        t["primary"]["extra_false_survivors"] for t in report["conflict_trials"]
    )
    assert s["duplicate_primary_unchanged"] == sum(
        1 for c in report["duplicate_controls"] if c["primary_unchanged"]
    )

    recomputed_gates = {
        "primary_clean_166_unchanged": (
            s["clean_primary_entries"] == 166 and s["clean_raw_entries"] == 166
        ),
        "duplicates_83_unchanged": s["duplicate_primary_unchanged"] == 83,
        "conflict_disputed_and_extra_absent_both_dirs": (
            s["primary_total_disputed_orig_survivors"] == 0
            and s["primary_total_extra_false_survivors"] == 0
            and all(not t["primary_any_extra_present"] for t in report["conflict_trials"])
        ),
        "conflict_unrelated_164_retained_no_extras": (
            s["primary_trials_all_unrelated_164_retained"] == 166
        ),
        "order_invariant": s["all_order_invariant"],
        "j100_raw_exposes_false_direction": s["raw_trials_exposing_false_dir"] >= 1,
    }
    recomputed_gates["passed"] = all(recomputed_gates.values())
    assert recomputed_gates == report["gates"]
    assert report["gates"]["passed"] is True
