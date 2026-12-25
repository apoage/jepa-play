"""Tests for J87 deferred value verification (name-blind presence probes)."""
from __future__ import annotations

import json
from collections import Counter
from itertools import permutations

import pytest
from pathlib import Path

from experiments import defer_check as dc
from experiments import latent_inverse as li

ROOT = Path(__file__).resolve().parents[1]
J85_JSON = ROOT / "notes/results/state-probes.json"
J86_JSON = ROOT / "notes/results/extra-links.json"
J87_JSON = ROOT / "notes/results/defer-check.json"


class _NamePoisonedLookup:
    """Raises if returned value is inspected as a string (tests name-blindness)."""

    def __init__(self, table: dict[tuple[int, str], object], words: set[str]) -> None:
        self._table = table
        self.words = words
        self.calls = 0

    def lookup(self, action: int, word: str) -> object | None:
        self.calls += 1
        return self._table.get((action, word))


def test_name_blind_estimator_and_read_accounting() -> None:
    sentinel = object()  # non-str sentinel: any string operation would raise
    raw = _NamePoisonedLookup({(0, "w"): sentinel, (2, "w"): sentinel}, {"w"})
    action_cands = {
        0: frozenset({10, 11}),
        1: frozenset({11}),
        2: frozenset({11, 12}),
        3: frozenset({12}),
    }
    est, vocab, stats = dc.make_deferred_state_estimator(raw, action_cands, n_actions=4)
    assert "w" in vocab
    assert est("w") == 11
    # Exhausted all 4 actions since intersection never became empty.
    assert raw.calls == 4
    assert stats["calls"] == 1
    assert stats["probes"] == 4
    assert stats["successes"] == 2
    assert stats["empty_intersection_early_stops"] == 0


def test_contradiction_early_stop() -> None:
    sentinel = object()
    raw = _NamePoisonedLookup(
        {(0, "w"): sentinel, (1, "w"): sentinel, (2, "w"): sentinel}, {"w"}
    )
    action_cands = {
        0: frozenset({10}),
        1: frozenset({11}),  # disjoint from {10} -> stop here
        2: frozenset({10}),
        3: frozenset({10}),
    }
    est, _vocab, stats = dc.make_deferred_state_estimator(raw, action_cands, n_actions=4)
    assert est("w") is None
    assert raw.calls == 2
    assert stats["probes"] == 2
    assert stats["successes"] == 2
    assert stats["empty_intersection_early_stops"] == 1


def test_guarded_execution_wiring() -> None:
    class _DummyRaw:
        words = {"a", "b"}

        def __init__(self) -> None:
            self.calls = 0

        def lookup(self, action: int, word: str) -> str | None:
            self.calls += 1
            if (action, word) == (0, "a"):
                return "b"
            if (action, word) == (1, "b"):
                return "a"
            return None

    class _DummyBase:
        perm = [0, 1]
        navigator = None
        missing_state = -1
        renderer = None

    raw = _DummyRaw()
    arm_sys, guard, stats = dc.make_deferred_system(
        _DummyBase(), raw, {0: 1, 1: 0}, {0: frozenset({0}), 1: frozenset({1})}
    )
    assert arm_sys.local_familiar is guard
    assert isinstance(guard, li.LatentInverseGuardLookup)
    # Estimator uses raw directly (1 call per action, 0 guard calls).
    assert arm_sys.estimate_local("a") == 0
    assert raw.calls == 2
    assert guard.guard_calls == 0
    assert stats["probes"] == 2
    # Execution goes through J84 guard (checks forward + inverse = 2 raw calls).
    assert arm_sys.local_familiar.lookup(0, "a") == "b"
    assert guard.guard_calls == 1
    assert guard.reciprocal_accepts == 1
    assert raw.calls == 4


def _read_report(path):
    for artifact in (path, path.with_suffix(".md")):
        assert artifact.is_file() and 0 < artifact.stat().st_size < 1_000_000
    return json.loads(path.read_text())


def _audit(report):
    cfg = report["config"]
    assert (cfg["nav_seed"], cfg["visual_seed"], cfg["depth"]) == (23, 25, 2)
    assert cfg["teacher"] is cfg["external_store"] is False
    assert cfg["raw_call_ratio_max"] == 0.85
    expected85, expected86 = {}, {}
    edges = [(0, 1), (1, 0), (0, 2), (2, 0)]
    for i in range(40):
        for s, d in permutations(range(3), 2):
            expected85[i, s, d, -1] = "clean"
            expected86[i, i, s, d, -1, -1] = "clean"
            steps = [(s, d)] if 0 in (s, d) else [(s, 0), (0, d)]
            for e, edge in enumerate(edges):
                expected85[i, s, d, e] = (
                    "affected" if edge in steps else
                    "inverse" if edge[::-1] in steps else "independent"
                )
                if s in edge:
                    ep = int(s == edge[0])
                    expected86[i, (i + 2 * ep) % 40, s, d, e, ep] = "conflict"

    a, b = report["j85_substitution"], report["j86_extra_links"]
    gates = {}
    for key, arm, expected, ref, base, early in (
        ("j85", a, expected85, J85_JSON, 17280, 12640),
        ("j86", b, expected86, J86_JSON, 10720, 7280),
    ):
        assert cfg[key + "_exhaustive_raw_ref"] == base
        assert cfg[key + "_early_raw_ref"] == early
        n = len(expected)
        assert len(arm["cases"]) == arm["total_queries"] == n
        counts = {c: Counter() for c in set(expected.values())}
        results = {}
        segments = 0
        for index, row in enumerate(arm["cases"]):
            identity = tuple(row[1:-4])
            cat, outcome, length, bad = row[-4:]
            assert row[0] == index and expected[identity] == cat
            assert length in (1, 2) and bad >= 0
            counts[cat].update([outcome, "total"])
            counts[cat]["incorrect_facts"] += bad
            results[identity] = outcome
            segments += length
        assert results.keys() == expected.keys()
        assert arm["summary"].keys() == counts.keys()
        for cat, values in counts.items():
            assert Counter(arm["summary"][cat]) == values
        totals = Counter(results.values())
        assert arm["total_abstain"] == totals["abstain"]
        assert arm["total_incorrect"] == totals["incorrect"] + totals["silent_wrong"]
        assert arm["incorrect_emitted_facts"] == sum(c["incorrect_facts"] for c in counts.values())
        assert segments == arm["segments_emitted"] == arm["visuals_rendered"]
        # In this substitution fixture the third read repeats y, ending each rejection.
        assert arm["raw_read_calls_incl_probes"] == (
            arm["probe_calls"] + 2 * arm["reciprocal_accepts"]
            + 4 * arm["witness_accepts"] + 3 * arm["guard_rejections"]
        )
        if arm is a:
            assert arm["total_correct"] == totals["correct"]
        else:
            assert arm["total_correct_clean"] == counts["clean"]["correct"]
            assert arm["total_correct_unflagged"] == totals["correct_unflagged"]
        source = json.loads(ref.read_text())
        for label, field in (("early", "primary_cases"), ("exhaustive", "exhaustive_cases")):
            rows = source[field]
            baseline = {tuple(r[1:-4]): r[-3] for r in rows}
            assert len(rows) == n and baseline.keys() == results.keys()
            matches = sum(v == baseline[k] for k, v in results.items())
            transitions = Counter(v + "_to_" + baseline[k] for k, v in results.items())
            assert report["paired"][key + "_vs_" + label] == dict(
                paired_cases=n, exact_outcome_matches=matches,
                outcome_mismatches=n - matches, transitions=dict(transitions)
            )
            if label == "exhaustive":
                gates[f"{key}_reproduces_exhaustive_all_{n}"] = matches == n
        gates[key + "_raw_calls_le_85pct_exhaustive"] = arm["raw_read_calls_incl_probes"] <= 0.85 * base
    gates.update(
        j85_880_correct_320_affected_abstain=a["total_correct"] == 880 and a["summary"]["affected"]["abstain"] == 320,
        j86_240_clean_correct_640_conflict_abstain=b["total_correct_clean"] == 240 and b["summary"]["conflict"]["abstain"] == 640,
        zero_wrong_finals_both=not any(x["total_incorrect"] for x in (a, b)),
        zero_incorrect_emitted_facts_both=not any(x["incorrect_emitted_facts"] for x in (a, b)),
        visual_coverage_complete_both=all(x["visual_ids_match_text_ids"] for x in (a, b)),
    )
    gates["passed"] = all(gates.values())
    assert gates == report["gates"] and gates["passed"]


def test_saved_json_independent_reconstruction_and_gates(tmp_path):
    _audit(_read_report(J87_JSON))
    with pytest.raises(AssertionError):
        _read_report(tmp_path / "missing.json")


@pytest.mark.parametrize("damage", ["fact", "visual", "summary", "gate"])
def test_audit_rejects_stale_results(damage):
    report = _read_report(J87_JSON)
    arm = report["j86_extra_links"]
    if damage == "fact":
        arm["cases"][-1][-1] += 1
    elif damage == "visual":
        arm["visual_ids_match_text_ids"] = False
    elif damage == "summary":
        arm["summary"]["conflict"]["abstain"] -= 1
    else:
        report["gates"]["passed"] = False
    with pytest.raises(AssertionError):
        _audit(report)
