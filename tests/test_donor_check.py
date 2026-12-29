"""Unit tests for experiments/donor_check.py (standard library only)."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import donor_check


def test_rows_json_compatible_and_no_label_leakage() -> None:
    for split in ("calibration", "eval"):
        data = donor_check.rows(split)
        assert data
        # Must round-trip cleanly through JSON
        dumped = json.dumps(data)
        loaded = json.loads(dumped)
        assert len(loaded) == len(data)
        for row in loaded:
            assert set(row.keys()) == {
                "prompt",
                "expected",
                "pair",
                "stratum",
                "lexical_items",
            }
            assert row["expected"] in {"YES", "NO"}
            # Pair ID must not appear in prompt text
            assert row["pair"] not in row["prompt"]
            # Stratum identifier must not appear in prompt text
            assert row["stratum"] not in row["prompt"]


def test_matched_bag_of_words_and_identical_query() -> None:
    for split in ("calibration", "eval"):
        data = donor_check.rows(split)
        by_pair: dict[str, list[dict]] = defaultdict(list)
        for row in data:
            by_pair[row["pair"]].append(row)

        assert by_pair
        for pair_id, members in by_pair.items():
            assert len(members) == 2, f"Pair {pair_id} does not have 2 members"
            m0, m1 = members
            assert {m0["expected"], m1["expected"]} == {"YES", "NO"}

            # Exact same bag of words within both pair members
            bag0 = Counter(m0["prompt"].split())
            bag1 = Counter(m1["prompt"].split())
            assert bag0 == bag1, f"Bag-of-words mismatch in {pair_id}"

            # Identical final query sentence
            marker = "Question:" if "Question:" in m0["prompt"] else "Verify"
            q0 = m0["prompt"][m0["prompt"].rfind(marker) :]
            q1 = m1["prompt"][m1["prompt"].rfind(marker) :]
            assert q0 == q1, f"Final query differs in {pair_id}"


def test_split_coverage_and_tokenizer_disjointness() -> None:
    cal = donor_check.rows("calibration")
    ev = donor_check.rows("eval")

    cal_strata = {r["stratum"] for r in cal}
    ev_strata = {r["stratum"] for r in ev}
    assert cal_strata == {"depth=1", "depth=2"}
    assert ev_strata == {"depth=3", "depth=4"}
    assert cal_strata.isdisjoint(ev_strata)

    # Default seeds are deterministic
    assert donor_check.rows("calibration") == donor_check.rows("calibration", seed=804000)
    assert donor_check.rows("eval") == donor_check.rows("eval", seed=804500)

    report = donor_check.check_tokenizer_disjointness(cal, ev)
    assert report["disjoint"], f"Unexpected overlap: {report['overlap']}"


def test_fixed_baseline_and_perfect_scores() -> None:
    ev = donor_check.rows("eval")

    # Oracle answers pass gate
    perfect = donor_check.summarize(ev, [r["expected"] for r in ev])
    assert perfect["individual_accuracy"] == 1.0
    assert perfect["pair_accuracy"] == 1.0
    assert perfect["min_stratum_pair_accuracy"] == 1.0
    assert perfect["n_invalid"] == 0
    assert perfect["gate_pass"] is True

    # Fixed baselines must get 50% individual accuracy and 0% strict pair accuracy
    always_yes = donor_check.summarize(ev, ["YES"] * len(ev))
    assert always_yes["individual_accuracy"] == 0.5
    assert always_yes["pair_accuracy"] == 0.0
    assert always_yes["gate_pass"] is False

    always_no = donor_check.summarize(ev, ["NO"] * len(ev))
    assert always_no["individual_accuracy"] == 0.5
    assert always_no["pair_accuracy"] == 0.0
    assert always_no["gate_pass"] is False


def test_malformed_replies_fail_closed() -> None:
    ev = donor_check.rows("eval")
    bad_answers: list[object] = [r["expected"] for r in ev]
    # Inject a variety of malformed replies into the first few rows
    bad_values = ["", None, "yes", "YES.", "YES maybe", "TRUE", 1, "NO!"]
    for i, val in enumerate(bad_values):
        bad_answers[i] = val

    summary = donor_check.summarize(ev, bad_answers)
    assert summary["n_invalid"] == len(bad_values)
    assert summary["n_valid"] == len(ev) - len(bad_values)
    assert summary["individual_accuracy"] < 1.0
    assert summary["pair_accuracy"] < 1.0


def test_same_evidence_requires_opposite_answers_by_query():
    for split, marker in [("calibration", "Question:"), ("eval", "Verify")]:
        labels = defaultdict(set)
        for row in donor_check.rows(split):
            labels[row["prompt"].split(marker)[0]].add(row["expected"])
        assert all(v == {"YES", "NO"} for v in labels.values())
