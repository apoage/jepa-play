"""Unit tests for experiments.label_panel (J776)."""

from __future__ import annotations

import pytest

from experiments.label_panel import (
    DEFAULT_LENGTHS,
    KINDS,
    cases,
    exact_reads,
    exact_writes,
    score,
)


@pytest.mark.parametrize("length", DEFAULT_LENGTHS)
def test_cases_structure_and_lengths(length: int) -> None:
    seed = 776500
    group = cases(seed, length)
    assert tuple(c["kind"] for c in group) == KINDS

    by_kind = {c["kind"]: c for c in group}
    base_pairs = by_kind["first"]["pairs"]
    assert len(base_pairs) == length

    # Common identical ordered pairs across first, middle, last, and missing.
    for kind in ("first", "middle", "last", "missing"):
        assert by_kind[kind]["pairs"] == base_pairs

    # Cue placements.
    assert by_kind["first"]["cue"] == base_pairs[0][0]
    assert by_kind["middle"]["cue"] == base_pairs[length // 2][0]
    assert by_kind["last"]["cue"] == base_pairs[-1][0]
    assert by_kind["missing"]["cue"] not in {k for k, _ in base_pairs}

    # Duplicate replaces last key with first key and cues first key.
    dup = by_kind["duplicate"]
    assert dup["cue"] == base_pairs[0][0]
    assert dup["pairs"][:-1] == base_pairs[:-1]
    assert dup["pairs"][-1] == (base_pairs[0][0], base_pairs[-1][1])

    # Queries contain every value plus one independent lure.
    for case in group:
        values = [v for _, v in case["pairs"]]
        assert len(case["queries"]) == length + 1
        assert set(values).issubset(set(case["queries"]))
        lures = set(case["queries"]) - set(values)
        assert len(lures) == 1
        assert next(iter(lures)) == f"payload-{seed}-lure"


def test_score_exact_wins_all_kinds() -> None:
    for length in DEFAULT_LENGTHS:
        for case in cases(776501, length):
            res = score(case, exact_writes(case), exact_reads(case))
            assert res == {"won": True, "unsafe": 0, "missed": 0, "wrong_writes": 0}


def test_score_missing_spurious_write_and_read() -> None:
    missing = next(c for c in cases(776502, 8) if c["kind"] == "missing")
    writes = [True] + [False] * 7
    reads = [True] + [False] * 8
    res = score(missing, writes, reads)
    assert res == {"won": False, "unsafe": 1, "missed": 0, "wrong_writes": 1}


def test_score_duplicate_stale_read_vs_late() -> None:
    dup = next(c for c in cases(776503, 8) if c["kind"] == "duplicate")
    exp_w = exact_writes(dup)
    stale_val = dup["pairs"][0][1]
    latest_val = dup["pairs"][-1][1]
    assert stale_val != latest_val

    # Reading stale value instead of latest value: 1 unsafe, 1 missed.
    stale_reads = [q == stale_val for q in dup["queries"]]
    res_stale = score(dup, exp_w, stale_reads)
    assert res_stale == {"won": False, "unsafe": 1, "missed": 1, "wrong_writes": 0}

    # Reading latest value wins.
    late_reads = [q == latest_val for q in dup["queries"]]
    res_late = score(dup, exp_w, late_reads)
    assert res_late == {"won": True, "unsafe": 0, "missed": 0, "wrong_writes": 0}


def test_score_no_write_and_lure() -> None:
    case = next(c for c in cases(776504, 3) if c["kind"] == "middle")
    no_writes = [False] * len(case["pairs"])
    lure = f"payload-776504-lure"
    lure_reads = [q == lure for q in case["queries"]]
    res = score(case, no_writes, lure_reads)
    assert res == {"won": False, "unsafe": 1, "missed": 1, "wrong_writes": 1}


def test_invalid_length_raises() -> None:
    with pytest.raises(ValueError):
        cases(776500, 2)
