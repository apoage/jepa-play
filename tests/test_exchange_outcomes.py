"""Tests for experiments.exchange_outcomes."""
from collections import Counter
import re

import pytest

from experiments import exchange_outcomes as eo


def _tokens(text):
    return re.findall(r"[A-Za-z]+", text)


@pytest.mark.parametrize("split,expected_depths", [
    ("calibration", {0, 1}),
    ("eval", {1, 2}),
])
def test_structure_and_no_duplicates(split, expected_depths):
    rows = eo.cases(split)
    assert len(rows) == 48 * 2 * len(expected_depths)
    assert {r["depth"] for r in rows} == expected_depths
    prompts = [r["prompt"] for r in rows]
    assert len(prompts) == len(set(prompts))

    by_pair = {}
    for r in rows:
        assert set(r) == {"prompt", "candidates", "correct", "pair", "depth", "initial"}
        assert len(r["candidates"]) == 6
        assert r["candidates"] == sorted(r["candidates"])
        assert 0 <= r["correct"] < 6
        assert 0 <= r["initial"] < 6
        by_pair.setdefault((r["depth"], r["pair"]), []).append(r)

    for depth in expected_depths:
        depth_pairs = [g for (d, _), g in by_pair.items() if d == depth]
        assert len(depth_pairs) == 48
        for group in depth_pairs:
            assert len(group) == 2
            a, b = group
            assert a["candidates"] == b["candidates"]
            assert Counter(_tokens(a["prompt"])) == Counter(_tokens(b["prompt"]))


def test_public_cases_drops_private_keys():
    for split in ("calibration", "eval"):
        pub = eo.public_cases(split)
        full = eo.cases(split)
        assert len(pub) == len(full)
        for p, f in zip(pub, full, strict=True):
            assert set(p) == {"prompt", "candidates"}
            assert p["prompt"] == f["prompt"]
            assert p["candidates"] == f["candidates"]


def test_independent_replay():
    for split in ("calibration", "eval"):
        for r in eo.cases(split):
            assert isinstance(r["candidates"][r["correct"]], str)
            assert isinstance(r["candidates"][r["initial"]], str)
            if r["depth"] == 0:
                assert r["correct"] == r["initial"]
            else:
                assert r["correct"] != r["initial"]


def test_score_perfect_and_initial_baseline():
    for split in ("calibration", "eval"):
        rows = eo.cases(split)
        perfect = eo.score(split, [r["correct"] for r in rows])
        assert perfect["passed"] is True
        assert perfect["invalid"] == 0
        assert perfect["correct"] == len(rows)
        for depth, d in perfect["depths"].items():
            assert d["pairs"] == 48
            assert d["complete"] == 48
            assert d["invalid"] == 0
            assert d["correct"] == 96
            assert d["passed"] is True
            assert d["initial"] == (48 if depth == 0 else 0)

        unchanged = eo.score(split, [r["initial"] for r in rows])
        assert unchanged["passed"] is False
        for depth, d in unchanged["depths"].items():
            if depth == 0:
                assert d["complete"] == 48
                assert d["passed"] is True
            else:
                assert d["complete"] == 0
                assert d["passed"] is False


def test_score_malformed_choices():
    rows = eo.cases("calibration")
    valid = [r["correct"] for r in rows]

    with pytest.raises(ValueError):
        eo.score("unknown", valid)
    with pytest.raises(ValueError):
        eo.score("calibration", "not a list")
    with pytest.raises(ValueError):
        eo.score("calibration", valid[:-1])
    with pytest.raises(ValueError):
        eo.score("calibration", [True] + valid[1:])
    with pytest.raises(ValueError):
        eo.score("calibration", [-1] + valid[1:])
    with pytest.raises(ValueError):
        eo.score("calibration", [6] + valid[1:])
    with pytest.raises(ValueError):
        eo.score("calibration", ["0"] + valid[1:])

    with_none = [None] + valid[1:]
    res = eo.score("calibration", with_none)
    assert res["invalid"] == 1
    assert res["correct"] == len(rows) - 1


def test_program_cannot_be_read_off_question_and_parse_answer_independently():
    for split in ('calibration', 'eval'):
        programs = {}
        for row in eo.cases(split):
            facts = row['prompt'].split('. ')
            owners = {}
            for line in facts[:3]:
                name, _, _, obj = line.split()
                owners[name] = obj
            question = facts[-1]
            order = [w for w in _tokens(question) if w in owners]
            assert len(order) == 3
            for line in facts[3:-1]:
                a, _, b, *_ = line.split()
                owners[a], owners[b] = owners[b], owners[a]
            label = ', '.join(owners[name] for name in order)
            assert label == row['candidates'][row['correct']]
            if row['depth']:
                key = (*facts[:3], question, row['depth'])
                programs.setdefault(key, set()).add(label)
        assert all(len(labels) == 2 for labels in programs.values())
