"""Tests for experiments/bias_proof.py."""

from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest

from experiments.bias_proof import ANSWER_INDEX, analyze


def _verify_json_safe(result: dict) -> None:
    dumped = json.dumps(result)
    reloaded = json.loads(dumped)
    assert isinstance(reloaded, dict)


def _check_potentials(logits: np.ndarray, targets: np.ndarray, potentials: list[str], margin: Fraction) -> None:
    b = [Fraction(s) for s in potentials]
    assert len(b) == 7
    for i in range(logits.shape[0]):
        t = int(targets[i])
        lt = Fraction.from_float(float(logits[i, t]))
        for j in range(7):
            if j == t:
                continue
            lj = Fraction.from_float(float(logits[i, j]))
            assert b[t] >= b[j] + lj - lt + margin


def test_empty_inputs():
    logits = np.zeros((0, 7), dtype=np.float32)
    targets = np.zeros((0,), dtype=np.int32)
    res = analyze(logits, targets, margin=0.001)
    _verify_json_safe(res)
    for key in ("unchanged", "answer_only", "free"):
        assert res[key]["feasible"] is True
        assert res[key]["verified"] is True
        assert res[key]["potentials"] == ["0"] * 7


def test_unchanged_feasible_and_negative_self_loop():
    # Target logit is comfortably above all others.
    logits = np.zeros((2, 7), dtype=np.float32)
    logits[0, 0] = 1.0
    logits[1, 4] = 2.0
    targets = np.array([0, 4], dtype=np.int32)
    res = analyze(logits, targets, margin=0.001)
    _verify_json_safe(res)
    for key in ("unchanged", "answer_only", "free"):
        assert res[key]["feasible"] is True
        assert res[key]["verified"] is True


def test_zero_cycle_and_ties_at_margin_zero():
    # Exact tie between action 0 and action 1 across two rows:
    # row 0 wants target 0 over 1 (w = 0), row 1 wants target 1 over 0 (w = 0).
    # Feasible at margin=0 (zero cycle), infeasible at margin=0.001 (positive 2-cycle).
    logits = np.full((2, 7), -10.0, dtype=np.float32)
    logits[0, 0] = 1.0
    logits[0, 1] = 1.0
    logits[1, 0] = 1.0
    logits[1, 1] = 1.0
    targets = np.array([0, 1], dtype=np.int32)

    res0 = analyze(logits, targets, margin=0)
    _verify_json_safe(res0)
    assert res0["unchanged"]["feasible"] is True
    assert res0["answer_only"]["feasible"] is True
    assert res0["free"]["feasible"] is True

    res_pos = analyze(logits, targets, margin=0.001)
    _verify_json_safe(res_pos)
    assert res_pos["unchanged"]["feasible"] is False
    assert res_pos["answer_only"]["feasible"] is False
    assert res_pos["free"]["feasible"] is False
    cycle = res_pos["free"]["cycle"]
    assert len(cycle["edges"]) == 2
    assert Fraction(cycle["sum"]) == Fraction(2, 1000)


def test_answer_only_feasible_when_unchanged_infeasible():
    # Row 0 needs target 4 boosted over 0 by at least 1.0 + margin.
    logits = np.full((1, 7), -10.0, dtype=np.float32)
    logits[0, 0] = 1.0
    logits[0, ANSWER_INDEX] = 0.0
    targets = np.array([ANSWER_INDEX], dtype=np.int32)

    res = analyze(logits, targets, margin=0.001)
    _verify_json_safe(res)
    assert res["unchanged"]["feasible"] is False
    assert res["answer_only"]["feasible"] is True
    assert res["answer_only"]["verified"] is True
    _check_potentials(logits, targets, res["answer_only"]["potentials"], Fraction("0.001"))
    for k in range(7):
        if k != ANSWER_INDEX:
            assert res["answer_only"]["potentials"][k] == "0"
    assert res["free"]["feasible"] is True
    assert res["free"]["verified"] is True


def test_free_feasible_when_answer_only_infeasible():
    # Only action 1 needs to beat action 0; answer index 4 is irrelevant.
    logits = np.full((1, 7), -10.0, dtype=np.float32)
    logits[0, 0] = 1.0
    logits[0, 1] = 0.0
    targets = np.array([1], dtype=np.int32)

    res = analyze(logits, targets, margin=0.001)
    _verify_json_safe(res)
    assert res["unchanged"]["feasible"] is False
    assert res["answer_only"]["feasible"] is False
    assert res["free"]["feasible"] is True
    assert res["free"]["verified"] is True
    _check_potentials(logits, targets, res["free"]["potentials"], Fraction("0.001"))


def test_infeasible_two_edge_cycle():
    # 0 -> 1 needs b[1] - b[0] >= 2.0 + m
    # 1 -> 0 needs b[0] - b[1] >= -1.0 + m
    # sum = 1.0 + 2m > 0
    logits = np.full((2, 7), -100.0, dtype=np.float32)
    logits[0, 0] = 2.0
    logits[0, 1] = 0.0
    logits[1, 1] = 0.0
    logits[1, 0] = 1.0
    targets = np.array([1, 0], dtype=np.int32)

    res = analyze(logits, targets, margin=0.001)
    _verify_json_safe(res)
    assert res["free"]["feasible"] is False
    cycle = res["free"]["cycle"]
    assert len(cycle["edges"]) == 2
    assert Fraction(cycle["sum"]) == Fraction("1.002")
    assert {e["row"] for e in cycle["edges"]} == {0, 1}


def test_infeasible_three_edge_cycle():
    # 0 -> 1: w = 1.0 + m
    # 1 -> 2: w = 1.0 + m
    # 2 -> 0: w = -1.0 + m
    # sum = 1.0 + 3m > 0
    logits = np.full((3, 7), -100.0, dtype=np.float32)
    logits[0, 0] = 1.0
    logits[0, 1] = 0.0
    logits[1, 1] = 1.0
    logits[1, 2] = 0.0
    logits[2, 2] = 0.0
    logits[2, 0] = 1.0
    targets = np.array([1, 2, 0], dtype=np.int32)

    res = analyze(logits, targets, margin=0.001)
    _verify_json_safe(res)
    assert res["free"]["feasible"] is False
    cycle = res["free"]["cycle"]
    assert len(cycle["edges"]) == 3
    assert Fraction(cycle["sum"]) == Fraction("1.003")
    assert {e["row"] for e in cycle["edges"]} == {0, 1, 2}


def test_overflow_extreme_float32_values():
    fmax = np.finfo(np.float32).max
    logits = np.full((2, 7), -fmax, dtype=np.float32)
    logits[0, 0] = fmax
    logits[0, 1] = -fmax
    logits[1, 1] = fmax
    logits[1, 0] = -fmax
    targets = np.array([1, 0], dtype=np.int32)

    res = analyze(logits, targets, margin=0.001)
    _verify_json_safe(res)
    assert res["free"]["feasible"] is False
    assert Fraction(res["free"]["cycle"]["sum"]) > 0


@pytest.mark.parametrize(
    "logits,targets,margin",
    [
        (np.zeros((1, 7), dtype=np.float64), np.array([0], dtype=np.int32), 0.001),
        (np.zeros((1, 6), dtype=np.float32), np.array([0], dtype=np.int32), 0.001),
        (np.array([[np.nan] + [0.0] * 6], dtype=np.float32), np.array([0], dtype=np.int32), 0.001),
        (np.array([[np.inf] + [0.0] * 6], dtype=np.float32), np.array([0], dtype=np.int32), 0.001),
        (np.zeros((1, 7), dtype=np.float32), np.array([7], dtype=np.int32), 0.001),
        (np.zeros((1, 7), dtype=np.float32), np.array([-1], dtype=np.int32), 0.001),
        (np.zeros((1, 7), dtype=np.float32), np.array([True], dtype=np.bool_), 0.001),
        (np.zeros((1, 7), dtype=np.float32), np.array([0, 1], dtype=np.int32), 0.001),
        (np.zeros((1, 7), dtype=np.float32), np.array([0], dtype=np.int32), -0.1),
    ],
)
def test_tamper_and_invalid_inputs(logits, targets, margin):
    with pytest.raises((TypeError, ValueError)):
        analyze(logits, targets, margin=margin)


def test_restricted_cycles_have_explicit_tie_edges():
    for pairs in [[(0, 1)], [(0, 4), (4, 1)]]:
        x = np.full((len(pairs), 7), -10, np.float32)
        y = np.array([t for _, t in pairs])
        for i, (source, target) in enumerate(pairs):
            x[i, source], x[i, target] = 1, 0
        result = analyze(x, y)
        assert result["free"]["feasible"]
        for regime in ("unchanged", "answer_only"):
            edges = result[regime]["cycle"]["edges"]
            assert sum(e["row"] is None for e in edges) == 1
            for i, edge in enumerate(edges):
                assert edge["from"] == edges[i - 1]["to"]
                if edge["row"] is None:
                    assert Fraction(edge["weight"]) == 0
                    if regime == "answer_only":
                        assert ANSWER_INDEX not in (edge["from"], edge["to"])
                else:
                    assert (edge["from"], edge["to"]) == pairs[edge["row"]]
