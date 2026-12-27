"""CPU-only unit tests for experiments.inverse_meaning using fabricated pooled states."""
from __future__ import annotations

import sys

import numpy as np

from experiments.inverse_meaning import (
    GATE_MIN_FINAL,
    GATE_MIN_GAIN_OVER_INPUT,
    GATE_REPEAT_SANITY,
    NOUN_PAIRS,
    NUM_DEPTHS,
    build_sentences,
    score_pooled,
)


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _make_fabricated_pooled(mode: str, num_pairs: int = 16, num_depths: int = NUM_DEPTHS, dim: int = 4) -> np.ndarray:
    """Build deterministic pooled vectors [num_pairs * 4, num_depths, dim] for test scenarios.

    For each pair block:
      0 = ab_left, 1 = ab_right, 2 = ba_left, 3 = ba_right
    """
    out = np.zeros((num_pairs * 4, num_depths, dim), dtype=np.float32)
    for d in range(num_depths):
        for p in range(num_pairs):
            base = p * 4
            if mode == "bow_tie":
                # Identical vector for all 4 sentences: strict cosine margin == 0.0.
                v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                out[base : base + 4, d] = v
            elif mode == "direction_copy_trap":
                # Same direction sentences are close regardless of noun order (trap!).
                out[base + 0, d] = [1.0, 0.2, 0.0, 0.0]   # ab_left
                out[base + 2, d] = [1.0, -0.2, 0.0, 0.0]  # ba_left  (high cos with ab_left!)
                out[base + 1, d] = [0.0, 0.0, 1.0, 0.2]   # ab_right
                out[base + 3, d] = [0.0, 0.0, 1.0, -0.2]  # ba_right (high cos with ab_right!)
            elif mode == "inverse_pass":
                # Inverse paraphrase pairs (0<->3, 1<->2) are close; same-dir pairs are orthogonal.
                out[base + 0, d] = [1.0, 0.2, 0.0, 0.0]   # ab_left
                out[base + 3, d] = [1.0, -0.2, 0.0, 0.0]  # ba_right
                out[base + 1, d] = [0.0, 0.0, 1.0, 0.2]   # ab_right
                out[base + 2, d] = [0.0, 0.0, 1.0, -0.2]  # ba_left
            else:
                raise ValueError(f"unknown mode {mode}")
    return _normalize(out)


def test_noun_pairs_disjoint_and_sentence_templates():
    assert len(NOUN_PAIRS) == 16
    all_nouns = [n for pair in NOUN_PAIRS for n in pair]
    assert len(set(all_nouns)) == 32

    texts = build_sentences(NOUN_PAIRS)
    assert len(texts) == 64
    assert texts[0] == "the key is left of the box"
    assert texts[1] == "the key is right of the box"
    assert texts[2] == "the box is left of the key"
    assert texts[3] == "the box is right of the key"


def test_lazy_teacher_imports():
    for forbidden in ("eqx_zoo", "tokenizers", "huggingface_hub"):
        assert forbidden not in sys.modules, f"{forbidden} should not be imported on module import"


def test_perfect_inverse_over_bow_input_passes_gate():
    pooled = _make_fabricated_pooled("bow_tie")
    final_layer = _make_fabricated_pooled("inverse_pass")
    pooled[:, -1, :] = final_layer[:, -1, :]

    res = score_pooled(pooled)
    gate = res["gate"]
    assert res["per_depth"][0]["inverse_pair_pass"] == 0
    assert res["per_depth"][-1]["inverse_pair_pass"] == 16
    assert res["per_depth"][-1]["repeat_pair_pass"] == GATE_REPEAT_SANITY
    assert gate["gain_over_input"] == 16
    assert gate["passed"] is True


def test_direction_copy_trap_fails():
    pooled = _make_fabricated_pooled("direction_copy_trap")
    res = score_pooled(pooled)
    assert res["per_depth"][-1]["inverse_pair_pass"] == 0
    assert res["per_depth"][-1]["inverse_query_pass"] == 0
    assert res["per_depth"][-1]["repeat_pair_pass"] == 16
    assert res["gate"]["passed"] is False


def test_bow_tie_strict_margin_fails():
    pooled = _make_fabricated_pooled("bow_tie")
    res = score_pooled(pooled)
    assert res["per_depth"][-1]["inverse_pair_pass"] == 0
    assert res["per_depth"][-1]["repeat_pair_pass"] == 0
    assert res["gate"]["passed"] is False


def test_insufficient_gain_over_input_fails_gate():
    pooled = _make_fabricated_pooled("bow_tie")
    inv = _make_fabricated_pooled("inverse_pass")
    # Input layer gets 10/16, final gets 12/16 (meets final >=12, fails gain >=4).
    for p in range(10):
        pooled[p * 4 : p * 4 + 4, 0, :] = inv[p * 4 : p * 4 + 4, 0, :]
    for p in range(12):
        pooled[p * 4 : p * 4 + 4, -1, :] = inv[p * 4 : p * 4 + 4, -1, :]

    res = score_pooled(pooled)
    gate = res["gate"]
    assert gate["final_inverse_pair_pass"] == GATE_MIN_FINAL
    assert gate["input_inverse_pair_pass"] == 10
    assert gate["gain_over_input"] < GATE_MIN_GAIN_OVER_INPUT
    assert gate["pass_final_threshold"] is True
    assert gate["pass_gain_threshold"] is False
    assert gate["passed"] is False
