"""Mock-tokenizer tests for experiments.binding_cases."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import binding_cases


def _make_mock_tokenizer(overrides: dict[str, list[int]] | None = None):
    cls_id = 101
    sep_id = 102
    vocab: dict[str, int] = {}
    next_id = 1000
    for word in (
        list(binding_cases.GRAMMAR_WORDS)
        + list(binding_cases.CALIBRATION_COLORS)
        + list(binding_cases.TEST_COLORS)
        + [n for pair in binding_cases.NAME_PAIRS for n in pair]
    ):
        if word not in vocab:
            vocab[word] = next_id
            next_id += 1

    overrides = overrides or {}

    def tokenize(text: str) -> list[int]:
        out = [cls_id]
        for word in text.split(" "):
            if word in overrides:
                out.extend(overrides[word])
            else:
                out.append(vocab[word])
        out.append(sep_id)
        return out

    return tokenize, vocab, cls_id, sep_id


def test_build_shapes_dtypes_and_exact_grid():
    tokenize, vocab, cls_id, sep_id = _make_mock_tokenizer()
    out = binding_cases.build(tokenize)

    ids = out["ids"]
    labels = out["labels"]
    assert isinstance(ids, np.ndarray) and ids.dtype == np.int32
    assert isinstance(labels, np.ndarray) and labels.dtype == np.int32
    assert ids.shape == (24, 8, 14)
    assert labels.shape == (24, 8)

    assert np.all(ids[:, :, 0] == cls_id)
    assert np.all(ids[:, :, 13] == sep_id)

    # Check exact first group ordering: name_flip, color_flip, query_idx.
    assert tuple(ids[0, 0]) == (
        cls_id,
        vocab["alice"],
        vocab["has"],
        vocab["red"],
        vocab["."],
        vocab["bob"],
        vocab["has"],
        vocab["blue"],
        vocab["."],
        vocab["who"],
        vocab["has"],
        vocab["red"],
        vocab["?"],
        sep_id,
    )
    assert list(labels[0]) == [0, 1, 1, 0, 0, 1, 1, 0]

    # Query token matches owner indicated by label for every row.
    for g in range(24):
        for r in range(8):
            owner_idx = binding_cases.OWNER_INDICES[labels[g, r]]
            color_idx = owner_idx + 2
            assert ids[g, r, color_idx] == ids[g, r, binding_cases.QUERY_INDEX]


def test_names_unique_and_content_disjoint():
    names = [n for pair in binding_cases.NAME_PAIRS for n in pair]
    assert len(names) == 48
    assert len(set(names)) == 48
    assert all(n.islower() and n.isalpha() for n in names)

    tokenize, vocab, _, _ = _make_mock_tokenizer()
    binding_cases.build(tokenize)

    cal_ids = {vocab[n] for pair in binding_cases.NAME_PAIRS[:8] for n in pair} | {
        vocab[c] for c in binding_cases.CALIBRATION_COLORS
    }
    test_ids = {vocab[n] for pair in binding_cases.NAME_PAIRS[8:] for n in pair} | {
        vocab[c] for c in binding_cases.TEST_COLORS
    }
    assert cal_ids.isdisjoint(test_ids)


def test_rejects_multi_token_name():
    tokenize, _, _, _ = _make_mock_tokenizer(overrides={"alice": [2000, 2001]})
    with pytest.raises(ValueError, match="length 14"):
        binding_cases.build(tokenize)


def test_rejects_overlapping_content_ids():
    tokenize, vocab, _, _ = _make_mock_tokenizer()
    # Force a test name to share the ID of a calibration name.
    overlap_tok, _, _, _ = _make_mock_tokenizer(overrides={"amy": [vocab["alice"]]})
    with pytest.raises(ValueError, match="unique"):
        binding_cases.build(overlap_tok)
