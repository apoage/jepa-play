"""Counterfactual color-owner binding cases for MiniLM head screening.

Builds a fixed 24-group x 8-row grid of short binding questions with no
padding. The first 8 groups use calibration names and red/blue colors; the
last 16 groups use disjoint test names and green/black colors.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

CALIBRATION_GROUPS = 8
TEST_GROUPS = 16
TOTAL_GROUPS = CALIBRATION_GROUPS + TEST_GROUPS
ROWS_PER_GROUP = 8
SEQ_LEN = 14
OWNER_INDICES = (1, 5)
QUERY_INDEX = 11

CALIBRATION_COLORS = ("red", "blue")
TEST_COLORS = ("green", "black")
GRAMMAR_WORDS = ("has", ".", "who", "?")

NAME_PAIRS: tuple[tuple[str, str], ...] = (
    # Calibration (8 pairs)
    ("alice", "bob"),
    ("mary", "john"),
    ("anna", "mark"),
    ("emma", "paul"),
    ("kate", "mike"),
    ("lisa", "dave"),
    ("sara", "tom"),
    ("jane", "sam"),
    # Test (16 pairs)
    ("amy", "ben"),
    ("kim", "dan"),
    ("lucy", "jack"),
    ("maya", "nick"),
    ("nina", "alex"),
    ("rosa", "carl"),
    ("tina", "eric"),
    ("zoe", "adam"),
    ("beth", "ryan"),
    ("eva", "luke"),
    ("helen", "peter"),
    ("julia", "david"),
    ("laura", "james"),
    ("megan", "kevin"),
    ("rachel", "steve"),
    ("susan", "henry"),
)


def _validate_name_pairs(pairs: tuple[tuple[str, str], ...]) -> None:
    if len(pairs) != TOTAL_GROUPS:
        raise ValueError(f"Expected {TOTAL_GROUPS} name pairs, got {len(pairs)}")
    names = [name for pair in pairs for name in pair]
    if len(set(names)) != 2 * TOTAL_GROUPS:
        raise ValueError("All names in NAME_PAIRS must be unique")
    for name in names:
        if not name.islower() or not name.isalpha():
            raise ValueError(f"Name must be lower-case alphabetic: {name!r}")


def _single_word_id(
    tokenize: Callable[[str], list[int]],
    word: str,
    cls_id: int,
    sep_id: int,
) -> int:
    toks = list(tokenize(word))
    if len(toks) != 3:
        raise ValueError(
            f"Word {word!r} must tokenize to 3 IDs [CLS, id, SEP], got {toks!r}"
        )
    if toks[0] != cls_id or toks[2] != sep_id:
        raise ValueError(
            f"Word {word!r} specials {toks[0], toks[2]} do not match "
            f"expected {(cls_id, sep_id)}"
        )
    return int(toks[1])


def render_sentence(owner0: str, color0: str, owner1: str, color1: str, query: str) -> str:
    """Format the fixed binding template."""
    return f"{owner0} has {color0} . {owner1} has {color1} . who has {query} ?"


def build(tokenize: Callable[[str], list[int]]) -> dict[str, Any]:
    """Build tokenized binding cases and binary owner-position labels.

    Args:
        tokenize: Callable mapping text -> list[int] including [CLS] and [SEP].

    Returns:
        Dict with:
          - "ids": int32 numpy array of shape (24, 8, 14)
          - "labels": int32 numpy array of shape (24, 8), 0=left owner, 1=right owner
    """
    _validate_name_pairs(NAME_PAIRS)

    ids = np.empty((TOTAL_GROUPS, ROWS_PER_GROUP, SEQ_LEN), dtype=np.int32)
    labels = np.empty((TOTAL_GROUPS, ROWS_PER_GROUP), dtype=np.int32)

    cls_id: int | None = None
    sep_id: int | None = None
    word_ids: dict[str, int] = {}

    for group_idx, (name_a, name_b) in enumerate(NAME_PAIRS):
        colors = CALIBRATION_COLORS if group_idx < CALIBRATION_GROUPS else TEST_COLORS
        c0, c1 = colors
        row_idx = 0
        for name_flip in (0, 1):
            owner0, owner1 = (name_b, name_a) if name_flip else (name_a, name_b)
            for color_flip in (0, 1):
                color0, color1 = (c1, c0) if color_flip else (c0, c1)
                for query_idx in (0, 1):
                    query = c1 if query_idx else c0
                    text = render_sentence(owner0, color0, owner1, color1, query)
                    toks = list(tokenize(text))
                    if len(toks) != SEQ_LEN:
                        raise ValueError(
                            f"Sentence {text!r} must tokenize to length {SEQ_LEN}, "
                            f"got {len(toks)}"
                        )
                    if cls_id is None:
                        cls_id = int(toks[0])
                        sep_id = int(toks[-1])
                    elif toks[0] != cls_id or toks[-1] != sep_id:
                        raise ValueError(
                            f"Sentence {text!r} specials {(toks[0], toks[-1])} do not "
                            f"match expected {(cls_id, sep_id)}"
                        )

                    words = text.split(" ")
                    if len(words) != SEQ_LEN - 2:
                        raise ValueError(
                            f"Expected {SEQ_LEN - 2} space-delimited words, got {len(words)}"
                        )
                    for pos, word in enumerate(words, start=1):
                        if word not in word_ids:
                            word_ids[word] = _single_word_id(tokenize, word, cls_id, sep_id)
                        if int(toks[pos]) != word_ids[word]:
                            raise ValueError(
                                f"Token mismatch in {text!r} at pos {pos} ({word!r}): "
                                f"sentence has {toks[pos]}, word gives {word_ids[word]}"
                            )

                    ids[group_idx, row_idx] = np.asarray(toks, dtype=np.int32)
                    labels[group_idx, row_idx] = np.int32(color_flip ^ query_idx)
                    row_idx += 1

    # Validate unique name token IDs and disjoint content IDs across cal/test.
    cal_name_ids = {
        word_ids[name] for pair in NAME_PAIRS[:CALIBRATION_GROUPS] for name in pair
    }
    test_name_ids = {
        word_ids[name] for pair in NAME_PAIRS[CALIBRATION_GROUPS:] for name in pair
    }
    all_name_ids = [
        word_ids[name] for pair in NAME_PAIRS for name in pair
    ]
    if len(set(all_name_ids)) != len(all_name_ids):
        raise ValueError("All name token IDs must be unique")

    cal_color_ids = {word_ids[c] for c in CALIBRATION_COLORS}
    test_color_ids = {word_ids[c] for c in TEST_COLORS}
    cal_content = cal_name_ids | cal_color_ids
    test_content = test_name_ids | test_color_ids
    overlap = cal_content & test_content
    if overlap:
        raise ValueError(
            f"Calibration and test content token IDs must be disjoint, overlap: {sorted(overlap)}"
        )

    return {"ids": ids, "labels": labels}
