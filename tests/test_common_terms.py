"""Unit tests for experiments/common_terms.py (CPU, standard library only)."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import common_terms, donor_check

_PLAIN_WORD_RE = re.compile(r"^[a-z]+$")


def _split_source_lexical_terms(split: str) -> set[str]:
    spec = donor_check.SPLIT_SPECS[split]
    terms: set[str] = set()
    for pair in spec["sources"]:
        terms.update(pair)
    for pair in spec["keys"]:
        terms.update(pair)
    for pair in spec["signs"]:
        terms.update(pair)
    for line in spec["distractors"]:
        terms.update(donor_check._extract_distractor_lexical(line))
    return terms


def _split_template_words(split: str) -> set[str]:
    spec = donor_check.SPLIT_SPECS[split]
    chunks = [
        spec["template_prefix"],
        spec["template_claim"].replace("{source}", " ").replace("{key}", " ").replace("{sign}", " "),
        spec["template_query"].replace("{query_key}", " "),
    ]
    words: set[str] = set()
    for chunk in chunks:
        words.update(re.findall(r"[A-Za-z0-9_]+", chunk))
    # Distractor category labels retained verbatim in prompts
    for line in spec["distractors"]:
        label = line.split(":", 1)[0].split()[-1]
        words.add(label)
    return words


def test_mappings_cover_all_lexical_terms_plain_and_disjoint() -> None:
    cal_map = common_terms.lexical_mapping("calibration")
    eval_map = common_terms.lexical_mapping("eval")

    for split, mapping in (("calibration", cal_map), ("eval", eval_map)):
        expected_keys = _split_source_lexical_terms(split)
        assert set(mapping.keys()) == expected_keys

        # Plain lower-case single words, no underscore, no same-split collisions
        values = list(mapping.values())
        assert len(values) == len(set(values)), f"Collision in {split}"
        for val in values:
            assert "_" not in val
            assert _PLAIN_WORD_RE.match(val), f"Non-plain word {val!r} in {split}"

        # No template word inadvertently targeted for replacement
        template_words = _split_template_words(split)
        assert set(mapping.keys()).isdisjoint(template_words)
        assert {w.lower() for w in template_words}.isdisjoint(set(mapping.keys()))

    # No shared target terms across splits
    assert set(cal_map.values()).isdisjoint(set(eval_map.values()))


def test_v3_rows_deterministic_and_preserves_structure() -> None:
    for split, seed in (("calibration", 804000), ("eval", 804500)):
        base = donor_check.rows(split, seed=seed)
        v3 = common_terms.v3_rows(split)
        v3_again = common_terms.v3_rows(split)
        assert v3 == v3_again
        assert len(v3) == len(base)

        mapping = common_terms.lexical_mapping(split)
        old_terms = set(mapping.keys())

        for b_row, r_row in zip(base, v3):
            assert r_row["expected"] == b_row["expected"]
            assert r_row["pair"] == b_row["pair"]
            assert r_row["stratum"] == b_row["stratum"]
            assert r_row["lexical_items"] == [mapping[t] for t in b_row["lexical_items"]]
            assert "_" not in r_row["prompt"]
            # No original lexical term remains in prompt
            prompt_tokens = set(re.findall(r"[A-Za-z0-9_]+", r_row["prompt"]))
            assert prompt_tokens.isdisjoint(old_terms)
            # Every mapped lexical item is present in prompt
            for term in r_row["lexical_items"]:
                assert term in prompt_tokens


def test_v3_pair_counterbalance_and_disjointness() -> None:
    cal = common_terms.v3_rows("calibration")
    ev = common_terms.v3_rows("eval")

    for rows, marker in ((cal, "Question:"), (ev, "Verify")):
        by_pair: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_pair[row["pair"]].append(row)
        for pair_id, members in by_pair.items():
            assert len(members) == 2
            assert {m["expected"] for m in members} == {"YES", "NO"}
            assert Counter(members[0]["prompt"].split()) == Counter(members[1]["prompt"].split())
            q0 = members[0]["prompt"][members[0]["prompt"].rfind(marker) :]
            q1 = members[1]["prompt"][members[1]["prompt"].rfind(marker) :]
            assert q0 == q1

    assert {r["stratum"] for r in cal} == {"depth=1", "depth=2"}
    assert {r["stratum"] for r in ev} == {"depth=3", "depth=4"}
    report = donor_check.check_tokenizer_disjointness(cal, ev)
    assert report["disjoint"], f"Unexpected overlap: {report['overlap']}"
