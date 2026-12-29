"""Draft v3 common-term lexical fixture for cross-donor preflight checks.

Derives deterministic rows from `experiments.donor_check.rows` using only the
fixed calibration (804000) and eval (804500) seeds via simultaneous lexical
substitution. Replaces underscore-joined and rare lexical terms with plain,
lower-case, single common English words disjoint across splits.

No model or tokenizer is loaded here. This module does not alter v1/v2 fixtures
or scores.
"""

from __future__ import annotations

import re

from experiments import donor_check

SEEDS: dict[str, int] = {
    "calibration": 804000,
    "eval": 804500,
}

# Exact simultaneous word-level lexical mappings per split.
# Keys cover every source, key, sign, and non-template distractor word in
# donor_check.SPLIT_SPECS[split]. Values are unique, plain lower-case single
# words with no underscores and no overlap between splits.
LEXICAL_MAPS: dict[str, dict[str, str]] = {
    "calibration": {
        # sources
        "alpha_log": "clerk",
        "beta_log": "warden",
        "cedar_desk": "steward",
        "birch_desk": "keeper",
        # keys
        "north_gate": "door",
        "south_gate": "window",
        "red_box": "chest",
        "blue_box": "crate",
        # signs
        "open": "free",
        "shut": "full",
        "warm": "hot",
        "cool": "cold",
        # distractors (excluding template labels note/fact/log/memo)
        "irrelevant": "minor",
        "courier": "runner",
        "arrived": "reached",
        "at": "by",
        "dawn": "noon",
        "background": "prior",
        "shelf": "bench",
        "count": "tally",
        "stayed": "seemed",
        "steady": "even",
        "unrelated": "apart",
        "lantern": "candle",
        "oil": "wax",
        "level": "depth",
        "normal": "usual",
        "side": "small",
        "courtyard": "garden",
        "sweep": "clean",
        "finished": "ended",
        "early": "soon",
    },
    "eval": {
        # sources
        "quartz_node": "pilot",
        "slate_node": "driver",
        "harbor_watch": "guard",
        "cliff_watch": "scout",
        # keys
        "inner_valve": "pipe",
        "outer_valve": "tank",
        "east_vault": "room",
        "west_vault": "hall",
        # signs
        "active": "ready",
        "idle": "quiet",
        "locked": "safe",
        "clear": "bare",
        # distractors (excluding template labels detail/item/remark/entry)
        "sidebar": "brief",
        "ferry": "boat",
        "horn": "bell",
        "sounded": "rang",
        "twice": "once",
        "context": "spare",
        "tide": "wave",
        "gauge": "meter",
        "remained": "looked",
        "flat": "low",
        "extra": "other",
        "crane": "lift",
        "brake": "wheel",
        "passed": "cleared",
        "inspection": "review",
        "ancillary": "outer",
        "beacon": "lamp",
        "lens": "glass",
        "dry": "damp",
    },
}


def lexical_mapping(split: str) -> dict[str, str]:
    """Return a copy of the lexical substitution mapping for `split`."""
    if split not in LEXICAL_MAPS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(LEXICAL_MAPS)}")
    return dict(LEXICAL_MAPS[split])


def _compile_pattern(mapping: dict[str, str]) -> re.Pattern[str]:
    terms = sorted(mapping, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b")


def _substitute(text: str, mapping: dict[str, str], pattern: re.Pattern[str]) -> str:
    return pattern.sub(lambda m: mapping[m.group(0)], text)


def v3_rows(split: str) -> list[dict]:
    """Return deterministic v3 rows derived from donor_check.rows(split).

    Uses only the fixed seeds 804000 (calibration) and 804500 (eval), applies
    simultaneous lexical substitution to prompt text and lexical_items, and
    preserves expected labels, pair IDs, strata, templates, and counterbalance.
    """
    if split not in SEEDS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SEEDS)}")

    mapping = LEXICAL_MAPS[split]
    pattern = _compile_pattern(mapping)
    base_rows = donor_check.rows(split, seed=SEEDS[split])

    out: list[dict] = []
    for row in base_rows:
        out.append(
            {
                "prompt": _substitute(row["prompt"], mapping, pattern),
                "expected": row["expected"],
                "pair": row["pair"],
                "stratum": row["stratum"],
                "lexical_items": [mapping[item] for item in row["lexical_items"]],
            }
        )
    return out
