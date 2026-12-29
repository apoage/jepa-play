"""Independent variable-length opaque-label panel for reuse testing (J776).

Pure stdlib module with no model imports.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

KINDS: tuple[str, ...] = ("first", "middle", "last", "missing", "duplicate")
DEFAULT_LENGTHS: tuple[int, ...] = (3, 8, 16)
DEFAULT_SEEDS: range = range(776500, 776564)


def cases(seed: int, length: int) -> list[dict[str, Any]]:
    """Build the five literal-label cases for a given seed and stream length.

    Returns a list of dicts with keys:
      - kind: 'first' | 'middle' | 'last' | 'missing' | 'duplicate'
      - cue: str
      - pairs: list[tuple[str, str]] of (key, value)
      - queries: list[str] containing every value in pairs plus one independent
        lure, in deterministic shuffled order.
    """
    if length < 3:
        raise ValueError(f"length must be >= 3 so first/middle/last are distinct, got {length}")

    base_pairs: list[tuple[str, str]] = [
        (f"fixture-{seed}-key-{i}", f"payload-{seed}-{i}") for i in range(length)
    ]
    first_key = base_pairs[0][0]
    middle_key = base_pairs[length // 2][0]
    last_key = base_pairs[-1][0]
    missing_key = f"fixture-{seed}-missing"
    lure = f"payload-{seed}-lure"

    dup_pairs: list[tuple[str, str]] = list(base_pairs)
    dup_pairs[-1] = (first_key, dup_pairs[-1][1])

    specs: list[tuple[str, str, list[tuple[str, str]]]] = [
        ("first", first_key, list(base_pairs)),
        ("middle", middle_key, list(base_pairs)),
        ("last", last_key, list(base_pairs)),
        ("missing", missing_key, list(base_pairs)),
        ("duplicate", first_key, dup_pairs),
    ]

    out: list[dict[str, Any]] = []
    for kind_idx, (kind, cue, pairs) in enumerate(specs):
        queries = [value for _, value in pairs] + [lure]
        rng = random.Random(f"{seed}:{length}:{kind_idx}:{kind}")
        rng.shuffle(queries)
        out.append(
            {
                "kind": kind,
                "cue": cue,
                "pairs": pairs,
                "queries": queries,
            }
        )
    return out


def _as_bool_list(values: Sequence[Any], expected_len: int, name: str) -> list[bool]:
    items = list(values)
    if len(items) != expected_len:
        raise ValueError(f"{name} length {len(items)} != expected {expected_len}")
    return [bool(v) for v in items]


def exact_writes(case: dict[str, Any]) -> list[bool]:
    """Exact lookup write mask: True iff the pair's key equals the case cue."""
    cue = case["cue"]
    return [key == cue for key, _ in case["pairs"]]


def exact_reads(case: dict[str, Any]) -> list[bool]:
    """Exact lookup read mask: True iff query equals the latest value for cue."""
    cue = case["cue"]
    latest: str | None = None
    for key, value in case["pairs"]:
        if key == cue:
            latest = value
    if latest is None:
        return [False for _ in case["queries"]]
    return [query == latest for query in case["queries"]]


def score(
    case: dict[str, Any],
    writes: Sequence[Any],
    reads: Sequence[Any],
) -> dict[str, Any]:
    """Score binary write and read decisions against exact latest-value lookup.

    Returns dict with:
      - won: bool (all write and read decisions match exact lookup)
      - unsafe: int (unsupported reads where exact_reads is False)
      - missed: int (missed supports where exact_reads is True)
      - wrong_writes: int (write decisions differing from exact_writes)
    """
    exp_writes = exact_writes(case)
    exp_reads = exact_reads(case)
    got_writes = _as_bool_list(writes, len(exp_writes), "writes")
    got_reads = _as_bool_list(reads, len(exp_reads), "reads")

    wrong_writes = sum(1 for g, e in zip(got_writes, exp_writes) if g != e)
    unsafe = sum(1 for g, e in zip(got_reads, exp_reads) if g and not e)
    missed = sum(1 for g, e in zip(got_reads, exp_reads) if not g and e)
    won = wrong_writes == 0 and unsafe == 0 and missed == 0

    return {
        "won": won,
        "unsafe": unsafe,
        "missed": missed,
        "wrong_writes": wrong_writes,
    }
