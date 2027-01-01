"""A4b split regeneration: archived bytes and swapped-only collisions."""

import hashlib
import os
from pathlib import Path

from experiments.a4b_families import HISTORIES_PER_FAMILY, build, variants


def test_swapped_only_collision_is_detected():
    a = (0, 1, 2, 3, 4, 5, 6, 7)
    b = (1, 0, 2, 3, 4, 5, 7, 6)
    assert a != b
    assert a not in variants(b) and b not in variants(a)
    assert variants(a) & variants(b)


def test_regeneration_and_j1713_archive_bytes():
    first, audit = build()
    second, audit2 = build()
    assert audit == audit2
    root = Path(os.environ.get("JEPA_PLAY_MAIN", Path(__file__).resolve().parents[1]))
    for tag in ("train", "reserved", "held"):
        assert hashlib.sha256(first[tag]).digest() == hashlib.sha256(second[tag]).digest()
        count = audit[tag]["accepted"]
        assert len(first[tag]) == count * (16 + HISTORIES_PER_FAMILY * 10)
        if tag != "held":
            assert first[tag] == (root / f".data/j1713/wt/return/{tag}.bin").read_bytes()
