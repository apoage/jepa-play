"""A4b family and display-order regeneration; no forecasts or labels.

The first three splits reproduce J1713's archive format. Held is constructed
by extending the same rejection rule, with an independent ordering generator.
"""

from itertools import combinations

import numpy as np

SPLITS = (
    ("prior", 128, 1654001, None),
    ("train", 256, 1711001, 1711011),
    ("reserved", 64, 1711002, 1711012),
    ("held", 128, 1711003, 1711013),
)
HISTORIES_PER_FAMILY = len(tuple(combinations(range(7), 2))) * 8


def variants(program):
    """Original plus every single adjacent swap, ignoring starting values."""
    program = tuple(int(v) for v in program)
    if len(program) != 8 or any(v not in range(12) for v in program):
        raise ValueError("expected eight opcode IDs")
    return {program} | {
        program[:i] + (program[i + 1], program[i]) + program[i + 2:]
        for i in range(7)
    }


def build():
    """Return binary archives and collision audit in locked split order."""
    used = set()
    archives = {}
    audit = {}
    for tag, count, seed, order_seed in SPLITS:
        rng = np.random.Generator(np.random.PCG64(seed))
        families = bytearray()
        rejected = []
        duplicate_variants = 0
        accepted = 0
        for attempt in range(10000):
            starts = rng.permutation(8).tolist()
            program = rng.integers(12, size=8).tolist()
            group = variants(program)
            overlap = group & used
            # J1713 retained prior-family collisions to reproduce the prior.
            if overlap and order_seed is not None:
                rejected.append({"attempt": attempt, "overlap": sorted(overlap)})
                continue
            used.update(group)
            duplicate_variants += 8 - len(group)
            families.extend(starts + program)
            accepted += 1
            if accepted == count:
                break
        if accepted != count:
            raise RuntimeError(f"{tag}: exhausted 10000 attempts")
        audit[tag] = {"attempts": attempt + 1, "accepted": accepted,
                      "duplicate_variants": duplicate_variants,
                      "used_variants": len(used), "rejected": rejected}
        if order_seed is not None:
            order_rng = np.random.Generator(np.random.PCG64(order_seed))
            orders = bytearray()
            for _ in range(count * HISTORIES_PER_FAMILY):
                orders.extend(order_rng.permutation(2).tolist())
                orders.extend(order_rng.permutation(8).tolist())
            archives[tag] = bytes(families + orders)
    return archives, audit
