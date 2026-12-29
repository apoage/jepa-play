"""Full-state outcome probe for role binding and reassignment.

Independent of teacher runtime. Uses tracked VOCAB from experiments.exchange_probe.
"""
from collections import Counter
from itertools import permutations, product
import random

from experiments.exchange_probe import VOCAB

DEPTHS = {"calibration": (0, 1), "eval": (1, 2)}
SEED = {"calibration": 922000, "eval": 922500}
PROGRAMS = (
    (((0, 2), (1, 0)), (0, 1, 2)),
    (((1, 2), (0, 1)), (2, 1, 0)),
)
TEMPLATES = {
    "calibration": {
        "declare": "{name} has the {item}.",
        "swap": "{a} and {b} exchange their items.",
        "ask": "List the items held by {n0}, {n1}, and {n2} in that order.",
    },
    "eval": {
        "declare": "{name} holds the {item}.",
        "swap": "{a} and {b} trade the objects they hold.",
        "ask": "State what {n0}, {n1}, and {n2} now keep, in that order.",
    },
}


def _check_split(split):
    if split not in VOCAB:
        raise ValueError(f"unknown split: {split!r}")


def _state_str(state, order):
    return ", ".join(state[i] for i in order)


def cases(split):
    _check_split(split)
    people, objects = VOCAB[split]
    tpl = TEMPLATES[split]
    rows = []
    pair = 0
    for depth in DEPTHS[split]:
        for names_s, items_s, reverse, offset, prog_id in product(
            people, objects, range(2), range(3), range(2)
        ):
            names = names_s.split()
            items = items_s.split()
            base = [items[(i + offset) % 3] for i in range(3)]
            program_moves, q_order = PROGRAMS[prog_id]
            moves = program_moves[:depth]
            candidates = sorted(", ".join(p) for p in permutations(items))
            decl_order = (2, 1, 0) if reverse else (0, 1, 2)
            # At positive depths the two programs must have identical context and query.
            if depth:
                q_order = decl_order
            for flip in range(2):
                start = [base[flip], base[1 - flip], base[2]]
                final = start.copy()
                for a, b in moves:
                    final[a], final[b] = final[b], final[a]
                parts = [
                    tpl["declare"].format(name=names[i], item=start[i])
                    for i in decl_order
                ]
                for a, b in moves:
                    parts.append(tpl["swap"].format(a=names[a], b=names[b]))
                parts.append(
                    tpl["ask"].format(
                        n0=names[q_order[0]],
                        n1=names[q_order[1]],
                        n2=names[q_order[2]],
                    )
                )
                correct = candidates.index(_state_str(final, q_order))
                initial = candidates.index(_state_str(start, q_order))
                rows.append(
                    {
                        "prompt": " ".join(parts),
                        "candidates": candidates,
                        "correct": correct,
                        "pair": pair,
                        "depth": depth,
                        "initial": initial,
                    }
                )
            pair += 1
    random.Random(SEED[split]).shuffle(rows)
    return rows


def public_cases(split):
    return [
        {"prompt": row["prompt"], "candidates": list(row["candidates"])}
        for row in cases(split)
    ]


def score(split, choices):
    rows = cases(split)
    if not isinstance(choices, (list, tuple)):
        raise ValueError("choices must be a list or tuple")
    if len(choices) != len(rows):
        raise ValueError(f"expected {len(rows)} choices, got {len(choices)}")

    pairs = {}
    totals = Counter()
    for row, choice in zip(rows, choices, strict=True):
        if choice is None:
            is_invalid = True
            is_correct = False
        elif isinstance(choice, bool) or not isinstance(choice, int):
            raise ValueError(f"invalid choice type: {choice!r}")
        elif not (0 <= choice < len(row["candidates"])):
            raise ValueError(f"choice out of range: {choice!r}")
        else:
            is_invalid = False
            is_correct = choice == row["correct"]

        totals["correct"] += int(is_correct)
        totals["invalid"] += int(is_invalid)
        key = (row["depth"], row["pair"])
        pairs.setdefault(key, []).append(
            (is_correct, is_invalid, row["initial"] == row["correct"])
        )

    by_depth = {}
    for (depth, _), group in sorted(pairs.items()):
        entry = by_depth.setdefault(
            depth,
            {
                "pairs": 0,
                "complete": 0,
                "initial": 0,
                "invalid": 0,
                "correct": 0,
                "passed": False,
            },
        )
        entry["pairs"] += 1
        entry["complete"] += int(all(x[0] for x in group))
        entry["initial"] += int(all(x[2] for x in group))
        entry["invalid"] += sum(int(x[1]) for x in group)
        entry["correct"] += sum(int(x[0]) for x in group)

    for depth, entry in by_depth.items():
        entry["passed"] = (
            entry["pairs"] == 48
            and entry["complete"] >= 44
            and (depth == 0 or entry["complete"] - entry["initial"] >= 10)
        )

    passed = all(entry["passed"] for entry in by_depth.values())
    return {
        "passed": passed,
        "depths": by_depth,
        "correct": totals["correct"],
        "invalid": totals["invalid"],
    }
