"""Anonymous role-binding and reassignment test. Never export the answer rows."""
from collections import Counter
import hashlib
from itertools import product
import random

VOCAB = {
    "calibration": (("Alice Bob Jane", "David Frank Grace"),
                    ("book coin ring", "ball cup pen")),
    "eval": (("Henry John Mary", "Paul Tom Rose"),
             ("key hat bag", "box card phone")),
}
SEED = {"calibration": 865000, "eval": 865500}


def lexical():
    return {s: {"items": sorted({t for group in spec for triad in group for t in triad.split()})}
            for s, spec in VOCAB.items()}


def _rows(split):
    people, objects = VOCAB[split]
    held = split == "eval"
    rows = []
    pair = 0
    for names, items, depth, reverse, role, asked in product(
            people, objects, (1, 2) if held else (0, 1), range(2), range(2), range(2)):
        names, items = names.split(), items.split()
        moves = [(0, 2), (1, 0)][:depth]
        # Trace the original owner's slot forward, independently of object assignment.
        query = role
        for a, b in moves:
            query = b if query == a else a if query == b else query
        for flip in range(2):
            start = [items[flip], items[1 - flip], items[2]]
            order = (2, 1, 0) if reverse else (0, 1, 2)
            parts = [f"{names[i]} {'holds' if held else 'has'} the {start[i]}." for i in order]
            for a, b in moves:
                verb = "trade the objects they hold" if held else "exchange their items"
                parts.append(f"{names[a]} and {names[b]} {verb}.")
            parts.append(f"Does {names[query]} now {'have' if held else 'hold'} the {items[asked]}?"
                         " Answer YES or NO.")
            rows.append((" ".join(parts), pair, depth, start, moves, query, items[asked]))
        pair += 1
    random.Random(SEED[split]).shuffle(rows)
    return rows


def prompts(split):
    return [r[0] for r in _rows(split)]


def score(split, replies):
    pairs = {}
    counts = Counter()
    for row, reply in zip(_rows(split), replies, strict=True):
        text, pair, depth, start, moves, query, item = row
        if (set(reply) != {"prompt", "tokens", "answer"}
                or reply["prompt"] != hashlib.sha256(text.encode()).hexdigest()
                or reply["answer"] not in ("YES", "NO", None)
                or len(reply["tokens"]) != 64
                or any(c not in "0123456789abcdef" for c in reply["tokens"])):
            raise ValueError("unrecognized response or ordering")
        final = start.copy()
        for a, b in moves:
            final[a], final[b] = final[b], final[a]
        answer = "YES" if final[query] == item else "NO"
        counts["correct"] += int(reply["answer"] == answer)
        counts["invalid"] += int(reply["answer"] is None)
        pairs.setdefault((depth, pair), []).append(
            (reply["answer"] == answer, (start[query] == item) == (answer == "YES")))
    by_depth = {}
    for (depth, _), group in pairs.items():
        outcome = by_depth.setdefault(depth, dict(pairs=0, complete=0, ignore_moves=0))
        outcome["pairs"] += 1
        outcome["complete"] += int(all(x[0] for x in group))
        outcome["ignore_moves"] += int(all(x[1] for x in group))
    passed = all(d["pairs"] == 32 and d["complete"] >= .9 * d["pairs"] and
                 (not k or d["complete"] - d["ignore_moves"] >= .2 * d["pairs"])
                 for k, d in by_depth.items())
    return dict(passed=passed, depths=by_depth, **counts)
