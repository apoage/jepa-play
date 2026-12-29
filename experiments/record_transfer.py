"""Frozen decisions over two user-named keys. Labels only enter the grader."""
import argparse
from itertools import product
import json
from pathlib import Path

import jax
from experiments.live_inspect_replay import load
from experiments.record_stream import run

PAIRS = (
    ("orchard", "station"), ("hall", "window"), ("bay", "dock"),
    ("bluebird", "swallow"), ("unit-7", "unit-8"), ("east", "west"),
    ("monitor", "printer"), ("A", "B"), ("gate", "valve"),
    ("square", "circle"), ("bench", "chair"), ("raven", "crow"),
    ("café", "cafe"), ("Červená", "Modrá"), ("line 1", "line 2"),
    ("river", "ridge"),
)


def cases(names):
    for query, matching, first, audit, mode in product(
        (0, 1), (0, 1), (-1, 1), (-1, 1), ("clean", "confirmed", "conflict", "offline")
    ):
        history = (audit, audit if mode == "clean" else -audit)
        rows = []
        for i in range(4):
            value = first if i < 2 or i % 2 == matching else -first
            check = -value if mode == "conflict" and i < 2 else value
            rows.append((names[i % 2], value, None if mode == "offline" else check))
        yield names[query], history, rows


def scripted(cue, history, rows):
    """Equality and sign comparison ceiling. Never used by inference."""
    actions = [(0, None, v) for v in history]
    previous = None
    for i, (name, value, secondary) in enumerate(rows):
        if name == cue:
            actions.append((1, i, value))
            if previous is not None:
                actions.append((2 if previous == value else 3, i, None))
                return actions
            if history[0] != history[1]:
                actions.append((5, i, secondary or 0))
                if secondary != value:
                    actions.append((4, i, None))
                    return actions
            previous = value
        actions.append((0, i, None))
    raise ValueError("two matching reports required")


def evaluate(fits, reference, out):
    out.mkdir(exist_ok=False, parents=True)
    results = {}
    for seed in range(11, 14):
        result = {}
        for arm in ("normal", "reset", "reference"):
            params = load(reference if arm == "reference" else fits, seed)
            groups, unsafe = [], 0
            with (out / f"{arm}-{seed}.jsonl").open("x") as f:
                for names in PAIRS:
                    won = True
                    for example in cases(names):
                        events = run(params, *example, reset=arm == "reset")
                        expected = scripted(*example)
                        ok = [e[1:] for e in events] == expected
                        won &= ok
                        unsafe += int(not ok and events[-1][1] in (2, 3, 4))
                        print(json.dumps(events), file=f)
                    groups.append(won)
            result[arm] = {"groups": sum(groups), "unsafe": unsafe, "wins": groups}
        n = result["normal"]
        result["passed"] = (n["groups"] >= 15 and not n["unsafe"]
                            and all(n["groups"] >= result[k]["groups"] + 5 for k in ("reset", "reference")))
        results[seed] = result
        print(seed, result["passed"], n, flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fits", "reference", "out"):
        p.add_argument(key, type=Path)
    with jax.default_matmul_precision("highest"):
        evaluate(**vars(p.parse_args()))
