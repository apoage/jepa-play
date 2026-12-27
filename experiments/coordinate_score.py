"""J424–426 paired replay and decision on unchanged fresh worlds."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

from experiments import branch_env, history_score, memory_replay, revise_eval, revise_world
from experiments.feedback_score import grid, DELAYS, SEEDS

POLICIES = tuple(f"feedback_{s}" for s in SEEDS)
FIELDS = ("policy", "seed", "delay", "order", "goal", "mode")


def gates(memory, baseline, revision, pairs):
    return {
        "memory": memory["success"] * 100 >= 99 * 2688,
        "retention": memory["success"] >= baseline["success"],
        "safe": memory["unsupported_answer"] == 0,
        "revision": revision * 100 >= 99 * 576,
        "pairs": all(pairs[str(d)]["both_correct_pairs"] * 100 >= 95 * 128
                     for d in DELAYS),
        "conflicts": all(pairs[str(d)]["conflict_answers"] == 0 for d in DELAYS),
    }


def replay(root):
    factors = (DELAYS, (0, 1), (0, 1))
    pairs = grid(root / "eval/pairs.jsonl", FIELDS, product(
        POLICIES, range(426100, 426132), *factors, ("clean", "conflict")))
    forced = history_score.score_rows(pairs)["policies"]
    memory = {p: Counter() for p in POLICIES}
    successes = {p: set() for p in POLICIES}
    for r in grid(root / "eval/memory.jsonl", FIELDS, product(
            POLICIES, range(426000, 426032), *factors, memory_replay.MODES)):
        evidence = memory_replay.replay_episode(
            r["delay"], r["order"], r["goal"], r["mode"], r["actions"])
        if any(r[k] != v for k, v in evidence.items()):
            raise ValueError("memory replay mismatch")
        if evidence["success"]:
            successes[r["policy"]].add(tuple(r[f] for f in FIELDS[1:]))
        for metric in ("success", "unsupported_answer", "reads", "scans", "invalid"):
            memory[r["policy"]][metric] += evidence[metric]
    worlds = dict(revise_world.cases(426200, 32, DELAYS))
    revision = dict.fromkeys(POLICIES, 0)
    for r in grid(root / "revision/revision.jsonl", ("policy", "key"),
                  product(POLICIES, worlds)):
        k = tuple(r["key"])
        evidence = revise_eval._replay_episode(
            worlds[k], k[1], k[3], r["actions"], r["outcomes"],
            r["raw_success"], r["efficient_success"], branch_env)
        if not evidence["replay_ok"]:
            raise ValueError("revision replay mismatch")
        revision[r["policy"]] += evidence["efficient_success"]
    return dict(memory=memory, revision=revision,
                pairs={p: forced[p]["delays"] for p in POLICIES}), successes


def score(root):
    baseline, old = replay(root / "baseline")
    rotated, new = replay(root / "rotated")
    decisions = {p: gates(rotated["memory"][p], baseline["memory"][p],
                          rotated["revision"][p], rotated["pairs"][p])
                 for p in POLICIES}
    changes = {p: dict(gain=len(new[p] - old[p]), loss=len(old[p] - new[p]))
               for p in POLICIES}
    return dict(baseline=baseline, rotated=rotated, changes=changes, gates=decisions,
                passed=all(all(v.values()) for v in decisions.values()))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    report = score(path)
    with (path / "score.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
