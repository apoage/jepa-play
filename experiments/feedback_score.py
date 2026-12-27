"""J420–423. Replay and score fixed-size executed-action feedback experiments."""
import json
from itertools import product
from pathlib import Path
import sys

from experiments import branch_env, history_score, memory_replay, revise_eval, revise_world

SEEDS = (2901, 2902, 2903)
POLICIES = tuple(f"{arm}_{s}" for arm in ("hidden", "feedback") for s in SEEDS)
DELAYS = (1, 2, 3)


def grid(path, fields, expected):
    pending = set(expected)
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            key = tuple(tuple(row[k]) if k == "key" else row[k] for k in fields)
            if key not in pending:
                raise ValueError(f"unrecognized or duplicate {key}")
            pending.remove(key)
            yield row
    if pending:
        raise ValueError(f"missing {len(pending)} rows")


def gates(full, hidden, memory, baseline, revision):
    # Compare integer counts to avoid rounding a gain near the threshold.
    return {
        "paired": all(
            100 * r["both_correct_pairs"] >= 95 * r["n_pairs"]
            and r["conflict_answers"] == 0
            and 100 * (r["both_correct_pairs"] - hidden[d]["both_correct_pairs"])
            >= 20 * r["n_pairs"]
            for d, r in full.items()
        ),
        "memory": memory["unsupported_answer"] == 0
        and memory["success"] >= baseline["success"],
        "revision": 100 * revision >= 99 * 576,
    }


def score(root):
    pairs = list(grid(root / "eval/pairs.jsonl",
                      ("policy", "seed", "delay", "order", "goal", "mode"),
                      product(POLICIES, range(422100, 422132), DELAYS, (0, 1),
                              (0, 1), ("clean", "conflict"))))
    forced = history_score.score_rows(pairs)["policies"]
    metrics = ("success", "unsupported_answer", "reads", "scans", "invalid")
    memory = {p: dict.fromkeys(metrics, 0) for p in POLICIES}
    for r in grid(root / "eval/memory.jsonl",
                  ("policy", "seed", "delay", "order", "goal", "mode"),
                  product(POLICIES, range(422000, 422032), DELAYS, (0, 1),
                          (0, 1), memory_replay.MODES)):
        evidence = memory_replay.replay_episode(r["delay"], r["order"], r["goal"],
                                                r["mode"], r["actions"])
        if any(r[k] != v for k, v in evidence.items()):
            raise ValueError("memory replay mismatch")
        for k in metrics:
            memory[r["policy"]][k] += evidence[k]
    worlds = dict(revise_world.cases(423000, 32, DELAYS))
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
    decisions = {}
    for seed in SEEDS:
        f, h = f"feedback_{seed}", f"hidden_{seed}"
        decisions[f] = gates(forced[f]["delays"], forced[h]["delays"],
                             memory[f], memory[h], revision[f])
    return dict(pairs={p: forced[p]["delays"] for p in POLICIES},
                memory=memory, revision=revision, gates=decisions,
                passed=all(all(v.values()) for v in decisions.values()))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    report = score(root)
    with (root / "score.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
