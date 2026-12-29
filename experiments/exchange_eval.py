"""Evaluate completed commands independently of the policy's believed state."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import exchange_control, exchange_fit, exchange_loop, exchange_world

MODES = ("hard", "soft", "scripted-update", "freeze", "random", "stop")


def grade(actions, goal):
    b, n = goal.shape
    if actions.shape != goal.shape:
        raise ValueError("budget mismatch")
    actual = np.tile(np.arange(n), (b, 1))
    initial_distance = exchange_world.distance(actual, goal)
    ended = np.zeros(b, dtype=bool)
    moves = np.zeros(b, int)
    for cmd in actions.T:
        if np.any((cmd == -1) != ended):
            raise ValueError("invalid padding after STOP")
        actual = exchange_world.execute(actual, np.where(ended, 0, cmd))
        ended |= cmd == 0
        moves += cmd > 0
    solved = (actual == goal).all(axis=1)
    shortest = ended & solved & (moves == initial_distance)
    hard = initial_distance >= 2
    return dict(shortest=int(shortest.sum()), wrong_stop=int((ended & ~solved).sum()),
                timeout=int((~ended).sum()), moves=int(moves.sum()),
                multi=int(hard.sum()), multi_shortest=int((hard & shortest).sum()))


def evaluate(fits, heads, out, dev, fresh=False, walk=False, seed=None, *, seed_base=None):
    out.mkdir(exist_ok=False, parents=True)
    stats, raw = {}, {}
    seeds = (11, 12, 13) if seed is None else (seed,)
    sizes = (3, 5, 8, 16, 32) if fresh or walk else (3, 5, 8, 16)
    if seed_base is None:
        seed_base = 888500 if walk else (885500 if fresh else 880500)
    for n in sizes:
        batch = 16 if dev else 512
        x, dest, goal = exchange_fit.observations(11 if dev else seed_base + n, batch, n)
        raw[f"goal-{n}"] = goal
        for seed in seeds:
            operator = exchange_fit.load_operator(fits / f"jepa-{seed}.npz")
            policy = exchange_fit.load_operator(heads / f"head-{seed}.npz")
            random = exchange_control.init(jax.random.split(jax.random.PRNGKey(seed))[0])
            cell = {}
            for mode in MODES:
                commands, states = exchange_loop.plan(operator, random if mode == "random" else policy,
                                                      x, dest, "hard" if mode == "random" else mode)
                if not np.isfinite(states).all():
                    raise ValueError("nonfinite state")
                raw[f"{mode}-{seed}-{n}"] = np.asarray(commands)
                cell[mode] = grade(np.asarray(commands), goal)
            r = cell["hard"]
            cell["passed"] = (r["shortest"] >= .99 * batch and not r["wrong_stop"] and not r["timeout"]
                              and (n == 3 or (r["multi"] > 0 and all(
                                  r["multi_shortest"] - cell[c]["multi_shortest"] >= .25 * r["multi"]
                                  for c in ("random", "freeze", "stop")))))
            stats[f"{seed}-{n}"] = cell
        print(n, "slots complete", flush=True)
    np.savez_compressed(out / "raw.npz", **raw)
    (out / "scores.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fits", "heads", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--seed", type=int, choices=(11, 12, 13), help="Evaluate a single fit on a leased device")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fresh", action="store_true", help="Round 173 evaluation worlds through 32 slots")
    group.add_argument("--walk", action="store_true", help="Round 174 evaluation worlds through 32 slots")
    with jax.default_matmul_precision("highest"):
        evaluate(**vars(parser.parse_args()))
