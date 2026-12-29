"""Reproduce the one-move learning comparison with no evaluation search."""
import argparse
from pathlib import Path
import json

import jax
import numpy as np

from experiments import exchange_audit, exchange_eval


def authored():
    """Order swaps by improvement of squared distance in normalized latent space."""
    weights = np.zeros((4, 16), dtype=np.float32)
    weights[:, 0] = (-1, -1, 1, 1)
    return dict(w1=weights, b1=np.zeros(16, np.float32), w2=np.eye(16, dtype=np.float32)[0],
                b2=np.float32(0.), stop=np.float32(0.))


def audit(root, seed):
    results = {}
    goals = {}
    for arm in ("ref", "gain", "shuffled", "unit", "permuted", "authored"):
        path = root / arm
        scores = json.loads((path / "scores.json").read_text())
        with np.load(path / "raw.npz", allow_pickle=False) as data:
            for n in (3, 5, 8, 16, 32):
                key = f"{seed}-{n}"
                goal = data[f"goal-{n}"]
                np.testing.assert_array_equal(goal, goals.setdefault(n, goal))
                for mode in exchange_eval.MODES:
                    stats = exchange_audit.grade(data[f"{mode}-{key}"], goal)
                    if stats != scores[key][mode]:
                        raise ValueError(f"{arm} {key} {mode} mismatch")
                results.setdefault(key, {})[arm] = scores[key]
    return results


def decide(cell, arm, n):
    if arm not in ("gain", "unit"):
        raise ValueError(arm)
    control = "shuffled" if arm == "gain" else "permuted"
    c = cell[arm]
    hard = c["hard"]
    enough = hard["shortest"] >= .99 * 512 and not hard["wrong_stop"] and not hard["timeout"]
    margin = all(hard["multi_shortest"] - lower["multi_shortest"] >= .25 * hard["multi"]
                 for lower in (c["random"], c["freeze"], c["stop"], cell[control]["hard"]))
    return bool(enough and hard["shortest"] >= cell["ref"]["hard"]["shortest"] - 5
                and (n == 3 or (margin and hard["multi"] > 0)))


def run(root, out, seed):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    # Keep authored weights separate from learned fits.
    path = root / "authored"
    path.mkdir(exist_ok=True)
    with (path / f"head-{seed}.npz").open("xb") as file:
        np.savez(file, **authored())
    for dev in (True, False):
        base = out / str(seed) / ("dev" if dev else "primary")
        for arm in ("ref", "gain", "shuffled", "unit", "permuted", "authored"):
            exchange_eval.evaluate(root / "fits", root / arm, base / arm, dev,
                                   fresh=True, seed=seed, seed_base=915500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=(11, 12, 13))
    with jax.default_matmul_precision("highest"):
        run(**vars(parser.parse_args()))
