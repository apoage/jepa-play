"""Train a frozen-state planner from the first move of unfiltered random walks."""
import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import exchange_fit


def walks():
    """Return initial vectors, endpoint vectors and observed commands (-1 padding)."""
    x = np.random.default_rng(880000).standard_normal((512, 4, 32)).astype(np.float32)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    desired = x.copy()
    commands = np.full((len(x), 3), -1, np.int32)
    rng = np.random.default_rng(888000)
    pairs = np.stack(np.triu_indices(4, 1), axis=-1)
    for row in range(len(x)):
        length = row // 128
        if not length:
            commands[row, 0] = 0
        for t in range(length):
            i, j = pairs[rng.integers(len(pairs))]
            desired[row, [i, j]] = desired[row, [j, i]]
            commands[row, t] = 1 + 4 * i + j
    return x, desired, commands


def examples(shuffled):
    x, desired, commands = walks()
    actions = commands[:, 0]
    if shuffled:
        actions = np.random.default_rng(888001).permutation(actions)
    return x, desired, np.eye(17, dtype=bool)[actions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=(11, 12, 13))
    args = parser.parse_args()
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    with jax.default_matmul_precision("highest"):
        operator = exchange_fit.load_operator(args.operator)
        for name in ("walk", "shuffled"):
            batch = examples(name == "shuffled")
            head, losses = exchange_fit.fit_batch(operator, args.seed, 1500, *batch)
            if sum(v.size for v in head.values()) != 98 or not all(
                np.isfinite(v).all() for v in [losses, *head.values()]
            ):
                raise ValueError("invalid fit")
            path = args.out / name
            path.mkdir(exist_ok=True)
            with (path / f"head-{args.seed}.npz").open("xb") as file:
                np.savez(file, **head, losses=losses)
            print(jax.devices()[0].device_kind, args.seed, name, float(losses[-1]), flush=True)


if __name__ == "__main__":
    main()
