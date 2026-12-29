"""One policy for primary omissions and optional second-source reads."""
import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import corroborate, inspect_core, inspect_missing


def traces(seeds, intervention):
    parts = []
    for world, modes in ((corroborate, corroborate.MODES[:7]), (inspect_missing, ("first", "second"))):
        for mode in modes:
            data = world.expert(world.build(seeds, (1, 2), mode), intervention=intervention)
            if world is inspect_missing:
                prev = data["prev"]
                data["prev"] = np.where(prev == world.START_PREV, corroborate.START_PREV, prev)
            parts.append(data)
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}


def train(out, seed):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    print(seed, jax.devices()[0].device_kind, jax.__version__, flush=True)
    data = [traces(range(816000, 816128), flag) for flag in (False, True)]
    for arm in ("policy", "jepa", "shuffled"):
        p, t, loss = inspect_core.fit(*data, seed, arm, steps=2000, num_actions=6)
        payload = {f"p_{k}": v for k, v in p.items()}
        payload.update({f"t_{k}": v for k, v in t.items()})
        if loss.shape != (2000,) or not all(np.isfinite(v).all() for v in [loss, *payload.values()]):
            raise ValueError("invalid fit")
        with (out / f"{arm}-{seed}.npz").open("xb") as f:
            np.savez(f, losses=loss, **payload)
        print(seed, arm, float(loss[-1]), flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=(11, 12, 13))
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        train(args.out, args.seed)
