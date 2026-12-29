"""Fixed-budget action effect comparison. One seed per leased device."""
import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import inspect_core, inspect_missing
from experiments.missing_run import ARMS, MODES, SEEDS


def training_data(seeds):
    worlds = [inspect_missing.build(seeds, (1, 2), mode) for mode in MODES]

    def combine(intervention):
        traces = [inspect_missing.expert(b, intervention=intervention) for b in worlds]
        return {key: np.concatenate([t[key] for t in traces]) for key in traces[0]}

    return combine(False), combine(True)


def train(out, seed, effects):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    print(seed, jax.__version__, jax.devices()[0].device_kind, flush=True)
    traces = training_data(range(793000, 793128))
    if effects:
        from experiments.effect_fit import fit
        arms, kwargs = ("effect", "scrambled"), {}
    else:
        fit, arms, kwargs = inspect_core.fit, ARMS, {"num_actions": 5}
    for arm in arms:
        p, t, loss = fit(*traces, seed, arm, steps=500, **kwargs)
        data = {f"p_{k}": v for k, v in p.items()}
        data.update({f"t_{k}": v for k, v in t.items()})
        if loss.shape != (500,) or not all(np.isfinite(v).all() for v in [loss, *data.values()]):
            raise ValueError("Invalid training run")
        with (out / f"{arm}-{seed}.npz").open("xb") as file:
            np.savez(file, losses=loss, **data)
        print(arm, seed, float(loss[-1]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--effects", action="store_true")
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        train(args.out, args.seed, args.effects)
