"""Use two past observations to decide when to challenge a report."""
import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import inspect_core
from experiments.audit_traces import traces


def train(out, seed):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    print(seed, jax.devices()[0].device_kind, jax.__version__, flush=True)
    data = [traces(range(843000, 843128), flag) for flag in (False, True)]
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
