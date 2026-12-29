"""Fixed update budget, varying number of worlds and GRU width."""
import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import inspect_core
from experiments.joint_retention_fit import traces


def train(root):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    root.mkdir(parents=True, exist_ok=False)
    for count in (16, 128):
        demos = traces(range(821000, 821000 + count), False)
        for width in (38, 124):
            out = root / f"w{width}-n{count}"
            out.mkdir()
            for seed in range(11, 14):
                p, t, loss = inspect_core.fit(demos, demos, seed, "policy", steps=500,
                                              num_actions=6, width=width)
                payload = {f"p_{k}": v for k, v in p.items()}
                payload.update({f"t_{k}": v for k, v in t.items()})
                if not all(np.isfinite(v).all() for v in [loss, *payload.values()]):
                    raise ValueError("nonfinite fit")
                with (out / f"policy-{seed}.npz").open("xb") as file:
                    np.savez(file, losses=loss, **payload)
                active = sum(p[k].size for k in inspect_core.CORE_KEYS + inspect_core.POLICY_KEYS)
                print(count, width, seed, active, sum(a.size for a in payload.values()),
                      float(loss[-1]), flush=True)
            jax.clear_caches()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with jax.default_matmul_precision("highest"):
        train(parser.parse_args().out)
