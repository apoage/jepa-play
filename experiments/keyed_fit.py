"""One policy for unfiltered history and the earlier inspection tasks."""
import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import inspect_core, keyed_history


def train(root):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    root.mkdir(exist_ok=False, parents=True)
    data = keyed_history.traces(range(864000, 864128))
    for width in (38, 124):
        out = root / f"w{width}"
        out.mkdir()
        for seed in range(11, 14):
            # The policy-only loss has no intervention term.
            p, t, loss = inspect_core.fit(data, data, seed, "policy", width=width,
                                          steps=2000, num_actions=6)
            arrays = {f"p_{k}": v for k, v in p.items()}
            arrays.update({f"t_{k}": v for k, v in t.items()})
            if loss.shape != (2000,) or not all(np.isfinite(v).all() for v in [loss, *arrays.values()]):
                raise ValueError("invalid fit")
            with (out / f"policy-{seed}.npz").open("xb") as f:
                np.savez(f, losses=loss, **arrays)
            used = inspect_core.CORE_KEYS + inspect_core.POLICY_KEYS
            print(width, seed, sum(p[k].size for k in used), sum(v.size for v in arrays.values()),
                  float(loss[-1]), flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with jax.default_matmul_precision("highest"):
        train(parser.parse_args().out)
