"""Fit policies that use latent effects at decision time and a direct baseline."""
import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import audit_traces, forecast_policy, inspect_core


def train(root):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    root.mkdir(exist_ok=False, parents=True)
    data = [audit_traces.traces(range(856000, 856128), flag) for flag in (False, True)]
    for arm in ("direct", "policy", "jepa", "shuffled"):
        for seed in range(11, 14):
            if arm == "direct":
                p, t, loss = inspect_core.fit(*data, seed, "policy", steps=500, num_actions=6)
            else:
                p, t, loss = forecast_policy.fit(*data, seed, arm, steps=500)
            arrays = {f"p_{key}": arr for key, arr in p.items()}
            arrays.update({f"t_{key}": arr for key, arr in t.items()})
            if loss.shape != (500,) or not all(np.isfinite(v).all() for v in [loss, *arrays.values()]):
                raise ValueError("invalid fit")
            with (root / f"{arm}-{seed}.npz").open("xb") as f:
                np.savez(f, losses=loss, **arrays)
            keys = inspect_core.CORE_KEYS + inspect_core.POLICY_KEYS if arm == "direct" else tuple(p)
            print(arm, seed, sum(p[k].size for k in keys), sum(x.size for x in arrays.values()),
                  float(loss[-1]), flush=True)
            jax.clear_caches()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with jax.default_matmul_precision("highest"):
        train(parser.parse_args().out)
