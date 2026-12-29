"""Fit an observation request after a predicted exchange on synthetic sensor data."""
from pathlib import Path
import argparse

import jax
import numpy as np

from experiments import effect_reader, effect_sensor


def run(out, *, fit=effect_reader.fit):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    out.mkdir(parents=True, exist_ok=False)
    x, distortion = effect_sensor.train()
    shuffled = np.random.default_rng(925001).permutation(distortion)
    for seed in (11, 12, 13):
        for arm, labels in (("cost", distortion), ("shuffle", shuffled)):
            p, losses = fit(x, labels, seed)
            if not all(np.isfinite(v).all() for v in [*p.values(), losses]):
                raise ValueError("nonfinite fit")
            with (out / f"{arm}-{seed}.npz").open("xb") as file:
                np.savez(file, **p, losses=losses)
            print(seed, arm, float(losses[-1]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with jax.default_matmul_precision("highest"):
        run(parser.parse_args().out)
