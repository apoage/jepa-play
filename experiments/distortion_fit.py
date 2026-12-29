"""Regress post-action residual to net distortion advantage on synthetic sensor data."""
from pathlib import Path
import argparse

import jax
import jax.numpy as jnp

from experiments import check_move_fit, effect_reader


def loss(p, x, distortion):
    """MSE of reader logits vs ``stop_gradient(distortion - READ_COST)``."""
    pred = effect_reader.logits(p, x)
    target = jax.lax.stop_gradient(distortion - effect_reader.READ_COST)
    return jnp.mean((pred - target) ** 2)


def fit(x, distortion, seed, steps=1500):
    """Fit ``w, b`` with ``jax.lax.scan`` and Adam(0.03) over batches of 64."""
    return effect_reader.fit(x, distortion, seed, steps, objective=loss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with jax.default_matmul_precision("highest"):
        check_move_fit.run(parser.parse_args().out, fit=fit)
