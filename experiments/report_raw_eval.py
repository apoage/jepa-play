"""Frozen raw report matchers scored beside the scalar gate on identical worlds."""
import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import report_eval, report_match, report_raw, report_raw_fit


def reader(fits, seed, kind):
    params = {"random": report_raw_fit.random_control(seed, kind)}
    for arm in ("endpoint", "direct", "shuffled"):
        with np.load(fits / f"{kind}-{arm}-{seed}.npz", allow_pickle=False) as data:
            params[arm] = {name: data[name] for name in params["random"]}

    @jax.jit
    def encode(p, q, k, signs):
        values = report_match.logits(p, q, k, kind)
        return report_raw_fit.packed(values, signs)

    def convert(batch, sign, distractor, layout, arm):
        inputs = report_raw.held(batch, sign, distractor, layout,
                                 arm if arm in ("swap", "erase") else "normal")
        obs = encode(params.get(arm, params["endpoint"]), *inputs)
        if not np.isfinite(obs).all():
            raise ValueError("nonfinite comparison")
        return report_raw_fit.BRIDGE, obs

    return convert


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=(11, 12, 13))
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        for kind in report_match.KINDS:
            convert = reader(args.fits, args.seed, kind)
            report_eval.evaluate(args.fits, args.out / kind, args.seed, args.dev, matcher=convert)
