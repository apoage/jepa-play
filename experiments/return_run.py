"""Fit and independently replay counterfactual bookmark predictors."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import return_core, return_score, return_world

ARMS = ("jepa", "erased", "shuffled", "supervised")
SEEDS = (11, 12, 13)


def copied(data):
    writes = (data["actions"] == 0) & data["mask"]
    if not np.all(writes.sum(axis=1) == 1):
        raise ValueError("Expected one write per history")
    saved = data["x"][writes]
    return np.stack((data["current"], saved), axis=1)


def panels(data, out, root):
    control = copied(data)
    np.testing.assert_array_equal(control, data["future"])
    scores = {"copy": return_score.score(data, control, data["future"])}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            with np.load(root / f"{key}.npz") as f:
                params = {k[2:]: f[k] for k in f.files if k.startswith("p_")}
                target = {k[2:]: f[k] for k in f.files if k.startswith("t_")}
            pred, targets = map(np.asarray, return_core.predict(params, target, data, arm))
            scores[key] = return_score.score(data, pred, targets)
            np.savez(out / f"{key}.npz", predictions=pred, targets=targets)
    np.savez(out / "inputs.npz", **data)
    (out / "scores.json").write_text(json.dumps(scores, allow_nan=False, indent=2))
    if len(np.unique(data["seed"])) == 64:
        verdict = return_score.decision(scores)
        (out / "decision.json").write_text(json.dumps(verdict, indent=2))


def fit(out):
    data = return_world.build(range(751000, 751256), (1, 2))
    np.testing.assert_array_equal(copied(data), data["future"])
    metrics = {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            params, target, losses = return_core.fit(data, arm, seed)
            losses = np.asarray(losses)
            if losses.shape != (1500,) or not np.isfinite(losses).all():
                raise ValueError(key)
            state = {"p_" + k: np.asarray(v) for k, v in params.items()}
            state.update({"t_" + k: np.asarray(v) for k, v in target.items()})
            if not all(np.isfinite(v).all() for v in state.values()):
                raise ValueError(f"Nonfinite {key}")
            np.savez(out / f"{key}.npz", **state, losses=losses)
            metrics[key] = dict(online=sum(v.size for v in params.values()),
                                target=sum(v.size for v in target.values()),
                                initial=float(losses[0]), final=float(losses[-1]))
            print(key, metrics[key], flush=True)
    (out / "fits.json").write_text(json.dumps(metrics, indent=2))
    dev = out / "dev"
    dev.mkdir()
    panels(return_world.build([11], (1, 2, 3)), dev, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--evaluate", type=Path, metavar="FITS")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with jax.default_matmul_precision("highest"):
        if args.evaluate is None:
            if jax.default_backend() != "gpu":
                raise RuntimeError("Training requires the leased GPU")
            fit(args.out)
        else:
            panels(return_world.build(range(751500, 751564), (1, 2, 3)), args.out, args.evaluate)


if __name__ == "__main__":
    main()
