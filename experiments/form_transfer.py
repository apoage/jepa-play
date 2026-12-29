"""Fit isolated spelling adapters, then evaluate through one frozen action predictor."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import form_projector, name_choice

ARMS = ("paired", "shuffled", "supervised", "random")
SEEDS = (11, 12, 13)


def read_pair(path):
    with np.load(path, allow_pickle=False) as data:
        return data["a"], data["b"]


def effective_rank(x):
    values = np.linalg.eigvalsh(np.cov(x, rowvar=False))
    values = values[values > 0]
    if not values.size:
        return 0.0
    p = values / values.sum()
    return float(np.exp(-p @ np.log(p)))


def projected(weights, pair):
    return tuple(np.asarray(form_projector.project(weights, x)) for x in pair)


def fit(data, out):
    if jax.default_backend() != "gpu":
        raise RuntimeError("Run training under the GPU lease")
    train = read_pair(data / "fit.npz")
    dev = read_pair(data / "dev.npz")
    out.mkdir(parents=True, exist_ok=False)
    metrics = {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{arm}-{seed}"
            weights, losses = form_projector.fit(*train, arm, seed)
            if not np.isfinite(weights).all() or not np.isfinite(losses).all():
                raise ValueError(f"Nonfinite fit: {key}")
            x, y = projected(weights, dev)
            metrics[key] = dict(
                fit_rank=effective_rank(np.vstack(projected(weights, train))),
                dev_top1=int(np.sum((x @ y.T).argmax(axis=1) == np.arange(len(x)))),
                steps=len(losses), parameters=int(weights.size),
            )
            np.savez(out / f"{key}.npz", weights=np.asarray(weights), losses=np.asarray(losses))
    (out / "dev.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


def evaluate(data, fits, frozen, out):
    from experiments import form_panel
    pair = read_pair(data / "test.npz")
    out.mkdir(parents=True, exist_ok=False)
    scores = {"raw_cosine": int(form_panel.raw_cosine(*pair))}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{arm}-{seed}"
            with np.load(fits / f"{key}.npz", allow_pickle=False) as f:
                x, y = projected(f["weights"], pair)
            folder = out / key
            form_panel.pack(x, y, folder)
            result = name_choice.evaluate(folder, frozen, folder, widths=(38,),
                                          arms=("jepa",), model_seeds=(12,))
            modes = result["widths"]["w38_n128"]["arms"]["jepa"]["12"]
            cosine = result["direct_cosine"]["alternate"]["choice_groups"]
            if cosine != form_panel.raw_cosine(x, y):
                raise ValueError("Cosine controls disagree")
            scores[key] = dict(
                cosine=cosine, reverse=modes["exact"]["rev_choice_groups"],
                **{k: v["choice_groups"] for k, v in modes.items()},
            )
    (out / "summary.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("fits", type=Path)
    parser.add_argument("--evaluate", type=Path, metavar="FROZEN")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        if args.evaluate is None:
            fit(args.data, args.fits)
        elif args.out is None:
            parser.error("--evaluate requires --out")
        else:
            evaluate(args.data, args.fits, args.evaluate, args.out)
