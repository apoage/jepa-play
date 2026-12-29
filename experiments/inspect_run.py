"""Closed-loop inspection timing and evidence comparison in held-out streams."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import inspect_core as model, inspect_score, inspect_world as world
from experiments.return_score import _effective_rank
from jepa_play import predictive

SEEDS = (11, 12, 13)
ARMS = ("jepa", "policy", "shuffled")


def train(out):
    if jax.default_backend() != "gpu":
        raise RuntimeError("Training requires GPU lease")
    out.mkdir(parents=True, exist_ok=False)
    batch = world.build(range(779000, 779128), (1, 2))
    expert = world.expert(batch)
    intervention = world.expert(batch, intervention=True)
    for seed in SEEDS:
        for arm in ARMS:
            params, target, losses = model.fit(expert, intervention, seed, arm)
            values = {f"p_{k}": v for k, v in params.items()}
            values.update({f"t_{k}": v for k, v in target.items()})
            if not all(np.isfinite(v).all() for v in [*values.values(), losses]):
                raise ValueError("Nonfinite fit")
            np.savez(out / f"{arm}-{seed}.npz", **values, losses=losses)
            print(arm, seed, float(losses[-1]), flush=True)
    evaluate(out, out / "dev", [11])


def rollout(batch, params=None, *, reset=False, threshold=False):
    env = world.Env(batch)
    obs = env.reset()
    n = len(obs)
    prev = np.full(n, 4, dtype=np.int32)
    actions = np.full((n, 12), -1, dtype=np.int32)
    done = np.zeros(n, dtype=bool)
    h = np.zeros((n, 38), dtype=np.float32)
    first_sign = np.zeros(n, dtype=np.float32)
    for tick in range(12):
        if threshold:
            # Hand-authored ceiling using only public observations and one signed register.
            sign = obs[:, -1]
            revealed = sign != 0
            second = revealed & (first_sign != 0)
            act = ((obs[:, :-1].sum(-1) > .5) & ~revealed).astype(np.int32)
            act[second] = np.where(first_sign[second] == sign[second], 2, 3)
            first_sign[revealed] = sign[revealed]
        elif params is None:
            # Scheduled inspections at positions 0 and 2, then compare reveals.
            if tick == 1:
                first_sign = obs[:, -1].copy()
            if tick == 4:
                act = np.where(first_sign == obs[:, -1], 2, 3)
            else:
                act = np.full(n, int(tick in (0, 3)), dtype=np.int32)
        else:
            h, logits = model.step(params, np.zeros_like(h) if reset else h, obs, prev)
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite policy scores")
            act = np.asarray(logits).argmax(-1).astype(np.int32)
        actions[~done, tick] = act[~done]
        obs, done, correct, premature = env.step(act)
        prev = act
        if done.all():
            break
    return actions, done, correct, premature


def evaluate(fits, out, seeds):
    out.mkdir(parents=True, exist_ok=False)
    batch = world.build(seeds, (1, 2, 4))
    np.savez(out / "inputs.npz", **batch)
    scores, ranks = {}, {}

    def record(name, trace):
        scores[name] = inspect_score.score(batch, *trace)
        np.savez(out / f"{name}.npz", **dict(zip(
            ("actions", "done", "correct", "premature"), trace, strict=True)))

    record("fixed", rollout(batch))
    record("threshold", rollout(batch, threshold=True))
    if any(v["groups"] != len(seeds) for v in scores["threshold"].values()):
        raise ValueError("Invalid public reference")
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}-{seed}"
            with np.load(fits / f"{name}.npz") as f:
                params = {k[2:]: f[k] for k in f.files if k.startswith("p_")}
            record(name, rollout(batch, params))
            if arm == "jepa":
                record(f"reset-{seed}", rollout(batch, params, reset=True))

    # Post-rollout diagnostic only. The policy never receives expert trajectories.
    reference = world.expert(batch)
    unique = np.unique(reference["x"][reference["mask"]], axis=0)
    for seed in SEEDS:
        name = f"jepa-{seed}"
        with np.load(fits / f"{name}.npz") as f:
            ranks[name] = [_effective_rank(predictive.encode(
                {k[2:]: f[k] for k in f.files if k.startswith(prefix)}, unique))
                for prefix in ("p_", "t_")]
    report = dict(scores=scores, ranks=ranks)
    if len(seeds) == 64:
        report["decision"] = inspect_score.decision(scores, ranks)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        if args.evaluate is None:
            train(args.out)
        else:
            evaluate(args.evaluate, args.out, range(779500, 779564))
