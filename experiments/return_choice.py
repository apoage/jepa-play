"""One learned RETURN/ABSTAIN decision after a supplied history."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import return_actions, return_policy
from experiments.return_run import ARMS, SEEDS
from itertools import product


def inputs(root, key, data, n_queries):
    with np.load(root / f"{key}.npz") as f:
        params = {k[2:]: f[k] for k in f.files if k.startswith("p_")}
        target = {k[2:]: f[k] for k in f.files if k.startswith("t_")}
    arm = key.split("-")[0]
    # The query axis is never a network input. Each call sees one query per row.
    return np.stack([
        np.asarray(return_policy.features(params, target, data["x"], data["actions"],
                                          data["mask"], data["current"], data["queries"][:, i], arm))
        for i in range(n_queries)
    ], axis=1)


def grade(data, commands):
    if not np.isin(commands, (3, 5)).all():
        raise ValueError("Unexpected action")
    success = return_actions.execute(data, commands)
    if not np.array_equal(success, (commands == 3) == data["labels"]):
        raise ValueError("Simulator and query labels disagree")
    report = {}
    for delay in np.unique(data["delay"]):
        mask = data["delay"] == delay
        seeds = np.unique(data["seed"][mask])
        won = sum(bool(success[mask & (data["seed"] == seed)].all()) for seed in seeds)
        errors = (commands[mask] == 3) & ~data["labels"][mask]
        report[str(delay)] = dict(groups=won, total=len(seeds), false_return=int(errors.sum()),
                                  lure=int(errors[:, 2].sum()),
                                  missed=int(((commands[mask] == 5) & data["labels"][mask]).sum()))
    return report


def decision(results):
    failed = []
    for seed in SEEDS:
        for delay in ("1", "2", "3"):
            primary = results[f"jepa-{seed}"][delay]
            comparisons = [results[f"{arm}-{seed}"][delay] for arm in ("erased", "shuffled")]
            if any(cell["total"] != 64 for cell in [primary, *comparisons]):
                raise ValueError("Incomplete panel")
            if (primary["groups"] < 58 or primary["false_return"] or
                    any(primary["groups"] - c["groups"] < 20 for c in comparisons)):
                failed.append(f"{seed}/{delay}")
    return dict(passed=not failed, failed=failed)


def latest_save(data):
    writes = (data["actions"] == 0) & data["mask"]
    if not writes.any(axis=1).all():
        raise ValueError("Missing SAVE")
    index = writes.shape[1] - 1 - writes[:, ::-1].argmax(axis=1)
    return data["x"][np.arange(len(index)), index]


def validate_panel(data, seeds, overwrite):
    expected = sorted(product(seeds, (1, 2, 3), (0, 1), (1,) if overwrite else (0, 1)))
    actual = sorted(zip(*(data[k] for k in ("seed", "delay", "order", "slot")), strict=True))
    if actual != expected:
        raise ValueError("Incomplete or duplicated history")


def evaluate(checkpoints, fits, out, *, dev=False, overwrite=False):
    world_seeds = [11] if dev else range(758500, 758564)
    data = return_actions.build(world_seeds, (1, 2, 3), overwrite=overwrite)
    validate_panel(data, world_seeds, overwrite)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "inputs.npz", **data)
    copied_goal = latest_save(data)
    exact = np.all(copied_goal[:, None] == data["queries"], axis=-1)
    if not np.array_equal(exact, data["labels"]):
        raise ValueError("Explicit memory disagrees with labels")
    commands = {"copy": np.where(exact, 3, 5), "abstain": np.full(exact.shape, 5)}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            x = inputs(checkpoints, key, data, 3)
            with np.load(fits / f"{key}.npz") as f:
                commands[key] = np.asarray(return_policy.decide(f["weights"], x.reshape(-1, 32))).reshape(exact.shape)
            commands[f"cosine-{key}"] = np.where(x.sum(axis=-1) >= .5, 3, 5)
    np.savez(out / "commands.npz", **commands)
    results = {key: grade(data, cmd) for key, cmd in commands.items()}
    (out / "scores.json").write_text(json.dumps(results, indent=2))
    if not dev:
        (out / "decision.json").write_text(json.dumps(decision(results), indent=2))


def fit(checkpoints, out):
    if jax.default_backend() != "gpu":
        raise RuntimeError("Training requires GPU lease")
    data = return_actions.build(range(758000, 758128), (1, 2))
    out.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            x = inputs(checkpoints, key, data, 2).reshape(-1, 32)
            labels = data["labels"][:, :2].reshape(-1).astype(np.float32)
            weights, losses = return_policy.fit(x, labels, seed)
            if not np.isfinite(weights).all() or not np.isfinite(losses).all():
                raise ValueError(key)
            np.savez(out / f"{key}.npz", weights=weights, losses=losses)
    evaluate(checkpoints, out, out / "dev", dev=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--evaluate", type=Path, metavar="FITS")
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        if args.evaluate is None:
            fit(args.checkpoints, args.out)
        else:
            args.out.mkdir(parents=True, exist_ok=False)
            for overwrite, label in ((False, "single"), (True, "overwrite")):
                evaluate(args.checkpoints, args.evaluate, args.out / label, overwrite=overwrite)
