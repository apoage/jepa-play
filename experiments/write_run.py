"""Fit command-specific write strength, then freeze for an exact-identity test."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import bookmark_transfer, bookmark_view, return_actions, return_choice
from experiments import return_world, write_certificate, write_gate

SEEDS = (11, 12, 13)
RADIUS = .01


def train(out):
    if jax.default_backend() != "gpu":
        raise RuntimeError("Training requires the GPU lease")
    out.mkdir(parents=True, exist_ok=False)
    data = return_world.build(range(751000, 751256), (1, 2))
    dev = return_actions.build([11], (1, 2, 3))
    for arm in write_gate.ARMS:
        for seed in SEEDS:
            logits, losses = write_gate.fit(data["x"], data["actions"], data["mask"],
                                            data["future"][:, 1], seed, arm)
            if not np.isfinite(logits).all() or not np.isfinite(losses).all():
                raise ValueError("Nonfinite fit")
            _, commands = policy(dev, logits, arm)
            dev_scores = return_choice.grade(dev, commands)
            print(arm, seed, dev_scores, flush=True)
            np.savez(out / f"{arm}-{seed}.npz", logits=logits, losses=losses)


def policy(obs, logits, arm):
    actions = obs["actions"]
    if arm == "erased":
        actions = np.zeros_like(actions)
    state = np.asarray(write_gate.predict(logits, obs["x"], actions, obs["mask"]))
    if not np.isfinite(state).all():
        raise ValueError("Nonfinite state")
    distance = np.linalg.norm(state[:, None] - obs["queries"], axis=-1)
    return state, np.where(distance <= RADIUS, 3, 5)


def verdict(scores, total):
    lead = {64: 20, 23: 7}[total]
    failed = []
    for seed in SEEDS:
        for delay in ("1", "2", "3"):
            primary, erased, shuffled = [scores[f"{arm}-{seed}"][delay] for arm in write_gate.ARMS]
            if any(cell["total"] != total for cell in (primary, erased, shuffled)):
                raise ValueError("Incomplete panel")
            if (primary["groups"] != total or primary["false_return"] or primary["missed"]
                    or max(erased["groups"], shuffled["groups"]) > total - lead):
                failed.append(f"{seed}/{delay}")
    return failed


REQUIRED = ("replication_single", "replication_overwrite", "fresh_single", "fresh_overwrite", "exact")


def combine(out):
    failures = {}
    for name in REQUIRED:
        cells = json.loads((out / name / "report.json").read_text())["failed"]
        if not isinstance(cells, list):
            raise ValueError("Missing scored panel")
        if cells:
            failures[name] = cells
    return dict(passed=not failures, failures=failures, radius=RADIUS,
                external_pairs=23, external_names=46, bank="J702", logits=6, state=32)


def panel(out, fits, seeds, overwrite=False, views=None, mode=None):
    data = return_actions.build(seeds, (1, 2, 3), overwrite=overwrite)
    return_choice.validate_panel(data, seeds, overwrite)
    obs = data if mode is None else bookmark_view.view(
        data, bookmark_transfer.names(views / "exact.npz"), bookmark_transfer.names(views / f"{mode}.npz"))
    saved = return_choice.latest_save(obs)
    match = (saved[:, None] == obs["queries"]).all(-1)
    if mode != "alternate" and not np.array_equal(match, data["labels"]):
        raise ValueError("Identity mapping error")
    scale = float(np.linalg.norm(obs["x"][obs["mask"]].astype(np.float64), axis=-1).max())
    separation = float(np.linalg.norm(saved[:, None].astype(np.float64) - obs["queries"],
                                      axis=-1)[~data["labels"]].min())
    commands = {"copy": np.where(match, 3, 5)}
    results = {}
    diagnostics = {}
    for arm in write_gate.ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            with np.load(fits / f"{key}.npz") as f:
                logits = f["logits"]
            state, commands[key] = policy(obs, logits, arm)
            if arm == "learned":
                bound = scale * write_certificate.bound(logits, obs["actions"], obs["mask"])
                error = np.linalg.norm(state - saved, axis=-1)
                if np.any(error > bound + 2e-6):
                    raise ValueError("State exceeds unit-vector envelope")
                diagnostics[key] = dict(max_error=float(error.max()), max_bound=float(bound.max()),
                                        max_input_norm=scale, min_unmatched=separation,
                                        ideal_sufficient=bool(mode != "alternate" and
                                                              separation > 2 * RADIUS and bound.max() < RADIUS))
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "commands.npz", **commands)
    for key, action in commands.items():
        results[key] = return_choice.grade(data, action)
    report = dict(scores=results, diagnostics=diagnostics,
                  failed=verdict(results, len(seeds)) if mode != "alternate" else None)
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--evaluate", type=Path, metavar="FITS")
    parser.add_argument("--views", type=Path)
    args = parser.parse_args()
    if args.evaluate is None:
        train(args.out)
    else:
        if args.views is None:
            parser.error("--views required during evaluation")
        args.out.mkdir(parents=True, exist_ok=False)
        for tag, start in (("replication", 758500), ("fresh", 764500)):
            for double in (False, True):
                name = tag + ("_overwrite" if double else "_single")
                panel(args.out / name, args.evaluate, range(start, start + 64), double)
        for form in ("exact", "alternate"):
            panel(args.out / form, args.evaluate, range(762000, 762023), views=args.views, mode=form)
        (args.out / "decision.json").write_text(json.dumps(combine(args.out), indent=2))
