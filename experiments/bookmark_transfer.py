"""Frozen synthetic bookmark decisions on historical Glimmer observation views."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import bookmark_view, return_actions, return_choice, return_policy

MODES = ("exact", "alternate", "shuffled", "random")


def names(path):
    with np.load(path, allow_pickle=False) as archive:
        seeds, goals = archive["seed"], archive["goals"]
    rows = []
    for seed in range(702000, 702023):
        pair = goals[seeds == seed]
        if pair.shape != (8, 2, 32) or not np.all(pair == pair[0]):
            raise ValueError("Inconsistent historical identity")
        rows.extend(pair[0])
    return np.stack(rows)


def decision(results, mode):
    failed = []
    for seed in return_choice.SEEDS:
        for delay in ("1", "2", "3"):
            key = f"jepa-{seed}"
            primary = results[mode][key][delay]
            controls = [results[mode][f"{arm}-{seed}"][delay] for arm in ("erased", "shuffled")]
            if mode == "alternate":
                controls.append(results["shuffled"][key][delay])
            if any(cell["total"] != 23 for cell in [primary, *controls]):
                raise ValueError("Incomplete panel")
            if primary["groups"] < 21 or primary["false_return"] or any(
                primary["groups"] - c["groups"] < 7 for c in controls
            ):
                failed.append(f"{seed}/{delay}")
    return dict(passed=not failed, failed=failed)


def run(cores, heads, views, out):
    seeds = range(762000, 762023)
    data = return_actions.build(seeds, (1, 2, 3))
    return_choice.validate_panel(data, seeds, False)
    out.mkdir(parents=True, exist_ok=False)
    tables = {mode: names(views / f"{mode}.npz") for mode in MODES}
    if not np.array_equal(tables["shuffled"], np.roll(tables["alternate"], 2, axis=0)):
        raise ValueError("Invalid shifted control")
    results = {}
    for mode in MODES:
        obs = bookmark_view.view(data, tables["exact"], tables[mode])
        saved = return_choice.latest_save(obs)
        dot = (saved[:, None] * obs["queries"]).sum(-1)
        if mode == "exact" and not np.array_equal(data["labels"], (saved[:, None] == obs["queries"]).all(-1)):
            raise ValueError("Wrong identity mapping")
        commands = {"direct": np.where(dot >= .5, 3, 5)}
        for arm in return_choice.ARMS:
            for seed in return_choice.SEEDS:
                key = f"{arm}-{seed}"
                features = return_choice.inputs(cores, key, obs, 3)
                with np.load(heads / f"{key}.npz") as f:
                    action = return_policy.decide(f["weights"], features.reshape(-1, 32))
                commands[key] = np.asarray(action).reshape(dot.shape)
                commands[f"cosine-{key}"] = np.where(features.sum(-1) >= .5, 3, 5)
        np.savez(out / f"{mode}.npz", **commands)
        # Re-execute in the original environment. The view changes the displayed
        # features, never the identity of the requested location or the simulator.
        results[mode] = {k: return_choice.grade(data, v) for k, v in commands.items()}
    (out / "scores.json").write_text(json.dumps(results, indent=2))
    verdict = {mode: decision(results, mode) for mode in ("exact", "alternate")}
    (out / "decision.json").write_text(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cores", "heads", "views", "out"):
        parser.add_argument(arg, type=Path)
    with jax.default_matmul_precision("highest"):
        run(**vars(parser.parse_args()))
