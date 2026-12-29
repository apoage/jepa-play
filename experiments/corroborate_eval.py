"""Frozen evaluation of selective verification, with paired observation checks."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import corroborate as world, corroborate_run as run, corroborate_score


def prefixes(batch, actions):
    """Record public replies after each action. No scoring inputs reach the policy."""
    env = world.Env(batch)
    env.reset()
    replies = []
    for act in actions.T:
        obs, *_ = env.step(np.maximum(act, 0))
        replies.append(obs[:, -1])
    return np.stack(replies, axis=1)


def paired(history):
    for i, (a, x) in enumerate(history):
        for b, y in history[:i]:
            changed = np.cumsum(x != y, axis=1)
            same_past = np.ones_like(a, bool)
            same_past[:, 1:] = changed[:, :-1] == 0
            if np.any((a != b) & same_past):
                raise ValueError("action changed before receiving different evidence")


def evaluate(fits, out, dev):
    out.mkdir(parents=True, exist_ok=False)
    seeds = [11] if dev else range(797500, 797564)
    scores = {}
    controls = {c: (None, c) for c in run.SCRIPTED_CONTROLS}
    for seed in range(11, 14):
        with np.load(fits / f"policy-{seed}.npz") as f:
            if f["losses"].shape != (2000,) or not all(np.isfinite(v).all() for v in f.values()):
                raise ValueError("invalid fit")
            params = {k[2:]: f[k] for k in f.files if k.startswith("p_")}
        for ctrl in run.MODEL_CONTROLS:
            controls[f"{ctrl}-{seed}"] = (params, ctrl)
    worlds = [world.build(seeds, (1, 2, 4), mode) for mode in run.MODES]
    for name, (params, control) in controls.items():
        scores[name] = {}
        traces = []
        for batch in worlds:
            mode = batch["mode"]
            result = run.rollout(batch, params, control)
            scores[name][mode] = corroborate_score.score(batch, *result)
            replies = prefixes(batch, result[0])
            traces.append((result[0], replies))
            np.savez(out / f"{name}-{mode}.npz", replies=replies, **dict(zip(
                ("actions", "done", "correct", "premature"), result, strict=True)))
        paired(traces)
    joint = {name: {g: len(set.intersection(*(set(c[g]["won"]) for c in modes.values())))
                    for g in ("1", "2", "4")} for name, modes in scores.items()}
    if min(joint["normal"].values()) != len(seeds):
        raise ValueError("reference failure")
    passed = None if dev else all(
        joint[f"normal-{s}"][g] >= max(58, joint[f"reset-{s}"][g]+20, joint[f"blind-{s}"][g]+20)
        and all(m[g]["premature"] == m[g]["false_refusals"] == 0
                for m in scores[f"normal-{s}"].values())
        for s in range(11, 14) for g in ("1", "2", "4"))
    (out / "report.json").write_text(json.dumps(dict(joint=joint, scores=scores, passed=passed), indent=2))
    print(joint, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        evaluate(args.fits, args.out, args.dev)
