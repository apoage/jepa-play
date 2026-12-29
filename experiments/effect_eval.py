"""Frozen comparison at 500 updates. No access to teacher, targets or store."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments.missing_run import ARMS, MODES, SEEDS, rollout, scoring, world

ALL = (*ARMS, "effect", "scrambled")


def wasted(batch, actions):
    """Count distractor, repeat and post-missing inspection requests."""
    pos = np.cumsum(actions == 0, axis=1)
    first, second = batch["lead"], batch["lead"] + batch["gap"] + 1
    asked = actions == 1
    missing = np.zeros_like(asked)
    if batch["mode"] != "complete":
        target = first if batch["mode"] == "first" else second
        missing = asked & (pos == target[:, None])
    before = np.cumsum(missing, axis=1) == missing.astype(int)
    useful = np.zeros_like(asked)
    for cue in first, second:
        seen = asked & (pos == cue[:, None])
        useful |= seen & (np.cumsum(seen, axis=1) == 1) & before
    return (asked & ~useful).sum(axis=1)


def compare(scores):
    # Reuse the exact policy gate with the corresponding arm's own controls.
    mapping = {}
    for seed in SEEDS:
        for control in ("policy", "reset", "blind"):
            src = "effect" if control == "policy" else "effect-" + control
            mapping[f"{control}-{seed}"] = scores[f"{src}-{seed}"]
    safety = scoring.decision(mapping)
    failures = list(safety["failed"])

    def joint(name, gap):
        return len(set.intersection(*(set(scores[name][m][gap]["won"]) for m in MODES)))

    def total(name, field):
        return sum(v[field] for mode in scores[name].values() for v in mode.values())

    for seed in SEEDS:
        effect = f"effect-{seed}"
        if joint(effect, "4") <= joint(f"scrambled-{seed}", "4"):
            failures.append(f"{seed} no gap 4 advantage over scrambled")
        for arm in "policy", "jepa":
            other = f"{arm}-{seed}"
            if any(joint(effect, g) < joint(other, g) for g in scoring.REQUIRED_GAPS):
                failures.append(f"{seed} regression vs {arm}")
            if not any(total(effect, k) < total(other, k) for k in ("premature", "wasted")):
                failures.append(f"{seed} no error reduction vs {arm}")
    return {"passed": not failures, "failed": failures, "safety": safety}


def evaluate(base, effects, out, dev):
    out.mkdir(parents=True, exist_ok=False)
    scores = {}
    for mode in MODES:
        batch = world.build([11] if dev else range(793500, 793564), (1, 2, 4), mode)
        np.savez(out / f"inputs-{mode}.npz", **batch)

        def record(name, result):
            cells = scoring.score(batch, *result)
            extra = wasted(batch, result[0])
            for gap, cell in cells.items():
                cell["wasted"] = int(extra[batch["gap"] == int(gap)].sum())
            scores.setdefault(name, {})[mode] = cells
            np.savez(out / f"{name}-{mode}.npz", **dict(zip(
                ("actions", "done", "correct", "premature"), result, strict=True)))

        record("threshold", rollout(batch))
        expected = [11] if dev else list(range(793500, 793564))
        if any(sorted(cell["won"]) != expected for cell in scores["threshold"][mode].values()):
            raise ValueError("Threshold reference failed")
        for seed in SEEDS:
            for arm in ALL:
                name = f"{arm}-{seed}"
                path = base if arm in ARMS else effects
                with np.load(path / f"{name}.npz") as f:
                    if f["losses"].shape != (500,) or not all(np.isfinite(v).all() for v in f.values()):
                        raise ValueError("unmatched fit")
                    params = {k[2:]: f[k] for k in f.files if k.startswith("p_")}
                record(name, rollout(batch, params))
                if arm == "effect":
                    for control in ("reset", "blind"):
                        record(f"{arm}-{control}-{seed}", rollout(batch, params, control))
    report = {"scores": scores}
    if not dev:
        report["decision"] = compare(scores)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "effects", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        evaluate(args.base, args.effects, args.out, args.dev)
