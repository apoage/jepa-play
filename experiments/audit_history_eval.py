"""Measure retained decisions and sensitivity to the two earlier audit signs."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import audit_replay, audit_grade, joint_retention_eval as legacy
from experiments import verified_store

KEYS = ("prefix", "actions", "done", "correct", "premature", "primary", "secondary")
ERRORS = ("prefix_errors", "premature", "false_refusals", "invalid_verifies", "count_errors")


def summarize(history, prior):
    decisions = {}
    for name, scores in history.items():
        fit = {}
        for gap in legacy.GAP_KEYS:
            def winners(mode_map):
                return set.intersection(*(set(stats[gap]["won"]) for stats in mode_map.values()))

            by_control = {c: winners(scores[c]) for c in audit_replay.CONTROLS}
            wins = by_control["normal"]
            errors = {key: sum(m[gap][key] for m in scores["normal"].values()) for key in ERRORS}
            old = prior["scores"][name]
            retained = winners({m: old[m] for m in legacy.JOINT_MODES})
            joint = wins & retained
            passed = (len(joint) >= legacy.MIN_JOINT and not any(errors.values())
                      and legacy._safety_ok(old, gap)
                      and all(len(wins) - len(by_control[c]) >= legacy.MIN_LEAD
                              for c in ("reset", "swap", "erase")))
            if not name.startswith("reference-"):
                arm, seed = name.split("-")
                passed &= all(len(retained) - prior["joint"][f"{arm}-{c}-{seed}"][gap]
                              >= legacy.MIN_LEAD for c in ("reset", "blind"))
            fit[gap] = dict(joint=len(joint), retained=len(retained), errors=errors,
                            history={c: len(v) for c, v in by_control.items()}, passed=passed)
        decisions[name] = fit
    passed = all(decisions[f"policy-{s}"][g]["passed"] for s in legacy.FITS for g in legacy.GAP_KEYS)
    gain = all(decisions[f"jepa-{s}"][g]["passed"] and
               decisions[f"jepa-{s}"][g]["joint"] > decisions[f"{arm}-{s}"][g]["joint"]
               for s in legacy.FITS for g in legacy.GAP_KEYS for arm in ("policy", "shuffled"))
    return dict(passed=passed, forecast_gain=gain, counts=decisions)


def evaluate(fits, reference, out, dev):
    out.mkdir(exist_ok=False, parents=True)
    seeds = legacy.DEV_SEEDS if dev else range(843500, 843564)
    params = {f"{arm}-{s}": legacy._load_params(root / f"{stem}-{s}.npz")
              for arm, root, stem in [(a, fits, a) for a in legacy.ARMS] + [("reference", reference, "policy")]
              for s in legacy.FITS}
    prior = legacy.evaluate(fits, reference, out / "legacy", dev, primary_seeds=seeds)
    history = {name: {c: {} for c in audit_replay.CONTROLS} for name in params}
    for mode in audit_replay.ALLOWED_MODES:
        batch = verified_store.build(seeds, legacy.GAPS, mode)
        for sign in (-1, 1):
            tag = f"{mode}_{sign}"
            for name, policy in params.items():
                for control in audit_replay.CONTROLS:
                    result = audit_replay.rollout(batch, policy, sign, control)
                    history[name][control][tag] = audit_grade.grade(batch, result)
                    np.savez(out / f"{name}_{control}_{tag}.npz", **dict(zip(KEYS, result, strict=True)))
    (out / "history.json").write_text(json.dumps(history))
    if not dev:
        (out / "decision.json").write_text(json.dumps(summarize(history, prior), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fits", "reference", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--dev", action="store_true")
    with jax.default_matmul_precision("highest"):
        evaluate(**vars(parser.parse_args()))
