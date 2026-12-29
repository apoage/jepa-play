"""Frozen replay of interleaved histories. Store the transcript of every decision."""
import argparse
from itertools import product
import json
from pathlib import Path

import jax
import numpy as np

from experiments import audit_grade, audit_replay, corroborate, inspect_core
from experiments import joint_retention_eval as legacy
from experiments import keyed_history, keyed_replay, live_store, verified_store

GAPS = legacy.GAP_KEYS
HELD = ("ABBA", "BAAB")
ERRORS = ("premature", "false_refusals", "invalid_verifies", "prefix_errors", "count_errors")


def grade(batch, trace, expected):
    prefix, actions, done, correct, premature, primary, secondary = trace
    errors = dict(
        prefix_errors=(prefix != 0).any(1),
        invalid_verifies=legacy.invalid_attempts(actions),
        premature=premature,
        false_refusals=(actions == 4).any(1) & ~correct,
        count_errors=secondary != int(batch["mode"] != "clean"),
    )
    good = done & correct & (actions == expected).all(axis=1)
    good &= primary == (expected == 1).sum(axis=1)
    for mask in errors.values():
        good &= ~mask
    scores = {}
    for gap in GAPS:
        ix = batch["gap"] == int(gap)
        worlds = np.unique(batch["seed"][ix])
        won = np.setdiff1d(worlds, batch["seed"][ix & ~good]).tolist()
        scores[gap] = dict(won=won, **{k: int(v[ix].sum()) for k, v in errors.items()})
    return scores


def summarize(results):
    cells = {}
    for name, stats in results.items():
        cells[name] = {}
        for gap in GAPS:
            def winners(group):
                return set.intersection(*(set(row[gap]["won"]) for row in stats[group].values()))

            retained = winners("legacy") & winners("history")
            wins = winners("normal")
            errors = {key: sum(row[gap].get(key, 0) for group in ("legacy", "history", "normal")
                               for row in stats[group].values()) for key in ERRORS}
            leads = {} if name == "reference" else {
                control: len(wins) - len(winners(control)) for control in ("erase", "swap", "reset")}
            cells[name][gap] = dict(joint=len(wins & retained), held=len(wins),
                                    familiar=len(winners("familiar")), retained=len(retained),
                                    errors=errors, leads=leads)
    for name in ("w38", "w124"):
        for gap, r in cells[name].items():
            r["leads"]["reference"] = r["held"] - cells["reference"][gap]["held"]
            r["passed"] = (r["joint"] >= 58 and not any(r["errors"].values())
                           and min(r["leads"].values()) >= 20)
    return cells


def evaluate(fits, out, seed, dev):
    out.mkdir(exist_ok=False, parents=True)
    seeds = [11] if dev else range(864500, 864564)
    params = {name: legacy._load_params(fits / name / f"policy-{seed}.npz")
              for name in ("reference", "w38", "w124")}
    results = {name: {} for name in params}
    step = jax.jit(inspect_core.step)

    def record(name, group, key, trace, stats):
        results[name].setdefault(group, {})[key] = stats
        # The longest recorded counter is 12. Store compact, lossless action rows.
        np.savez_compressed(out / f"{name}-{group}-{key}.npz",
                            *(np.asarray(x, dtype=np.int8) for x in trace))

    for mode in legacy.ALL_MODES:
        missing = mode in legacy.MISSING_MODES
        store = live_store if missing else verified_store
        batch = store.build(seeds, legacy.GAPS, mode)
        for name, p in params.items():
            env = legacy.MissingStoreWrapper(batch) if missing else verified_store.Env(batch)
            trace = legacy.run.rollout(batch, p, env=env, step_fn=step)
            invalid = env.invalid_verify if missing else legacy.invalid_attempts(trace[0])
            trace += (invalid, env.primary_reads, env.secondary_reads)
            record(name, "stress" if mode == "silent" else "legacy", mode,
                   trace, legacy.score_mode(batch, *trace))
    for mode in audit_replay.ALLOWED_MODES:
        batch = verified_store.build(seeds, legacy.GAPS, mode)
        expert = corroborate.expert(batch)
        expected = np.where(expert["mask"], expert["actions"], -1)
        for sign in (-1, 1):
            for name, p in params.items():
                trace = audit_replay.rollout(batch, p, sign, step_fn=step)
                record(name, "history", f"{mode}_{sign}", trace, audit_grade.grade(batch, trace))
            for layout, d0, d1 in product((*HELD, "ABAB"), (-1, 1), (-1, 1)):
                key = f"{mode}_{sign}_{layout}_{d0}_{d1}"
                controls = ("normal", "erase", "reset", "swap") if layout in HELD else ("familiar",)
                for ctrl in controls:
                    obs = keyed_history.prefix(batch, sign, (d0, d1), layout,
                                               ctrl if ctrl in ("erase", "swap") else "normal")
                    if ctrl in ("normal", "familiar"):
                        indices = np.argsort(obs[:, :, :-1].sum(-1), axis=1)[:, -2:]
                        signs = np.take_along_axis(obs[:, :, -1], indices, axis=1)
                        if not np.all((signs[:, 0] == signs[:, 1]) == (mode == "clean")):
                            raise ValueError("scripted prefix ceiling failed")
                    for name, p in params.items():
                        if name == "reference" and ctrl not in ("normal", "familiar"):
                            continue
                        trace = keyed_replay.rollout(batch, p, obs, reset=ctrl == "reset", step_fn=step)
                        record(name, ctrl, key, trace, grade(batch, trace, expected))
        print(seed, mode, "complete", flush=True)
    (out / "scores.json").write_text(json.dumps(results))
    (out / "decision.json").write_text(json.dumps(summarize(results), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=legacy.FITS)
    parser.add_argument("--dev", action="store_true")
    with jax.default_matmul_precision("highest"):
        evaluate(**vars(parser.parse_args()))
