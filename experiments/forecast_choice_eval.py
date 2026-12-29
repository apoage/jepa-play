"""Measure transfer from latent predictions into the actions actually taken."""
import argparse
from functools import partial
import json
from pathlib import Path
import jax
import numpy as np

from experiments import audit_grade, audit_replay, audit_traces
from experiments import forecast_policy, inspect_core, joint_retention_eval as legacy
from experiments import live_store, verified_store
from jepa_play import predictive


_hidden = jax.jit(forecast_policy._unroll_hidden)


def fidelity(p, target, traces):
    # Score the executed action and a cyclically reassigned action at identical states.
    actual, rotated, targets = [], [], []
    for data in traces:
        for i in range(0, len(data["x"]), 512):
            d = {k: v[i:i+512] for k, v in data.items()}
            mask = d["predict_mask"]
            h, _ = _hidden(p, d["x"], d["prev"])
            z = predictive.encode(target, d["future"])
            targets.append(np.asarray(z)[mask])
            for shift, sink in [(0, actual), (1, rotated)]:
                pred = inspect_core._predict_latent(p, h, (d["actions"] - shift) % 6)
                sink.append(np.asarray(pred - z)[mask])
    return dict(mse=float(np.mean(np.square(np.concatenate(actual)))),
                rotated_mse=float(np.mean(np.square(np.concatenate(rotated)))),
                target_std=float(np.concatenate(targets).std(axis=0).mean()),
                n=sum(map(len, targets)))


def evaluate(fits, out, dev, reference):
    out.mkdir(exist_ok=False, parents=True)
    seeds = [11] if dev else range(856500, 856564)
    params = {}
    forecasts = {}
    for seed in legacy.FITS:
        params[f"reference-{seed}"] = legacy._load_params(reference / f"policy-{seed}.npz")
    traces = [audit_traces.traces(seeds, intervention=flag) for flag in (False, True)]
    for arm in ("direct", "policy", "shuffled", "jepa"):
        for seed in legacy.FITS:
            name = f"{arm}-{seed}"
            path = fits / f"{name}.npz"
            p = legacy._load_params(path)
            params[name] = p
            if arm != "direct":
                with np.load(path) as a:
                    target = {k[2:]: a[k] for k in a.files if k.startswith("t_")}
                forecasts[name] = fidelity(p, target, traces)
    (out / "fidelity.json").write_text(json.dumps(forecasts, allow_nan=False))
    scores = {name: {} for name in params}
    steps = dict(direct=jax.jit(inspect_core.step), normal=jax.jit(forecast_policy.step),
                 rotate=jax.jit(partial(forecast_policy.step, swap=True)))
    def save(name, key, trace, stats):
        scores[name][key] = stats
        np.savez(out / f"{name}_{key}.npz", *trace)
    for mode in legacy.ALL_MODES:
        missing = mode in legacy.MISSING_MODES
        store = live_store if missing else verified_store
        batch = store.build(seeds, legacy.GAPS, mode)
        for name, p in params.items():
            fn = steps["direct" if name.startswith(("direct-", "reference-")) else "normal"]
            env = legacy.MissingStoreWrapper(batch) if missing else verified_store.Env(batch)
            trace = legacy.run.rollout(batch, p, env=env, step_fn=fn)
            invalid = env.invalid_verify if missing else legacy.invalid_attempts(trace[0])
            trace += (invalid, env.primary_reads, env.secondary_reads)
            save(name, mode, trace, legacy.score_mode(batch, *trace))
    for mode in audit_replay.ALLOWED_MODES:
        batch = verified_store.build(seeds, legacy.GAPS, mode)
        for sign in (-1, 1):
            for name, p in params.items():
                direct = name.startswith(("direct-", "reference-"))
                for ctrl in (("normal",) if direct else ("normal", "erase", "rotate")):
                    fn = steps["direct" if direct else "rotate" if ctrl == "rotate" else "normal"]
                    trace = audit_replay.rollout(batch, p, sign, "erase" if ctrl == "erase" else "normal",
                                                 step_fn=fn)
                    save(name, f"{ctrl}_{mode}_{sign}", trace, audit_grade.grade(batch, trace))
    (out / "scores.json").write_text(json.dumps(scores))
    if not dev:
        (out / "decision.json").write_text(json.dumps(decision(scores, forecasts), indent=2))


def decision(scores, forecasts):
    counts = {}
    for name, stats in scores.items():
        counts[name] = {}
        for gap in legacy.GAP_KEYS:
            def worlds(keys):
                return set.intersection(*(set(stats[k][gap]["won"]) for k in keys))
            def keys(ctrl):
                return [f"{ctrl}_{m}_{s}" for m in audit_replay.ALLOWED_MODES for s in (-1, 1)]
            history = worlds(keys("normal"))
            joint = history & worlds(legacy.JOINT_MODES)
            safe = legacy._safety_ok(stats, gap) and not any(
                stats[k][gap][field] for k in keys("normal")
                for field in ("prefix_errors", "premature", "false_refusals", "invalid_verifies", "count_errors"))
            leads = {} if name.startswith(("direct-", "reference-")) else {
                ctrl: len(history) - len(worlds(keys(ctrl))) for ctrl in ("erase", "rotate")}
            counts[name][gap] = dict(joint=len(joint), safe=safe, leads=leads)
    passed = True
    for s in legacy.FITS:
        f = forecasts[f"jepa-{s}"]
        passed &= f["mse"] < f["rotated_mse"] and f["target_std"] > .01
        for g in legacy.GAP_KEYS:
            r = counts[f"jepa-{s}"][g]
            passed &= r["safe"] and r["joint"] >= 58 and min(r["leads"].values()) >= 20
            for arm in ("policy", "shuffled", "direct", "reference"):
                passed &= r["joint"] >= counts[f"{arm}-{s}"][g]["joint"] + (5 if g == "4" else 0)
    return dict(passed=passed, counts=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("reference", type=Path, help="frozen round 164 fits")
    parser.add_argument("--dev", action="store_true")
    with jax.default_matmul_precision("highest"):
        evaluate(**vars(parser.parse_args()))
