"""Choose SAVE from a prior request and each currently visible key."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import keyed_predictor as model, keyed_world, return_choice, return_score
from jepa_play import predictive

SEEDS = (11, 12, 13)


def train(out):
    if jax.default_backend() != "gpu":
        raise RuntimeError("Training requires GPU lease")
    out.mkdir(parents=True, exist_ok=False)
    batch = keyed_world.build(range(768000, 768256), (1, 2))
    for arm in model.ARMS:
        for seed in SEEDS:
            params, ema, losses = model.fit(batch["keys"], batch["cue"], batch["values"],
                                             batch["env"]["future"][:, 1], seed, arm)
            weights = {f"p_{k}": v for k, v in params.items()}
            weights.update({f"t_{k}": v for k, v in (ema or {}).items()})
            if not all(np.isfinite(v).all() for v in [losses, *weights.values()]):
                raise ValueError("Nonfinite fit")
            np.savez(out / f"{arm}-{seed}.npz", losses=losses, **weights)
    evaluate(out, out / "dev", [11], False)


def decision(results, ranks):
    failures = []
    for seed in SEEDS:
        key = f"jepa-{seed}"
        if min(ranks[key]) < 8:
            failures.append(f"{seed}/rank")
        for delay in ("1", "2", "3"):
            primary = results[key][delay]
            other = [results[name][delay] for name in (f"erased-{seed}", "first", "last")]
            if (primary["groups"] < 58 or primary["false_return"] or
                    any(primary["groups"] - c["groups"] < 20 for c in other)):
                failures.append(f"{seed}/{delay}")
    return dict(passed=not failures, failed=failures)


def evaluate(fits, out, seeds, duplicate):
    batch = keyed_world.build(seeds, (1, 2, 3), duplicate=duplicate)
    data = batch["env"]
    return_choice.validate_panel(data, seeds, duplicate)
    out.mkdir(parents=True, exist_ok=False)
    keys, cue = batch["keys"], batch["cue"]
    exact = (keys == cue[:, None]).all(-1)
    if not np.array_equal(exact[:, 1], data["slot"] == 1) or not np.all(exact.sum(1) == 1 + duplicate):
        raise ValueError("Unbound cue")
    choices = {"exact": exact, "first": np.broadcast_to([True, False], exact.shape),
               "last": np.broadcast_to([False, True], exact.shape)}
    values = np.unique(batch["values"].reshape(-1, 32), axis=0)
    ranks = {}
    for arm in model.ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            with np.load(fits / f"{key}.npz") as f:
                params = {k[2:]: f[k] for k in f.files if k.startswith("p_")}
                target = {k[2:]: f[k] for k in f.files if k.startswith("t_")}
            # Present one key at a time. No later key, stored value or eventual query.
            choices[key] = np.concatenate([
                np.asarray(model.writes(params, keys[:, i:i+1], cue, arm)) for i in range(2)
            ], axis=1)
            if target:
                ranks[key] = [return_score._effective_rank(predictive.encode(enc, values))
                              for enc in (params, target)]
    results, traces, cache = {}, {}, {}
    for key, writes in choices.items():
        identity = writes.tobytes()
        if identity not in cache:
            cache[identity] = keyed_world.execute(batch, writes)
        commands, correct = cache[identity]
        traces[key + "_writes"] = writes
        traces[key + "_commands"] = commands
        traces[key + "_correct"] = correct
        valid = correct.all(-1) & (writes == exact).all(-1)
        if key == "exact" and not valid.all():
            raise ValueError("Broken copy baseline")
        results[key] = {}
        for delay in (1, 2, 3):
            subset = data["delay"] == delay
            groups = sum(bool(valid[subset & (data["seed"] == seed)].all()) for seed in seeds)
            results[key][str(delay)] = dict(groups=groups, total=len(seeds),
                false_return=int(((commands[subset] == 3) & ~correct[subset]).sum()),
                wrong_writes=int((writes[subset] != exact[subset]).sum()))
    np.savez(out / "traces.npz", **traces, seed=data["seed"], order=data["order"],
             slot=data["slot"], delay=data["delay"], keys=keys, cue=cue)
    report = dict(scores=results, ranks=ranks)
    if len(seeds) == 64:
        report["decision"] = decision(results, ranks)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    if args.evaluate is None:
        train(args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for tag in ("single", "duplicate"):
            evaluate(args.evaluate, args.out / tag, range(768500, 768564), tag == "duplicate")
