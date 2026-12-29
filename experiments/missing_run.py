"""One controller for inspection, evidence comparison and missing-sign refusal."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import inspect_core as model, inspect_missing as world
from experiments import inspect_missing_score as scoring
from experiments.inspect_run import ARMS, SEEDS

MODES = ("complete", "first", "second")


def train(out):
    if jax.default_backend() != "gpu":
        raise RuntimeError("Training requires GPU lease")
    out.mkdir(parents=True, exist_ok=False)
    worlds = [world.build(range(785000, 785128), (1, 2), mode) for mode in MODES]

    def combined(intervention):
        traces = [world.expert(b, intervention=intervention) for b in worlds]
        return {key: np.concatenate([t[key] for t in traces]) for key in traces[0]}

    demos, probes = combined(False), combined(True)
    for seed in SEEDS:
        for arm in ARMS:
            p, t, loss = model.fit(demos, probes, seed, arm, num_actions=5)
            data = {f"p_{k}": v for k, v in p.items()}
            data.update({f"t_{k}": v for k, v in t.items()})
            if not all(np.isfinite(v).all() for v in [loss, *data.values()]):
                raise ValueError("Nonfinite fit")
            np.savez(out / f"{arm}-{seed}.npz", losses=loss, **data)
            print(arm, seed, float(loss[-1]), flush=True)
    evaluate(out, out / "dev", [11])


def rollout(batch, params=None, control="normal"):
    env = world.Env(batch)
    obs = env.reset()
    n = len(obs)
    prev = np.full(n, 5, np.int32)
    actions = np.full((n, 12), -1, np.int32)
    h = np.zeros((n, 38), np.float32)
    first_sign = np.zeros(n, np.float32)
    done = np.zeros(n, bool)
    for tick in range(12):
        if params is None:
            sign = obs[:, -1]
            revealed = prev == 1
            second = revealed & (first_sign != 0)
            act = ((obs[:, :-1].sum(-1) > .5) & ~revealed).astype(np.int32)
            act[second] = np.where(first_sign[second] == sign[second], 2, 3)
            act[revealed & (sign == 0)] = 4
            first_sign[revealed] = sign[revealed]
        else:
            if control == "blind":
                obs = obs.copy()
                obs[:, -1] = 0
            h, logits = model.step(params, np.zeros_like(h) if control == "reset" else h, obs, prev)
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite action")
            act = np.asarray(logits).argmax(-1).astype(np.int32)
        actions[~done, tick] = act[~done]
        obs, done, correct, premature = env.step(act)
        prev = act
        if done.all():
            break
    return actions, done, correct, premature


def evaluate(fits, out, seeds):
    out.mkdir(parents=True, exist_ok=False)
    scores = {}
    for mode in MODES:
        batch = world.build(seeds, (1, 2, 4), mode)
        np.savez(out / f"inputs-{mode}.npz", **batch)

        def record(name, result):
            scores.setdefault(name, {})[mode] = scoring.score(batch, *result)
            np.savez(out / f"{name}-{mode}.npz", **dict(zip(
                ("actions", "done", "correct", "premature"), result, strict=True)))

        record("threshold", rollout(batch))
        if any(len(v["won"]) != len(seeds) for v in scores["threshold"][mode].values()):
            raise ValueError("Invalid reference")
        for arm in ARMS:
            for seed in SEEDS:
                name = f"{arm}-{seed}"
                with np.load(fits / f"{name}.npz") as f:
                    params = {k[2:]: f[k] for k in f.files if k.startswith("p_")}
                record(name, rollout(batch, params))
                if arm == "policy":
                    for control in ("reset", "blind"):
                        record(f"{control}-{seed}", rollout(batch, params, control))
    report = dict(scores=scores)
    if len(seeds) == 64:
        report["decision"] = scoring.decision(scores)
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
            evaluate(args.evaluate, args.out, range(785500, 785564))
