"""Measure mixing versus discrete transport on frozen one-step exchange fits."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import role_discrete, role_eval, role_fit, role_operator
from jepa_play import predictive


def commands(n):
    pairs = list(combinations(range(n), 2))
    flags = np.zeros((len(pairs) + 1, n), np.float32)
    expected = np.tile(np.arange(n), (len(flags), 1))
    for k, (a, b) in enumerate(pairs, 1):
        flags[k, [a, b]] = 1
        expected[k, [a, b]] = (b, a)
    return flags, expected


@jax.jit
def replay(p, x, flags):
    z = predictive.encode(p, x)

    def advance(carry, command):
        soft, hard = carry
        return (role_operator.step(p, soft, command), role_discrete.hard_step(p, hard, command)), None

    (soft, hard), _ = jax.lax.scan(advance, (z, z), flags)
    return z, soft, hard


def evaluate(fits, out, dev):
    out.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(11 if dev else 877500)
    batch = 4 if dev else 128
    report, evidence = {}, {}
    for slots in (3, 8, 32):
        commands_all, expected = commands(slots)
        x, flags, truth = role_fit.worlds(rng, batch, slots, 256)
        evidence[f"truth-{slots}"] = truth[-1]
        for seed in role_eval.SEEDS:
            controls = role_eval.make_control_params(seed)
            for arm in role_eval.ALL_ARMS:
                key = f"{arm}-{seed}-{slots}"
                p = (controls[arm] if arm in controls else
                     role_eval.load_online_params(fits / f"{arm}-{seed}.npz"))
                route = np.asarray(role_discrete.destinations(p, commands_all))
                stats = role_discrete.route_stats(p, commands_all)
                z, soft, hard = map(np.asarray, replay(p, x, flags))
                goal = z[np.arange(batch)[:, None], truth[-1]]
                finite = bool(np.asarray(stats["finite"]).all() and
                              all(np.isfinite(v).all() for v in (z, soft, hard)))
                if not finite:
                    raise ValueError(f"{key} nonfinite")
                info = dict(correct=int((route == expected).all(axis=1).sum()),
                            commands=len(route), margin=float(stats["margin"].min()),
                            unique=bool(stats["permutation"].all()))
                for label, final in (("soft", soft), ("hard", hard)):
                    exact = (final.view(np.uint32) == goal.view(np.uint32)).all(axis=(1, 2))
                    rel = np.linalg.norm(final - goal, axis=(1, 2)) / np.linalg.norm(goal, axis=(1, 2))
                    info[label] = dict(exact=int(exact.sum()), median=float(np.median(rel)))
                    evidence[f"{key}-{label}"] = final
                evidence[key + "-initial"] = z
                evidence[key + "-routing"] = np.asarray(role_operator.routing(p, commands_all))
                info["passed"] = bool(info["correct"] == info["commands"] and info["unique"]
                                      and info["margin"] > 1e-4 and info["hard"]["exact"] == batch
                                      and info["hard"]["median"] < info["soft"]["median"])
                report[key] = info
        print(slots, "actors complete", flush=True)
    passed = all(report[f"jepa-{s}-{n}"]["passed"] for s in role_eval.SEEDS for n in (3, 8, 32))
    np.savez_compressed(out / "raw.npz", **evidence)
    (out / "summary.json").write_text(json.dumps(dict(passed=passed, cells=report),
                                                 indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    with jax.default_matmul_precision("highest"):
        evaluate(**vars(parser.parse_args()))
