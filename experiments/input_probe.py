"""Fit only the reserved observation columns, then replay legacy decisions."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import (evidence_history, input_fit, input_score, live_stream,
                         reverse_fit, stream_cases, stream_replay)


def check_update(before, after):
    """Enforce exact preservation, including parameters outside the first layer."""
    if before.keys() != after.keys():
        raise ValueError("Parameter set changed")
    for name in before:
        a, b = np.asarray(before[name]), np.asarray(after[name])
        if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(b).all():
            raise ValueError(f"Bad parameter {name}")
        diff = a != b
        if name == "w1":
            if a.shape != (88, 110):
                raise ValueError("Unexpected first layer")
            diff[64:, 66:68] = False
        if diff.any():
            raise ValueError(f"Changed protected entries in {name}")


def inputs(rows):
    return jnp.asarray(np.stack([evidence_history.frames(*row) for row in rows]))


def run(fit, archive, out):
    out.mkdir(exist_ok=False, parents=True)
    originals = reverse_fit.load_all(fit)
    train = evidence_history.cases("train")
    x = inputs(train)
    y = jnp.asarray([6 if sum(b) > 4*p else 5 for b, p in train], dtype=jnp.int32)
    policies = {}
    report = {}
    for name, params in originals.items():
        updated = input_fit.fit(params, x, y)
        check_update(params, updated)
        policies[name] = updated
        np.savez(out / f"{name}.npz", **updated)
    predict = input_fit.logits
    for split in ("train", "unseen_order", "unseen_price"):
        rows = evidence_history.cases(split)
        observations = inputs(rows)
        report[split] = {}
        for name, params in policies.items():
            results = {}
            for arm, weights in (("original", originals[name]), ("tuned", params), ("reset", params)):
                values = np.asarray(predict(weights, observations, reset=arm == "reset"))
                results[arm] = dict(input_score.score(rows, values), logits=values.tolist())
            report[split][name] = results
    (out / "scores.json").write_text(json.dumps(report, allow_nan=False))
    legacy = stream_cases.select(archive)
    if len(legacy) != 720:
        raise ValueError("Incomplete legacy sample")
    return stream_replay.replay(policies, legacy, out / "legacy", episode=live_stream.episode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "archive", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    with jax.default_matmul_precision("highest"):
        print(run(**vars(parser.parse_args())))
