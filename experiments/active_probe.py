"""Fit on causal prefixes, evaluate only through the live action callback."""
import argparse
from itertools import product
import json
from pathlib import Path

import jax
import numpy as np

from experiments import (active_fit, active_live, channel_replay, inspection_oracle,
                         inspection_world, legacy_parity, reverse_fit, stream_cases,
                         stream_replay)
from jepa_play import policy_step, read_action

TRAIN = (7/16, 9/16)
NOVEL = (13/32, 19/32)


def batch(prices):
    frames, lengths, labels = [], [], []
    for price in prices:
        for depth in range(5):
            for prefix in product((0, 1), repeat=depth):
                row = np.zeros((5, 78), np.float32)
                for i, bit in enumerate((None, *prefix)):
                    row[i] = inspection_world.frame(bit, price)
                frames.append(row)
                lengths.append(depth + 1)
                labels.append(inspection_oracle.optimal(prefix, price)[1][0])
    return np.stack(frames), np.array(lengths, np.int32), np.array(labels, np.int32)


def check_update(base, tuned):
    read_action.validate_params(tuned)
    policy_step.validate_alignment(tuned)
    for key in base:
        difference = np.asarray(base[key]) != np.asarray(tuned[key])
        if key == "w1":
            difference[64:, 68:70] = False
        if difference.any():
            raise ValueError(f"Unexpected change in {key}")


def run(fit, archive, baseline_trace, out):
    out.mkdir(exist_ok=False, parents=True)
    originals = reverse_fit.load_all(fit)
    x, lengths, y = batch(TRAIN)
    trained, report = {}, {}
    step = jax.jit(policy_step.step)
    for name, base in originals.items():
        tuned = active_fit.fit(base, x, lengths, y)
        check_update(base, tuned)
        trained[name] = tuned
        np.savez(out / f"{name}.npz", **tuned)
        report[name] = {"prefix_logits": np.asarray(
            active_fit.logits(tuned, x, lengths)).tolist()}
    for name, tuned in trained.items():
        for arm, params in (("tuned", tuned), ("reset", tuned), ("original", originals[name])):
            report[name][arm] = [
                record for price in TRAIN + NOVEL
                for record in active_live.evaluate(params, price, inspection_world.play,
                                                   reset=arm == "reset", step_fn=step)]
    (out / "actions.json").write_text(json.dumps(report, allow_nan=False))
    legacy = out / "legacy"
    stream_replay.replay(trained, stream_cases.select(archive), legacy,
                         episode=channel_replay.guarded_episode)
    return legacy_parity.compare(baseline_trace, legacy / "trace.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "archive", "baseline_trace", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    with jax.default_matmul_precision("highest"):
        print(run(**vars(parser.parse_args())))
