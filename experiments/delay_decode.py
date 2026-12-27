"""Measure 2x2 delay-specific linear recovery of ordered destination contrast."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import late_goal_data, late_goal_probe, late_goal_readout, reverse_fit
from jepa_play import policy_step

TRAIN_SEEDS = range(541000, 541512)
TEST_SEEDS = range(542000, 542256)
DELAYS = (1, 3)


def _cell_passed(result):
    return bool(
        result["n"] == 256
        and result["paired"] >= 192
        and result["paired"] - result["shifted"] >= 26
        and result["mean_cosine"] >= 0.15
    )


def run(fit, out):
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    policies = reverse_fit.load_all(fit)

    train_obs1, train_y1 = late_goal_data.build(TRAIN_SEEDS, 1)
    train_obs3, train_y3 = late_goal_data.build(TRAIN_SEEDS, 3)
    if not np.array_equal(train_y1, train_y3):
        raise ValueError("Train targets differ across delays")

    test_obs1, test_y1 = late_goal_data.build(TEST_SEEDS, 1)
    test_obs3, test_y3 = late_goal_data.build(TEST_SEEDS, 3)
    if not np.array_equal(test_y1, test_y3):
        raise ValueError("Test targets differ across delays")

    train_obs = {1: train_obs1, 3: train_obs3}
    test_obs = {1: test_obs1, 3: test_obs3}
    train_y = train_y1
    test_y = test_y1

    report = {}
    for name, params in policies.items():
        policy_step.validate_alignment(params)
        train_x = {d: late_goal_probe.states(params, train_obs[d]) for d in DELAYS}
        test_x = {d: late_goal_probe.states(params, test_obs[d]) for d in DELAYS}

        arrays = {
            "train_x1": train_x[1],
            "train_x3": train_x[3],
            "train_y": train_y,
            "x1": test_x[1],
            "x3": test_x[3],
            "y": test_y,
        }
        report[name] = {}
        for train_d in DELAYS:
            for test_d in DELAYS:
                key = f"{train_d}{test_d}"
                pred = late_goal_readout.predict(train_x[train_d], train_y, test_x[test_d])
                result = late_goal_readout.metrics(pred, test_y)
                result["passed"] = _cell_passed(result)
                report[name][key] = result
                arrays[f"pred{key}"] = pred

        np.savez(out / f"{name}.npz", **arrays)

    (out / "scores.json").write_text(json.dumps(report, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    with jax.default_matmul_precision("highest"):
        print(run(**vars(parser.parse_args())))
