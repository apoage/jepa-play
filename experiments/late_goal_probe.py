"""Measure linear recovery of the ordered destination contrast without a goal."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import late_goal_data, late_goal_readout, reverse_fit
from jepa_play import policy_step


@jax.jit
def states(params, frames):
    state = jnp.broadcast_to(params["h0"], (*frames.shape[:2], 32))
    for t in range(frames.shape[2]):
        state = policy_step.step(params, frames[:, :, t], state).state
    return state


def run(fit, out):
    out.mkdir(exist_ok=False, parents=True)
    policies = reverse_fit.load_all(fit)
    train, labels = late_goal_data.build(range(535000, 535512), 1)
    test = {d: late_goal_data.build(range(536000, 536256), d) for d in (1, 3)}
    report = {}
    for name, params in policies.items():
        policy_step.validate_alignment(params)
        train_x = states(params, train)
        arrays = dict(train_x=train_x, train_y=labels)
        report[name] = {}
        for delay, (obs, target) in test.items():
            features = states(params, obs)
            pred = late_goal_readout.predict(train_x, labels, features)
            reset = states(params, obs[:, :, -1:])
            if not np.array_equal(reset[:, 0], reset[:, 1]):
                raise ValueError("Nonidentical reset states")
            copied = obs[:, :, 1, :32] - obs[:, :, 2, :32]
            if not np.array_equal(copied, target):
                raise ValueError("Preview control failed")
            result = late_goal_readout.metrics(pred, target)
            result["passed"] = bool(result["n"] == 256 and result["paired"] >= 192
                                    and result["paired"] - result["shifted"] >= 26
                                    and result["mean_cosine"] >= 0.15)
            report[name][delay] = result
            arrays.update({f"x{delay}": features, f"y{delay}": target, f"pred{delay}": pred})
        np.savez(out / f"{name}.npz", **arrays)
    (out / "scores.json").write_text(json.dumps(report, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    with jax.default_matmul_precision("highest"):
        print(run(**vars(parser.parse_args())))
