"""Enumerate the authored count control without supplying length to the cell."""
from itertools import product
import json

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import policy_step, read_action


def audit(params):
    policy_step.validate_alignment(params)
    read_action.validate_params(params)
    step = jax.jit(policy_step.step)
    report = {}
    for length in range(2, 9):
        rows = [(bits, odd) for bits in product((0, 1), repeat=length)
                for odd in range(1, 16, 2) if 16 * sum(bits) != odd * length]
        x = np.zeros((len(rows), length + 1, 78), np.float32)
        x[:, :length, 66] = 2 * np.asarray([b for b, _ in rows]) - 1
        x[:, length, 67] = [odd/16 for _, odd in rows]
        state = jnp.broadcast_to(params["h0"], (len(rows), 32))
        for frame in x.transpose(1, 0, 2):
            out = step(params, jnp.asarray(frame), state)
            state = out.state
        labels = [6 if 16 * sum(b) > odd * length else 5 for b, odd in rows]
        scores = np.asarray(out.logits).copy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite action logits")
        index = (np.arange(len(rows)), labels)
        expected = scores[index]
        scores[index] = -np.inf
        margin = expected - scores.max(axis=1)
        report[length] = dict(n=len(rows), correct=int((margin > 0).sum()),
                              min_margin=float(margin.min()))
    return report


if __name__ == "__main__":
    from experiments.authored_count import author

    with jax.default_matmul_precision("highest"):
        print(json.dumps(audit(author()), allow_nan=False))
