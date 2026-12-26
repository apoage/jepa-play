"""J311 regenerative-bit capacity control in the 15,727-entry FP32 read_action cell.

Authors all weights directly to test whether an open constant update gate
(z[0] = sigmoid(ln(3)) = 0.75) can retain and replace one signed bit via
state feedback despite arbitrary-length low-magnitude distractions in [-0.02, 0.02].

Protocol:
- All parameters are zero except:
  * Two opposing ReLUs in rows 64 and 65 representing +/-(3*h[0] + 6*obs[0])
    (feedback arm) or +/-(6*obs[0]) (matched no-feedback ablation).
  * wh[0, 64] = 1, wh[0, 65] = -1 so candidate[0] = tanh(3*h[0] + 6*obs[0]).
  * bz[0] = ln(3) so z[0] = 0.75.
  * wa[0, 0] = -1, wa[1, 0] = 1 so logits[0:2] = [-h[0], h[0]] and logits[2:] = 0.
- Evaluation uses jax.lax.scan with one read_action.step call per input, no masks.
- Shortcuts:
  * one-bit script: exact state update tracking latest write sign.
  * last-sign shortcut: predicts action from sign(obs[0]).
  * first-sign shortcut: predicts action from the stream's first write sign.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import read_action, recurrent

NUM_STREAMS = 16
BLOCK_LENGTHS = (1, 8, 64, 256, 1024)
DISTRACTION_BOUND = 0.02
POS_ROW = 64
NEG_ROW = 65
STATE_FEEDBACK_WEIGHT = 3.0
OBS_WEIGHT = 6.0
GATE_BIAS = math.log(3.0)
MIN_STATE_THRESHOLD = 0.45
MIN_MARGIN_THRESHOLD = 0.45
STEPS_PER_STREAM = len(BLOCK_LENGTHS) + sum(BLOCK_LENGTHS)  # 5 + 1353 = 1358


def build_params(*, feedback_weight: float) -> dict[str, jax.Array]:
    """Construct authored FP32 read_action params with optional state feedback."""
    params: dict[str, jax.Array] = {
        name: jnp.zeros(shape, dtype=jnp.float32)
        for name, shape in read_action.PARAM_SHAPES.items()
    }
    h0_col = recurrent.OBS_DIM + 0  # index 78 in concat([obs, state])
    w1 = params["w1"]
    w1 = w1.at[POS_ROW, 0].set(jnp.float32(OBS_WEIGHT))
    w1 = w1.at[POS_ROW, h0_col].set(jnp.float32(feedback_weight))
    w1 = w1.at[NEG_ROW, 0].set(jnp.float32(-OBS_WEIGHT))
    w1 = w1.at[NEG_ROW, h0_col].set(jnp.float32(-feedback_weight))
    params["w1"] = w1

    wh = params["wh"]
    wh = wh.at[0, POS_ROW].set(jnp.float32(1.0))
    wh = wh.at[0, NEG_ROW].set(jnp.float32(-1.0))
    params["wh"] = wh

    params["bz"] = params["bz"].at[0].set(jnp.float32(GATE_BIAS))

    wa = params["wa"]
    wa = wa.at[0, 0].set(jnp.float32(-1.0))
    wa = wa.at[1, 0].set(jnp.float32(1.0))
    params["wa"] = wa

    read_action.validate_params(params)
    return params


def generate_dataset(seed: int) -> dict[str, np.ndarray]:
    """Generate 16 deterministic streams with numpy default_rng(seed)."""
    rng = np.random.default_rng(seed)
    obs = np.zeros((NUM_STREAMS, STEPS_PER_STREAM, recurrent.OBS_DIM), dtype=np.float32)
    target_sign = np.zeros((NUM_STREAMS, STEPS_PER_STREAM), dtype=np.float32)
    first_sign = np.zeros((NUM_STREAMS,), dtype=np.float32)
    forced_long_mask = np.zeros((NUM_STREAMS, STEPS_PER_STREAM), dtype=bool)

    for s in range(NUM_STREAMS):
        first = -1.0 if s % 2 == 0 else 1.0
        first_sign[s] = first
        write_signs = (first, first, -first, first, -first)
        t = 0
        for sign, n_dist in zip(write_signs, BLOCK_LENGTHS):
            obs[s, t, 0] = np.float32(sign)
            target_sign[s, t] = np.float32(sign)
            t += 1

            draws = rng.uniform(
                -DISTRACTION_BOUND, DISTRACTION_BOUND, size=n_dist
            ).astype(np.float32)
            draws[-1] = np.float32(-DISTRACTION_BOUND * sign)
            obs[s, t : t + n_dist, 0] = draws
            target_sign[s, t : t + n_dist] = np.float32(sign)
            if n_dist >= 64:
                forced_long_mask[s, t + n_dist - 1] = True
            t += n_dist

    target_action = (target_sign > 0.0).astype(np.int32)
    return {
        "obs": obs,
        "target_sign": target_sign,
        "target_action": target_action,
        "first_sign": first_sign,
        "forced_long_mask": forced_long_mask,
    }


def _eval_arm(
    params: dict[str, jax.Array],
    obs: np.ndarray,
    target_sign: np.ndarray,
    target_action: np.ndarray,
    forced_long_mask: np.ndarray,
) -> dict[str, Any]:
    """Run fixed one-step read_action.step via jax.lax.scan across all streams."""
    read_action.validate_params(params)
    obs_j = jnp.asarray(obs, dtype=jnp.float32)  # (S, T, 78)
    obs_time_major = jnp.swapaxes(obs_j, 0, 1)  # (T, S, 78)
    h0_batch = jnp.broadcast_to(params["h0"], (obs.shape[0], recurrent.STATE_DIM))

    def scan_fn(state: jax.Array, x_t: jax.Array):
        out = read_action.step(params, x_t, state)
        return out.state, (out.state[:, 0], out.action, out.margin)

    _, (h0_seq, actions_seq, margins_seq) = jax.lax.scan(
        scan_fn, h0_batch, obs_time_major
    )

    h0_arr = np.asarray(jnp.swapaxes(h0_seq, 0, 1), dtype=np.float32)
    actions = np.asarray(jnp.swapaxes(actions_seq, 0, 1), dtype=np.int32)
    margins = np.asarray(jnp.swapaxes(margins_seq, 0, 1), dtype=np.float32)

    signed_state = h0_arr * target_sign
    errors_mask = actions != target_action
    forced_long_total = int(np.sum(forced_long_mask))
    forced_long_errors = int(np.sum(errors_mask & forced_long_mask))

    return {
        "errors": int(np.sum(errors_mask)),
        "total_steps": int(actions.size),
        "min_signed_state": float(np.min(signed_state)),
        "min_margin": float(np.min(margins)),
        "forced_long_errors": forced_long_errors,
        "forced_long_total": forced_long_total,
    }


def _eval_shortcuts(dataset: dict[str, np.ndarray]) -> dict[str, int]:
    """Evaluate one-bit script, last-sign shortcut, and first-sign shortcut."""
    obs0 = dataset["obs"][:, :, 0]
    target_action = dataset["target_action"]
    first_sign = dataset["first_sign"]

    # One-bit script: update stored bit when |obs[0]| >= 0.5
    script_actions = np.zeros_like(target_action)
    for s in range(obs0.shape[0]):
        bit = 0.0
        for t in range(obs0.shape[1]):
            if abs(float(obs0[s, t])) >= 0.5:
                bit = 1.0 if obs0[s, t] > 0.0 else -1.0
            script_actions[s, t] = 1 if bit > 0.0 else 0

    last_sign_actions = (obs0 > 0.0).astype(np.int32)
    first_sign_actions = np.broadcast_to(
        (first_sign[:, None] > 0.0).astype(np.int32), target_action.shape
    )

    return {
        "script_errors": int(np.sum(script_actions != target_action)),
        "last_sign_errors": int(np.sum(last_sign_actions != target_action)),
        "first_sign_errors": int(np.sum(first_sign_actions != target_action)),
    }


def run(seed: int) -> dict[str, Any]:
    """Execute the regenerative-bit control and return a JSON-friendly summary."""
    dataset = generate_dataset(seed)
    authored_params = build_params(feedback_weight=STATE_FEEDBACK_WEIGHT)
    ablation_params = build_params(feedback_weight=0.0)

    authored = _eval_arm(
        authored_params,
        dataset["obs"],
        dataset["target_sign"],
        dataset["target_action"],
        dataset["forced_long_mask"],
    )
    no_feedback = _eval_arm(
        ablation_params,
        dataset["obs"],
        dataset["target_sign"],
        dataset["target_action"],
        dataset["forced_long_mask"],
    )
    shortcuts = _eval_shortcuts(dataset)

    gate_passed = (
        authored["errors"] == 0
        and authored["min_signed_state"] >= MIN_STATE_THRESHOLD
        and authored["min_margin"] >= MIN_MARGIN_THRESHOLD
        and no_feedback["forced_long_errors"] == no_feedback["forced_long_total"]
        and shortcuts["script_errors"] == authored["errors"]
        and shortcuts["first_sign_errors"] > 0
        and shortcuts["last_sign_errors"] > 0
    )

    return {
        "seed": int(seed),
        "total_params": int(read_action.TOTAL_PARAMS),
        "num_streams": NUM_STREAMS,
        "steps_per_stream": STEPS_PER_STREAM,
        "block_lengths": list(BLOCK_LENGTHS),
        "distraction_bound": DISTRACTION_BOUND,
        "authored": authored,
        "no_feedback": no_feedback,
        "shortcuts": shortcuts,
        "gate_passed": bool(gate_passed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="J311 regenerative-bit capacity control in read_action cell."
    )
    parser.add_argument("--seed", type=int, required=True, help="RNG seed.")
    args = parser.parse_args()
    summary = run(args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
