"""Direct construction upper control for evidence-sensitive READ decisions (J521).

Analytically authors a single fixed FP32 parameter dict for the 7-action
J500 recurrent controller (``jepa_play.policy_step.step`` with ``aligned=True``
and canonical ``w1[:64]`` / ``b1[:64]`` alignment rows).

Mathematical rationale
----------------------
Only 4 of the 24 free ReLU hidden units (``u[64:68]``) and 11 of the 32 state
coordinates (``state[0:11]``) are used:

- ``u[64] = relu(obs[66])`` fires (1.0) on positive evidence frames.
- ``u[65] = relu(-obs[66])`` fires (1.0) on negative evidence frames.
- ``u[66] = relu(obs[67])`` equals the price ``p > 0`` on the final frame.
- ``u[67] = relu(state[1])`` exposes the length accumulator.

State layout:
- ``state[0]``: positive-count accumulator with tiny gate ``z_c = 1e-4`` on
  ``u[64]`` only and ``candidate[0] = tanh(10) ~ 1``. After ``c`` positive
  frames, ``state[0] = 1 - (1 - z_c)^c ≈ c * z_c``.
- ``state[1]``: length accumulator with gate ``z_L = 0.1`` on every evidence
  frame (``u[64] + u[65] = 1``) and ``candidate[1] = tanh(10) ~ 1``. After
  ``L`` evidence frames, ``state[1] = 1 - (1 - z_L)^L``.
- ``state[2 + k]`` for ``k = 0..8``: step-gated price accumulators whose gate
  switches sharply from 0 to 1 at the midpoint between ``state[1](L=k)`` and
  ``state[1](L=k+1)`` (minimum half-gap > 0.0215, scaled by ``big = 10000``).
  Their candidate is ``tanh(alpha * p) ≈ alpha * p`` with ``alpha = 0.01``.
  On evidence frames ``p = 0`` so they remain 0; on the final frame,
  ``sum_{k=0..8} next_state[2+k] = L * tanh(alpha * p) ≈ alpha * p * L``.

Readout:
- ``read_w[0] = scale / z_c``, ``read_w[2:11] = -scale / alpha``, ``read_b = 0``.
  Hence ``logits[READ] ≈ scale * (c - p * L)``.
- ``wa = 0``, ``ba[ABSTAIN] = 0``, ``ba[0..4] = -1000``. Thus the controller
  selects ``READ (6)`` when ``c / L > p`` and ``ABSTAIN (5)`` otherwise.

Known limits
------------
- Constructed for the clean evidence/price channel (slots 66 and 67 only, with
  all other observation slots zero so canonical ``u[:64]`` stays 0).
- Supports prefix lengths ``1 <= L <= 9`` (9 threshold gates).
- Small ``O(z_c * c)`` and ``O(alpha^2 * p^2)`` linearization errors remain;
  for the J521 domain (``L in 2..8``, odd sixteenths excluding exact ties)
  these are far below the minimum gap ``1/112``.
- No coexistence with previously learned skills or learned generalization is
  claimed.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import policy_step, read_action, recurrent

EVIDENCE_SLOT = 66
PRICE_SLOT = 67
ABSTAIN = 5
READ = read_action.READ  # 6

MAX_LEN = 9
Z_C = 1e-4
Z_L = 0.1
ALPHA = 0.01
GATE_SHUT = 40.0
THRESH_GAIN = 10000.0
CAND_SAT = 10.0
READOUT_SCALE = 1.0
INACTIVE_BIAS = -1000.0


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def author() -> dict[str, jax.Array]:
    """Return a fixed valid FP32 7-action parameter dict for evidence counting."""
    w1 = np.zeros(recurrent.PARAM_SHAPES["w1"], dtype=np.float32)
    b1 = np.zeros(recurrent.PARAM_SHAPES["b1"], dtype=np.float32)
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    w1[: policy_step.ALIGNED_ROWS, :] = canon_w1
    b1[: policy_step.ALIGNED_ROWS] = canon_b1

    # Free hidden units 64..67
    w1[64, EVIDENCE_SLOT] = 1.0  # u_pos = relu(obs[66])
    w1[65, EVIDENCE_SLOT] = -1.0  # u_neg = relu(-obs[66])
    w1[66, PRICE_SLOT] = 1.0  # u_p   = relu(obs[67])
    w1[67, recurrent.OBS_DIM + 1] = 1.0  # u_L   = relu(state[1])

    wz = np.zeros(recurrent.PARAM_SHAPES["wz"], dtype=np.float32)
    bz = np.zeros(recurrent.PARAM_SHAPES["bz"], dtype=np.float32)
    wh = np.zeros(recurrent.PARAM_SHAPES["wh"], dtype=np.float32)
    bh = np.zeros(recurrent.PARAM_SHAPES["bh"], dtype=np.float32)

    # state[0]: positive-evidence accumulator
    bz[0] = -GATE_SHUT
    wz[0, 64] = GATE_SHUT + _logit(Z_C)
    wh[0, 64] = CAND_SAT

    # state[1]: total-length accumulator
    bz[1] = -GATE_SHUT
    wz[1, 64] = GATE_SHUT + _logit(Z_L)
    wz[1, 65] = GATE_SHUT + _logit(Z_L)
    wh[1, 64] = CAND_SAT
    wh[1, 65] = CAND_SAT

    # state[2..10]: thresholded price copies for L >= 1..9
    l_vals = [1.0 - (1.0 - Z_L) ** n for n in range(MAX_LEN + 1)]
    for k in range(MAX_LEN):
        thresh = 0.5 * (l_vals[k] + l_vals[k + 1])
        idx = 2 + k
        wz[idx, 67] = THRESH_GAIN
        bz[idx] = -THRESH_GAIN * thresh
        wh[idx, 66] = ALPHA

    wa = np.zeros(recurrent.PARAM_SHAPES["wa"], dtype=np.float32)
    ba = np.full(recurrent.PARAM_SHAPES["ba"], INACTIVE_BIAS, dtype=np.float32)
    ba[ABSTAIN] = 0.0

    read_w = np.zeros(read_action.EXTRA_PARAM_SHAPES["read_w"], dtype=np.float32)
    read_w[0] = READOUT_SCALE / Z_C
    read_w[2 : 2 + MAX_LEN] = -READOUT_SCALE / ALPHA
    read_b = np.zeros(read_action.EXTRA_PARAM_SHAPES["read_b"], dtype=np.float32)

    h0 = np.zeros(recurrent.PARAM_SHAPES["h0"], dtype=np.float32)

    params = {
        "w1": jnp.asarray(w1, dtype=jnp.float32),
        "b1": jnp.asarray(b1, dtype=jnp.float32),
        "wz": jnp.asarray(wz, dtype=jnp.float32),
        "bz": jnp.asarray(bz, dtype=jnp.float32),
        "wh": jnp.asarray(wh, dtype=jnp.float32),
        "bh": jnp.asarray(bh, dtype=jnp.float32),
        "wa": jnp.asarray(wa, dtype=jnp.float32),
        "ba": jnp.asarray(ba, dtype=jnp.float32),
        "h0": jnp.asarray(h0, dtype=jnp.float32),
        "read_w": jnp.asarray(read_w, dtype=jnp.float32),
        "read_b": jnp.asarray(read_b, dtype=jnp.float32),
    }
    read_action.validate_params(params)
    policy_step.validate_alignment(params)
    return params


def run_sequence(
    params: dict[str, jax.Array],
    evidence: tuple[float, ...] | list[float],
    price: float,
) -> recurrent.StepOutput:
    """Run ``jepa_play.policy_step.step(..., aligned=True)`` on one sequence."""
    state = params["h0"]
    for val in evidence:
        obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32).at[EVIDENCE_SLOT].set(
            jnp.asarray(val, dtype=jnp.float32)
        )
        out = policy_step.step(params, obs, state, aligned=True)
        state = out.state
    final_obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32).at[PRICE_SLOT].set(
        jnp.asarray(price, dtype=jnp.float32)
    )
    return policy_step.step(params, final_obs, state, aligned=True)


def dev_check() -> dict[str, object]:
    """Run DEV implementation checks on L=1 and L=9 with p=0.5 (no gate rows)."""
    params = author()
    cases = [
        ("L1_pos", (1.0,), 0.5, READ),
        ("L1_neg", (-1.0,), 0.5, ABSTAIN),
        ("L9_5pos", (1.0,) * 5 + (-1.0,) * 4, 0.5, READ),
        ("L9_4pos", (1.0,) * 4 + (-1.0,) * 5, 0.5, ABSTAIN),
    ]
    results = []
    for name, ev, p, expected in cases:
        out = run_sequence(params, ev, p)
        action = int(out.action)
        margin = float(out.margin)
        results.append(
            {
                "name": name,
                "expected": expected,
                "action": action,
                "margin": margin,
                "ok": action == expected and margin > 0.0,
            }
        )
    return {"all_ok": all(r["ok"] for r in results), "cases": results}


if __name__ == "__main__":
    summary = dev_check()
    print(summary)
