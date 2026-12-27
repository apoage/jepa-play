"""J414-answer-skip: Authored internal skip connection from signed differences to ANSWER logit.

Tests one internal readout modification on the frozen 7-action recurrent policy
(``jepa_play.read_action``):
    - ``control``: exact ``read_action.step``.
    - ``constant``: subtract 6.0 from the ANSWER logit (index 4).
    - ``aligned``: subtract the sum of the first 64 ReLU hidden features
      (64 fixed -1 skip weights; equivalent to L1 distance for canonical aligned
      J273 comparison rows) from the ANSWER logit.

No change to recurrent state, detached segment latent, or other logits.
No runtime oracle, clipping, explicit equality test, or post-selection.
"""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import read_action, recurrent

VARIANTS: tuple[str, ...] = ("control", "constant", "aligned")
ANSWER_INDEX: int = 4
CONSTANT_BIAS: float = 6.0
VEC_DIM: int = 32
ALIGNED_ROWS: int = 2 * VEC_DIM  # 64


def canonical_alignment_rows() -> tuple[np.ndarray, np.ndarray]:
    """Return canonical FP32 ``(w1[:64, :], b1[:64])`` for signed differences.

    Row ``i`` computes ``c[i] - g[i]`` and row ``32 + i`` computes
    ``-(c[i] - g[i])`` for ``i = 0..31``. All other weights and biases are zero.
    """
    w1_rows = np.zeros((ALIGNED_ROWS, recurrent.INPUT_DIM), dtype=np.float32)
    b1_rows = np.zeros((ALIGNED_ROWS,), dtype=np.float32)
    idx = np.arange(VEC_DIM)
    w1_rows[idx, idx] = 1.0
    w1_rows[idx, VEC_DIM + idx] = -1.0
    w1_rows[VEC_DIM + idx, idx] = -1.0
    w1_rows[VEC_DIM + idx, VEC_DIM + idx] = 1.0
    return w1_rows, b1_rows


def validate_alignment(params: Mapping[str, jax.Array]) -> None:
    """Validate that the first 64 rows of ``w1`` and ``b1`` match canonical J273 alignment.

    Raises ``ValueError`` if keys are missing, shapes/dtypes are wrong, values
    are non-finite, or the first 64 rows differ from the canonical signed
    difference construction. Call outside ``jax.jit``.
    """
    for key in ("w1", "b1"):
        if key not in params:
            raise ValueError(f"Missing required parameter {key!r}")

    w1 = params["w1"]
    b1 = params["b1"]

    if w1.dtype != jnp.float32:
        raise ValueError(f"Parameter 'w1' dtype {w1.dtype} != float32")
    if b1.dtype != jnp.float32:
        raise ValueError(f"Parameter 'b1' dtype {b1.dtype} != float32")

    if tuple(w1.shape) != recurrent.PARAM_SHAPES["w1"]:
        raise ValueError(
            f"Parameter 'w1' shape {tuple(w1.shape)} != {recurrent.PARAM_SHAPES['w1']}"
        )
    if tuple(b1.shape) != recurrent.PARAM_SHAPES["b1"]:
        raise ValueError(
            f"Parameter 'b1' shape {tuple(b1.shape)} != {recurrent.PARAM_SHAPES['b1']}"
        )

    w1_head = np.asarray(w1[:ALIGNED_ROWS, :], dtype=np.float32)
    b1_head = np.asarray(b1[:ALIGNED_ROWS], dtype=np.float32)

    if not bool(np.all(np.isfinite(w1_head))):
        raise ValueError("Parameter 'w1[:64]' contains non-finite values")
    if not bool(np.all(np.isfinite(b1_head))):
        raise ValueError("Parameter 'b1[:64]' contains non-finite values")

    canon_w1, canon_b1 = canonical_alignment_rows()
    if not np.array_equal(w1_head, canon_w1):
        raise ValueError("Parameter 'w1[:64]' does not match canonical aligned rows")
    if not np.array_equal(b1_head, canon_b1):
        raise ValueError("Parameter 'b1[:64]' does not match canonical zero biases")


def step(
    params: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
    *,
    variant: str,
) -> recurrent.StepOutput:
    """Pure FP32 single-step update for ``control``, ``constant``, or ``aligned``.

    Supports single ``(78,)`` / ``(32,)`` and arbitrarily batched inputs.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported variant: {variant!r}; expected one of {VARIANTS}")

    base = read_action.step(params, observation, state)
    if variant == "control":
        return base

    if variant == "constant":
        penalty = jnp.float32(CONSTANT_BIAS)
    else:
        x = jnp.concatenate([observation, state], axis=-1)
        u64 = jax.nn.relu(
            x @ params["w1"][:ALIGNED_ROWS, :].T + params["b1"][:ALIGNED_ROWS]
        )
        penalty = jnp.sum(u64, axis=-1)

    logits = base.logits.at[..., ANSWER_INDEX].add(-penalty)
    action = jnp.argmax(logits, axis=-1)
    top2, _ = jax.lax.top_k(logits, 2)
    margin = top2[..., 0] - top2[..., 1]
    return recurrent.StepOutput(
        state=base.state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=base.segment_latent,
    )
