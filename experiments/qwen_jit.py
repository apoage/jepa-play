"""Jitted, length-bucketed form of the validated Qwen3 forward pass (``experiments.qwen_forward``).

``qwen_forward.forward`` runs op by op, so every new sequence length dispatches and compiles
each primitive again. Here the whole forward is one ``jax.jit`` function over a few fixed
lengths: ids are right-padded to the next multiple of ``BUCKET`` and the logits are read at the
last real position. Attention is causal, so real positions never see the padding. The validated
``forward`` and ``reference`` are not modified; callers check this path against them on the first
prompt (``check_parity``) before using it.
"""
from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from experiments.qwen_forward import _as_f32, _linear, _rms_norm, _validate_config, forward

BUCKET = 16  # reason: at most 32 shapes under the 512-token context, so compiles stay few
PAD_ID = 0  # any token: padding sits after every real position


class JittedForward:
    """``__call__(ids) -> (logits [vocab], boundaries [L+1, d])`` at the last real position."""

    def __init__(self, config: dict[str, Any], get: Callable[[str], Any], bucket: int = BUCKET):
        cfg = _validate_config(config)
        self.bucket = bucket
        layers = cfg["num_hidden_layers"]
        eps = cfg["rms_norm_eps"]
        head_name = "model.embed_tokens.weight" if cfg["tie_word_embeddings"] else "lm_head.weight"

        # record which tensors the validated forward asks for, so they can be jit arguments
        # (closing over them would bake gigabytes of constants into the compiled program)
        names: list[str] = []

        def recording(name: str):
            names.append(name)
            return get(name)

        jax.eval_shape(lambda ids: forward(config, recording, ids), jnp.zeros(bucket, jnp.int32))
        self.params = {name: _as_f32(get, name) for name in dict.fromkeys(names)}

        def run(params, ids, last):
            taps: dict[int, Any] = {}
            forward(config, params.__getitem__, ids, tap=taps.__setitem__)  # its own output is dead code
            boundaries = jnp.stack([taps[b][last] for b in range(layers + 1)])
            hidden = _rms_norm(taps[layers][last], params["model.norm.weight"], eps)
            return _linear(hidden, params[head_name]), boundaries

        self._run = jax.jit(run)

    def padded_length(self, n: int) -> int:
        return -(-n // self.bucket) * self.bucket

    def __call__(self, ids) -> tuple[np.ndarray, np.ndarray]:
        real = np.asarray(ids, dtype=np.int32)
        if real.ndim != 1 or real.shape[0] < 1:
            raise ValueError("ids must be a non-empty 1D array")
        padded = np.full(self.padded_length(real.shape[0]), PAD_ID, np.int32)
        padded[: real.shape[0]] = real
        logits, boundaries = self._run(self.params, padded, real.shape[0] - 1)
        return np.asarray(logits), np.asarray(boundaries)


def logits_agree(valid: np.ndarray, logits: np.ndarray, tolerance: float) -> tuple[float, float]:
    """(absolute error, relative error) of the last-position logits, or a raise.

    Accepted when the largest difference is at most ``tolerance``, or when it is at most ``tolerance`` relative
    to the largest logit and the chosen token is the same. The second rule is the lead's, 31 December 2026, before
    any donor was scored: a jitted graph sums in another order, and the first real run (Qwen3-4B on a 170HX) gave
    4.9e-5 absolute on logits of about 25 with the same top token, against 1e-5. A different token is never accepted.
    """
    error = float(np.max(np.abs(logits - valid)))
    if error <= tolerance:
        return error, 0.0
    relative = error / max(1.0, float(np.max(np.abs(valid))))
    if relative <= tolerance and int(np.argmax(logits)) == int(np.argmax(valid)):
        return error, relative
    raise ValueError(f"jitted forward parity error {error} (relative {relative:.2e}, tolerance {tolerance})")


def check_parity(jitted: JittedForward, config, get, ids, tolerance: float) -> float:
    """Compare the jitted padded forward with the validated one at the last real position:
    final logits and every boundary residual. Raises above ``tolerance`` on the logits."""
    taps: dict[int, np.ndarray] = {}
    valid = np.asarray(
        forward(config, get, np.asarray(ids, np.int32), tap=lambda b, r: taps.__setitem__(b, np.asarray(r)[-1]))
    )
    logits, boundaries = jitted(ids)
    error, relative = logits_agree(valid, logits, tolerance)
    residual_error = max(float(np.max(np.abs(boundaries[b] - taps[b]))) for b in taps)
    again = jitted(ids)[0]
    if not np.array_equal(logits, again):
        raise ValueError("jitted forward not deterministic")
    print(f"jit parity: logits {error} absolute, {relative:.2e} relative; boundary residuals {residual_error}", flush=True)
    return error
