"""Validated sequence log-likelihood scoring on the frozen JAX Qwen3 forward pass.

Computes the summed conditional log probability of a continuation given a prefix
in a single causal ``experiments.qwen_forward.forward`` call by tapping the final
pre-norm residual in memory only. Uses explicit FP32 highest precision.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from experiments.qwen_forward import _as_f32, _linear, _rms_norm, _validate_config, forward
from experiments.qwen_reference import reference

GetFn = Callable[[str], Any]

CHECK_TOLERANCE = 1e-5


def _validate_token_ids(arr: Any, name: str) -> jax.Array:
    out = jnp.asarray(arr)
    if out.ndim != 1 or out.shape[0] < 1:
        raise ValueError(f"{name} must be a non-empty 1D integer array, got shape {out.shape}")
    if not jnp.issubdtype(out.dtype, jnp.integer):
        raise ValueError(f"{name} must have integer dtype, got {out.dtype}")
    return out


def _forward_used_logits(
    config: dict[str, Any],
    cfg: dict[str, Any],
    get: GetFn,
    prefix: jax.Array,
    continuation: jax.Array,
) -> jax.Array:
    num_layers = cfg["num_hidden_layers"]
    full_ids = (
        jnp.concatenate([prefix, continuation[:-1]], axis=0)
        if continuation.shape[0] > 1
        else prefix
    )

    captured: dict[str, jax.Array] = {}

    def _tap(boundary: int, residual: jax.Array) -> None:
        if boundary == num_layers:
            captured["final"] = residual

    forward(config, get, full_ids, tap=_tap)

    if "final" not in captured:
        raise RuntimeError(
            f"Final residual boundary {num_layers} was not captured by tap callback"
        )

    start_pos = int(prefix.shape[0]) - 1
    end_pos = start_pos + int(continuation.shape[0])
    hidden_used = captured["final"][start_pos:end_pos]

    normed = _rms_norm(hidden_used, _as_f32(get, "model.norm.weight"), cfg["rms_norm_eps"])
    head_name = "model.embed_tokens.weight" if cfg["tie_word_embeddings"] else "lm_head.weight"
    lm_head = _as_f32(get, head_name)
    logits = _linear(normed, lm_head).astype(jnp.float32)
    return logits


def score(
    config: dict[str, Any],
    get: GetFn,
    prefix: Any,
    continuation: Any,
    *,
    check: bool = False,
) -> float:
    """Return summed conditional log-likelihood of ``continuation`` given ``prefix``.

    Args:
        config: HuggingFace-style Qwen3 config dictionary.
        get: Callable mapping HuggingFace tensor names to array-like weights.
        prefix: Non-empty 1D integer array of prompt/prefix token IDs.
        continuation: Non-empty 1D integer array of continuation token IDs
            (scored without EOT).
        check: When True, verify exact repeatability and compare logits at every
            scored position against ``experiments.qwen_reference.reference`` on
            the independent prefix (max abs error <= 1e-5). Fails closed.

    Returns:
        Python float containing the summed conditional log-likelihood.
    """
    cfg = _validate_config(config)
    prefix_arr = _validate_token_ids(prefix, "prefix")
    cont_arr = _validate_token_ids(continuation, "continuation")

    vocab_size = cfg["vocab_size"]
    if bool(jnp.any((prefix_arr < 0) | (prefix_arr >= vocab_size))):
        raise ValueError(f"prefix token IDs must be in [0, {vocab_size})")
    if bool(jnp.any((cont_arr < 0) | (cont_arr >= vocab_size))):
        raise ValueError(f"continuation token IDs must be in [0, {vocab_size})")

    logits = _forward_used_logits(config, cfg, get, prefix_arr, cont_arr)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    token_log_probs = log_probs[jnp.arange(cont_arr.shape[0]), cont_arr]
    total_arr = jnp.sum(token_log_probs, dtype=jnp.float32)
    total = float(total_arr)
    if not bool(jnp.isfinite(total_arr)):
        raise ValueError(f"Non-finite log-likelihood computed: {total}")

    if check:
        logits_repeat = _forward_used_logits(config, cfg, get, prefix_arr, cont_arr)
        if not bool(jnp.array_equal(logits, logits_repeat)):
            max_diff = float(jnp.max(jnp.abs(logits - logits_repeat)))
            raise ValueError(
                f"Repeated computation mismatch: max abs diff = {max_diff}"
            )

        full_ids = (
            jnp.concatenate([prefix_arr, cont_arr[:-1]], axis=0)
            if cont_arr.shape[0] > 1
            else prefix_arr
        )
        start_pos = int(prefix_arr.shape[0]) - 1
        for i in range(int(cont_arr.shape[0])):
            ref_logits = reference(config, get, full_ids[: start_pos + i + 1]).astype(
                jnp.float32
            )
            if ref_logits.shape != logits[i].shape:
                raise ValueError(
                    f"Reference logits shape mismatch at position {start_pos + i}: "
                    f"{ref_logits.shape} vs {logits[i].shape}"
                )
            abs_err = jnp.abs(logits[i] - ref_logits)
            max_err = float(jnp.max(abs_err))
            if not bool(jnp.isfinite(jnp.asarray(max_err))) or max_err > CHECK_TOLERANCE:
                raise ValueError(
                    f"Logit check failed at position {start_pos + i}: "
                    f"max abs err = {max_err} > {CHECK_TOLERANCE}"
                )

    return total


def serial_scores(config, get, prefix, candidates, *, check=False):
    """Use the original last-position GEMV shape for every conditional.

    Reuse a conditional distribution only for identical histories within
    this single call. No hidden states or distributions are exported.
    """
    cfg = _validate_config(config)
    x = _validate_token_ids(prefix, "prefix")
    opts = jnp.asarray(candidates)
    if opts.ndim != 2 or not all(opts.shape) or not jnp.issubdtype(opts.dtype, jnp.integer):
        raise ValueError("expected nonempty integer candidate matrix")
    for tokens in (x, opts):
        if bool(jnp.any((tokens < 0) | (tokens >= cfg["vocab_size"]))):
            raise ValueError("token out of bounds")
    # Group rows with the same previous tokens, then discard the full logits.
    totals = jnp.zeros(opts.shape[0], dtype=jnp.float32)
    rows = opts.tolist()
    for pos in range(opts.shape[1]):
        groups = {}
        for idx, row in enumerate(rows):
            groups.setdefault(tuple(row[:pos]), []).append(idx)
        for previous, indices in groups.items():
            seq = jnp.concatenate((x, jnp.asarray(previous, x.dtype))) if pos else x
            logits = forward(config, get, seq)
            if check:
                ref = reference(config, get, seq)
                if ref.shape != logits.shape or not jnp.array_equal(logits, forward(config, get, seq)):
                    raise ValueError("serial replay mismatch")
                err = jnp.max(jnp.abs(ref - logits))
                if not bool(jnp.isfinite(err)) or float(err) > CHECK_TOLERANCE:
                    raise ValueError(f"serial parity failed at {pos}, max error {float(err)}")
            ix = jnp.asarray(indices, jnp.int32)
            totals = totals.at[ix].add(jax.nn.log_softmax(logits)[opts[ix, pos]])
    if not bool(jnp.all(jnp.isfinite(totals))):
        raise ValueError("nonfinite scores")
    return totals.tolist()
