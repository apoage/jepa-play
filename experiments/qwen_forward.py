"""Minimal JAX-only Qwen3 dense reference forward pass.

Implements GQA with q/k RMS norms, split-half RoPE, full causal attention,
SwiGLU MLP, optional tied embeddings, RMSNorm, and residual boundary
capture/resume for a single unpadded sequence in explicit FP32 highest
precision.

HuggingFace parameter names are requested via the ``get`` callable. No model
weights are loaded or accessed by this module.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

TapFn = Callable[[int, jax.Array], Any]
GetFn = Callable[[str], Any]

_HIGHEST = jax.lax.Precision.HIGHEST


def _validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate Qwen3 dense config and reject unsupported features."""
    model_type = config.get("model_type")
    if model_type is not None and model_type != "qwen3":
        raise ValueError(f"Unsupported model_type: {model_type!r} (expected 'qwen3')")

    if config.get("quantization_config") is not None:
        raise ValueError("Quantized configs are not supported")

    if config.get("use_sliding_window") or config.get("sliding_window") is not None:
        raise ValueError("Sliding window attention is not supported")

    layer_types = config.get("layer_types")
    if layer_types is not None and any(lt != "full_attention" for lt in layer_types):
        raise ValueError(f"Unsupported layer_types: {layer_types!r} (only 'full_attention')")

    if config.get("rope_scaling") is not None:
        raise ValueError("RoPE scaling is not supported")

    hidden_act = config.get("hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(f"Unsupported hidden_act: {hidden_act!r} (expected 'silu')")

    if config.get("attention_bias", False):
        raise ValueError("attention_bias=True is not supported")

    if config.get("mlp_bias", False):
        raise ValueError("mlp_bias=True is not supported")

    attn_dropout = config.get("attention_dropout", 0.0)
    if attn_dropout:
        raise ValueError(f"Non-zero attention_dropout is not supported: {attn_dropout!r}")

    hidden_size = int(config["hidden_size"])
    intermediate_size = int(config["intermediate_size"])
    num_layers = int(config["num_hidden_layers"])
    num_heads = int(config["num_attention_heads"])
    num_kv_heads = int(config["num_key_value_heads"])
    vocab_size = int(config["vocab_size"])

    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_attention_heads ({num_heads}) must be divisible by "
            f"num_key_value_heads ({num_kv_heads})"
        )

    head_dim = int(config.get("head_dim", hidden_size // num_heads))
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")

    rms_norm_eps = float(config.get("rms_norm_eps", 1e-6))
    rope_theta = float(config.get("rope_theta", 1000000.0))
    tie_word_embeddings = bool(config.get("tie_word_embeddings", True))
    max_pos = config.get("max_position_embeddings")
    if max_pos is not None:
        max_pos = int(max_pos)

    return {
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
        "tie_word_embeddings": tie_word_embeddings,
        "max_position_embeddings": max_pos,
    }


def _as_f32(get: GetFn, name: str) -> jax.Array:
    return jnp.asarray(get(name), dtype=jnp.float32)


def _linear(x: jax.Array, weight: jax.Array) -> jax.Array:
    return jnp.matmul(x, weight.T, precision=_HIGHEST)


def _rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    x = x.astype(jnp.float32)
    var = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
    return (x * jax.lax.rsqrt(var + eps)) * weight


def _rotate_half(x: jax.Array) -> jax.Array:
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _rope_cos_sin(seq_len: int, head_dim: int, theta: float) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(pos, inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb), jnp.sin(emb)


def _attention(
    x: jax.Array,
    prefix: str,
    get: GetFn,
    cfg: dict[str, Any],
    cos: jax.Array,
    sin: jax.Array,
) -> jax.Array:
    seq_len = x.shape[0]
    num_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    group_size = num_heads // num_kv_heads

    q = _linear(x, _as_f32(get, f"{prefix}.q_proj.weight")).reshape(seq_len, num_heads, head_dim)
    k = _linear(x, _as_f32(get, f"{prefix}.k_proj.weight")).reshape(seq_len, num_kv_heads, head_dim)
    v = _linear(x, _as_f32(get, f"{prefix}.v_proj.weight")).reshape(seq_len, num_kv_heads, head_dim)

    q = _rms_norm(q, _as_f32(get, f"{prefix}.q_norm.weight"), eps)
    k = _rms_norm(k, _as_f32(get, f"{prefix}.k_norm.weight"), eps)

    q = q * cos[:, None, :] + _rotate_half(q) * sin[:, None, :]
    k = k * cos[:, None, :] + _rotate_half(k) * sin[:, None, :]

    if group_size > 1:
        k = jnp.repeat(k, group_size, axis=1)
        v = jnp.repeat(v, group_size, axis=1)

    # Contract over features, batching directly on the head axis.
    scale = jnp.float32(head_dim) ** -0.5
    scores = jax.lax.dot_general(
        q, k, (((2,), (2,)), ((1,), (1,))), precision=_HIGHEST
    ) * scale
    mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    scores = jnp.where(mask[None, :, :], scores, -jnp.inf)

    attn = jax.nn.softmax(scores, axis=-1)
    out = jax.lax.dot_general(
        attn, v, (((2,), (0,)), ((0,), (1,))), precision=_HIGHEST
    )
    out = out.transpose(1, 0, 2).reshape(seq_len, num_heads * head_dim)
    return _linear(out, _as_f32(get, f"{prefix}.o_proj.weight"))


def _mlp(x: jax.Array, prefix: str, get: GetFn) -> jax.Array:
    gate = _linear(x, _as_f32(get, f"{prefix}.gate_proj.weight"))
    up = _linear(x, _as_f32(get, f"{prefix}.up_proj.weight"))
    return _linear(jax.nn.silu(gate) * up, _as_f32(get, f"{prefix}.down_proj.weight"))


def forward(
    config: dict[str, Any],
    get: GetFn,
    ids: jax.Array,
    *,
    start: int = 0,
    state: jax.Array | None = None,
    tap: TapFn | None = None,
    pulse: Callable[[int, jax.Array], jax.Array] | None = None,
) -> jax.Array:
    """Run Qwen3 dense forward pass and return final token logits [vocab_size].

    An optional pulse replaces a block output before the tap on that boundary.

    Args:
        config: HuggingFace-style Qwen3 config dictionary.
        get: Callable mapping HuggingFace tensor names to array-like weights.
        ids: 1D integer token ID array of shape ``[T]`` (no padding).
        start: Residual boundary index to start from (0 = embeddings, L = final
            pre-norm residual).
        state: Residual tensor of shape ``[T, hidden_size]`` required when
            ``start > 0`` and forbidden when ``start == 0``.
        tap: Optional callback ``tap(boundary, residual)`` invoked at boundary 0
            (when ``start == 0``) and after each executed layer (``start + 1``
            through ``num_hidden_layers``).
    """
    cfg = _validate_config(config)
    num_layers = cfg["num_hidden_layers"]
    hidden_size = cfg["hidden_size"]
    eps = cfg["rms_norm_eps"]

    if start < 0 or start > num_layers:
        raise ValueError(f"start ({start}) must be in [0, {num_layers}]")

    ids_arr = jnp.asarray(ids)
    if ids_arr.ndim != 1 or ids_arr.shape[0] < 1:
        raise ValueError(f"ids must be a non-empty 1D array, got shape {ids_arr.shape}")
    if not jnp.issubdtype(ids_arr.dtype, jnp.integer):
        raise ValueError(f"ids must have integer dtype, got {ids_arr.dtype}")

    seq_len = ids_arr.shape[0]
    max_pos = cfg["max_position_embeddings"]
    if max_pos is not None and seq_len > max_pos:
        raise ValueError(f"Sequence length {seq_len} exceeds max_position_embeddings ({max_pos})")

    if start == 0:
        if state is not None:
            raise ValueError("state must be None when start == 0")
        embed = _as_f32(get, "model.embed_tokens.weight")
        x = embed[ids_arr]
        if tap is not None:
            tap(0, x)
    else:
        if state is None:
            raise ValueError("state is required when start > 0")
        x = jnp.asarray(state, dtype=jnp.float32)
        if x.ndim != 2 or x.shape != (seq_len, hidden_size):
            raise ValueError(
                f"state must have shape ({seq_len}, {hidden_size}), got {x.shape}"
            )

    cos, sin = _rope_cos_sin(seq_len, cfg["head_dim"], cfg["rope_theta"])

    for layer_idx in range(start, num_layers):
        prefix = f"model.layers.{layer_idx}"
        h = _rms_norm(x, _as_f32(get, f"{prefix}.input_layernorm.weight"), eps)
        x = x + _attention(h, f"{prefix}.self_attn", get, cfg, cos, sin)
        h = _rms_norm(x, _as_f32(get, f"{prefix}.post_attention_layernorm.weight"), eps)
        x = x + _mlp(h, f"{prefix}.mlp", get)
        if pulse is not None:
            x = pulse(layer_idx + 1, x)
        if tap is not None:
            tap(layer_idx + 1, x)

    x = _rms_norm(x, _as_f32(get, "model.norm.weight"), eps)
    head_name = "model.embed_tokens.weight" if cfg["tie_word_embeddings"] else "lm_head.weight"
    lm_head = _as_f32(get, head_name)
    return _linear(x[-1], lm_head)
