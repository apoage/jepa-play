"""Independent full dense Qwen3 reference forward pass in JAX FP32 (highest precision).

Computes an unpadded forward pass for a short 1-D token id sequence using
standard HuggingFace Qwen3 tensor names and equation order:
  embed -> [RMSNorm -> QKV -> Q/K RMSNorm -> half-split RoPE -> GQA causal attn -> O -> +res
            -> RMSNorm -> SwiGLU MLP -> +res] * L -> RMSNorm -> lm_head (final token).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp

ArrayGetter = Callable[[str], jax.Array]


def _fp32(x: Any) -> jax.Array:
    return jnp.asarray(x, dtype=jnp.float32)


def _linear(x: jax.Array, weight: jax.Array, bias: jax.Array | None = None) -> jax.Array:
    y = jnp.matmul(x, jnp.swapaxes(weight, -1, -2), precision=jax.lax.Precision.HIGHEST)
    if bias is not None:
        y = y + bias
    return y


def _rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    x_fp32 = _fp32(x)
    variance = jnp.mean(jnp.square(x_fp32), axis=-1, keepdims=True)
    inv_rms = jax.lax.rsqrt(variance + jnp.float32(eps))
    return (x_fp32 * inv_rms) * _fp32(weight)


def _rope_cos_sin(seq_len: int, head_dim: int, theta: float) -> tuple[jax.Array, jax.Array]:
    half = head_dim // 2
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for half-split RoPE, got {head_dim}")
    exponent = jnp.arange(0, half, dtype=jnp.float32) * (jnp.float32(2.0) / jnp.float32(head_dim))
    inv_freq = jnp.float32(1.0) / (jnp.float32(theta) ** exponent)
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(positions, inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb), jnp.sin(emb)


def _rotate_half(x: jax.Array) -> jax.Array:
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    # x: (seq_len, num_heads, head_dim); cos/sin: (seq_len, head_dim)
    c = cos[:, None, :]
    s = sin[:, None, :]
    return x * c + _rotate_half(x) * s


def _repeat_kv(x: jax.Array, n_rep: int) -> jax.Array:
    if n_rep == 1:
        return x
    return jnp.repeat(x, n_rep, axis=1)


def _get_tensor(get: ArrayGetter, name: str) -> jax.Array:
    return _fp32(get(name))


def _cfg_get(config: Mapping[str, Any], key: str, default: Any = None) -> Any:
    if key in config:
        return config[key]
    return default


def reference(config: Mapping[str, Any], get: ArrayGetter, ids: Any) -> jax.Array:
    """Run an unpadded dense Qwen3 FP32 forward pass and return final-token logits.

    Args:
        config: HuggingFace-style Qwen3 config mapping (supports 4B-Instruct-2507 and 8B
            unquantized defaults, plus smaller toy configs for testing).
        get: Callable mapping HF tensor name -> array (converted to FP32).
        ids: 1-D sequence of integer token IDs, shape ``(seq_len,)``.

    Returns:
        1-D FP32 logits array of shape ``(vocab_size,)`` for the final token position.
    """
    token_ids = jnp.asarray(ids, dtype=jnp.int32)
    if token_ids.ndim != 1 or token_ids.shape[0] < 1:
        raise ValueError(f"ids must be a non-empty 1-D sequence, got shape {token_ids.shape}")

    seq_len = int(token_ids.shape[0])
    hidden_size = int(config["hidden_size"])
    num_layers = int(config["num_hidden_layers"])
    num_q_heads = int(config["num_attention_heads"])
    num_kv_heads = int(_cfg_get(config, "num_key_value_heads", num_q_heads))
    head_dim = int(_cfg_get(config, "head_dim", hidden_size // num_q_heads))
    rms_eps = float(_cfg_get(config, "rms_norm_eps", 1e-6))
    rope_theta = float(_cfg_get(config, "rope_theta", 1000000.0))
    attention_bias = bool(_cfg_get(config, "attention_bias", False))
    tie_word_embeddings = bool(_cfg_get(config, "tie_word_embeddings", False))

    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_attention_heads ({num_q_heads}) must be divisible by "
            f"num_key_value_heads ({num_kv_heads})"
        )
    num_kv_groups = num_q_heads // num_kv_heads

    embed_weight = _get_tensor(get, "model.embed_tokens.weight")
    hidden = embed_weight[token_ids]

    cos, sin = _rope_cos_sin(seq_len, head_dim, rope_theta)
    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    scale = jnp.float32(head_dim ** -0.5)

    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"

        normed = _rms_norm(hidden, _get_tensor(get, f"{prefix}.input_layernorm.weight"), rms_eps)

        q_bias = _get_tensor(get, f"{prefix}.self_attn.q_proj.bias") if attention_bias else None
        k_bias = _get_tensor(get, f"{prefix}.self_attn.k_proj.bias") if attention_bias else None
        v_bias = _get_tensor(get, f"{prefix}.self_attn.v_proj.bias") if attention_bias else None

        q = _linear(normed, _get_tensor(get, f"{prefix}.self_attn.q_proj.weight"), q_bias)
        k = _linear(normed, _get_tensor(get, f"{prefix}.self_attn.k_proj.weight"), k_bias)
        v = _linear(normed, _get_tensor(get, f"{prefix}.self_attn.v_proj.weight"), v_bias)

        q = q.reshape(seq_len, num_q_heads, head_dim)
        k = k.reshape(seq_len, num_kv_heads, head_dim)
        v = v.reshape(seq_len, num_kv_heads, head_dim)

        # Q/K RMSNorm before RoPE.
        q = _rms_norm(q, _get_tensor(get, f"{prefix}.self_attn.q_norm.weight"), rms_eps)
        k = _rms_norm(k, _get_tensor(get, f"{prefix}.self_attn.k_norm.weight"), rms_eps)

        # Half-split RoPE.
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # Grouped-query attention.
        k = _repeat_kv(k, num_kv_groups)
        v = _repeat_kv(v, num_kv_groups)

        scores = jnp.einsum("qhd,khd->hqk", q, k, precision=jax.lax.Precision.HIGHEST) * scale
        scores = jnp.where(causal_mask[None, :, :], scores, jnp.float32(-jnp.inf))
        attn_weights = jax.nn.softmax(scores, axis=-1)
        attn_out = jnp.einsum(
            "hqk,khd->qhd", attn_weights, v, precision=jax.lax.Precision.HIGHEST
        )
        attn_out = attn_out.reshape(seq_len, num_q_heads * head_dim)

        o_proj = _linear(attn_out, _get_tensor(get, f"{prefix}.self_attn.o_proj.weight"))
        hidden = hidden + o_proj

        # SwiGLU MLP.
        mlp_in = _rms_norm(
            hidden, _get_tensor(get, f"{prefix}.post_attention_layernorm.weight"), rms_eps
        )
        gate = _linear(mlp_in, _get_tensor(get, f"{prefix}.mlp.gate_proj.weight"))
        up = _linear(mlp_in, _get_tensor(get, f"{prefix}.mlp.up_proj.weight"))
        act = jax.nn.silu(gate) * up
        mlp_out = _linear(act, _get_tensor(get, f"{prefix}.mlp.down_proj.weight"))
        hidden = hidden + mlp_out

    final_hidden = _rms_norm(hidden[-1], _get_tensor(get, "model.norm.weight"), rms_eps)
    lm_head_weight = embed_weight if tie_word_embeddings else _get_tensor(get, "lm_head.weight")
    logits = _linear(final_hidden, lm_head_weight)
    return _fp32(logits)
