"""Toy CPU tests for the independent Qwen3 FP32 reference forward pass."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.qwen_reference import (
    _apply_rope,
    _rms_norm,
    _rope_cos_sin,
    reference,
)


def _make_toy_weights(config: dict, seed: int = 0) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)

    def randn(*shape: int, scale: float = 0.02) -> jax.Array:
        return jnp.asarray(rng.standard_normal(shape).astype(np.float32) * scale)

    def ones(*shape: int) -> jax.Array:
        return jnp.ones(shape, dtype=jnp.float32)

    h = config["hidden_size"]
    v = config["vocab_size"]
    n_q = config["num_attention_heads"]
    n_kv = config["num_key_value_heads"]
    d = config["head_dim"]
    inter = config["intermediate_size"]

    weights: dict[str, jax.Array] = {
        "model.embed_tokens.weight": randn(v, h, scale=0.1),
        "model.norm.weight": ones(h),
    }
    if not config.get("tie_word_embeddings", False):
        weights["lm_head.weight"] = randn(v, h, scale=0.1)

    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = ones(h)
        weights[f"{p}.post_attention_layernorm.weight"] = ones(h)
        weights[f"{p}.self_attn.q_proj.weight"] = randn(n_q * d, h, scale=0.1)
        weights[f"{p}.self_attn.k_proj.weight"] = randn(n_kv * d, h, scale=0.1)
        weights[f"{p}.self_attn.v_proj.weight"] = randn(n_kv * d, h, scale=0.1)
        weights[f"{p}.self_attn.o_proj.weight"] = randn(h, n_q * d, scale=0.1)
        weights[f"{p}.self_attn.q_norm.weight"] = ones(d)
        weights[f"{p}.self_attn.k_norm.weight"] = ones(d)
        weights[f"{p}.mlp.gate_proj.weight"] = randn(inter, h, scale=0.1)
        weights[f"{p}.mlp.up_proj.weight"] = randn(inter, h, scale=0.1)
        weights[f"{p}.mlp.down_proj.weight"] = randn(h, inter, scale=0.1)
    return weights


def test_rope_half_split_preserves_norm() -> None:
    cos, sin = _rope_cos_sin(seq_len=5, head_dim=8, theta=1000000.0)
    x = jnp.asarray(np.random.default_rng(1).standard_normal((5, 4, 8)).astype(np.float32))
    y = _apply_rope(x, cos, sin)
    assert np.allclose(np.linalg.norm(np.asarray(x), axis=-1), np.linalg.norm(np.asarray(y), axis=-1), atol=1e-5)


def test_rms_norm_unit_rms() -> None:
    x = jnp.array([[3.0, 4.0, 0.0, 0.0]], dtype=jnp.float32)
    w = jnp.ones((4,), dtype=jnp.float32)
    y = _rms_norm(x, w, eps=1e-6)
    rms = float(jnp.sqrt(jnp.mean(jnp.square(y))))
    assert abs(rms - 1.0) < 1e-5


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_reference_shape_dtype_and_tied_vs_untied(tie_word_embeddings: bool) -> None:
    config = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": tie_word_embeddings,
    }
    weights = _make_toy_weights(config, seed=7)
    accessed: list[str] = []

    def get(name: str) -> jax.Array:
        accessed.append(name)
        return weights[name]

    logits = reference(config, get, ids=[1, 5, 12, 3])
    assert logits.shape == (config["vocab_size"],)
    assert logits.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(logits)))
    if tie_word_embeddings:
        assert "lm_head.weight" not in accessed
    else:
        assert "lm_head.weight" in accessed


def test_reference_is_causal() -> None:
    config = {
        "vocab_size": 16,
        "hidden_size": 8,
        "intermediate_size": 12,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
    }
    weights = _make_toy_weights(config, seed=42)
    get = weights.__getitem__

    logits_short = reference(config, get, ids=[2, 4, 6])
    logits_same_prefix = reference(config, get, ids=[2, 4, 6])
    logits_diff_past = reference(config, get, ids=[9, 4, 6])

    assert np.allclose(np.asarray(logits_short), np.asarray(logits_same_prefix), atol=0.0)
    assert not np.allclose(np.asarray(logits_short), np.asarray(logits_diff_past), atol=1e-5)


def test_reference_rejects_invalid_ids() -> None:
    config = {
        "vocab_size": 8,
        "hidden_size": 8,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
    }
    with pytest.raises(ValueError):
        reference(config, lambda _: jnp.zeros((1,)), ids=[])
    with pytest.raises(ValueError):
        reference(config, lambda _: jnp.zeros((1,)), ids=[[1, 2]])
