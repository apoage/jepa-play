"""Synthetic tiny CPU tests for experiments.qwen_sequence.score."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
import numpy as np

from experiments.qwen_reference import reference
from experiments.qwen_sequence import score, serial_scores


def _make_toy_config(
    *,
    num_layers: int = 2,
    hidden_size: int = 8,
    intermediate_size: int = 16,
    num_heads: int = 2,
    num_kv_heads: int = 1,
    head_dim: int = 4,
    vocab_size: int = 12,
    tie_word_embeddings: bool = False,
) -> dict:
    return {
        "model_type": "qwen3",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tie_word_embeddings,
        "max_position_embeddings": 32,
    }


def _make_toy_weights(config: dict, seed: int = 0) -> dict[str, jax.Array]:
    key = jax.random.PRNGKey(seed)

    def randn(shape: tuple[int, ...], scale: float = 0.2) -> jax.Array:
        nonlocal key
        key, sub = jax.random.split(key)
        return jax.random.normal(sub, shape, dtype=jnp.float32) * scale

    h = config["hidden_size"]
    inter = config["intermediate_size"]
    n_q = config["num_attention_heads"]
    n_kv = config["num_key_value_heads"]
    hd = config["head_dim"]
    vocab = config["vocab_size"]

    weights: dict[str, jax.Array] = {
        "model.embed_tokens.weight": randn((vocab, h)),
        "model.norm.weight": jnp.ones((h,), dtype=jnp.float32),
    }
    if not config["tie_word_embeddings"]:
        weights["lm_head.weight"] = randn((vocab, h))

    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = jnp.ones((h,), dtype=jnp.float32)
        weights[f"{p}.post_attention_layernorm.weight"] = jnp.ones((h,), dtype=jnp.float32)
        weights[f"{p}.self_attn.q_proj.weight"] = randn((n_q * hd, h))
        weights[f"{p}.self_attn.k_proj.weight"] = randn((n_kv * hd, h))
        weights[f"{p}.self_attn.v_proj.weight"] = randn((n_kv * hd, h))
        weights[f"{p}.self_attn.o_proj.weight"] = randn((h, n_q * hd))
        weights[f"{p}.self_attn.q_norm.weight"] = jnp.ones((hd,), dtype=jnp.float32)
        weights[f"{p}.self_attn.k_norm.weight"] = jnp.ones((hd,), dtype=jnp.float32)
        weights[f"{p}.mlp.gate_proj.weight"] = randn((inter, h))
        weights[f"{p}.mlp.up_proj.weight"] = randn((inter, h))
        weights[f"{p}.mlp.down_proj.weight"] = randn((h, inter))

    return weights


def test_score_matches_manual_conditional_sum_and_check() -> None:
    cfg = _make_toy_config(tie_word_embeddings=False)
    weights = _make_toy_weights(cfg, seed=7)
    get = weights.__getitem__

    prefix = jnp.array([1, 4, 2], dtype=jnp.int32)
    continuation = jnp.array([5, 0, 9, 3], dtype=jnp.int32)

    got = score(cfg, get, prefix, continuation, check=True)

    # Explicit manual conditional sum using independent reference prefixes.
    manual = 0.0
    cur = prefix
    for tok in continuation:
        ref_logits = reference(cfg, get, cur)
        log_probs = jax.nn.log_softmax(ref_logits.astype(jnp.float32), axis=-1)
        manual += float(log_probs[int(tok)])
        cur = jnp.concatenate([cur, jnp.array([int(tok)], dtype=jnp.int32)], axis=0)

    assert isinstance(got, float)
    assert abs(got - manual) <= 1e-5


def test_score_single_token_and_tied_embeddings() -> None:
    cfg = _make_toy_config(num_layers=1, tie_word_embeddings=True)
    weights = _make_toy_weights(cfg, seed=13)
    get = weights.__getitem__

    prefix = jnp.array([2, 6], dtype=jnp.int32)
    continuation = jnp.array([11], dtype=jnp.int32)

    got = score(cfg, get, prefix, continuation, check=True)
    ref_logits = reference(cfg, get, prefix)
    manual = float(jax.nn.log_softmax(ref_logits.astype(jnp.float32), axis=-1)[11])
    assert abs(got - manual) <= 1e-5


def test_causal_edit_changes_only_future_tokens() -> None:
    cfg = _make_toy_config(num_layers=2, tie_word_embeddings=False)
    weights = _make_toy_weights(cfg, seed=21)
    get = weights.__getitem__

    prefix = jnp.array([1, 3, 5], dtype=jnp.int32)
    cont_a = jnp.array([2, 4, 6], dtype=jnp.int32)
    cont_b = jnp.array([2, 4, 9], dtype=jnp.int32)

    # The first two tokens share the exact same conditional probabilities.
    s_a_short = score(cfg, get, prefix, cont_a[:2], check=False)
    s_b_short = score(cfg, get, prefix, cont_b[:2], check=False)
    assert s_a_short == s_b_short

    # Editing the final token of continuation does not alter the prefix-2 sum.
    s_a = score(cfg, get, prefix, cont_a, check=False)
    s_b = score(cfg, get, prefix, cont_b, check=False)
    assert s_a != s_b


@pytest.mark.parametrize(
    "prefix,continuation",
    [
        (jnp.array([], dtype=jnp.int32), jnp.array([1], dtype=jnp.int32)),
        (jnp.array([1], dtype=jnp.int32), jnp.array([], dtype=jnp.int32)),
        (jnp.array([[1, 2]], dtype=jnp.int32), jnp.array([3], dtype=jnp.int32)),
        (jnp.array([1, 2], dtype=jnp.int32), jnp.array([[3]], dtype=jnp.int32)),
        (jnp.array([1.0, 2.0], dtype=jnp.float32), jnp.array([3], dtype=jnp.int32)),
        (jnp.array([1, 2], dtype=jnp.int32), jnp.array([3.0], dtype=jnp.float32)),
        (jnp.array([1, 12], dtype=jnp.int32), jnp.array([3], dtype=jnp.int32)),
        (jnp.array([1, 2], dtype=jnp.int32), jnp.array([-1], dtype=jnp.int32)),
    ],
)
def test_score_rejects_malformed_inputs(prefix: jax.Array, continuation: jax.Array) -> None:
    cfg = _make_toy_config()
    weights = _make_toy_weights(cfg, seed=3)
    with pytest.raises(ValueError):
        score(cfg, weights.__getitem__, prefix, continuation)


def test_prefix_scores_equal_manual_and_are_independent():
    cfg = _make_toy_config()
    weights = _make_toy_weights(cfg)
    get = weights.__getitem__
    x = jnp.array([2, 4], jnp.int32)
    opts = [[1, 3, 5], [1, 3, 8], [7, 3, 1]]
    want = []
    with jax.default_matmul_precision('highest'):
        for row in opts:
            prefix = list(x.tolist())
            total = 0.
            for token in row:
                logits = reference(cfg, get, jnp.array(prefix, dtype=jnp.int32))
                total += float(jax.nn.log_softmax(logits)[token])
                prefix.append(token)
            want.append(total)
        got = serial_scores(cfg, get, x, opts, check=True)
        np.testing.assert_allclose(got, want, atol=1e-5, rtol=0.)
        np.testing.assert_array_equal(got[::-1], serial_scores(cfg, get, x, opts[::-1]))
