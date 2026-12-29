"""Independent NumPy oracle parity test for the J824 Qwen3 dense reference forward pass.

No real weights or shared reference helpers.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import qwen_forward
SEED = 824
ATOL = 1e-5




def _make_config(*, tie_word_embeddings: bool) -> dict[str, Any]:
    return {
        "model_type": "qwen3",
        "hidden_size": 12,
        "intermediate_size": 20,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 6,
        "vocab_size": 17,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tie_word_embeddings,
        "max_position_embeddings": 16,
    }


def _make_weights(
    cfg: dict[str, Any], seed: int = SEED
) -> dict[str, np.ndarray]:
    """Generate seeded FP32 synthetic weights with nontrivial q/k norms."""
    rng = np.random.default_rng(seed)
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    n_q = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    d = cfg["head_dim"]
    vocab = cfg["vocab_size"]

    def w(shape: tuple[int, ...], scale: float = 0.25) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm_w(shape: tuple[int, ...]) -> np.ndarray:
        return (1.0 + 0.3 * rng.standard_normal(shape)).astype(np.float32)

    weights: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": w((vocab, h), 0.3),
        "model.norm.weight": norm_w((h,)),
    }
    if not cfg["tie_word_embeddings"]:
        weights["lm_head.weight"] = w((vocab, h), 0.3)

    for layer_idx in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer_idx}"
        weights[f"{p}.input_layernorm.weight"] = norm_w((h,))
        weights[f"{p}.post_attention_layernorm.weight"] = norm_w((h,))
        weights[f"{p}.self_attn.q_proj.weight"] = w((n_q * d, h))
        weights[f"{p}.self_attn.k_proj.weight"] = w((n_kv * d, h))
        weights[f"{p}.self_attn.v_proj.weight"] = w((n_kv * d, h))
        weights[f"{p}.self_attn.o_proj.weight"] = w((h, n_q * d))
        weights[f"{p}.self_attn.q_norm.weight"] = norm_w((d,))
        weights[f"{p}.self_attn.k_norm.weight"] = norm_w((d,))
        weights[f"{p}.mlp.gate_proj.weight"] = w((inter, h))
        weights[f"{p}.mlp.up_proj.weight"] = w((inter, h))
        weights[f"{p}.mlp.down_proj.weight"] = w((h, inter))

    return weights


def _np_rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    denom = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x64 / denom) * w64


def _np_rope_split_half(x: np.ndarray, theta: float) -> np.ndarray:
    """Apply split-half RoPE to [T, H, D] array in float64."""
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    idx = np.arange(half, dtype=np.float64)
    inv_freq = 1.0 / (theta ** (2.0 * idx / head_dim))
    pos = np.arange(seq_len, dtype=np.float64)
    angles = np.outer(pos, inv_freq)[:, None, :]
    cos = np.cos(angles)
    sin = np.sin(angles)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _np_softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _numpy_oracle(
    cfg: dict[str, Any], weights: dict[str, np.ndarray], ids: np.ndarray
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Independent dense NumPy reference from Qwen3 equations (FP64 internal)."""
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    group_size = n_q // n_kv
    head_dim = int(cfg["head_dim"])
    seq_len = int(ids.shape[0])

    boundaries: dict[int, np.ndarray] = {}
    x = weights["model.embed_tokens.weight"][ids].astype(np.float64)
    boundaries[0] = x.astype(np.float32)

    scale = 1.0 / np.sqrt(float(head_dim))
    causal_mask = np.tril(np.ones((seq_len, seq_len), dtype=bool))

    for layer_idx in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer_idx}"
        h = _np_rms_norm(x, weights[f"{p}.input_layernorm.weight"], eps)

        q = (h @ weights[f"{p}.self_attn.q_proj.weight"].astype(np.float64).T).reshape(
            seq_len, n_q, head_dim
        )
        k = (h @ weights[f"{p}.self_attn.k_proj.weight"].astype(np.float64).T).reshape(
            seq_len, n_kv, head_dim
        )
        v = (h @ weights[f"{p}.self_attn.v_proj.weight"].astype(np.float64).T).reshape(
            seq_len, n_kv, head_dim
        )

        q = _np_rms_norm(q, weights[f"{p}.self_attn.q_norm.weight"], eps)
        k = _np_rms_norm(k, weights[f"{p}.self_attn.k_norm.weight"], eps)

        q = _np_rope_split_half(q, theta)
        k = _np_rope_split_half(k, theta)

        attn_heads = []
        for q_h in range(n_q):
            kv_h = q_h // group_size
            scores = (q[:, q_h, :] @ k[:, kv_h, :].T) * scale
            scores = np.where(causal_mask, scores, -np.inf)
            probs = _np_softmax(scores)
            attn_heads.append(probs @ v[:, kv_h, :])
        attn_cat = np.concatenate(attn_heads, axis=-1)
        x = x + attn_cat @ weights[f"{p}.self_attn.o_proj.weight"].astype(np.float64).T

        h2 = _np_rms_norm(x, weights[f"{p}.post_attention_layernorm.weight"], eps)
        gate = h2 @ weights[f"{p}.mlp.gate_proj.weight"].astype(np.float64).T
        up = h2 @ weights[f"{p}.mlp.up_proj.weight"].astype(np.float64).T
        mlp_out = (_np_silu(gate) * up) @ weights[f"{p}.mlp.down_proj.weight"].astype(
            np.float64
        ).T
        x = x + mlp_out
        boundaries[layer_idx + 1] = x.astype(np.float32)

    final_norm = _np_rms_norm(x, weights["model.norm.weight"], eps)
    head_name = "model.embed_tokens.weight" if cfg["tie_word_embeddings"] else "lm_head.weight"
    logits = final_norm[-1] @ weights[head_name].astype(np.float64).T
    return boundaries, logits.astype(np.float32)


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_qwen_forward_matches_numpy_oracle(tie_word_embeddings: bool) -> None:
    cfg = _make_config(tie_word_embeddings=tie_word_embeddings)
    weights = _make_weights(cfg, seed=SEED)
    ids = np.array([3, 11, 0, 7, 15], dtype=np.int32)

    oracle_boundaries, oracle_logits = _numpy_oracle(cfg, weights, ids)

    jax_boundaries: dict[int, np.ndarray] = {}

    def tap(boundary: int, residual: jax.Array) -> None:
        jax_boundaries[boundary] = np.asarray(residual, dtype=np.float32)

    jax_logits = np.asarray(
        qwen_forward.forward(cfg, lambda name: jnp.asarray(weights[name]), jnp.asarray(ids), tap=tap),
        dtype=np.float32,
    )

    assert set(jax_boundaries.keys()) == set(oracle_boundaries.keys())
    for boundary in sorted(oracle_boundaries.keys()):
        max_diff = float(np.max(np.abs(jax_boundaries[boundary] - oracle_boundaries[boundary])))
        assert max_diff <= ATOL, f"boundary {boundary} max_diff={max_diff} > {ATOL}"

    logits_diff = float(np.max(np.abs(jax_logits - oracle_logits)))
    assert logits_diff <= ATOL, f"logits max_diff={logits_diff} > {ATOL}"

    # Verify resume from intermediate boundary matches full pass.
    resumed_logits = np.asarray(
        qwen_forward.forward(
            cfg,
            lambda name: jnp.asarray(weights[name]),
            jnp.asarray(ids),
            start=1,
            state=jnp.asarray(jax_boundaries[1]),
        ),
        dtype=np.float32,
    )
    resume_diff = float(np.max(np.abs(resumed_logits - oracle_logits)))
    assert resume_diff <= ATOL, f"resumed logits max_diff={resume_diff} > {ATOL}"


def test_qwen_parity_falsified_by_positions_and_weights() -> None:
    cfg = _make_config(tie_word_embeddings=False)
    weights = _make_weights(cfg, seed=SEED)
    ids = np.array([3, 11, 0, 7, 15], dtype=np.int32)
    _, oracle_logits = _numpy_oracle(cfg, weights, ids)

    # Reordered positions (same last token) must falsify parity.
    reordered_ids = np.array([11, 3, 7, 0, 15], dtype=np.int32)
    reordered_logits = np.asarray(
        qwen_forward.forward(cfg, lambda name: jnp.asarray(weights[name]), jnp.asarray(reordered_ids)),
        dtype=np.float32,
    )
    pos_diff = float(np.max(np.abs(reordered_logits - oracle_logits)))
    assert pos_diff > 1e-3, f"expected reordered positions to break parity, got diff={pos_diff}"

    # Perturbed q_norm weight must falsify parity.
    bad_weights = dict(weights)
    bad_weights["model.layers.0.self_attn.q_norm.weight"] = (
        weights["model.layers.0.self_attn.q_norm.weight"] + 0.1
    )
    bad_logits = np.asarray(
        qwen_forward.forward(cfg, lambda name: jnp.asarray(bad_weights[name]), jnp.asarray(ids)),
        dtype=np.float32,
    )
    w_diff = float(np.max(np.abs(bad_logits - oracle_logits)))
    assert w_diff > 1e-3, f"expected perturbed weight to break parity, got diff={w_diff}"
