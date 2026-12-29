"""Tiny synthetic tests for experiments.qwen_forward."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.qwen_forward import forward


def _make_config(
    *,
    hidden_size: int = 16,
    intermediate_size: int = 24,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 4,
    vocab_size: int = 19,
    tie_word_embeddings: bool = True,
    **extra,
) -> dict:
    cfg = {
        "model_type": "qwen3",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tie_word_embeddings,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
    }
    cfg.update(extra)
    return cfg


def _make_weights(cfg: dict, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = cfg["hidden_size"]
    i = cfg["intermediate_size"]
    h = cfg["num_attention_heads"]
    h_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    v = cfg["vocab_size"]

    def randn(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.1).astype(np.float32)

    w: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": randn(v, d),
        "model.norm.weight": (1.0 + randn(d)).astype(np.float32),
    }
    if not cfg.get("tie_word_embeddings", True):
        w["lm_head.weight"] = randn(v, d)

    for layer in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        w[f"{p}.input_layernorm.weight"] = (1.0 + randn(d)).astype(np.float32)
        w[f"{p}.self_attn.q_proj.weight"] = randn(h * hd, d)
        w[f"{p}.self_attn.k_proj.weight"] = randn(h_kv * hd, d)
        w[f"{p}.self_attn.v_proj.weight"] = randn(h_kv * hd, d)
        w[f"{p}.self_attn.q_norm.weight"] = (1.0 + randn(hd)).astype(np.float32)
        w[f"{p}.self_attn.k_norm.weight"] = (1.0 + randn(hd)).astype(np.float32)
        w[f"{p}.self_attn.o_proj.weight"] = randn(d, h * hd)
        w[f"{p}.post_attention_layernorm.weight"] = (1.0 + randn(d)).astype(np.float32)
        w[f"{p}.mlp.gate_proj.weight"] = randn(i, d)
        w[f"{p}.mlp.up_proj.weight"] = randn(i, d)
        w[f"{p}.mlp.down_proj.weight"] = randn(d, i)
    return w


def _np_rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x = x.astype(np.float64)
    w = w.astype(np.float64)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(var + eps) * w


def _np_rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _np_forward(cfg: dict, w: dict[str, np.ndarray], ids: np.ndarray) -> np.ndarray:
    t = ids.shape[0]
    h = cfg["num_attention_heads"]
    h_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    group = h // h_kv

    inv_freq = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    pos = np.arange(t, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb)[:, None, :]
    sin = np.sin(emb)[:, None, :]

    x = w["model.embed_tokens.weight"][ids].astype(np.float64)
    for layer in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        xn = _np_rms_norm(x, w[f"{p}.input_layernorm.weight"], eps)
        q = (xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(t, h, hd)
        k = (xn @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(t, h_kv, hd)
        v = (xn @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(t, h_kv, hd)
        q = _np_rms_norm(q, w[f"{p}.self_attn.q_norm.weight"], eps)
        k = _np_rms_norm(k, w[f"{p}.self_attn.k_norm.weight"], eps)
        q = q * cos + _np_rotate_half(q) * sin
        k = k * cos + _np_rotate_half(k) * sin
        k = np.repeat(k, group, axis=1)
        v = np.repeat(v, group, axis=1)

        out = np.zeros((t, h, hd), dtype=np.float64)
        scale = 1.0 / np.sqrt(hd)
        for ti in range(t):
            for hi in range(h):
                scores = (q[ti, hi] @ k[: ti + 1, hi].T) * scale
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs = probs / np.sum(probs)
                out[ti, hi] = probs @ v[: ti + 1, hi]
        x = x + out.reshape(t, h * hd) @ w[f"{p}.self_attn.o_proj.weight"].T

        xn = _np_rms_norm(x, w[f"{p}.post_attention_layernorm.weight"], eps)
        gate = xn @ w[f"{p}.mlp.gate_proj.weight"].T
        up = xn @ w[f"{p}.mlp.up_proj.weight"].T
        silu_gate = gate / (1.0 + np.exp(-gate))
        x = x + (silu_gate * up) @ w[f"{p}.mlp.down_proj.weight"].T

    x = _np_rms_norm(x, w["model.norm.weight"], eps)
    head = w["model.embed_tokens.weight"] if cfg["tie_word_embeddings"] else w["lm_head.weight"]
    return (x[-1] @ head.T).astype(np.float32)


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_matches_numpy_reference(tie_word_embeddings: bool) -> None:
    cfg = _make_config(tie_word_embeddings=tie_word_embeddings)
    w = _make_weights(cfg, seed=7 if tie_word_embeddings else 11)
    ids = np.array([1, 5, 2, 13, 0], dtype=np.int32)

    got = np.asarray(forward(cfg, w.__getitem__, ids))
    ref = _np_forward(cfg, w, ids)

    assert got.dtype == np.float32
    assert got.shape == (cfg["vocab_size"],)
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_causality_prefix_invariant() -> None:
    cfg = _make_config()
    w = _make_weights(cfg, seed=19)
    ids_a = np.array([3, 7, 1, 9, 4], dtype=np.int32)
    ids_b = np.array([3, 7, 1, 14, 18], dtype=np.int32)

    taps_a: dict[int, np.ndarray] = {}
    taps_b: dict[int, np.ndarray] = {}
    forward(cfg, w.__getitem__, ids_a, tap=lambda b, r: taps_a.setdefault(b, np.asarray(r)))
    forward(cfg, w.__getitem__, ids_b, tap=lambda b, r: taps_b.setdefault(b, np.asarray(r)))

    for boundary in range(cfg["num_hidden_layers"] + 1):
        np.testing.assert_allclose(taps_a[boundary][:3], taps_b[boundary][:3], atol=0.0, rtol=0.0)
        if boundary > 0:
            assert not np.allclose(taps_a[boundary][3:], taps_b[boundary][3:])


def test_resume_parity_all_boundaries() -> None:
    cfg = _make_config(num_hidden_layers=3)
    w = _make_weights(cfg, seed=23)
    ids = np.array([4, 2, 8, 6], dtype=np.int32)

    captured: dict[int, np.ndarray] = {}
    full = np.asarray(
        forward(cfg, w.__getitem__, ids, tap=lambda b, r: captured.setdefault(b, np.asarray(r)))
    )
    assert list(captured.keys()) == [0, 1, 2, 3]

    for start in range(1, cfg["num_hidden_layers"] + 1):
        resumed_taps: list[int] = []
        resumed = np.asarray(
            forward(
                cfg,
                w.__getitem__,
                ids,
                start=start,
                state=captured[start],
                tap=lambda b, r: resumed_taps.append(b),
            )
        )
        np.testing.assert_allclose(resumed, full, atol=0.0, rtol=0.0)
        assert resumed_taps == list(range(start + 1, cfg["num_hidden_layers"] + 1))


@pytest.mark.parametrize(
    "bad_extra",
    [
        {"use_sliding_window": True},
        {"sliding_window": 4},
        {"layer_types": ["full_attention", "sliding_attention"]},
        {"rope_scaling": {"type": "linear", "factor": 2.0}},
        {"quantization_config": {"quant_method": "fp8"}},
        {"hidden_act": "gelu"},
        {"attention_bias": True},
        {"mlp_bias": True},
        {"model_type": "llama"},
    ],
)
def test_rejects_unsupported_config(bad_extra: dict) -> None:
    cfg = _make_config(**bad_extra)
    w = _make_weights(_make_config(), seed=5)
    ids = np.array([1, 2], dtype=np.int32)
    with pytest.raises(ValueError):
        forward(cfg, w.__getitem__, ids)
