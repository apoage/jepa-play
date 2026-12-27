"""CPU mock tests for experiments.binding_head."""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.binding_head import (
    OWNER_POSITIONS,
    PARITY_TOLERANCE,
    PERMUTATION_SEED,
    QUERY_POSITION,
    measure,
)


class _FakeEmbeddings(eqx.Module):
    weight: jax.Array

    def __init__(self, vocab_size: int, dim: int, key: jax.Array):
        self.weight = jax.random.normal(key, (vocab_size, dim), dtype=jnp.float32)

    def __call__(self, input_ids: jax.Array, token_type_ids: jax.Array) -> jax.Array:
        return self.weight[input_ids] + 0.0 * token_type_ids[:, None].astype(jnp.float32)


class _FakeSelfAttention(eqx.Module):
    query: eqx.nn.Linear
    key: eqx.nn.Linear
    value: eqx.nn.Linear
    num_heads: int = eqx.field(static=True)

    def __init__(self, dim: int, num_heads: int, key: jax.Array):
        qk, kk, vk = jax.random.split(key, 3)
        self.query = eqx.nn.Linear(dim, dim, key=qk)
        self.key = eqx.nn.Linear(dim, dim, key=kk)
        self.value = eqx.nn.Linear(dim, dim, key=vk)
        self.num_heads = num_heads

    def __call__(self, x: jax.Array, mask: jax.Array) -> jax.Array:
        seq, dim = x.shape
        head_dim = dim // self.num_heads
        q = jax.vmap(self.query)(x).reshape(seq, self.num_heads, head_dim)
        k = jax.vmap(self.key)(x).reshape(seq, self.num_heads, head_dim)
        v = jax.vmap(self.value)(x).reshape(seq, self.num_heads, head_dim)
        scale = float(head_dim**-0.5)
        logits = jnp.einsum("qhd,khd->hqk", q, k) * scale
        logits = jnp.where(mask[None, :, :], logits, jnp.finfo(jnp.float32).min)
        weights = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(q.dtype)
        return jnp.einsum("hqk,khd->qhd", weights, v).reshape(seq, dim)


class _FakeAttentionBlock(eqx.Module):
    self: _FakeSelfAttention

    def __init__(self, dim: int, num_heads: int, key: jax.Array):
        self.self = _FakeSelfAttention(dim, num_heads, key)

    def __call__(self, x: jax.Array, mask: jax.Array) -> jax.Array:
        return x + self.self(x, mask)


class _FakeLayer(eqx.Module):
    attention: _FakeAttentionBlock

    def __init__(self, dim: int, num_heads: int, key: jax.Array):
        self.attention = _FakeAttentionBlock(dim, num_heads, key)

    def __call__(self, x: jax.Array, mask: jax.Array) -> jax.Array:
        return self.attention(x, mask)


class _FakeEncoderStack(eqx.Module):
    layer: list[_FakeLayer]

    def __init__(self, num_layers: int, dim: int, num_heads: int, key: jax.Array):
        keys = jax.random.split(key, num_layers)
        self.layer = [_FakeLayer(dim, num_heads, k) for k in keys]


class _FakeModel(eqx.Module):
    embeddings: _FakeEmbeddings
    encoder: _FakeEncoderStack

    def __init__(self, vocab_size: int, num_layers: int, dim: int, num_heads: int, seed: int = 0):
        key = jax.random.PRNGKey(seed)
        ek, sk = jax.random.split(key)
        self.embeddings = _FakeEmbeddings(vocab_size, dim, ek)
        self.encoder = _FakeEncoderStack(num_layers, dim, num_heads, sk)


def test_measure_shapes_dtypes_parity_and_controls():
    num_groups, num_rows, seq = 4, 8, 14
    num_layers, num_heads, head_dim = 3, 2, 32
    dim = num_heads * head_dim

    model = _FakeModel(vocab_size=64, num_layers=num_layers, dim=dim, num_heads=num_heads, seed=7)
    rng = np.random.default_rng(123)
    ids = rng.integers(0, 64, size=(num_groups, num_rows, seq), dtype=np.int32)

    out = measure(model, ids)

    assert set(out.keys()) == {"native", "embedding", "permuted", "parity"}
    expected_shape = (num_groups, num_rows, num_layers, num_heads, 2)
    for arm in ("native", "embedding", "permuted"):
        arr = out[arm]
        assert isinstance(arr, np.ndarray)
        assert arr.shape == expected_shape
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()

    assert isinstance(out["parity"], float)
    assert out["parity"] <= PARITY_TOLERANCE

    # Layer 0 receives capture depth 0, so embedding control must equal native there.
    np.testing.assert_allclose(out["native"][:, :, 0, :, :], out["embedding"][:, :, 0, :, :], atol=1e-6)
    # Deeper layers receive transformed hidden states, so embedding control differs.
    assert np.max(np.abs(out["native"][:, :, 1:, :, :] - out["embedding"][:, :, 1:, :, :])) > 1e-4

    # Verify permuted arm matches applying default_rng(581).permutation(32) to Q at layer 0.
    perm = np.random.default_rng(PERMUTATION_SEED).permutation(head_dim)
    x0 = model.embeddings(jnp.asarray(ids[0, 0]), jnp.zeros((seq,), dtype=jnp.int32))
    attn0 = model.encoder.layer[0].attention.self
    q0 = jax.vmap(attn0.query)(x0).reshape(seq, num_heads, head_dim)
    k0 = jax.vmap(attn0.key)(x0).reshape(seq, num_heads, head_dim)
    expected_perm = np.asarray(
        jnp.einsum("hd,ohd->ho", q0[QUERY_POSITION][:, perm], k0[jnp.asarray(OWNER_POSITIONS)])
        * (head_dim**-0.5),
        dtype=np.float32,
    )
    np.testing.assert_allclose(out["permuted"][0, 0, 0], expected_perm, atol=1e-5)


def test_measure_rejects_bad_shapes():
    model = _FakeModel(vocab_size=32, num_layers=1, dim=64, num_heads=2, seed=0)
    with pytest.raises(ValueError, match="expected ids"):
        measure(model, np.zeros((2, 14), dtype=np.int32))
    with pytest.raises(ValueError, match="sequence length"):
        measure(model, np.zeros((1, 2, 10), dtype=np.int32))


def test_nonfinite_reconstruction_rejected(monkeypatch):
    from experiments import binding_head
    original = binding_head._reconstruct_attention
    monkeypatch.setattr(binding_head, "_reconstruct_attention",
                        lambda *args: original(*args) * jnp.nan)
    with pytest.raises(ValueError, match="Nonfinite"):
        measure(_FakeModel(64, 3, 64, 2), np.zeros((4, 8, 14), dtype=np.int32))
