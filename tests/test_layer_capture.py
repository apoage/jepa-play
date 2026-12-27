"""Synthetic mock tests for experiments.layer_capture (no teacher deps, no weights)."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.layer_capture import capture, mean_pool_l2, resume, run_preflight


class _MockEmbeddings:
    def __init__(self, dim: int = 8):
        self.dim = dim

    def __call__(self, input_ids, token_type_ids):
        # Deterministic embedding depending on token id and position.
        seq = input_ids.shape[0]
        pos = jnp.arange(seq, dtype=jnp.float32)[:, None]
        tok = input_ids.astype(jnp.float32)[:, None]
        base = jnp.arange(self.dim, dtype=jnp.float32)[None, :]
        return (tok * 0.1 + pos * 0.01 + base * 0.001 + token_type_ids.astype(jnp.float32)[:, None]).astype(
            jnp.float32
        )


class _MockLayer:
    def __init__(self, idx: int):
        self.idx = idx

    def __call__(self, x, mask):
        # Masked residual update that respects attention mask.
        valid = mask[0].astype(jnp.float32)[:, None]
        denom = jnp.maximum(jnp.sum(valid), 1.0)
        mean = jnp.sum(x * valid, axis=0, keepdims=True) / denom
        return x + 0.05 * (self.idx + 1) * mean


class _MockEncoderStack:
    def __init__(self, num_layers: int = 6):
        self.layer = [_MockLayer(i) for i in range(num_layers)]


class _MockEncoder:
    def __init__(self, num_layers: int = 6, dim: int = 8):
        self.embeddings = _MockEmbeddings(dim=dim)
        self.encoder = _MockEncoderStack(num_layers=num_layers)

    def __call__(self, input_ids, attention_mask=None, token_type_ids=None):
        seq = input_ids.shape[0]
        valid = jnp.ones(seq, dtype=bool) if attention_mask is None else attention_mask.astype(bool)
        if token_type_ids is None:
            token_type_ids = jnp.zeros_like(input_ids)
        mask = jnp.broadcast_to(valid[None, :], (seq, seq))
        x = self.embeddings(input_ids, token_type_ids)
        for layer in self.encoder.layer:
            x = layer(x, mask)
        return x

    def embed(self, input_ids, attention_mask=None, token_type_ids=None):
        hidden = self(input_ids, attention_mask, token_type_ids)
        mask = (
            jnp.ones(input_ids.shape[0], dtype=bool)
            if attention_mask is None
            else attention_mask.astype(bool)
        )
        return mean_pool_l2(hidden, mask)


def _sample_inputs():
    ids = np.zeros((3, 32), dtype=np.int32)
    mask = np.zeros((3, 32), dtype=bool)
    row_a = np.array([101, 10, 20, 30, 40, 102], dtype=np.int32)
    row_b = np.array([101, 10, 20, 99, 40, 102], dtype=np.int32)
    ids[0, : len(row_a)] = row_a
    ids[1, : len(row_b)] = row_b
    ids[2, : len(row_a)] = row_a
    mask[:, : len(row_a)] = True
    return ids, mask


def test_capture_and_resume_match_native():
    model = _MockEncoder(num_layers=6, dim=8)
    ids_np, mask_np = _sample_inputs()
    ids = jnp.asarray(ids_np[0])
    mask = jnp.asarray(mask_np[0])

    states = capture(model, ids, mask)
    native = model(ids, mask)
    assert states.shape == (7, 32, 8)
    assert states.dtype == jnp.float32
    assert np.allclose(np.asarray(states[-1]), np.asarray(native), atol=1e-6)

    for depth in range(7):
        resumed = resume(model, states[depth], mask, depth)
        assert np.allclose(np.asarray(resumed), np.asarray(native), atol=1e-6)


def test_resume_rejects_out_of_range_depth():
    model = _MockEncoder(num_layers=6, dim=8)
    ids_np, mask_np = _sample_inputs()
    states = capture(model, jnp.asarray(ids_np[0]), jnp.asarray(mask_np[0]))
    with pytest.raises(ValueError):
        resume(model, states[0], jnp.asarray(mask_np[0]), -1)
    with pytest.raises(ValueError):
        resume(model, states[0], jnp.asarray(mask_np[0]), 7)


def test_run_preflight_passes_on_mock():
    model = _MockEncoder(num_layers=6, dim=384)
    ids_np, mask_np = _sample_inputs()
    meta = {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "mock-rev",
        "port": "eqx-zoo",
        "port_version": "0.3.7",
    }
    report, stacked = run_preflight(model, ids_np, mask_np, meta)
    assert report["passed"] is True
    assert report["all_finite"] is True
    assert report["same_input_max_abs_delta"] == 0.0
    assert report["changed_input_max_abs_delta"] > 0.0
    assert report["changed_token_positions"] == [3]
    assert report["states_shape"] == [3, 7, 32, 384]
    assert stacked.shape == (3, 7, 32, 384)
    assert stacked.dtype == np.float32
    assert "a red key" not in str(report)


def test_run_preflight_rejects_two_changed_tokens():
    model = _MockEncoder(num_layers=6, dim=8)
    ids_np, mask_np = _sample_inputs()
    ids_np[1, 1] = 77  # now 2 tokens differ from ids_np[0]
    meta = {
        "model": "mock",
        "revision": "mock",
        "port": "eqx-zoo",
        "port_version": "0.3.7",
    }
    with pytest.raises(AssertionError, match="exactly 1 changed non-padding token ID"):
        run_preflight(model, ids_np, mask_np, meta)
