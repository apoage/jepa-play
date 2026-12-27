"""CPU mock unit tests for experiments/sense_operation.py (no weights, no GPU, no network)."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.sense_operation import (
    GROUPS,
    build_group_inputs,
    locate_spans,
    run_sense_operation,
    score_group_vectors,
)


def _make_fake_tokenizer(extra_tokens: dict[str, list[int]] | None = None):
    vocab: dict[str, int] = {"the": 10, "near": 11}
    next_id = 100
    for noun, *cues in GROUPS:
        for w in (noun, *cues):
            if w not in vocab:
                vocab[w] = next_id
                next_id += 1
    overrides = extra_tokens or {}

    def tokenize(text: str) -> list[int]:
        ids = [1]  # CLS
        for word in text.split():
            if word in overrides:
                ids.extend(overrides[word])
            else:
                if word not in vocab:
                    nonlocal next_id
                    vocab[word] = next_id
                    next_id += 1
                ids.append(vocab[word])
        ids.append(2)  # SEP
        return ids

    return tokenize, vocab


class _FakeEmbeddings:
    def __init__(self, table: np.ndarray):
        self.table = jnp.asarray(table, dtype=jnp.float32)

    def __call__(self, ids, token_type_ids):
        return self.table[ids]


class _ContextLayer:
    """Adds the mean of all valid tokens (scaled by alpha) to every position."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha

    def __call__(self, x, attn_mask):
        valid = attn_mask[0].astype(jnp.float32)[:, None]
        mean = jnp.sum(x * valid, axis=0, keepdims=True) / jnp.maximum(jnp.sum(valid), 1.0)
        return x + self.alpha * mean


class _FakeEncoder:
    def __init__(self, layers):
        self.layer = layers


class _FakeModel:
    def __init__(self, table: np.ndarray, alpha: float = 0.5, num_layers: int = 2):
        self.embeddings = _FakeEmbeddings(table)
        self.encoder = _FakeEncoder([_ContextLayer(alpha=alpha) for _ in range(num_layers)])

    def __call__(self, ids, mask):
        token_type_ids = jnp.zeros_like(ids)
        valid = mask.astype(bool)
        attn_mask = jnp.broadcast_to(valid[None, :], (valid.shape[0], valid.shape[0]))
        x = self.embeddings(ids, token_type_ids)
        for layer in self.encoder.layer:
            x = layer(x, attn_mask)
        return x


def test_locate_spans_and_build_group_invariants():
    tok, _ = _make_fake_tokenizer({"money": [200, 201], "cash": [202, 203]})
    g = build_group_inputs(tok, GROUPS[0], pad_length=16)
    assert g["noun_span"] == (2, 3)
    assert g["cue_spans"][0] == (4, 6)
    assert g["cue_spans"][1] == (4, 6)
    assert g["ids"].shape == (4, 16)
    assert g["mask"].dtype == bool
    assert int(g["noun_mask"][0].sum()) == 1
    assert int(g["cue_mask"][0].sum()) == 2


def test_build_group_rejects_duplicate_cues():
    tok, _ = _make_fake_tokenizer()
    bad_group = ("bank", "money", "money", "river", "shore")
    with pytest.raises(AssertionError, match="4 distinct cue"):
        build_group_inputs(tok, bad_group, pad_length=16)


def test_locate_spans_rejects_missing_token():
    with pytest.raises(AssertionError, match="expected exactly 1 match"):
        locate_spans([1, 10, 20, 11, 30, 2], [1, 99, 2], [1, 30, 2])


def test_score_group_vectors_strict_cosine_ties_fail():
    identical = np.ones((4, 4), dtype=np.float32)
    res = score_group_vectors(identical)
    assert res["goal_0"] is False
    assert res["goal_2"] is False
    assert res["passed"] is False


def test_run_sense_operation_pass_and_bypass_tie():
    tok, vocab = _make_fake_tokenizer()
    dim = 16
    table = np.zeros((300, dim), dtype=np.float32)
    # Give noun tokens a zero vector so contextual cue average dominates cleanly.
    # For each group, give cue0/cue1 orthogonal to cue2/cue3, with pairs aligned.
    for g_idx, (noun, c0, c1, c2, c3) in enumerate(GROUPS):
        table[vocab[c0], 0] = 1.0
        table[vocab[c1], 0] = 1.0
        table[vocab[c2], 1] = 1.0
        table[vocab[c3], 1] = 1.0
        # Add small group-specific offset on another dim so raw cue cosine is orthogonalized
        # only where needed; here all cues sit in a clean 2D subspace.
        _ = (noun, g_idx)

    model = _FakeModel(table, alpha=0.8, num_layers=2)
    report, audit = run_sense_operation(model, tok, teacher_meta={"model": "fake"}, pad_length=16)

    assert report["num_groups"] == 12
    assert report["aggregates"]["final_passed"] == 12
    # Bypass resets noun to layer-0 identical vector, so strict cosine ties => 0/12.
    assert report["aggregates"]["bypass_passed"] == 0
    assert report["aggregates"]["native_parity_max_err"] <= 1e-5
    assert report["aggregates"]["repeat_max_abs_delta"] == 0.0
    assert report["aggregates"]["all_finite"] is True

    # Audit arrays have expected shapes and dtypes.
    assert audit["ids"].shape == (12, 4, 16)
    assert audit["mask"].shape == (12, 4, 16)
    assert audit["noun_mask"].shape == (12, 4, 16)
    assert audit["cue_mask"].shape == (12, 4, 16)
    assert audit["noun_vectors"].shape == (12, 3, 4, dim)
    assert audit["bypass_vectors"].shape == (12, 4, dim)
    assert audit["cue_vectors"].shape == (12, 4, dim)


def test_run_sense_operation_gate_fails_when_no_context_update():
    tok, vocab = _make_fake_tokenizer()
    dim = 8
    table = np.zeros((300, dim), dtype=np.float32)
    for noun, c0, c1, c2, c3 in GROUPS:
        table[vocab[noun], 0] = 1.0
        table[vocab[c0], 1] = 1.0
        table[vocab[c1], 1] = 1.0
        table[vocab[c2], 2] = 1.0
        table[vocab[c3], 2] = 1.0

    model = _FakeModel(table, alpha=0.0, num_layers=2)
    report, _ = run_sense_operation(model, tok, teacher_meta={"model": "fake"}, pad_length=16)

    assert report["aggregates"]["final_passed"] == 0
    assert report["aggregates"]["bypass_passed"] == 0
    assert report["aggregates"]["raw_cue_passed"] == 12
    assert report["gate"]["passed"] is False
    assert report["gate"]["checks"]["final_min_9"] is False
    assert report["gate"]["checks"]["margin_vs_bypass_min_3"] is False
    assert report["gate"]["checks"]["margin_vs_cue_min_3"] is False


def test_nonfinite_repeat_rejected(monkeypatch):
    from experiments import sense_operation as probe
    tok, _ = _make_fake_tokenizer()
    model = _FakeModel(np.ones((300, 8), dtype=np.float32))
    original = probe.capture
    calls = iter([1, np.nan])

    def corrupt(*args):
        return original(*args) * next(calls)

    monkeypatch.setattr(probe, "capture", corrupt)
    with pytest.raises(ValueError, match="Nonfinite repeat"):
        run_sense_operation(model, tok, teacher_meta={}, pad_length=16)
