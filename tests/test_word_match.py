"""Unit tests for experiments.word_match (J447-word-match).

Uses synthetic FP32 vectors (seeds 1402/1403) only: no real weights, no
teacher calls, no network, no held-out scoring.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import alias_inputs, word_match


def _make_synthetic_raw(seed: int, sep: float = 0.85) -> np.ndarray:
    """Create unit-length FP32 [16, 2, 2, 384] where synonyms align with canonicals."""
    rng = np.random.default_rng(seed)
    raw = np.zeros((16, 2, 2, 384), dtype=np.float32)
    for p in range(16):
        c0 = rng.standard_normal(384).astype(np.float32)
        c0 /= np.linalg.norm(c0)
        c1 = rng.standard_normal(384).astype(np.float32)
        c1 -= np.dot(c1, c0) * c0
        c1 /= np.linalg.norm(c1)

        n0 = rng.standard_normal(384).astype(np.float32)
        n0 /= np.linalg.norm(n0)
        n1 = rng.standard_normal(384).astype(np.float32)
        n1 /= np.linalg.norm(n1)

        s0 = sep * c0 + np.sqrt(1.0 - sep * sep) * n0
        s0 /= np.linalg.norm(s0)
        s1 = sep * c1 + np.sqrt(1.0 - sep * sep) * n1
        s1 /= np.linalg.norm(s1)

        raw[p, 0, 0] = c0
        raw[p, 0, 1] = s0
        raw[p, 1, 0] = c1
        raw[p, 1, 1] = s1
    return raw


def test_pairs_shape_and_disjoint_from_j438() -> None:
    assert len(word_match.PAIRS) == 16
    for pair in word_match.PAIRS:
        assert len(pair) == 2
        for entity in pair:
            assert len(entity) == 2
            assert all(isinstance(w, str) and len(w) > 0 for w in entity)

    words = word_match._flat_words()
    assert len(words) == 64
    assert len(set(w.lower() for w in words)) == 64
    word_match._validate_disjoint_from_j438(words)


def test_fit_gradient_direction_normal_vs_reversed() -> None:
    raw = _make_synthetic_raw(seed=1402)
    learned = word_match.fit(raw, reverse=False)
    reversed_params = word_match.fit(raw, reverse=True)

    assert learned.shape == (2,)
    assert learned.dtype == jnp.float32
    assert reversed_params.shape == (2,)
    assert reversed_params.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(learned))
    assert jnp.all(jnp.isfinite(reversed_params))

    # Normal fit assigns positive slope; reversed fit assigns negative slope.
    assert float(learned[0]) > 0.0
    assert float(reversed_params[0]) < 0.0


def test_adapt_arms_and_purity() -> None:
    rng = np.random.default_rng(1403)
    obs = rng.standard_normal(78).astype(np.float32)
    cur = obs[:32] / np.linalg.norm(obs[:32])
    # Construct a goal with cosine > 0.5 and another with cosine < 0.5.
    orth = rng.standard_normal(32).astype(np.float32)
    orth -= np.dot(orth, cur) * cur
    orth /= np.linalg.norm(orth)

    goal_high = (0.8 * cur + 0.6 * orth).astype(np.float32)
    goal_low = (0.2 * cur + np.sqrt(1.0 - 0.04) * orth).astype(np.float32)

    obs_high = obs.copy()
    obs_high[:32] = cur
    obs_high[32:64] = goal_high

    obs_low = obs.copy()
    obs_low[:32] = cur
    obs_low[32:64] = goal_low

    params = jnp.array([10.0, -5.0], dtype=jnp.float32)

    # raw: unchanged
    out_raw = word_match.adapt(jnp.asarray(obs_high), params, "raw")
    assert np.allclose(np.asarray(out_raw), obs_high)

    # hard: replaces current when cos >= 0.5, leaves unchanged otherwise
    out_hard_high = word_match.adapt(jnp.asarray(obs_high), params, "hard")
    assert np.allclose(np.asarray(out_hard_high[:32]), goal_high, atol=1e-6)
    assert np.allclose(np.asarray(out_hard_high[32:]), obs_high[32:])

    out_hard_low = word_match.adapt(jnp.asarray(obs_low), params, "hard")
    assert np.allclose(np.asarray(out_hard_low), obs_low, atol=1e-6)

    # learned: smoothly interpolates toward goal, leaves obs[32:] untouched
    out_learned_high = word_match.adapt(jnp.asarray(obs_high), params, "learned")
    out_learned_low = word_match.adapt(jnp.asarray(obs_low), params, "learned")
    assert out_learned_high.dtype == jnp.float32
    assert out_learned_high.shape == (78,)
    assert np.allclose(np.asarray(out_learned_high[32:]), obs_high[32:])
    assert np.allclose(np.asarray(out_learned_low[32:]), obs_low[32:])

    # High cosine moves closer to goal than low cosine under positive slope
    dist_high = float(jnp.linalg.norm(out_learned_high[:32] - jnp.asarray(goal_high)))
    dist_low = float(jnp.linalg.norm(out_learned_low[:32] - jnp.asarray(goal_low)))
    assert dist_high < dist_low

    # Pure under jax.jit
    jitted = jax.jit(lambda x, p: word_match.adapt(x, p, "learned"))
    assert np.allclose(
        np.asarray(jitted(jnp.asarray(obs_high), params)),
        np.asarray(out_learned_high),
        atol=1e-6,
    )


def test_adapt_zero_denominator_safe() -> None:
    obs = jnp.zeros((78,), dtype=jnp.float32)
    params = jnp.array([5.0, -2.5], dtype=jnp.float32)
    for arm in word_match.ARMS:
        out = word_match.adapt(obs, params, arm)
        assert out.shape == (78,)
        assert out.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(out))


def test_cli_saves_npz_without_overwrite(tmp_path: Path) -> None:
    raw = _make_synthetic_raw(seed=1402)
    train_path = tmp_path / "train.npy"
    out_path = tmp_path / "params.npz"
    np.save(train_path, raw, allow_pickle=False)
    expected_sha = hashlib.sha256(train_path.read_bytes()).hexdigest()

    rc = word_match._main(["--train", str(train_path), "--out", str(out_path)])
    assert rc == 0

    data = np.load(out_path, allow_pickle=False)
    assert set(data.files) == {"learned", "reversed", "train_sha256"}
    assert data["learned"].shape == (2,)
    assert data["learned"].dtype == np.float32
    assert data["reversed"].shape == (2,)
    assert data["reversed"].dtype == np.float32
    assert str(data["train_sha256"]) == expected_sha

    # Refuse overwrite
    with pytest.raises(FileExistsError):
        word_match._main(["--train", str(train_path), "--out", str(out_path)])
