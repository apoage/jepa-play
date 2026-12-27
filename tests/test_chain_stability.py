"""Tests for J391-stability-loss (experiments.chain_stability).

CPU-only tests using untrained init and synthetic/mock batches. No optimizer
steps, no GPU, no scored worlds.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments import chain_fit, chain_stability, memory_fit


def _make_synthetic_batch(seed: int = 1402):
    rng = np.random.default_rng(seed)
    # Cover all four training schedules: (1,1), (1,2), (2,1), (2,2)
    keys = np.array(
        [
            [0, 1, 1, 0, 0, 0, 0],  # len1=5, len2=5, total=10 -> no selected
            [0, 1, 2, 0, 0, 0, 0],  # len1=5, len2=6, total=11 -> E2 t=8
            [0, 2, 1, 0, 0, 0, 0],  # len1=6, len2=5, total=11 -> E1 t=3
            [0, 2, 2, 0, 0, 0, 0],  # len1=6, len2=6, total=12 -> E1 t=3, E2 t=9
        ],
        dtype=np.int32,
    )
    bsz, t_len = 4, 12
    obs = rng.normal(size=(bsz, t_len, 78)).astype(np.float32)
    actions = rng.integers(0, 7, size=(bsz, t_len), dtype=np.int32)
    valid = np.zeros((bsz, t_len), dtype=bool)
    reset = np.zeros((bsz, t_len), dtype=bool)
    for r, row in enumerate(keys):
        d1, d2 = int(row[1]), int(row[2])
        len1 = d1 + 4
        len2 = d2 + 4
        valid[r, : len1 + len2] = True
        reset[r, len1] = True
    return obs, actions, valid, reset, keys


def _untrained_params(seed: int = 2901):
    return memory_fit.init_memory_params(seed)


def test_selection_mask_schedules_and_padding():
    _obs, _actions, valid, _reset, keys = _make_synthetic_batch()
    mask = np.asarray(chain_stability.selection_mask(keys, valid))
    assert mask.dtype == np.bool_
    assert mask.shape == (4, 12)

    expected = np.zeros((4, 12), dtype=bool)
    expected[1, 8] = True  # (1,2): E2 at 1+4+3=8
    expected[2, 3] = True  # (2,1): E1 at 3
    expected[3, 3] = True  # (2,2): E1 at 3
    expected[3, 9] = True  # (2,2): E2 at 2+4+3=9
    np.testing.assert_array_equal(mask, expected)

    # Masking out valid removes selected positions (never selects padding).
    valid_trunc = valid.copy()
    valid_trunc[3, 9] = False
    mask_trunc = np.asarray(chain_stability.selection_mask(keys, valid_trunc))
    expected_trunc = expected.copy()
    expected_trunc[3, 9] = False
    np.testing.assert_array_equal(mask_trunc, expected_trunc)


def test_plain_equals_chain_fit_ce_loss():
    params = _untrained_params()
    obs, actions, valid, reset, keys = _make_synthetic_batch()

    ce_ref, _ = chain_fit.compute_ce_loss(params, obs, actions, valid, reset, arm="carry")
    ce_got = chain_stability.loss(params, obs, actions, valid, reset, keys, arm="plain")
    np.testing.assert_allclose(np.asarray(ce_got), np.asarray(ce_ref), rtol=1e-6, atol=1e-6)


def test_weighted_and_stable_match_direct_reference():
    params = _untrained_params()
    obs, actions, valid, reset, keys = _make_synthetic_batch()

    with jax.default_matmul_precision("highest"):
        states, logits = chain_fit.scan_policy(params, obs, reset, arm="carry")
    states_np = np.asarray(states, dtype=np.float32)
    logits_np = np.asarray(logits, dtype=np.float32)
    ce_np = np.asarray(
        optax.softmax_cross_entropy_with_integer_labels(logits_np, actions), dtype=np.float32
    )
    valid_f = valid.astype(np.float32)
    mask_np = np.asarray(chain_stability.selection_mask(keys, valid))

    # Direct reference: weighted
    w = valid_f * np.where(mask_np, 2.0, 1.0)
    ref_weighted = float(np.sum(ce_np * w) / np.sum(w))
    got_weighted = float(
        chain_stability.loss(params, obs, actions, valid, reset, keys, arm="weighted")
    )
    np.testing.assert_allclose(got_weighted, ref_weighted, rtol=1e-6, atol=1e-6)

    # Direct reference: stable
    ref_ce = float(np.sum(ce_np * valid_f) / np.sum(valid_f))
    sel_sq = []
    for b, t in zip(*np.nonzero(mask_np)):
        diff = states_np[b, t] - states_np[b, t - 1]
        sel_sq.append(diff * diff)
    ref_stab = float(np.mean(np.stack(sel_sq, axis=0)))
    ref_stable = ref_ce + 1.0 * ref_stab
    got_stable = float(
        chain_stability.loss(params, obs, actions, valid, reset, keys, arm="stable")
    )
    np.testing.assert_allclose(got_stable, ref_stable, rtol=1e-6, atol=1e-6)


def test_no_selected_frames_zero_aux_no_nan():
    params = _untrained_params()
    obs, actions, valid, reset, keys = _make_synthetic_batch()
    # Keep only the (1,1) row which has no d=2 episodes.
    obs1, act1, val1, rst1, key1 = obs[:1], actions[:1], valid[:1], reset[:1], keys[:1]

    plain = chain_stability.loss(params, obs1, act1, val1, rst1, key1, arm="plain")
    weighted = chain_stability.loss(params, obs1, act1, val1, rst1, key1, arm="weighted")
    stable = chain_stability.loss(params, obs1, act1, val1, rst1, key1, arm="stable")

    for v in (plain, weighted, stable):
        assert np.isfinite(np.asarray(v))
    np.testing.assert_allclose(np.asarray(weighted), np.asarray(plain), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(stable), np.asarray(plain), rtol=1e-6, atol=1e-6)


def test_no_reset_used_in_carry_scan():
    params = _untrained_params()
    obs, actions, valid, reset, keys = _make_synthetic_batch()
    reset_flipped = np.ones_like(reset)

    for arm in chain_stability.ARMS:
        l1 = chain_stability.loss(params, obs, actions, valid, reset, keys, arm=arm)
        l2 = chain_stability.loss(params, obs, actions, valid, reset_flipped, keys, arm=arm)
        np.testing.assert_allclose(np.asarray(l1), np.asarray(l2), rtol=0.0, atol=0.0)


def test_jit_safe_and_gradients_both_sides():
    params = _untrained_params()
    obs, actions, valid, reset, keys = _make_synthetic_batch()

    for arm in chain_stability.ARMS:
        jit_fn = jax.jit(
            lambda p, o, a, v, r, k: chain_stability.loss(p, o, a, v, r, k, arm=arm)
        )
        eager = chain_stability.loss(params, obs, actions, valid, reset, keys, arm=arm)
        compiled = jit_fn(params, obs, actions, valid, reset, keys)
        assert compiled.shape == ()
        np.testing.assert_allclose(np.asarray(compiled), np.asarray(eager), rtol=1e-6, atol=1e-6)

    # Verify gradients flow through both states[:, t] and states[:, t-1] in stability term.
    states = jnp.arange(4 * 12 * 32, dtype=jnp.float32).reshape((4, 12, 32)) / 1000.0
    mask = chain_stability.selection_mask(keys, valid)
    mask_f = mask.astype(jnp.float32)

    def _stab_only(s):
        zeros_t0 = jnp.zeros_like(s[:, :1, :])
        diffs = jnp.concatenate([zeros_t0, s[:, 1:, :] - s[:, :-1, :]], axis=1)
        sq = diffs * diffs
        denom = jnp.sum(mask_f) * jnp.asarray(s.shape[-1], dtype=jnp.float32)
        return jnp.sum(sq * mask_f[:, :, None]) / denom

    g = np.asarray(jax.grad(_stab_only)(states))
    # For row 3 ((2,2)), t=3 is selected -> both t=3 and t=2 have equal-opposite nonzero grads.
    np.testing.assert_allclose(g[3, 3], -g[3, 2], rtol=1e-6, atol=1e-6)
    assert np.linalg.norm(g[3, 3]) > 0.0
    # Same for E2 t=9 and t=8.
    np.testing.assert_allclose(g[3, 9], -g[3, 8], rtol=1e-6, atol=1e-6)
    assert np.linalg.norm(g[3, 9]) > 0.0


def test_unknown_arm_raises():
    params = _untrained_params()
    obs, actions, valid, reset, keys = _make_synthetic_batch()
    with pytest.raises(ValueError, match="Unknown arm"):
        chain_stability.loss(params, obs, actions, valid, reset, keys, arm="bogus")
