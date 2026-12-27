"""Tests for J403-attempt-targets (CPU mock tests, no real fits or scored worlds)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import attempt_targets


def _mock_batch(batch_size: int = 2, seq_len: int = 8):
    rng = np.random.default_rng(1402)
    obs = rng.normal(size=(batch_size, seq_len, 78)).astype(np.float32)
    actions = np.array(
        [
            [0, 1, 2, 3, 1, 0, 2, 4],
            [1, 0, 2, 2, 3, 1, 4, 4],
        ],
        dtype=np.int32,
    )[:batch_size, :seq_len]
    valid = np.ones((batch_size, seq_len), dtype=bool)
    reset = np.zeros((batch_size, seq_len), dtype=bool)
    keys = np.zeros((batch_size, 7), dtype=np.int32)
    return obs, actions, valid, reset, keys


def test_invalid_arm_raises():
    actions = jnp.zeros((1, 4), dtype=jnp.int32)
    valid = jnp.ones((1, 4), dtype=jnp.bool_)
    with pytest.raises(ValueError, match="Unknown arm"):
        attempt_targets.targets(actions, valid, "bogus")
    with pytest.raises(ValueError, match="Unknown arm"):
        attempt_targets.loss(
            {},
            jnp.zeros((1, 4, 78), dtype=jnp.float32),
            actions,
            valid,
            jnp.zeros((1, 4), dtype=jnp.bool_),
            jnp.zeros((1, 7), dtype=jnp.int32),
            arm="bogus",
        )


def test_targets_order_repeated_side_and_restore():
    # Sequence: 1 (pre-SAVE, ignored), 0 (SAVE, unmasked), 2, 2 (repeat), 3 (restore), 1, 4
    actions = jnp.array([[1, 0, 2, 2, 3, 1, 4]], dtype=jnp.int32)
    valid = jnp.ones((1, 7), dtype=jnp.bool_)

    vals_id, mask_id = attempt_targets.targets(actions, valid, "identity")
    vals_cnt, mask_cnt = attempt_targets.targets(actions, valid, "count")

    assert vals_id.dtype == jnp.float32
    assert mask_id.dtype == jnp.bool_
    assert vals_id.shape == (1, 7, 2)
    assert mask_id.shape == (1, 7)

    expected_mask = np.array([[False, False, True, True, True, True, True]], dtype=bool)
    np.testing.assert_array_equal(np.asarray(mask_id), expected_mask)
    np.testing.assert_array_equal(np.asarray(mask_cnt), expected_mask)

    # Strictly after SAVE (t=1) and strictly before current action:
    # t=2 (a=2): seen1=F, seen2=F -> [-1, -1]
    # t=3 (a=2): seen1=F, seen2=T -> id [-1, +1], cnt [+1, -1]
    # t=4 (a=3): seen1=F, seen2=T -> id [-1, +1], cnt [+1, -1]  (repeat didn't change)
    # t=5 (a=1): seen1=F, seen2=T -> id [-1, +1], cnt [+1, -1]  (restore didn't clear)
    # t=6 (a=4): seen1=T, seen2=T -> id [+1, +1], cnt [+1, +1]
    expected_id = np.array(
        [[[0, 0], [0, 0], [-1, -1], [-1, 1], [-1, 1], [-1, 1], [1, 1]]],
        dtype=np.float32,
    )
    expected_cnt = np.array(
        [[[0, 0], [0, 0], [-1, -1], [1, -1], [1, -1], [1, -1], [1, 1]]],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(np.asarray(vals_id), expected_id)
    np.testing.assert_array_equal(np.asarray(vals_cnt), expected_cnt)


def test_targets_causal_independence():
    # Changing action at t should not affect targets or mask at any step <= t.
    base_actions = jnp.array([[0, 1, 2, 3, 4]], dtype=jnp.int32)
    valid = jnp.ones((1, 5), dtype=jnp.bool_)
    for arm in attempt_targets.ARMS:
        base_vals, base_mask = attempt_targets.targets(base_actions, valid, arm)
        for t in range(5):
            mod_actions = base_actions.at[0, t].set((base_actions[0, t] + 1) % 5)
            mod_vals, mod_mask = attempt_targets.targets(mod_actions, valid, arm)
            np.testing.assert_array_equal(
                np.asarray(base_vals[:, : t + 1]),
                np.asarray(mod_vals[:, : t + 1]),
            )
            np.testing.assert_array_equal(
                np.asarray(base_mask[:, : t + 1]),
                np.asarray(mod_mask[:, : t + 1]),
            )


def test_targets_no_pad_leakage():
    # Invalid SAVE or inspection actions must never affect masks or values.
    a1 = jnp.array([[0, 1, 2, 3, 1, 4]], dtype=jnp.int32)
    valid = jnp.array([[False, True, False, True, True, True]], dtype=jnp.bool_)
    a2 = jnp.array([[9, 1, 1, 3, 1, 4]], dtype=jnp.int32)

    for arm in attempt_targets.ARMS:
        v1, m1 = attempt_targets.targets(a1, valid, arm)
        v2, m2 = attempt_targets.targets(a2, valid, arm)
        assert not bool(jnp.any(m1))
        np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))
        np.testing.assert_array_equal(np.asarray(m1), np.asarray(m2))


def test_loss_arithmetic_and_jit(monkeypatch):
    from experiments import chain_fit, chain_stability

    obs, actions, valid, reset, keys = _mock_batch(batch_size=2, seq_len=6)
    fake_states = jnp.full((2, 6, 4), 0.5, dtype=jnp.float32)
    fake_base = jnp.float32(1.25)

    monkeypatch.setattr(
        chain_stability,
        "loss",
        lambda *args, **kwargs: fake_base,
    )
    monkeypatch.setattr(
        chain_fit,
        "scan_policy",
        lambda *args, **kwargs: (fake_states, jnp.zeros((2, 6, 5), dtype=jnp.float32)),
    )

    for arm in attempt_targets.ARMS:
        expected_vals, expected_mask = attempt_targets.targets(actions, valid, arm)
        sq = (fake_states[:, :, :2] - expected_vals) ** 2
        m_f = expected_mask.astype(jnp.float32)
        expected_aux = jnp.sum(sq * m_f[:, :, None]) / (jnp.sum(m_f) * 2.0)
        expected_total = float(fake_base + expected_aux)

        got = attempt_targets.loss({}, obs, actions, valid, reset, keys, arm=arm)
        got_jit = jax.jit(lambda o, a, v, r, k: attempt_targets.loss({}, o, a, v, r, k, arm=arm))(
            obs, actions, valid, reset, keys
        )
        np.testing.assert_allclose(float(got), expected_total, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(float(got_jit), expected_total, rtol=1e-6, atol=1e-6)


def test_loss_empty_mask_zero_aux(monkeypatch):
    from experiments import chain_fit, chain_stability

    obs, actions, valid, reset, keys = _mock_batch(batch_size=1, seq_len=4)
    actions_no_save = np.full_like(actions, 1)
    fake_base = jnp.float32(0.75)

    monkeypatch.setattr(chain_stability, "loss", lambda *args, **kwargs: fake_base)
    monkeypatch.setattr(
        chain_fit,
        "scan_policy",
        lambda *args, **kwargs: (
            jnp.full((1, 4, 4), 9.0, dtype=jnp.float32),
            jnp.zeros((1, 4, 5), dtype=jnp.float32),
        ),
    )

    for arm in attempt_targets.ARMS:
        got = attempt_targets.loss({}, obs, actions_no_save, valid, reset, keys, arm=arm)
        assert float(got) == pytest.approx(0.75, abs=0.0)


def test_real_dev_loss_matches_prefix_reference():
    from experiments import chain_fit, chain_stability, evidence_batch, memory_fit
    from experiments.attempt_targets import loss, targets

    b = evidence_batch.training_batch("compose", seed=1402, n=2)
    p = memory_fit.init_memory_params(1402)
    args = [b[k] for k in ("obs", "actions", "valid", "reset", "keys")]
    states, _ = chain_fit.scan_policy(p, b["obs"], b["reset"], arm="carry")
    base = chain_stability.loss(p, *args, arm="stable")
    for arm in ("identity", "count"):
        values, mask = map(np.asarray, targets(b["actions"], b["valid"], arm))
        errors = []
        for i, row in enumerate(b["actions"]):
            bookmark = list(row).index(0)
            for t, valid in enumerate(b["valid"][i]):
                assert mask[i, t] == (valid and t > bookmark)
                if mask[i, t]:
                    seen = set(row[bookmark+1:t]) & {1, 2}
                    bits = [1 in seen, 2 in seen] if arm == "identity" else [bool(seen), len(seen) == 2]
                    expected = np.where(bits, 1, -1)
                    np.testing.assert_array_equal(values[i, t], expected)
                    errors.extend((np.asarray(states[i, t, :2]) - expected)**2)
        np.testing.assert_allclose(loss(p, *args, arm=arm), base + np.mean(errors), rtol=1e-5)
