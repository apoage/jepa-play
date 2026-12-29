"""Focused CPU toy tests for experiments.audit_replay (J840)."""
from __future__ import annotations

import jax
import numpy as np
import pytest

from experiments import audit_replay, inspect_core, verified_store


def _toy_params(seed: int = 0) -> dict:
    return inspect_core.init_params(
        jax.random.PRNGKey(seed),
        width=inspect_core.WIDTH,
        num_actions=verified_store.START_PREV,
    )


def _toy_batch(mode: str = "clean", seeds=(10, 11), gaps=(1,)):
    return verified_store.build(seeds, gaps, mode=mode)


def test_prefix_signs_and_controls():
    assert audit_replay._prefix_signs("clean", 1, "normal") == (1.0, 1.0)
    assert audit_replay._prefix_signs("clean", -1, "normal") == (-1.0, -1.0)
    assert audit_replay._prefix_signs("first_ok", 1, "normal") == (1.0, -1.0)
    assert audit_replay._prefix_signs("first_flip", -1, "normal") == (-1.0, 1.0)
    assert audit_replay._prefix_signs("first_void", 1, "normal") == (1.0, -1.0)

    assert audit_replay._prefix_signs("clean", 1, "swap") == (1.0, -1.0)
    assert audit_replay._prefix_signs("first_ok", 1, "swap") == (1.0, 1.0)

    assert audit_replay._prefix_signs("clean", 1, "erase") == (0.0, 0.0)
    assert audit_replay._prefix_signs("first_flip", -1, "erase") == (0.0, 0.0)

    assert audit_replay._prefix_signs("first_ok", 1, "reset") == (1.0, -1.0)


def test_validation_rejects_bad_inputs():
    params = _toy_params()
    bad_mode = _toy_batch("second_ok")
    with pytest.raises(ValueError, match="mode"):
        audit_replay.rollout(bad_mode, params, 1)

    batch = _toy_batch("clean")
    with pytest.raises(ValueError, match="control"):
        audit_replay.rollout(batch, params, 1, control="bogus")
    with pytest.raises(ValueError, match="sign"):
        audit_replay.rollout(batch, params, 0)


@pytest.mark.parametrize("mode", audit_replay.ALLOWED_MODES)
@pytest.mark.parametrize("control", audit_replay.CONTROLS)
def test_rollout_shapes_and_emit(mode, control):
    params = _toy_params()
    batch = _toy_batch(mode=mode, seeds=(20, 21), gaps=(1,))
    emitted = []

    def emit(tick, act, rev, h):
        emitted.append((tick, act, rev, h.shape))

    pa, acts, done, correct, premature, p_reads, s_reads = audit_replay.rollout(
        batch, params, 1, control=control, emit=emit
    )
    n = len(batch["keys"])
    assert pa.shape == (n, 2)
    assert acts.shape == (n, 12)
    assert done.shape == (n,)
    assert correct.shape == (n,)
    assert premature.shape == (n,)
    assert p_reads.shape == (n,)
    assert s_reads.shape == (n,)
    assert emitted[0][0] == 0
    assert emitted[1][0] == 1
    assert emitted[0][3] == (inspect_core.WIDTH,)


def test_reset_control_discards_prefix_hidden_state(monkeypatch):
    params = _toy_params()
    batch = _toy_batch("first_ok", seeds=(30,), gaps=(1,))
    seen_h = []
    real_step = inspect_core.step

    def spy_step(p, h, x, prev):
        seen_h.append(np.array(h, copy=True))
        return real_step(p, h, x, prev)

    monkeypatch.setattr(inspect_core, "step", spy_step)
    audit_replay.rollout(batch, params, 1, control="reset")
    # Tick 0 (start), tick 1 (after prefix 0), tick 2 (first body tick: must be zeroed)
    assert np.allclose(seen_h[0], 0.0)
    assert not np.allclose(seen_h[1], 0.0)
    assert np.allclose(seen_h[2], 0.0)


def test_normalize_sign_strips_magnitude():
    obs = np.zeros((2, 32), dtype=np.float32)
    obs[:, -1] = np.array([0.5, -0.5], dtype=np.float32)
    norm = audit_replay._normalize_sign(obs)
    assert np.array_equal(norm[:, -1], np.array([1.0, -1.0], dtype=np.float32))
    assert np.array_equal(obs[:, -1], np.array([0.5, -0.5], dtype=np.float32))
