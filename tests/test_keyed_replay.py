"""CPU stub tests for experiments.keyed_replay (J864)."""
from __future__ import annotations

import numpy as np
import pytest

from experiments import keyed_replay, verified_store


def _make_batch(mode: str = "clean", seed: int = 0) -> dict:
    return verified_store.build(seeds=[seed], gaps=[1], mode=mode)


def _make_params(width: int = 4) -> dict:
    return {"gru_w_hh": np.zeros((width, width), dtype=np.float32)}


def _make_prefix(n: int) -> np.ndarray:
    rng = np.random.default_rng(123)
    return rng.standard_normal((n, keyed_replay.PREFIX_TICKS, keyed_replay.OBS_DIM)).astype(
        np.float32
    )


def test_prev_and_causal_prefix_feedback():
    batch = _make_batch()
    n = len(batch["seed"])
    params = _make_params()
    prefix = _make_prefix(n)
    seen = []

    def stub_step(p, h, obs, prev):
        tick = len(seen)
        seen.append((h.copy(), obs.copy(), prev.copy()))
        logits = np.zeros((len(prev), 7), dtype=np.float32)
        if tick < 4:
            # Distinct per-row, per-tick actions
            for i in range(len(prev)):
                logits[i, (tick + i) % 6] = 1.0
        else:
            logits[:, 0] = 1.0
        return h + np.float32(1.0), logits

    out = keyed_replay.rollout(batch, params, prefix, reset=False, step_fn=stub_step)
    assert len(out) == 7
    prefix_actions, actions, done, correct, premature, primary_reads, secondary_reads = out

    assert prefix_actions.shape == (n, 4)
    assert actions.shape == (n, 12)
    assert np.all(seen[0][2] == keyed_replay.START_PREV)
    for t in range(4):
        np.testing.assert_allclose(seen[t][1], prefix[:, t, :])
        if t > 0:
            np.testing.assert_array_equal(seen[t][2], prefix_actions[:, t - 1])
    # First body tick sees last prefix action and un-reset h == 4.0
    np.testing.assert_array_equal(seen[4][2], prefix_actions[:, 3])
    np.testing.assert_allclose(seen[4][0], 4.0)
    # Subsequent body ticks feed back actual body actions
    for t in range(1, len(seen) - 4):
        np.testing.assert_array_equal(seen[4 + t][2], actions[:, t - 1])


def test_reset_control_zeros_only_h():
    batch = _make_batch()
    n = len(batch["seed"])
    params = _make_params()
    prefix = _make_prefix(n)
    body_entry = {}

    def stub_step(p, h, obs, prev):
        tick = body_entry.setdefault("tick", 0)
        if tick == 4:
            body_entry["h"] = h.copy()
            body_entry["prev"] = prev.copy()
        body_entry["tick"] = tick + 1
        logits = np.zeros((len(prev), 7), dtype=np.float32)
        logits[:, tick % 6] = 1.0
        return h + np.float32(2.0), logits

    prefix_actions, *_ = keyed_replay.rollout(batch, params, prefix, reset=True, step_fn=stub_step)
    np.testing.assert_allclose(body_entry["h"], 0.0)
    np.testing.assert_array_equal(body_entry["prev"], prefix_actions[:, 3])


def test_prefix_errors_and_invalid_mode():
    batch = _make_batch()
    n = len(batch["seed"])
    params = _make_params()
    good_prefix = _make_prefix(n)

    with pytest.raises(ValueError, match="mode"):
        keyed_replay.rollout({**batch, "mode": "bad"}, params, good_prefix)

    with pytest.raises(ValueError, match="float32"):
        keyed_replay.rollout(batch, params, good_prefix.astype(np.float64))

    with pytest.raises(ValueError, match="shape"):
        keyed_replay.rollout(batch, params, good_prefix[:, :2, :])

    bad_prefix = good_prefix.copy()
    bad_prefix[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        keyed_replay.rollout(batch, params, bad_prefix)


def test_nonfinite_prefix_logits_raises():
    batch = _make_batch()
    n = len(batch["seed"])
    params = _make_params()
    prefix = _make_prefix(n)

    def bad_step(p, h, obs, prev):
        return h, np.full((len(prev), 7), np.nan, dtype=np.float32)

    with pytest.raises(ValueError, match="Nonfinite prefix action"):
        keyed_replay.rollout(batch, params, prefix, step_fn=bad_step)
