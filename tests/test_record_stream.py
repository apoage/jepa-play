"""Focused CPU toy tests for experiments.record_stream (J851)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import inspect_core, record_stream


def _base_params() -> dict[str, jax.Array]:
    return inspect_core.init_params(jax.random.PRNGKey(0), width=38, num_actions=record_stream.NUM_ACTIONS)


def _scripted_step(monkeypatch: pytest.MonkeyPatch, actions: list[int]) -> list[tuple[np.ndarray, int]]:
    """Patch inspect_core.step to return scripted argmax actions and record (obs, prev)."""
    seen: list[tuple[np.ndarray, int]] = []
    it = iter(actions)

    def fake_step(params, h, x, prev):
        seen.append((np.asarray(x[0], dtype=np.float32).copy(), int(prev[0])))
        a = next(it)
        logits = np.full((1, record_stream.NUM_ACTIONS), -10.0, dtype=np.float32)
        logits[0, a] = 10.0
        h_new = h + jnp.float32(1.0)
        return h_new, jnp.asarray(logits, dtype=jnp.float32)

    monkeypatch.setattr(record_stream, "step", fake_step)
    return seen


def test_encode_name_deterministic_unit_31d() -> None:
    v1 = record_stream.encode_name("alpha")
    v2 = record_stream.encode_name("alpha")
    v3 = record_stream.encode_name("beta")
    assert v1.shape == (31,)
    assert v1.dtype == np.float32
    np.testing.assert_array_equal(v1, v2)
    assert not np.allclose(v1, v3)
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-5)


def test_prefix_non_advance_halts_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _base_params()
    seen = _scripted_step(monkeypatch, [record_stream.INSPECT, record_stream.ADVANCE])
    emitted = []
    out = record_stream.run(
        params,
        "cue_a",
        (-1, 1),
        [("e0", 1, -1)],
        emit=lambda t, a, r, rep, lat: emitted.append((t, a, r, rep, lat.copy())),
    )
    assert out == [(0, record_stream.INSPECT, None, -1)]
    assert len(seen) == 1
    assert seen[0][1] == record_stream.START_PREV
    np.testing.assert_array_equal(seen[0][0][:31], np.zeros(31, dtype=np.float32))
    assert seen[0][0][31] == -1.0
    assert len(emitted) == 1
    assert emitted[0][4].shape == (38,)


def test_inspect_verify_same_with_emit_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _base_params()
    _scripted_step(
        monkeypatch,
        [
            record_stream.ADVANCE,
            record_stream.ADVANCE,
            record_stream.INSPECT,
            record_stream.VERIFY,
            record_stream.SAME,
        ],
    )
    emitted = []
    out = record_stream.run(
        params,
        "cue_x",
        (1, -1),
        [("ev0", 1, -1), ("ev1", -1, 1)],
        emit=lambda t, a, r, rep, lat: emitted.append((t, a, r, rep, lat.copy())),
        reset=True,
    )
    assert out == [
        (0, record_stream.ADVANCE, None, 1),
        (1, record_stream.ADVANCE, None, -1),
        (2, record_stream.INSPECT, 0, 1),
        (3, record_stream.VERIFY, 0, -1),
        (4, record_stream.SAME, 0, None),
    ]
    # After reset=True, latent at first body tick starts from zeros + 1.0 (not 3.0)
    assert np.allclose(emitted[2][4], 1.0)


def test_disconnected_secondary_returns_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _base_params()
    _scripted_step(
        monkeypatch,
        [
            record_stream.ADVANCE,
            record_stream.ADVANCE,
            record_stream.INSPECT,
            record_stream.VERIFY,
            record_stream.REFUSE,
        ],
    )
    out = record_stream.run(params, "cue_x", (1, 1), [("ev0", -1, None)])
    assert out[2] == (2, record_stream.INSPECT, 0, -1)
    assert out[3] == (3, record_stream.VERIFY, 0, 0)
    assert out[4] == (4, record_stream.REFUSE, 0, None)


def test_verify_without_inspect_halts(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _base_params()
    _scripted_step(monkeypatch, [record_stream.ADVANCE, record_stream.ADVANCE, record_stream.VERIFY])
    out = record_stream.run(params, "cue_x", (1, 1), [("ev0", 1, -1)])
    assert out == [
        (0, record_stream.ADVANCE, None, 1),
        (1, record_stream.ADVANCE, None, 1),
        (2, record_stream.VERIFY, 0, None),
    ]


def test_advance_past_end_halts(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _base_params()
    _scripted_step(monkeypatch, [record_stream.ADVANCE, record_stream.ADVANCE, record_stream.ADVANCE])
    out = record_stream.run(params, "cue_x", (1, 1), [("only", 1, 1)])
    assert out == [
        (0, record_stream.ADVANCE, None, 1),
        (1, record_stream.ADVANCE, None, 1),
        (2, record_stream.ADVANCE, 0, None),
    ]


def test_validation_fails_closed() -> None:
    params = _base_params()
    with pytest.raises(ValueError):
        record_stream.run(params, "", (1, -1), [("a", 1, None)])
    with pytest.raises(ValueError):
        record_stream.run(params, "cue", (0, 1), [("a", 1, None)])
    with pytest.raises(ValueError):
        record_stream.run(params, "cue", (1, 1), [])
    with pytest.raises(ValueError):
        record_stream.run(params, "cue", (1, 1), [("a", 2, None)])
