"""Focused CPU toy tests for experiments.record_stream.run_keyed (J907)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import inspect_core, record_stream, report_gate


def _base_params() -> dict[str, jax.Array]:
    return inspect_core.init_params(jax.random.PRNGKey(0), width=38, num_actions=record_stream.NUM_ACTIONS)


def _positive_gate() -> dict[str, jax.Array]:
    return {"w": jnp.array(10.0, dtype=jnp.float32), "b": jnp.array(-5.0, dtype=jnp.float32)}


def _scripted_step(monkeypatch: pytest.MonkeyPatch, actions: list[int]) -> list[tuple[np.ndarray, int]]:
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


def test_key_reversal_and_ignored_signs(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _base_params()
    gate = _positive_gate()
    cue = "target_cue"
    other = "distractor_a"

    def _run_case(reports):
        seen = _scripted_step(
            monkeypatch,
            [
                record_stream.ADVANCE,
                record_stream.ADVANCE,
                record_stream.ADVANCE,
                record_stream.ADVANCE,
                record_stream.SAME,
            ],
        )
        emitted = []
        events = record_stream.run_keyed(
            params,
            gate,
            cue,
            reports,
            [("ev0", 1, -1)],
            emit=lambda t, a, r, rep, lat, w: emitted.append((t, a, r, rep, lat.copy(), w)),
            mode="hard",
        )
        return events, emitted, seen

    r1 = [(other, -1), (cue, 1), (other, -1), (cue, -1)]
    r2 = [(other, 1), (cue, 1), (other, 1), (cue, -1)]
    events1, em1, seen1 = _run_case(r1)
    events2, em2, seen2 = _run_case(r2)

    # Prefix obs fed to core are sign-only (zeros in :31)
    for x, _ in seen1[:4]:
        np.testing.assert_array_equal(x[:31], np.zeros(31, dtype=np.float32))

    # Writes happen only at cue positions (1 and 3)
    assert [e[5] for e in em1] == [False, True, False, True, None]
    assert [e[5] for e in em2] == [False, True, False, True, None]

    # Committed state retains h across skipped writes
    assert np.allclose(em1[0][4], 0.0)
    assert np.allclose(em1[1][4], 1.0)
    assert np.allclose(em1[2][4], 1.0)
    assert np.allclose(em1[3][4], 2.0)
    assert np.allclose(em1[4][4], 3.0)

    # Ignored signs do not change committed latents or body events
    np.testing.assert_allclose(em1[3][4], em2[3][4])
    assert events1[4] == events2[4]
    # prev stays START_PREV (6) until first write at tick 1
    assert [prev for _, prev in seen1[:4]] == [record_stream.START_PREV, record_stream.START_PREV, record_stream.ADVANCE, record_stream.ADVANCE]
    assert len(seen2) == 5


def test_modes_authored_and_all(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _base_params()
    gate = report_gate.init()
    cue = "cue_m"
    reports = [("d0", 1), (cue, -1), ("d1", 1), (cue, 1)]

    _scripted_step(monkeypatch, [record_stream.ADVANCE] * 4 + [record_stream.REFUSE])
    em_auth = []
    record_stream.run_keyed(
        params,
        gate,
        cue,
        reports,
        [("ev0", 1, None)],
        emit=lambda t, a, r, rep, lat, w: em_auth.append(w),
        mode="authored",
    )
    assert em_auth == [False, True, False, True, None]

    _scripted_step(monkeypatch, [record_stream.ADVANCE] * 4 + [record_stream.REFUSE])
    em_all = []
    record_stream.run_keyed(
        params,
        gate,
        cue,
        reports,
        [("ev0", 1, None)],
        emit=lambda t, a, r, rep, lat, w: em_all.append(w),
        mode="all",
    )
    assert em_all == [True, True, True, True, None]


def test_prefix_terminal_early_even_when_write_false(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _base_params()
    gate = _positive_gate()
    seen = _scripted_step(monkeypatch, [record_stream.INSPECT, record_stream.ADVANCE])
    emitted = []
    events = record_stream.run_keyed(
        params,
        gate,
        "cue_t",
        [("other", 1), ("cue_t", 1), ("other", -1), ("cue_t", -1)],
        [("ev0", 1, -1)],
        emit=lambda t, a, r, rep, lat, w: emitted.append((t, a, r, rep, lat.copy(), w)),
        mode="hard",
    )
    assert events == [(0, record_stream.INSPECT, None, 1)]
    assert len(seen) == 1
    assert emitted[0][5] is False
    # Committed latent remains zero since write was False
    np.testing.assert_allclose(emitted[0][4], 0.0)


def test_reset_intervention(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _base_params()
    gate = _positive_gate()
    _scripted_step(monkeypatch, [record_stream.ADVANCE] * 4 + [record_stream.SAME])
    emitted = []
    record_stream.run_keyed(
        params,
        gate,
        "cue_r",
        [("cue_r", 1), ("cue_r", -1), ("d0", 1), ("d1", -1)],
        [("ev0", 1, None)],
        emit=lambda t, a, r, rep, lat, w: emitted.append(lat.copy()),
        reset=True,
        mode="hard",
    )
    # Prefix wrote twice -> h=2.0, then reset=True -> body step gives h=1.0
    assert np.allclose(emitted[3], 2.0)
    assert np.allclose(emitted[4], 1.0)


def test_validation_fails_closed() -> None:
    params = _base_params()
    gate = report_gate.init()
    valid_reports = [("a", 1), ("b", -1), ("c", 1), ("d", -1)]
    with pytest.raises(ValueError):
        record_stream.run_keyed(params, gate, "cue", valid_reports, [("e", 1, None)], mode="bogus")
    with pytest.raises(ValueError):
        record_stream.run_keyed(params, gate, "cue", valid_reports[:3], [("e", 1, None)])
    with pytest.raises(ValueError):
        record_stream.run_keyed(params, gate, "cue", [("a", 0), ("b", 1), ("c", 1), ("d", 1)], [("e", 1, None)])
    with pytest.raises(ValueError):
        record_stream.run_keyed(params, gate, "cue", [("", 1), ("b", 1), ("c", 1), ("d", 1)], [("e", 1, None)])
    with pytest.raises(ValueError):
        record_stream.run_keyed(params, gate, "", valid_reports, [("e", 1, None)])
    with pytest.raises(ValueError):
        record_stream.run_keyed(params, gate, "cue", valid_reports, [])
