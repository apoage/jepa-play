"""Small packaging checks for the frozen Register demo. No checkpoint needed."""

from base64 import b64decode
import json
from pathlib import Path
from threading import Event
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from demos.register_v0 import emit, revise
from experiments import register_questions
from experiments.register_questions import (
    AGREE, DECLINE, Replay, finish, load_replay, question, winners,
)
from experiments.register_v0 import Memory, load_fit, winner
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest


def toy():
    # Exact one-hot maps to check axes, candidate order and boundary invalidation.
    bank = np.repeat(np.eye(32, dtype="f4")[None], 12, axis=0)
    bank[0, :8, :8] = np.roll(np.eye(8), 1, axis=1)
    bank[3, :8, :8] = np.eye(8)[::-1]
    return jnp.zeros((8, 32), "f4"), jnp.asarray(bank), jnp.ones(32, "f4")


def test_frozen_revision_and_pair_exit():
    params = toy()
    starts = tuple(reversed(range(8)))
    with jax.disable_jit():
        old = Memory.begin(params, (0, 0, 3), starts)
        assert old.goal(0)[0] == 5
        assert old.goal(1)[0] == 4
        changed = old.swap(1)
        assert changed.goal(0)[0] == 7
        assert old.program == (0, 0, 3)
        assert old.work == 24 and changed.work == 16
        np.testing.assert_array_equal(changed.states[:2], old.states[:2])
        full = Memory.begin(params, (0, 3, 0), starts)
        np.testing.assert_allclose(changed.states, full.states, atol=2e-5, rtol=0)
        scores = old.repair_scores(1)
        assert [starts[winner(s)] for s in scores] == [changed.goal(g)[0] for g in range(8)]
        value, local, _ = old.terminal(1, old.goal(1)[0])
        assert value == changed.goal(1)[0]
        np.testing.assert_array_equal(local, scores[1])
        steps = list(revise(old, 0, 1, 1))
        assert all(z.shape == (32,) for _, z in steps)
        assert [t.split("(")[1] for t, _ in steps] == [
            "24 transitions)", "0 transitions)", "16 transitions)",
        ]
        for bad in (-1, 2, False):
            with pytest.raises(ValueError):
                old.swap(bad)
        with pytest.raises(ValueError):
            old.correct(2, (12,))
        with pytest.raises(ValueError):
            old.goal(False)
        with pytest.raises(ValueError):
            old.terminal(1, None)
    assert winner(np.zeros(8)) is None
    with pytest.raises(ValueError):
        winner(np.full(8, np.nan))


def test_hash_before_deserialization(tmp_path):
    wrong = tmp_path / "wrong.npz"
    wrong.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="forecast seed 11"):
        load_fit(wrong)
    with pytest.raises(ValueError, match="SHA256"):
        load_replay(wrong, wrong, wrong)
    with pytest.raises(ValueError, match="history"):
        load_replay(wrong, wrong, wrong, history=-1)


def test_question_cost_wraparound_and_untrusted_service():
    # The third probe wraps around. Its distinguishing slots are 3 and 5.
    pair = np.tile(np.arange(8), (2, 1))
    pair[:, 7] = [4, 6]
    pair[:, 2] = [3, 5]
    assert question(pair, 7) == question(pair[::-1], 7) == 3
    assert question(pair, 7, online=False) == DECLINE
    assert question(pair, 7, trusted=False) == DECLINE
    assert question(pair, 1) == AGREE
    assert finish(pair, 1, AGREE) == 1
    assert finish(pair, 7, 3, 3) == 4
    assert finish(pair, 7, 3, 5) == 6
    assert finish(pair, 7, 3, 5, clear=True) == -1
    assert finish(pair, 7, 3, 5, trusted=False) == -1
    assert finish(pair, 7, 3, 2) == finish(pair, 7, 3) == -1
    assert finish(pair, 7, 1, 0) == -1  # both repairs survive
    with pytest.raises(ValueError):
        finish(pair, 7, DECLINE, 2)
    np.testing.assert_array_equal(winners(np.eye(8)[pair]), pair)
    with pytest.raises(ValueError, match="tied"):
        winners(np.zeros((2, 8, 8)))
    pair[:, 2] = 2
    assert question(pair, 7) == DECLINE
    pair[1, 0] = 4
    assert question(pair, 7) == 1


def test_logged_replay_checks_actions_and_uses_slots(monkeypatch):
    # Lightweight views with repeated synthetic programs. History 177 refers
    # to program 1, positions (0, 2), goal 1. Candidate slots are reversed.
    starts = np.broadcast_to(np.arange(7, -1, -1), (128, 8))
    tape = np.broadcast_to(np.eye(8, 32, dtype="f4"), (128, 9, 8, 32))
    scores = np.tile(np.eye(8, dtype="f4"), (128, 7, 1, 1))
    scores[1, 2, 1] = scores[1, 2, 2]
    scores[1, 2, 4] = scores[1, 2, 5]
    ask = np.zeros(178, dtype=np.int8)
    replies = np.zeros((178, 2), dtype=np.int8)
    ask[177], replies[177] = 3, (5, 2)
    arrays = {"x": starts, "tape": tape, "fixed": scores, "honest_q": ask, "honest_1": replies}
    monkeypatch.setattr(register_questions, "_read", lambda path, h, *keys: tuple(arrays[k] for k in keys))
    record = load_replay(None, None, None, history=177, world=1)
    assert record.query == 10002479 and record.positions == (0, 2)
    assert "choose start 5." in list(record.segments())[-1][0]
    replies[177, 1] = 1
    with pytest.raises(ValueError, match="disagrees"):
        load_replay(None, None, None, history=177, world=1)


def test_text_and_tiles_when_renderer_is_blocked():
    codes = np.eye(8, 32, dtype="f4")
    pair = np.tile(np.arange(8), (2, 1))
    pair[:, 1] = [4, 5]
    pair[:, 4] = [5, 3]
    records = [
        Replay(41, np.arange(8), codes, (0, 2), 1, pair, 3, 5, 4, "honest"),
        Replay(42, np.arange(8), codes, (0, 2), 1, pair, 3, 3, 5, "honest"),
        Replay(43, np.arange(8), codes, (0, 2), 1, pair, 4, -1, -1, "off"),
    ]
    steps = [list(r.segments()) for r in records]
    for (a, x), (b, y) in zip(steps[0][:2], steps[1][:2], strict=True):
        assert a == b
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(steps[0][-1][1], np.tile(codes[4], 2))
    entered, release = Event(), Event()
    renderer = LatentVisualRenderer(64)

    def blocked(z):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("text producer waited for rendering")
        return renderer.render(z)

    lines = []
    with ExpressionStream(blocked) as stream:
        try:
            start = perf_counter()
            counts = [emit(r.query, s, stream, lines.append)
                      for r, s in zip(records, steps, strict=True)]
            elapsed = perf_counter() - start
            assert entered.wait(1)
            assert counts == [3, 3, 2] and len(lines) == 8
            assert elapsed < 1 and not stream.results()
        finally:
            release.set()
    expected = [(r.query, i, tile_digest(renderer.render(z)))
                for r, view in zip(records, steps, strict=True)
                for i, (_, z) in enumerate(view)]
    assert [(t.query_id, t.segment_index, t.digest) for t in stream.results()] == expected


def test_embedded_examples_cover_every_segment():
    html = (Path(__file__).parents[1] / "demos/register-v0.html").read_text()
    payload = html.split('<script id="records" type="application/json">')[1].split("</script>")[0]
    view = json.loads(payload)
    program = view["program"]
    assert [(r["goal"], r["swap"]) for r in program["runs"]] == [(0, 4), (0, 5), (1, 4), (1, 5)]
    for run in program["runs"]:
        steps = run["segments"]
        assert [s["id"] for s in steps] == [0, 1, 2]
        assert [s["work"] for s in steps] == [64, 0, 8 * (8 - run["swap"])]
        for s in steps:
            assert s["text"] and s["action"] == program["x"][winner(s["scores"])]
            png = b64decode(s["tile"].removeprefix("data:image/png;base64,"), validate=True)
            assert png.startswith(b"\x89PNG\r\n\x1a\n")
            assert png[16:24] == (16).to_bytes(4, "big") * 2
    cases = view["replies"]
    assert [len(case) for case in cases] == [3, 3, 3, 3, 3, 2]
    for case in cases:
        for i, segment in enumerate(case):
            assert segment["id"].endswith(f".{i}") and segment["text"]
            assert len(segment["strip"]) == 16
            assert len(bytes.fromhex("".join(segment["strip"]))) == 48
    assert [s["digest"] for s in cases[1]] == [s["digest"] for s in cases[2]]
    assert cases[0][-1]["digest"] != cases[2][-1]["digest"]
