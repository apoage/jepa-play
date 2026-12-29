"""CPU synthetic tests for experiments.audit_stream (J849)."""
from __future__ import annotations

import threading

import numpy as np
import pytest

from experiments import audit_replay, audit_stream, verified_store
from jepa_play.expression import LatentVisualRenderer



def _fake_model_step(monkeypatch, audit_replay, actions_by_call: list[int]):
    """Replace inspect_core.step with deterministic synthetic action logits."""
    idx = {"i": 0}

    def step(params, h, obs, prev):
        n = obs.shape[0]
        width = int(params["gru_w_hh"].shape[0])
        act = actions_by_call[min(idx["i"], len(actions_by_call) - 1)]
        idx["i"] += 1
        logits = np.full((n, 6), -10.0, dtype=np.float32)
        logits[:, act] = 10.0
        next_h = np.full((n, width), float(idx["i"]) * 0.1, dtype=np.float32)
        return next_h, logits

    monkeypatch.setattr(audit_replay.model, "step", step)


def _dummy_params(width: int = 8) -> dict:
    return {"gru_w_hh": np.zeros((width, width), dtype=np.float32)}


def test_prefix_and_body_stream_order_and_normalized_signs(monkeypatch):
    # Prefix ticks 0,1: advance (0), advance (0).
    # Body ticks 2..5: inspect (1), verify (5), advance (0), same (2).
    _fake_model_step(monkeypatch, audit_replay, [0, 0, 1, 5, 0, 2])
    batch = verified_store.build([11], [4], "first_flip")
    renderer = LatentVisualRenderer(8)
    segments = []

    tiles = audit_stream.stream(batch, _dummy_params(8), -1, segments.append, renderer.render)

    assert audit_stream._norm_sign(3.75) == "1.0"
    assert audit_stream._norm_sign(-2.5) == "-1.0"
    assert audit_stream._norm_sign(0.0) == "0.0"

    assert [s.segment_index for s in segments] == list(range(len(segments)))
    assert [t.segment_index for t in tiles] == [s.segment_index for s in segments]
    # Exact prefix observations and own actions for first_flip with sign=-1.
    assert segments[0].text == "prefix obs -1.0 advance"
    assert segments[0].returned == "-1.0"
    assert segments[0].is_unknown is False
    assert segments[1].text == "prefix obs 1.0 advance"
    assert segments[1].returned == "1.0"
    assert segments[1].is_unknown is False
    # Body regular output.
    assert segments[2].text.startswith("inspect ")
    assert segments[2].returned in ("-1.0", "0.0", "1.0")
    assert segments[3].text.startswith("verify ")
    assert segments[3].returned in ("-1.0", "0.0", "1.0")
    assert segments[4].text == "advance"
    assert segments[4].returned is None
    assert segments[5].text == "same"
    assert segments[5].returned is None
    # Never emit raw magnitude or hidden source quality label.
    joined = "\n".join(s.text for s in segments)
    assert "3.75" not in joined
    assert "first_flip" not in joined
    assert "first_void" not in joined
    assert "first_ok" not in joined


def test_prefix_non_advance_failure_flagged(monkeypatch):
    # Prefix tick 0 takes inspect (1) instead of advance (0).
    _fake_model_step(monkeypatch, audit_replay, [1, 0, 2])
    batch = verified_store.build([11], [4], "clean")
    segments = []

    tiles = audit_stream.stream(
        batch,
        _dummy_params(8),
        1,
        segments.append,
        LatentVisualRenderer(8).render,
    )

    assert segments[0].action == 1
    assert segments[0].text == "prefix obs 1.0 inspect [non-advance failure]"
    assert segments[0].is_unknown is True
    assert segments[1].action == 0
    assert segments[1].text == "prefix obs 1.0 advance"
    assert segments[1].is_unknown is False
    assert len(tiles) == len(segments)


def test_text_does_not_wait_for_blocked_renderer(monkeypatch):
    _fake_model_step(monkeypatch, audit_replay, [0, 0, 2])
    batch = verified_store.build([11], [4], "clean")
    renderer = LatentVisualRenderer(8)
    release = threading.Event()
    started = threading.Event()
    segments = []
    done = threading.Event()
    result = {}

    def blocked_render(latent):
        started.set()
        assert release.wait(timeout=5.0), "renderer was never released"
        return renderer.render(latent)

    def run():
        result["tiles"] = audit_stream.stream(batch, _dummy_params(8), 1, segments.append, blocked_render)
        done.set()

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert started.wait(timeout=2.0), "render worker did not start"
        # Wait briefly for all text segments to be emitted while rendering is still blocked.
        deadline = threading.Event()
        for _ in range(50):
            if len(segments) >= 3:
                break
            deadline.wait(0.01)
        assert len(segments) == 3, f"expected 3 text segments while blocked, got {len(segments)}"
        assert not done.is_set(), "stream should still be waiting on ExpressionStream close"
    finally:
        release.set()
        thread.join(timeout=5.0)

    assert done.is_set()
    assert [t.segment_index for t in result["tiles"]] == [0, 1, 2]
