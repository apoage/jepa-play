"""Synthetic tests for experiments.menu_demo (no .data required)."""
from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from experiments import example_menu as em
from experiments import menu_demo as md
from jepa_play import expression as expr


class _FakeNavigator:
    def __init__(self) -> None:
        # States: 0=hub, 1=leaf_a, 2=leaf_b, 3=missing
        self.codes = np.eye(4, dtype=np.float32)
        maps = np.zeros((4, 4, 4), dtype=np.float32)
        maps[0, 0, 1] = 1.0  # hub -> leaf_a
        maps[1, 1, 2] = 1.0  # leaf_a -> leaf_b
        maps[3, 2, 0] = 1.0  # leaf_b -> hub
        for a in range(4):
            for s in range(4):
                if maps[a, s].sum() == 0:
                    maps[a, s, 3] = 1.0
        self.maps = maps

    def predict(self, start_state: int, actions: tuple[int, ...]) -> np.ndarray:
        vec = self.codes[int(start_state)].copy()
        for act in actions:
            vec = vec @ self.maps[int(act)]
        return vec


class _FakeFamiliar:
    def __init__(self, edges: dict[tuple[int, str], str]) -> None:
        self._edges = edges

    def lookup(self, action: int, entity: str) -> str | None:
        return self._edges.get((int(action), entity))


def _make_fake_system() -> SimpleNamespace:
    local_edges = {
        (0, "France"): "Paris",
        (1, "Paris"): "French",
        (2, "France"): "French",
        (3, "French"): "France",
    }
    state_by_word = {"France": 0, "Paris": 1, "French": 2}
    return SimpleNamespace(
        navigator=_FakeNavigator(),
        missing_state=3,
        local_familiar=_FakeFamiliar(local_edges),
        local_vocab=set(state_by_word.keys()),
        estimate_local=lambda w: state_by_word.get(w),
        renderer=expr.LatentVisualRenderer(latent_dim=4, size=16, seed=7),
    )


def _make_fake_ctx(monkeypatch: Any) -> dict[str, Any]:
    class _FakeChecker:
        trace: list[list[Any]] = []

    call_count = {"n": 0}

    def fake_dual(*args: Any, **kwargs: Any):
        call_count["n"] += 1
        stream = kwargs["stream"]
        qid = kwargs["query_id"]
        if call_count["n"] == 1:
            return None, [], {}, _FakeChecker(), None, None, {
                "conflict_stage": None,
                "source_trace": [],
            }
        # Retry returns one verified answer segment.
        seg = expr.TextSegment(qid, 0, "step 0: op 0 on Albania -> Albanian", 0, "Albania", "Albanian", True)
        stream.submit(qid, 0, np.zeros(4, dtype=np.float32))
        return "Albanian", [seg], {}, _FakeChecker(), 0, 2, {
            "conflict_stage": None,
            "source_trace": [],
        }

    def fake_diag(**kwargs: Any) -> dict[str, Any]:
        if kwargs["answer"] is not None:
            return {"reason": "answered", "presence_trace": []}
        return {"reason": "unknown_goal", "presence_trace": []}

    monkeypatch.setattr(em.ds, "run_dual_stream_request", fake_dual)
    monkeypatch.setattr(em.v130, "diagnose_missing_evidence", fake_diag)

    # Include a rejected tombstone and a witness value to verify neither leaks into question text.
    table = {
        (0, "albania"): ("secret_witness_val", False),
        (1, "secret_witness_val"): ("albania", False),
        (2, "albania"): (None, True),
    }
    return {
        "tombstone_table": table,
        "goal_lookup_raw": lambda a, e: None,
        "local_goal_lookup_raw": lambda a, e: "local_ok",
        "local_reps": {0: "Australian", 1: "Australia", 2: "Amsterdam"},
        "inverse_map": {0: 1, 1: 0, 2: 3, 3: 2},
        "base_plans_by_goal": {0: [(1, (0,), 1)], 2: [(1, (2,), 1)]},
        "action_candidates": {0: frozenset({1})},
        "suffix_index": {},
        "basis": np.eye(4, dtype=np.float32),
        "n_actions": 4,
        "mid_guard": None,
        "ans_guard": None,
        "missing_code": np.zeros(4, dtype=np.float32),
        "depth": 2,
    }


def test_offline_supported_and_external_refusal() -> None:
    system = _make_fake_system()
    out_ok = io.StringIO()
    res_ok = md.run_menu_demo(system, "France", "Paris", connected_ctx=None, out=out_ok, plain=True)
    assert res_ok["answer"] == "Paris"
    assert res_ok["n_tiles"] == 2
    assert "\x1b[" not in out_ok.getvalue()

    out_ref = io.StringIO()

    def fail_input(_msg: str) -> str:
        raise AssertionError("offline mode must not prompt")

    res_ref = md.run_menu_demo(
        system, "Albania", "Algerian", connected_ctx=None, input_fn=fail_input, out=out_ref, plain=True
    )
    assert res_ref["answer"] is None
    assert res_ref["callback_asked"] is False
    assert res_ref["n_tiles"] == 2
    assert "result: unknown" in out_ref.getvalue()


def test_connected_question_flushed_before_input_and_no_leak(monkeypatch: Any) -> None:
    system = _make_fake_system()
    ctx = _make_fake_ctx(monkeypatch)
    out = io.StringIO()
    seen_before_input: list[str] = []

    def input_fn(_msg: str) -> str:
        seen_before_input.append(out.getvalue())
        return "1"

    res = md.run_menu_demo(
        system, "Albania", "Algerian", connected_ctx=ctx, input_fn=input_fn, out=out, plain=True
    )
    assert len(seen_before_input) == 1
    assert "Which example matches what you want? 0: Amsterdam 1: Australian" in seen_before_input[0]
    assert "[tile" not in seen_before_input[0]
    assert "secret_witness_val" not in seen_before_input[0]
    assert res["callback_asked"] is True
    assert res["selected_idx"] == 1
    assert res["callback_exemplar"] == "Australian"
    assert res["retried"] is True
    assert res["input_status"] == "selected"
    assert res["answer"] == "Albanian"
    assert res["tile_keys"] == [(0, 0), (0, 1), (md.RETRY_STREAM_OFFSET, 0), (md.RETRY_STREAM_OFFSET, 1)]
    text = out.getvalue()
    assert text.count("Which example matches what you want?") == 1
    assert text.count("[tile q=0 s=0") == 1
    assert text.count(f"[tile q={md.RETRY_STREAM_OFFSET} s=0") == 1
    assert "\x1b[" not in text


@pytest.mark.parametrize(
    "raw,expected_status",
    [
        ("", "blank"),
        ("   ", "blank"),
        ("2", "invalid"),
        ("-1", "invalid"),
        ("abc", "invalid"),
        ("01", "invalid"),
        ("\x1b[31m1", "invalid"),
        (" 0", "invalid"),
    ],
)
def test_connected_blank_and_invalid_abstain_without_retry(
    monkeypatch: Any, raw: str, expected_status: str
) -> None:
    system = _make_fake_system()
    ctx = _make_fake_ctx(monkeypatch)
    out = io.StringIO()
    res = md.run_menu_demo(
        system, "Albania", "Algerian", connected_ctx=ctx, input_fn=lambda _m: raw, out=out, plain=True
    )
    assert res["callback_asked"] is True
    assert res["retried"] is False
    assert res["selected_idx"] is None
    assert res["answer"] is None
    assert res["input_status"] == expected_status
    assert res["tile_keys"] == [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert "step 0:" not in out.getvalue()


def test_connected_eof_abstains_without_retry(monkeypatch: Any) -> None:
    system = _make_fake_system()
    ctx = _make_fake_ctx(monkeypatch)
    out = io.StringIO()

    def eof_input(_msg: str) -> str:
        raise EOFError

    res = md.run_menu_demo(
        system, "Albania", "Algerian", connected_ctx=ctx, input_fn=eof_input, out=out, plain=True
    )
    assert res["callback_asked"] is True
    assert res["retried"] is False
    assert res["selected_idx"] is None
    assert res["answer"] is None
    assert res["input_status"] == "eof"
    assert res["tile_keys"] == [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert "step 0:" not in out.getvalue()


@pytest.mark.parametrize("refuse", [False, True])
def test_connected_text_flush_does_not_wait_for_render(monkeypatch, refuse):
    from threading import Event

    system = _make_fake_system()
    ctx = _make_fake_ctx(monkeypatch)
    if refuse:
        ctx["tombstone_table"] = {}
    markers = ([em.r131.ABSTENTION_TEXTS["ordinary_missing"]] if refuse
               else ["Which example matches", "Which example matches", "step 0:"])
    markers.append('result:')
    flushed = [Event() for _ in markers]

    class Output(io.StringIO):
        def flush(self):
            for marker, event in zip(markers, flushed, strict=True):
                if marker in self.getvalue():
                    event.set()
            super().flush()

    observed = []

    def render(code):
        observed.append(flushed[len(observed)].wait(2))
        return system.renderer.render(code)

    md.run_menu_demo(system, "Albania", "Algerian", connected_ctx=ctx,
                     out=Output(), plain=True, input_fn=lambda _: "1", render_fn=render)
    assert observed == [True] * len(markers)
