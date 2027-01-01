"""Synthetic tests for experiments.ask_example (no .data required)."""
from __future__ import annotations

import io
import threading
from types import SimpleNamespace

import numpy as np

from experiments import ask_example as ae
from jepa_play import expression as expr


class _FakeNavigator:
    def __init__(self) -> None:
        # States: 0=hub, 1=leaf_a, 2=leaf_b, 3=missing
        self.codes = np.eye(4, dtype=np.float32)
        maps = np.zeros((4, 4, 4), dtype=np.float32)
        # action 0: hub -> leaf_a
        maps[0, 0, 1] = 1.0
        # action 1: leaf_a -> leaf_b
        maps[1, 1, 2] = 1.0
        # action 2: unused for hub (forces 2-hop 0->1->2)
        # action 3: leaf_b -> hub
        maps[3, 2, 0] = 1.0
        # default missing transitions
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
    nav_model = _FakeNavigator()
    local_edges = {
        (0, "France"): "Paris",
        (1, "Paris"): "French",
        (2, "France"): "French",
        (3, "French"): "France",
    }
    state_by_word = {
        "France": 0,
        "Paris": 1,
        "French": 2,
    }
    renderer = expr.LatentVisualRenderer(latent_dim=4, size=16, seed=7)
    return SimpleNamespace(
        navigator=nav_model,
        missing_state=3,
        local_familiar=_FakeFamiliar(local_edges),
        local_vocab=set(state_by_word.keys()),
        estimate_local=lambda w: state_by_word.get(w),
        perm=np.array([0, 1, 2, 3]),
        renderer=renderer,
    )


def _make_connected_ctx() -> dict:
    edges = {
        (0, "Albanian"): "Albania",
        (1, "Albania"): "Tirana",
        (3, "Luanda"): "Angola",
    }
    action_candidates = {
        0: frozenset({0}),
        1: frozenset({1}),
        2: frozenset({0}),
        3: frozenset({2}),
    }
    plans_by_goal = {
        0: [(1, (3,), 2)],
        1: [(1, (0,), 0)],
        2: [(2, (0, 1), 0)],
    }
    return {
        "base_lookup": lambda a, e: edges.get((int(a), e)),
        "plans_by_goal": plans_by_goal,
        "action_candidates": action_candidates,
        "basis": np.eye(4, dtype=np.float32),
        "n_actions": 4,
        "depth": 2,
    }


def test_gated_renderer_text_first_and_plain_output():
    system = _make_fake_system()
    gate = threading.Event()
    started = threading.Event()

    class _RecordingOut(io.StringIO):
        def write(self, s: str) -> int:
            if "step 0:" in s:
                # Text arrived before gate was released!
                gate.set()
            return super().write(s)

    def gated_render(latent: np.ndarray) -> np.ndarray:
        started.set()
        assert gate.wait(timeout=2.0), "renderer blocked waiting for text-first emission"
        return system.renderer.render(latent)

    out = _RecordingOut()
    res = ae.run_ask_example(
        system,
        "France",
        "Paris",
        out=out,
        plain=True,
        render_fn=gated_render,
    )
    text = out.getvalue()
    assert res["answer"] == "Paris"
    assert res["n_tiles"] == 2
    assert "\x1b[" not in text
    assert "digest=" in text
    assert "step 0:" in text
    assert text.index("step 0:") < text.index("[tile q=0 s=0")


def test_offline_unsupported_abstains_with_tile_and_no_prompt():
    system = _make_fake_system()
    out = io.StringIO()
    prompted = False

    def fail_input(_msg: str) -> str:
        nonlocal prompted
        prompted = True
        return "should-not-happen"

    res = ae.run_ask_example(
        system,
        "Albanian",
        "Algiers",
        connected_ctx=None,
        input_fn=fail_input,
        out=out,
        plain=True,
    )
    assert res["answer"] is None
    assert not prompted
    assert not res["callback_asked"]
    assert res["n_tiles"] == 2
    assert "result: unknown" in out.getvalue()


def test_connected_retry_flushes_question_before_input_and_tiles_after_result():
    system = _make_fake_system()
    ctx = _make_connected_ctx()
    out = io.StringIO()
    seen_before_prompt: list[str] = []

    def input_fn(_msg: str) -> str:
        seen_before_prompt.append(out.getvalue())
        return "Luanda"

    res = ae.run_ask_example(
        system,
        "Albanian",
        "Algiers",
        connected_ctx=ctx,
        input_fn=input_fn,
        out=out,
        plain=True,
    )
    assert len(seen_before_prompt) == 1
    assert "source exists" in seen_before_prompt[0] and "[tile" not in seen_before_prompt[0]
    assert res["callback_asked"] is True
    assert res["callback_exemplar"] == "Luanda"
    assert res["declined"] is False
    assert res["answer"] == "Tirana"
    assert res["n_tiles"] == 6
    assert len(set(res["tile_keys"])) == 6


def test_connected_eof_and_blank_decline_no_retry():
    system = _make_fake_system()
    ctx = _make_connected_ctx()

    out_eof = io.StringIO()

    def eof_input(_msg: str) -> str:
        raise EOFError

    res_eof = ae.run_ask_example(
        system,
        "Albanian",
        "Algiers",
        connected_ctx=ctx,
        input_fn=eof_input,
        out=out_eof,
        plain=True,
    )
    assert res_eof["callback_asked"] is True
    assert res_eof["declined"] is True
    assert res_eof["answer"] is None
    assert res_eof["n_tiles"] == 5

    out_blank = io.StringIO()
    res_blank = ae.run_ask_example(
        system,
        "Albanian",
        "Algiers",
        connected_ctx=ctx,
        input_fn=lambda _msg: "   ",
        out=out_blank,
        plain=True,
    )
    assert res_blank["callback_asked"] is True
    assert res_blank["declined"] is True
    assert res_blank["answer"] is None
    assert res_blank["n_tiles"] == 5


def test_ansi_color_and_sanitize_control_codes():
    system = _make_fake_system()
    out = io.StringIO()
    res = ae.run_ask_example(
        system,
        "France",
        "Paris",
        out=out,
        plain=False,
    )
    text = out.getvalue()
    assert res["answer"] == "Paris"
    assert "\x1b[38;2;" in text
    assert "\x1b[0m" in text
    assert ae.sanitize_text("ok\x1b[31mred\x07\n") == "okred"


def test_mixed_pairs_use_only_lookup_for_external_name():
    def no_prompt(_):
        raise AssertionError("Unexpected clarification")

    for source, exemplar, expected, tiles in [
        ("Albanian", "French", "Tirana", 2),
        ("France", "Luanda", "French", 2),
        ("France", "Unknown", None, 1),
    ]:
        result = ae.run_ask_example(
            _make_fake_system(), source, exemplar, connected_ctx=_make_connected_ctx(),
            input_fn=no_prompt, plain=True, out=io.StringIO(),
        )
        assert result["answer"] == expected
        assert result["n_tiles"] == tiles + 1  # terminal result
