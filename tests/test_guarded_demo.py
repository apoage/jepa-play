"""Tests for J155 guarded demo (no .data required)."""
from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import guarded_demo as gd
from experiments import live_role_guard as lrg


def test_offline_delegates_to_menu_demo_without_connected_ctx() -> None:
    captured: dict = {}

    def fake_run_menu_demo(system, source_name, exemplar_name, **kwargs):
        captured["system"] = system
        captured["source"] = source_name
        captured["exemplar"] = exemplar_name
        captured["kwargs"] = kwargs
        return {"mode": "offline", "answer": "French"}

    sentinel_system = object()
    with patch("experiments.menu_demo.run_menu_demo", fake_run_menu_demo):
        res = gd.run_guarded_demo(
            sentinel_system,
            "Paris",
            "German",
            connected_bundle=None,
            plain=True,
        )

    assert res["answer"] == "French"
    assert captured["system"] is sentinel_system
    assert captured["source"] == "Paris"
    assert captured["exemplar"] == "German"
    assert captured["kwargs"]["connected_ctx"] is None
    assert captured["kwargs"]["plain"] is True


def test_connected_wires_live_role_guard_with_no_reply() -> None:
    captured: dict = {}

    def fake_live_role_guard(system, source_name, exemplar_name, connected_ctx, **kwargs):
        captured["system"] = system
        captured["source"] = source_name
        captured["exemplar"] = exemplar_name
        captured["ctx"] = connected_ctx
        captured["kwargs"] = kwargs
        return {
            "answer": "Afghan",
            "vetoed": False,
            "callback_asked": False,
            "seg_ids": [[0, 0], [0, 1]],
            "seg_texts": ["step 0", "step 1"],
            "tile_keys": [[0, 0], [0, 1]],
        }

    sentinel_system = object()
    fake_ctx = {"missing_code": np.zeros(8, dtype=np.float32)}
    fake_presence = frozenset({(1, "kabul")})
    fake_veto = frozenset({"tirana"})
    bundle = {
        "ctx": fake_ctx,
        "presence_keys": fake_presence,
        "vetoed_dest_keys": fake_veto,
    }

    def failing_input(_prompt: str) -> str:
        raise AssertionError("connected mode must never call caller input_fn")

    with patch("experiments.live_role_guard.run_live_role_guarded_demo", fake_live_role_guard):
        res = gd.run_guarded_demo(
            sentinel_system,
            "Kabul",
            "Albanian",
            connected_bundle=bundle,
            input_fn=failing_input,
            plain=True,
        )

    assert res["answer"] == "Afghan"
    assert captured["system"] is sentinel_system
    assert captured["ctx"] is fake_ctx
    assert captured["kwargs"]["presence_keys"] is fake_presence
    assert captured["kwargs"]["vetoed_dest_keys"] is fake_veto
    assert captured["kwargs"]["input_fn"]("any prompt") == ""


def test_connected_veto_abstains_text_before_visual_tile() -> None:
    events: list[str] = []

    class TrackingOut(io.StringIO):
        def flush(self) -> None:
            events.append("flush")
            super().flush()

    out = TrackingOut()

    def spy_render(code: np.ndarray) -> np.ndarray:
        assert "abstained: unverified goal role for Tirana" in out.getvalue()
        events.append("render")
        return np.zeros((16, 16, 3), dtype=np.uint8)

    bundle = {
        "ctx": {"missing_code": np.zeros(8, dtype=np.float32)},
        "presence_keys": frozenset(),
        "vetoed_dest_keys": frozenset({"tirana"}),
    }

    res = gd.run_guarded_demo(
        system=None,
        source_name="Afghanistan",
        exemplar_name="Tirana",
        connected_bundle=bundle,
        plain=True,
        render_fn=spy_render,
        out=out,
    )

    assert res["answer"] is None
    assert res["vetoed"] is True
    assert res["final_reason"] == lrg.VETO_REASON
    assert res["callback_asked"] is False
    assert res["seg_ids"] == [[0, 0]]
    assert res["tile_keys"] == [[0, 0]]
    assert events == ["flush", "render", "flush"]
    assert out.getvalue().count("[tile q=0 s=0") == 1


def test_main_offline_does_not_call_load_guarded_context() -> None:
    with (
        patch("experiments.guarded_demo.load_offline_system", return_value=object()) as mock_off,
        patch("experiments.guarded_demo.load_guarded_context") as mock_conn,
        patch("experiments.guarded_demo.run_guarded_demo", return_value={"answer": None}) as mock_run,
    ):
        rc = gd.main(["Paris", "German", "--plain", "--data-root", "fake-data"])

    assert rc == 0
    mock_off.assert_called_once_with(Path("fake-data"))
    mock_conn.assert_not_called()
    assert mock_run.call_args.kwargs["connected_bundle"] is None
    assert mock_run.call_args.kwargs["plain"] is True


def test_main_connected_calls_load_guarded_context() -> None:
    fake_bundle = {
        "ctx": {"missing_code": np.zeros(8, dtype=np.float32)},
        "presence_keys": frozenset(),
        "vetoed_dest_keys": frozenset(),
    }
    with (
        patch("experiments.guarded_demo.load_offline_system") as mock_off,
        patch(
            "experiments.guarded_demo.load_guarded_context",
            return_value=(object(), fake_bundle),
        ) as mock_conn,
        patch("experiments.guarded_demo.run_guarded_demo", return_value={"answer": "Afghan"}) as mock_run,
    ):
        rc = gd.main(["Kabul", "Albanian", "--connected", "--plain", "--data-root", "fake-data"])

    assert rc == 0
    mock_off.assert_not_called()
    mock_conn.assert_called_once_with(Path("fake-data"))
    assert mock_run.call_args.kwargs["connected_bundle"] is fake_bundle
    assert mock_run.call_args.kwargs["plain"] is True
