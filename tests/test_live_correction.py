"""CPU-only mock tests for demos.live_correction (J749-live-correction)."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from demos import live_correction


def _make_input_dir(tmp_path: Path) -> Path:
    inp = tmp_path / "inputs"
    inp.mkdir()
    for name in live_correction.REQUIRED_INPUT_FILES:
        (inp / name).write_bytes(b"stub")
    return inp


def _make_fake_deps(result: dict) -> tuple[MagicMock, MagicMock, MagicMock]:
    gc = MagicMock()
    gc.load_gate.return_value = np.zeros((65,), dtype=np.float32)
    gc.run_correction_demo.return_value = result
    gc.render_html.return_value = "<!DOCTYPE html><html><body>replay</body></html>"

    def _write_html(path: Path | str, text: str) -> None:
        p = Path(path)
        if p.exists():
            raise FileExistsError(f"Output file already exists: {p}")
        p.write_text(text, encoding="utf-8")

    gc.write_html.side_effect = _write_html

    vb = MagicMock()
    vb.load_bundle.return_value = {"base": True}

    dm = MagicMock()
    dm.augment.return_value = {"dual": True}
    return gc, vb, dm


def test_cli_wiring_and_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    inp = _make_input_dir(tmp_path)
    out = tmp_path / "replay.html"
    fake_result = {
        "policy_name": live_correction.POLICY_NAME,
        "mode": "clean",
        "dual": True,
        "clips": [
            {
                "steps": [{"action_label": "wait"}, {"action_label": "answer_goal_1"}],
                "success": True, "unsupported_answer": False,
                "terminated_by": "ANSWER",
                "reads": 2,
            }
        ],
    }
    gc, vb, dm = _make_fake_deps(fake_result)
    monkeypatch.setattr(live_correction, "_get_goal_correction", lambda: gc)
    monkeypatch.setattr(live_correction, "_get_visible_bridge", lambda: vb)
    monkeypatch.setattr(live_correction, "_get_dual_memory", lambda: dm)

    rc = live_correction.main(
        [
            str(inp),
            str(out),
            "--seed", "11",
            "--order", "0",
            "--delay", "1",
            "--initial", "0",
            "--condition", "pulse_revise",
            "--mode", "clean",
        ]
    )
    assert rc == 0
    assert out.exists()

    vb.load_bundle.assert_called_once_with(
        inp / "base",
        inp / "pred",
        inp / "read",
        inp / "compact",
        inp / "trained",
        "rotated_2902",
    )
    gc.load_gate.assert_called_once_with(inp / "gate.npz")
    dm.augment.assert_called_once_with({"base": True}, gc.load_gate.return_value)
    gc.run_correction_demo.assert_called_once_with(
        {"dual": True},
        policy_name="rotated_2902",
        seed=11,
        delays=(1,),
        order=0,
        initial_goals=(0,),
        conditions=(("pulse_revise", "pulse", "revise"),),
        controls=("dual",),
        mode="clean",
        dual=True,
    )
    gc.render_html.assert_called_once_with(fake_result)
    gc.write_html.assert_called_once()

    captured = capsys.readouterr().out
    assert "authored routing" in captured
    assert "no promotion" in captured
    assert "passed evidence checks · 2 reads" in captured


def test_refuses_existing_out(tmp_path: Path) -> None:
    inp = _make_input_dir(tmp_path)
    out = tmp_path / "existing.html"
    out.write_text("old", encoding="utf-8")

    with pytest.raises(FileExistsError):
        live_correction.main([str(inp), str(out)])


def test_missing_input_files_raises(tmp_path: Path) -> None:
    inp = tmp_path / "incomplete"
    inp.mkdir()
    (inp / "base").write_bytes(b"stub")
    out = tmp_path / "out.html"

    with pytest.raises(FileNotFoundError, match="Missing required input files"):
        live_correction.main([str(inp), str(out)])


def test_flags_unsupported_answer() -> None:
    buf = io.StringIO()
    result = {
        "policy_name": "rotated_2902",
        "mode": "clean",
        "clips": [
            {
                "steps": [{"action_label": "wait"}],
                "success": False, "unsupported_answer": True,
                "terminated_by": "ANSWER",
                "reads": 0,
            }
        ],
    }
    live_correction.print_rollout_summary(result, stream=buf)
    text = buf.getvalue()
    assert "unsupported answer" in text
    assert "0 reads" in text
