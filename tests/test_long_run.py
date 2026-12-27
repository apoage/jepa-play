"""Unit tests for experiments.long_run (J659)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from experiments import long_run, predictive_eval


def test_run_grid_forwarding_and_lazy_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grid = tmp_path / "j649"
    root = tmp_path / "out"

    fake_mixed = types.ModuleType("experiments.mixed_world")
    fake_long = types.ModuleType("experiments.long_world")
    monkeypatch.setitem(sys.modules, "experiments.mixed_world", fake_mixed)
    monkeypatch.setitem(sys.modules, "experiments.long_world", fake_long)

    calls: list[dict] = []

    def fake_evaluate_fit(fit_dir: Path, out_dir: Path, **kwargs) -> dict:
        calls.append({"fit_dir": fit_dir, "out_dir": out_dir, **kwargs})
        return {"gate_passed": True}

    monkeypatch.setattr(predictive_eval, "evaluate_fit", fake_evaluate_fit)

    res = long_run.run_grid(grid, root)

    assert len(calls) == 6
    expected_pairs = [
        (38, "base", fake_mixed),
        (38, "extended", fake_long),
        (112, "base", fake_mixed),
        (112, "extended", fake_long),
        (256, "base", fake_mixed),
        (256, "extended", fake_long),
    ]
    for call, (width, cond, world) in zip(calls, expected_pairs, strict=True):
        assert call["fit_dir"] == grid / f"w{width}_n128" / "fit"
        assert call["out_dir"] == root / f"w{width}" / cond
        assert call["arms"] == ("jepa", "supervised")
        assert call["model_seeds"] == (11, 12, 13)
        assert call["test_seeds"] == tuple(range(658000, 658032))
        assert call["delays"] == (1, 3)
        assert call["layouts"] == (0, 1)
        assert call["world"] is world

    assert set(res.keys()) == {"w38", "w112", "w256"}
    for width_key in ("w38", "w112", "w256"):
        assert set(res[width_key].keys()) == {"base", "extended"}


def test_run_grid_rejects_existing_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grid = tmp_path / "j649"
    root = tmp_path / "existing"
    root.mkdir()

    def fail_evaluate_fit(*args, **kwargs):
        raise AssertionError("evaluate_fit should not be called when root exists")

    monkeypatch.setattr(predictive_eval, "evaluate_fit", fail_evaluate_fit)

    with pytest.raises(FileExistsError):
        long_run.run_grid(grid, root)


def test_main_cli_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    grid = tmp_path / "j649"
    root = tmp_path / "out"
    seen: list[tuple[Path, Path]] = []

    def fake_run_grid(g: Path, r: Path):
        seen.append((g, r))
        return {}

    monkeypatch.setattr(long_run, "run_grid", fake_run_grid)

    rc = long_run.main(["--grid", str(grid), "--root", str(root)])
    assert rc == 0
    assert seen == [(grid, root)]
