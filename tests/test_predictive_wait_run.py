"""Unit tests for experiments.predictive_wait_run (J664)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import predictive_wait_run


def _make_fake_scale_run(calls: list[dict]):
    def cell_dir(root: str | Path, width: int, worlds: int) -> Path:
        return Path(root) / f"w{width}_n{worlds}"

    def run_cell(root, *, width, worlds, stage, world=None):
        calls.append(
            {
                "root": Path(root),
                "width": width,
                "worlds": worlds,
                "stage": stage,
                "world": world,
            }
        )
        fit_dir = cell_dir(root, width, worlds) / "fit"
        fit_dir.mkdir(parents=True, exist_ok=True)
        return {"ok": True}

    return SimpleNamespace(cell_dir=cell_dir, run_cell=run_cell)


def _make_fake_wait_world(calls: list[str]):
    def make_world(condition: str):
        calls.append(condition)
        return {"condition": condition}

    return SimpleNamespace(make_world=make_world)


def _make_fake_predictive_eval(calls: list[dict]):
    def evaluate_fit(fit_dir, out_dir, *, arms, model_seeds, test_seeds, world):
        calls.append(
            {
                "fit_dir": Path(fit_dir),
                "out_dir": Path(out_dir),
                "arms": arms,
                "model_seeds": model_seeds,
                "test_seeds": test_seeds,
                "world": world,
            }
        )
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return {"gate_passed": True}

    return SimpleNamespace(evaluate_fit=evaluate_fit)


def test_fit_calls_scale_run_with_train_world(tmp_path: Path):
    scale_calls: list[dict] = []
    world_calls: list[str] = []
    root = tmp_path / "new"
    grid = tmp_path / "j649"

    res = predictive_wait_run.run_wait(
        root,
        grid,
        stage="fit",
        scale_run=_make_fake_scale_run(scale_calls),
        wait_world=_make_fake_wait_world(world_calls),
    )

    assert res == {"ok": True}
    assert world_calls == ["train"]
    assert len(scale_calls) == 1
    assert scale_calls[0] == {
        "root": root / "augmented",
        "width": 38,
        "worlds": 128,
        "stage": "fit",
        "world": {"condition": "train"},
    }


def test_fit_rejects_overwrite(tmp_path: Path):
    root = tmp_path / "new"
    grid = tmp_path / "j649"
    existing = root / "augmented" / "w38_n128" / "fit"
    existing.mkdir(parents=True)

    with pytest.raises(FileExistsError):
        predictive_wait_run.run_wait(
            root,
            grid,
            stage="fit",
            scale_run=_make_fake_scale_run([]),
            wait_world=_make_fake_wait_world([]),
        )


def test_eval_runs_both_sources_and_all_conditions(tmp_path: Path):
    eval_calls: list[dict] = []
    world_calls: list[str] = []
    root = tmp_path / "new"
    grid = tmp_path / "j649"

    res = predictive_wait_run.run_wait(
        root,
        grid,
        stage="eval",
        scale_run=_make_fake_scale_run([]),
        wait_world=_make_fake_wait_world(world_calls),
        predictive_eval=_make_fake_predictive_eval(eval_calls),
    )

    assert set(res.keys()) == {"augmented", "original"}
    assert world_calls == ["base", "repeat", "varied", "base", "repeat", "varied"]
    assert len(eval_calls) == 6

    expected_seeds = tuple(range(664000, 664032))
    expected_pairs = [
        ("augmented", root / "augmented" / "w38_n128" / "fit"),
        ("original", grid / "w38_n128" / "fit"),
    ]
    idx = 0
    for source, fit_dir in expected_pairs:
        for cond in ("base", "repeat", "varied"):
            call = eval_calls[idx]
            assert call["fit_dir"] == fit_dir
            assert call["out_dir"] == root / source / cond
            assert call["arms"] == ("jepa", "supervised")
            assert call["model_seeds"] == (11, 12, 13)
            assert call["test_seeds"] == expected_seeds
            assert call["world"] == {"condition": cond}
            idx += 1


def test_eval_rejects_overwrite(tmp_path: Path):
    root = tmp_path / "new"
    grid = tmp_path / "j649"
    (root / "original" / "varied").mkdir(parents=True)

    with pytest.raises(FileExistsError):
        predictive_wait_run.run_wait(
            root,
            grid,
            stage="eval",
            scale_run=_make_fake_scale_run([]),
            wait_world=_make_fake_wait_world([]),
            predictive_eval=_make_fake_predictive_eval([]),
        )


def test_lazy_import_mocked_via_monkeypatch(tmp_path: Path, monkeypatch):
    scale_calls: list[dict] = []
    world_calls: list[str] = []
    eval_calls: list[dict] = []
    modules = {
        "experiments.scale_run": _make_fake_scale_run(scale_calls),
        "experiments.wait_world": _make_fake_wait_world(world_calls),
        "experiments.predictive_eval": _make_fake_predictive_eval(eval_calls),
    }
    monkeypatch.setattr(
        predictive_wait_run.importlib,
        "import_module",
        lambda name: modules[name],
    )

    root = tmp_path / "cli_root"
    grid = tmp_path / "cli_grid"
    assert predictive_wait_run.main(["--root", str(root), "--grid", str(grid), "--stage", "fit"]) == 0
    assert predictive_wait_run.main(["--root", str(root), "--grid", str(grid), "--stage", "eval"]) == 0
    assert len(scale_calls) == 1
    assert len(eval_calls) == 6
    assert world_calls == ["train", "base", "repeat", "varied", "base", "repeat", "varied"]


def test_validate_config_rejects_bad_stage():
    with pytest.raises(ValueError):
        predictive_wait_run.validate_config("score")
