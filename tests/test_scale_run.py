"""Unit tests for experiments.scale_run (J649) using mocks only."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import jax
import pytest

from experiments import scale_run


def test_cell_dir_and_config_validation() -> None:
    assert scale_run.cell_dir("/tmp/out", 38, 32) == Path("/tmp/out/w38_n32")
    assert scale_run.cell_dir("/tmp/out", 256, 128) == Path("/tmp/out/w256_n128")

    assert scale_run.validate_config(38, 32, "fit") == (649000, 649031)
    assert scale_run.validate_config(112, 128, "eval") == (649000, 649127)
    assert scale_run.TEST_SEEDS == tuple(range(650000, 650032))

    # Disjoint train/test grids for all supported budgets.
    for worlds in scale_run.WORLDS:
        start, end = scale_run.validate_config(112, worlds, "fit")
        assert set(range(start, end + 1)).isdisjoint(set(scale_run.TEST_SEEDS))

    with pytest.raises(ValueError, match="width"):
        scale_run.validate_config(64, 32, "fit")
    with pytest.raises(ValueError, match="worlds"):
        scale_run.validate_config(112, 64, "fit")
    with pytest.raises(ValueError, match="stage"):
        scale_run.validate_config(112, 32, "score")


def test_fit_forwarding_and_precision(tmp_path: Path) -> None:
    mock_world = SimpleNamespace(name="mixed_world")
    mock_fit = SimpleNamespace(run_fit=MagicMock(return_value={"loss": 1.25}))

    res = scale_run.run_cell(
        tmp_path,
        width=256,
        worlds=128,
        stage="fit",
        predictive_fit=mock_fit,
        world=mock_world,
    )
    assert res == {"loss": 1.25}
    assert jax.config.jax_default_matmul_precision == "highest"

    mock_fit.run_fit.assert_called_once_with(
        tmp_path / "w256_n128" / "fit",
        width=256,
        seeds=(11, 12, 13),
        arms=("jepa", "supervised"),
        steps=1500,
        batch_size=128,
        lr=0.001,
        train_seed_start=649000,
        train_seed_end=649127,
        world=mock_world,
    )


def test_eval_forwarding_and_precision(tmp_path: Path) -> None:
    mock_world = SimpleNamespace(name="mixed_world")
    mock_eval = SimpleNamespace(evaluate_fit=MagicMock(return_value={"gate_passed": True}))

    res = scale_run.run_cell(
        tmp_path,
        width=38,
        worlds=32,
        stage="eval",
        predictive_eval=mock_eval,
        world=mock_world,
    )
    assert res == {"gate_passed": True}
    assert jax.config.jax_default_matmul_precision == "highest"

    mock_eval.evaluate_fit.assert_called_once_with(
        tmp_path / "w38_n32" / "fit",
        tmp_path / "w38_n32" / "eval",
        arms=("jepa", "supervised"),
        model_seeds=(11, 12, 13),
        test_seeds=tuple(range(650000, 650032)),
        world=mock_world,
    )


def test_refuses_overwrite(tmp_path: Path) -> None:
    fit_dir = tmp_path / "w112_n32" / "fit"
    eval_dir = tmp_path / "w112_n32" / "eval"
    fit_dir.mkdir(parents=True)
    eval_dir.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="fit directory"):
        scale_run.run_cell(
            tmp_path,
            width=112,
            worlds=32,
            stage="fit",
            predictive_fit=SimpleNamespace(run_fit=MagicMock()),
            world=SimpleNamespace(),
        )
    with pytest.raises(FileExistsError, match="eval directory"):
        scale_run.run_cell(
            tmp_path,
            width=112,
            worlds=32,
            stage="eval",
            predictive_eval=SimpleNamespace(evaluate_fit=MagicMock()),
            world=SimpleNamespace(),
        )


def test_rejects_non_finite_metrics(tmp_path: Path) -> None:
    mock_fit = SimpleNamespace(run_fit=MagicMock(return_value={"loss": float("nan")}))
    with pytest.raises(FloatingPointError, match="Non-finite"):
        scale_run.run_cell(
            tmp_path,
            width=38,
            worlds=32,
            stage="fit",
            predictive_fit=mock_fit,
            world=SimpleNamespace(),
        )


def test_main_cli_parses_and_dispatches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_run_cell(root, *, width, worlds, stage):
        captured.update(root=root, width=width, worlds=worlds, stage=stage)
        return {}

    monkeypatch.setattr(scale_run, "run_cell", fake_run_cell)
    rc = scale_run.main(
        ["--root", str(tmp_path), "--width", "112", "--worlds", "32", "--stage", "eval"]
    )
    assert rc == 0
    assert captured == {
        "root": str(tmp_path),
        "width": 112,
        "worlds": 32,
        "stage": "eval",
    }
