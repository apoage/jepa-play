"""Unit tests for experiments.distill_run using mocked siblings and synthetic arrays."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import distill_run


def _make_raw_dataset(n_rows: int = 8) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "x": rng.normal(size=(n_rows, 4, 32)).astype(np.float32),
        "mask": np.ones((n_rows, 4), dtype=bool),
        "future": rng.normal(size=(n_rows, 2, 32)).astype(np.float32),
        "goals": rng.normal(size=(n_rows, 2, 32)).astype(np.float32),
        "labels": rng.integers(0, 2, size=(n_rows, 2)).astype(np.int32),
        "seed": np.arange(n_rows, dtype=np.int32),
        "delay": np.ones((n_rows,), dtype=np.int32),
        "layout": np.zeros((n_rows,), dtype=np.int32),
        "order": np.zeros((n_rows,), dtype=np.int32),
    }


def _make_scores_payload(
    *,
    gate_passed: bool,
    match_per_cell: dict[str, int],
    choice_per_cell: dict[str, int],
    total_per_cell: int = 32,
) -> dict:
    arms = {"jepa": {}}
    for seed in distill_run.MODEL_SEEDS:
        s_key = str(seed)
        cells = {}
        for delay in distill_run.TEST_DELAYS:
            for layout in distill_run.TEST_LAYOUTS:
                cells[f"d{delay}_l{layout}"] = {
                    "total_groups": total_per_cell,
                    "match_groups": match_per_cell[s_key],
                    "choice_groups": choice_per_cell[s_key],
                }
        arms["jepa"][s_key] = cells
    return {"gate_passed": gate_passed, "arms": arms, "config": {
        "arms": ["jepa"], "model_seeds": [11, 12, 13],
        "test_seeds": [654000, 654031], "delays": [1, 3],
        "layouts": [0, 1], "precision": "float32_highest",
    }}


def _write_scores(root: Path, name: str, payload: dict) -> None:
    d = root / name / "eval"
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores.json").write_text(json.dumps(payload), encoding="utf-8")


def test_run_fit_aligned_and_shuffled_and_no_overwrite(tmp_path: Path) -> None:
    grid = tmp_path / "grid"
    root = tmp_path / "out"

    n_rows = 8
    raw = _make_raw_dataset(n_rows)
    teacher_base = np.arange(n_rows * 2 * 32, dtype=np.float32).reshape(n_rows, 2, 32)
    expected_shuffled = np.asarray(
        jax.random.permutation(
            jax.random.PRNGKey(distill_run.SHUFFLE_KEY_SEED),
            jnp.asarray(teacher_base),
            axis=0,
        )
    )

    loaded_paths: list[Path] = []
    fit_calls: list[dict] = []
    sentinel_model = object()

    mock_world = SimpleNamespace(build=lambda seeds, delays, layouts: raw)
    mock_signal = SimpleNamespace(
        make_model=lambda: sentinel_model,
        teacher_predictions=lambda params, data: teacher_base,
    )
    mock_eval = SimpleNamespace(
        load_checkpoint=lambda path: (loaded_paths.append(Path(path)) or {"w": np.ones((2,), np.float32)}, {"w": np.ones((2,), np.float32)})
    )

    def fake_fit_single(**kwargs):
        fit_calls.append(kwargs)
        return {
            "params": {"w": jnp.ones((2,), dtype=jnp.float32)},
            "target": {"w": jnp.ones((2,), dtype=jnp.float32)},
            "losses": {"0": 1.0, "1500": 0.5},
            "finite": True,
            "param_count": 2,
            "target_param_count": 2,
            "n_train": n_rows,
        }

    mock_fit = SimpleNamespace(
        FIXED_SUBSET_SIZE=4,
        DEFAULT_STEPS=1500,
        DEFAULT_BATCH_SIZE=128,
        DEFAULT_LR=0.001,
        DEFAULT_EMA_DECAY=0.99,
        DEFAULT_REPORT_STEPS=(0, 100, 500, 1500),
        fit_single=fake_fit_single,
    )

    distill_run.run_fit(
        grid,
        root,
        distill_signal=mock_signal,
        mixed_world=mock_world,
        predictive_fit=mock_fit,
        predictive_eval=mock_eval,
    )

    assert len(loaded_paths) == 3
    for seed, lp in zip(distill_run.MODEL_SEEDS, loaded_paths, strict=True):
        assert lp == grid / "w256_n128" / "fit" / "jepa" / f"{seed}.npz"

    assert len(fit_calls) == 6
    for i, seed in enumerate(distill_run.MODEL_SEEDS):
        aligned_call = fit_calls[2 * i]
        shuffled_call = fit_calls[2 * i + 1]
        assert aligned_call["arm"] == "jepa"
        assert aligned_call["width"] == 38
        assert aligned_call["seed"] == seed
        assert aligned_call["predictive"] is sentinel_model
        assert "teacher" in aligned_call["data"]
        assert "teacher" in aligned_call["subset"]
        assert aligned_call["subset"]["teacher"].shape == (4, 2, 32)
        np.testing.assert_array_equal(np.asarray(aligned_call["data"]["teacher"]), teacher_base)
        np.testing.assert_array_equal(np.asarray(shuffled_call["data"]["teacher"]), expected_shuffled)
        # Checkpoint files exist
        assert (root / "aligned" / "fit" / "jepa" / f"{seed}.npz").exists()
        assert (root / "shuffled" / "fit" / "jepa" / f"{seed}.npz").exists()

    assert (root / "aligned" / "fit" / "metrics.json").exists()
    assert (root / "shuffled" / "fit" / "metrics.json").exists()

    with pytest.raises(FileExistsError):
        distill_run.run_fit(
            grid,
            root,
            distill_signal=mock_signal,
            mixed_world=mock_world,
            predictive_fit=mock_fit,
            predictive_eval=mock_eval,
        )


def test_run_eval_calls_evaluate_fit_and_writes_decision(tmp_path: Path) -> None:
    grid = tmp_path / "grid"
    root = tmp_path / "out"
    calls: list[tuple[Path, Path, dict]] = []
    mock_world = object()

    def fake_evaluate_fit(fit_dir: Path, out_dir: Path, **kwargs):
        calls.append((fit_dir, out_dir, kwargs))
        name = out_dir.parent.name
        if name == "teacher":
            payload = _make_scores_payload(
                gate_passed=True,
                match_per_cell={"11": 32, "12": 32, "13": 32},
                choice_per_cell={"11": 32, "12": 32, "13": 32},
            )
        elif name == "aligned":
            payload = _make_scores_payload(
                gate_passed=True,
                match_per_cell={"11": 30, "12": 30, "13": 30},
                choice_per_cell={"11": 30, "12": 30, "13": 30},
            )
        elif name == "shuffled":
            payload = _make_scores_payload(
                gate_passed=True,
                match_per_cell={"11": 27, "12": 27, "13": 27},
                choice_per_cell={"11": 27, "12": 27, "13": 27},
            )
        else:
            payload = _make_scores_payload(
                gate_passed=True,
                match_per_cell={"11": 28, "12": 28, "13": 28},
                choice_per_cell={"11": 28, "12": 28, "13": 28},
            )
        _write_scores(root, name, payload)
        return payload

    mock_eval = SimpleNamespace(evaluate_fit=fake_evaluate_fit)
    decision = distill_run.run_eval(grid, root, mixed_world=mock_world, predictive_eval=mock_eval)

    assert len(calls) == 4
    expected_fits = {
        "aligned": root / "aligned" / "fit",
        "shuffled": root / "shuffled" / "fit",
        "plain": grid / "w38_n32" / "fit",
        "teacher": grid / "w256_n128" / "fit",
    }
    for fit_dir, out_dir, kwargs in calls:
        name = out_dir.parent.name
        assert fit_dir == expected_fits[name]
        assert kwargs["arms"] == ("jepa",)
        assert kwargs["world"] is mock_world
        assert tuple(kwargs["test_seeds"]) == distill_run.TEST_SEEDS

    assert (root / "decision.json").exists()
    assert decision["gate_passed"] is True
    assert decision["baseline_saturated"] is False
    for s_key in ("11", "12", "13"):
        assert decision["per_seed"][s_key]["choice_gain_vs_plain"] == 8
        assert decision["per_seed"][s_key]["choice_gain_vs_shuffled"] == 12
        assert decision["per_seed"][s_key]["match_diff_vs_plain"] == 8


def test_score_gate_rejects_failures(tmp_path: Path) -> None:
    root = tmp_path / "case_gain"
    _write_scores(root, "teacher", _make_scores_payload(gate_passed=True, match_per_cell={"11": 32, "12": 32, "13": 32}, choice_per_cell={"11": 32, "12": 32, "13": 32}))
    _write_scores(root, "aligned", _make_scores_payload(gate_passed=True, match_per_cell={"11": 29, "12": 29, "13": 29}, choice_per_cell={"11": 29, "12": 29, "13": 29}))
    _write_scores(root, "shuffled", _make_scores_payload(gate_passed=True, match_per_cell={"11": 27, "12": 27, "13": 27}, choice_per_cell={"11": 27, "12": 27, "13": 27}))
    _write_scores(root, "plain", _make_scores_payload(gate_passed=True, match_per_cell={"11": 30, "12": 30, "13": 30}, choice_per_cell={"11": 28, "12": 28, "13": 28}))
    res = distill_run.score(root)
    assert res["gate_passed"] is False
    assert any("gain vs plain" in f for f in res["failures"])
    assert any("match regression" in f for f in res["failures"])

    root_sat = tmp_path / "case_sat"
    _write_scores(root_sat, "teacher", _make_scores_payload(gate_passed=True, match_per_cell={"11": 32, "12": 32, "13": 32}, choice_per_cell={"11": 32, "12": 32, "13": 32}))
    _write_scores(root_sat, "aligned", _make_scores_payload(gate_passed=True, match_per_cell={"11": 32, "12": 32, "13": 32}, choice_per_cell={"11": 32, "12": 32, "13": 32}))
    _write_scores(root_sat, "shuffled", _make_scores_payload(gate_passed=True, match_per_cell={"11": 32, "12": 32, "13": 32}, choice_per_cell={"11": 32, "12": 32, "13": 32}))
    _write_scores(root_sat, "plain", _make_scores_payload(gate_passed=True, match_per_cell={"11": 32, "12": 32, "13": 32}, choice_per_cell={"11": 32, "12": 32, "13": 32}))
    res_sat = distill_run.score(root_sat)
    assert res_sat["gate_passed"] is False
    assert res_sat["baseline_saturated"] is True


def test_build_parser() -> None:
    args = distill_run.build_parser().parse_args(["--grid", "/g", "--root", "/r", "--stage", "fit"])
    assert args.grid == Path("/g")
    assert args.root == Path("/r")
    assert args.stage == "fit"


def test_reject_foreign_reports(tmp_path):
    import pytest
    counts = dict.fromkeys(("11", "12", "13"), 32)
    for name in ("teacher", "aligned", "plain", "shuffled"):
        payload = _make_scores_payload(gate_passed=True, match_per_cell=counts, choice_per_cell=counts)
        _write_scores(tmp_path, name, payload)
    cells = payload["arms"]["jepa"]["11"]
    for field, key, value in [(cells["d1_l0"], "choice_groups", 33),
                              (cells["d1_l0"], "match_groups", 0.5),
                              (payload["config"], "test_seeds", [0, 31]),
                              (cells, "foreign", {})]:
        old = field.get(key)
        field[key] = value
        _write_scores(tmp_path, "shuffled", payload)
        with pytest.raises(ValueError):
            distill_run.score(tmp_path)
        field[key] = old
