"""Unit tests for experiments.scale_score (mocks only, no training)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from experiments import scale_score


def _make_cell_metrics(match: int = 31, choice: int = 31, sup_g: int = 30, sup_acc: float = 0.95) -> dict:
    return {
        "total_groups": 32,
        "match_groups": match,
        "choice_groups": choice,
        "mean_match_groups": 0,
        "mean_choice_groups": 0,
        "rev_match_groups": 0,
        "rev_choice_groups": 0,
        "supervised_groups": sup_g,
        "supervised_item_acc": sup_acc,
        "target_eff_rank": 12.0,
        "pred_eff_rank": 12.0,
        "target_mean_std": 0.5,
        "pred_mean_std": 0.5,
    }


def _write_cell(
    root: Path,
    width: int,
    budget: int,
    *,
    jepa_match: int = 31,
    sup_match: int = 31,
    batch_hash_prefix: str = "bh",
    override_fit_cfg: dict | None = None,
    override_eval_cfg: dict | None = None,
) -> None:
    cell = root / f"w{width}_n{budget}"
    (cell / "fit").mkdir(parents=True, exist_ok=True)
    (cell / "eval").mkdir(parents=True, exist_ok=True)

    b_hashes = {str(s): f"{batch_hash_prefix}_n{budget}_s{s}" for s in (11, 12, 13)}
    fit_cfg = {
        "width": width,
        "seeds": [11, 12, 13],
        "arms": ["jepa", "supervised"],
        "steps": 1500,
        "batch_size": 128,
        "lr": 0.001,
        "precision": "highest",
        "train_seed_start": 649000,
        "train_seed_end": 649000 + budget - 1,
        "train_delays": [1, 2],
        "train_layouts": [0],
    }
    if override_fit_cfg:
        fit_cfg.update(override_fit_cfg)

    runs = {}
    for arm in ("jepa", "supervised"):
        runs[arm] = {}
        for s in (11, 12, 13):
            runs[arm][str(s)] = {
                "seed": s,
                "width": width,
                "losses": {"0": 1.0, "1500": 0.2},
                "finite": True,
                "batch_hash": b_hashes[str(s)],
                "param_count": {38: 18432, 112: 68530, 256: 260194}[width],
                "target_param_count": 4256,
            }

    fit_metrics = {"config": fit_cfg, "batch_hashes": b_hashes, "runs": runs}
    (cell / "fit" / "metrics.json").write_text(json.dumps(fit_metrics), encoding="utf-8")

    eval_cfg = {
        "arms": ["jepa", "supervised"],
        "model_seeds": [11, 12, 13],
        "test_seeds": [650000, 650031],
        "delays": [1, 3],
        "layouts": [0, 1],
        "precision": "float32_highest",
    }
    if override_eval_cfg:
        eval_cfg.update(override_eval_cfg)

    arms_data = {}
    for arm, m in (("jepa", jepa_match), ("supervised", sup_match)):
        arms_data[arm] = {}
        for s in (11, 12, 13):
            arms_data[arm][str(s)] = {
                f"d{d}_l{l}": _make_cell_metrics(match=m, choice=m)
                for d in (1, 3)
                for l in (0, 1)
            }

    eval_scores = {"config": eval_cfg, "arms": arms_data, "gate": {}, "gate_passed": True}
    (cell / "eval" / "scores.json").write_text(json.dumps(eval_scores), encoding="utf-8")


def _write_full_grid(root: Path, pass_map: dict[tuple[int, int], bool]) -> None:
    for w in scale_score.WIDTHS:
        for b in scale_score.BUDGETS:
            m = 31 if pass_map[(w, b)] else 10
            _write_cell(root, w, b, jepa_match=m, sup_match=31)


def test_scaling_and_compression_decisions(tmp_path: Path) -> None:
    pass_map = {
        (38, 32): True,
        (38, 128): True,
        (112, 32): False,
        (112, 128): True,
        (256, 32): True,
        (256, 128): True,
    }
    _write_full_grid(tmp_path, pass_map)
    report = scale_score.score_root(tmp_path)

    assert report["valid"] is True
    assert report["errors"] == []
    assert report["decisions"]["scaling_candidate"] is True
    assert report["decisions"]["compression_candidate"] is True
    assert report["decisions"]["smallest_passing_budget"] == {
        "38": 32,
        "112": 128,
        "256": 32,
    }
    assert report["cells"]["w112_n32"]["active_counts"] == {
        "online_jepa": 63824,
        "ema_target": 4256,
        "stored_jepa": 72786,
        "supervised": 57682,
        "stored_supervised": 72786,
    }
    assert report["cells"]["w112_n32"]["supervised_unused_predictor_passed"] is True
    assert report["cells"]["w112_n32"]["jepa_passed"] is False


def test_missing_cell_fails_validation(tmp_path: Path) -> None:
    pass_map = {(w, b): True for w in scale_score.WIDTHS for b in scale_score.BUDGETS}
    _write_full_grid(tmp_path, pass_map)
    (tmp_path / "w256_n128" / "eval" / "scores.json").unlink()

    report = scale_score.score_root(tmp_path)
    assert report["valid"] is False
    assert any("w256_n128" in err for err in report["errors"])
    assert report["decisions"]["scaling_candidate"] is False
    assert report["decisions"]["compression_candidate"] is False


def test_mismatched_grid_and_batch_hash_fail(tmp_path: Path) -> None:
    pass_map = {(w, b): True for w in scale_score.WIDTHS for b in scale_score.BUDGETS}
    _write_full_grid(tmp_path, pass_map)
    _write_cell(
        tmp_path,
        256,
        32,
        batch_hash_prefix="different",
        override_eval_cfg={"test_seeds": [599000, 599031]},
    )

    report = scale_score.score_root(tmp_path)
    assert report["valid"] is False
    assert any("test_seeds" in err for err in report["errors"])
    assert any("batch_hashes" in err for err in report["errors"])


def test_cli_json_stdout(tmp_path: Path) -> None:
    pass_map = {(w, b): True for w in scale_score.WIDTHS for b in scale_score.BUDGETS}
    _write_full_grid(tmp_path, pass_map)

    proc = subprocess.run(
        [sys.executable, "-m", "experiments.scale_score", "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["valid"] is True
    assert payload["decisions"]["compression_candidate"] is True
    assert payload["decisions"]["scaling_candidate"] is False
