"""CPU unit tests for J375-rearm-eval using a mock checkpoint loader."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from experiments import echo_rearm as j372
from experiments import rearm_eval


def _make_mock_loader(mapping: Dict[Tuple[str, int, bool], Dict[str, Any]]):
    calls: List[Tuple[Path, str, int, bool]] = []

    def _loader(root: Path, arm: str, seed: int, *, initial: bool = False):
        calls.append((root, arm, seed, initial))
        return mapping[(arm, seed, initial)]

    return _loader, calls


def test_lazy_import_does_not_load_rearm_fit(tmp_path: Path) -> None:
    """Running evaluate with an injected mock loader must not import experiments.rearm_fit."""
    sys.modules.pop("experiments.rearm_fit", None)

    baseline = j372.build_baseline_params()
    authored = j372.build_rearm_params()
    mapping = {
        ("connected", 2701, True): baseline,
        ("connected", 2701, False): authored,
        ("blind", 2701, True): baseline,
        ("blind", 2701, False): baseline,
    }
    loader, calls = _make_mock_loader(mapping)

    out_dir = tmp_path / "dev_eval"
    summary_path = rearm_eval.evaluate(
        tmp_path / "fits",
        out_dir,
        held_out=False,
        loader=loader,
        seeds=(1402,),
        fit_seeds=(2701,),
    )

    assert "experiments.rearm_fit" not in sys.modules
    assert len(calls) == 4
    assert summary_path == out_dir / "summary.json"
    assert (out_dir / "traces.jsonl").exists()


def test_dev_eval_preserves_arm_identities_and_scores_gates(tmp_path: Path) -> None:
    baseline = j372.build_baseline_params()
    authored = j372.build_rearm_params()
    fit_seeds = (2701, 2702)
    mapping = {}
    for s in fit_seeds:
        mapping[("connected", s, True)] = baseline
        mapping[("connected", s, False)] = authored
        mapping[("blind", s, True)] = baseline
        mapping[("blind", s, False)] = baseline
    loader, _ = _make_mock_loader(mapping)

    out_dir = tmp_path / "eval_out"
    summary_path = rearm_eval.evaluate(
        tmp_path / "fits",
        out_dir,
        held_out=False,
        loader=loader,
        seeds=(1402,),
        fit_seeds=fit_seeds,
        group_threshold=1,
        gain_threshold=1,
    )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["experiment"] == "J375-rearm-eval"
    assert summary["n_seeds"] == 1
    assert summary["all_controls_pass"] is True
    assert summary["controls"] == {
        "authored_rearm_perfect": True,
        "reset_perfect": True,
        "equality_perfect": True,
        "baseline_zero": True,
        "repeat_zero": True,
    }
    assert summary["primary_pass"] is True
    assert summary["secondary_pass"] is True

    for s in fit_seeds:
        entry = summary["fits"][str(s)]
        assert entry["arm_identities"] == {
            "connected_initial": f"connected_initial_{s}",
            "connected_final": f"connected_final_{s}",
            "blind_initial": f"blind_initial_{s}",
            "blind_final": f"blind_final_{s}",
        }
        assert entry["primary"]["connected_final_groups"] == 1
        assert entry["primary"]["connected_initial_groups"] == 0
        assert entry["primary"]["gain_over_initial"] == 1
        assert entry["secondary"]["blind_final_groups"] == 0
        assert entry["secondary"]["gain_over_blind"] == 1
        assert entry["primary"]["pass"] is True
        assert entry["secondary"]["pass"] is True

    # Verify traces.jsonl keeps actual arm identities (no relabeled "rearm" row).
    seen_arms = set()
    for line in (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        seen_arms.add(row["arm"])

    assert "rearm" not in seen_arms
    assert "authored_rearm" in seen_arms
    assert "baseline" in seen_arms
    assert "reset" in seen_arms
    assert "equality" in seen_arms
    assert "repeat" in seen_arms
    for s in fit_seeds:
        assert f"connected_initial_{s}" in seen_arms
        assert f"connected_final_{s}" in seen_arms
        assert f"blind_initial_{s}" in seen_arms
        assert f"blind_final_{s}" in seen_arms


def test_refuses_existing_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    with pytest.raises(FileExistsError):
        rearm_eval.evaluate(tmp_path / "fits", out_dir, loader=lambda *a, **kw: None)


def test_cli_requires_held_out_flag(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        rearm_eval.main(["--root", str(tmp_path / "fits"), "--out", str(tmp_path / "out")])


def test_last_checkpoint_required_before_world_construction(tmp_path, monkeypatch):
    def loader(root, arm, seed, *, initial):
        if (arm, seed, initial) == ("blind", 2703, False):
            raise FileNotFoundError("missing final fit")
        return {}

    def reject(*args, **kwargs):
        pytest.fail("worlds constructed before all fits validated")

    monkeypatch.setattr(rearm_eval, "_build_cases", reject)
    with pytest.raises(FileNotFoundError, match="missing final fit"):
        rearm_eval.evaluate(tmp_path, tmp_path / "out", loader=loader)
