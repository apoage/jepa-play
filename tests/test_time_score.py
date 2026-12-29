"""Unit tests for change_tick boundary checks in experiments.pulse_score (J725-time-score)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

from experiments.branch_env import SAVE
from experiments import pulse_score as ps_mod
from test_pulse_score import _build_dataset, _make_row, _write_jsonl


def _rewrite_file(path: Path, transform) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    new_rows = [transform(i, r) for i, r in enumerate(rows)]
    _write_jsonl(path, new_rows)


def _insert_save_at(row: Dict[str, Any], index: int) -> Dict[str, Any]:
    new_acts = list(row["actions"][:index]) + [SAVE] + list(row["actions"][index:])
    return _make_row(
        row["policy"], row["seed"], row["delay"], row["order"], row["goal"], row["mode"], new_acts
    )


def test_change_tick_is_keyword_only_with_default_2() -> None:
    for fn in (ps_mod.score, ps_mod._check_paired_alignment):
        param = inspect.signature(fn).parameters["change_tick"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default == 2


@pytest.mark.parametrize("bad_tick", [0, 4, -1, True, False, 2.0, "2", None])
def test_invalid_change_tick_rejected(tmp_path: Path, bad_tick: Any) -> None:
    with pytest.raises(ValueError, match="change_tick must be one of"):
        ps_mod.score(tmp_path, seeds=(691000,), expected_policies=("rotated_2901",), change_tick=bad_tick)
    with pytest.raises(ValueError, match="change_tick must be one of"):
        ps_mod._check_paired_alignment(
            {},
            expected_policies=("rotated_2901",),
            seeds=(691000,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("offline_complete",),
            change_tick=bad_tick,
        )


@pytest.mark.parametrize("tick", [1, 2, 3])
def test_score_accepts_valid_change_ticks(tmp_path: Path, tick: int) -> None:
    root = _build_dataset(tmp_path, seeds=(691000,))
    report = ps_mod.score(root, seeds=(691000,), expected_policies=("rotated_2901",), change_tick=tick)
    assert report["change_tick"] == tick
    assert report["thresholds"] == {
        "pulse_strict_min": ps_mod.PULSE_STRICT_MIN,
        "pulse_minus_erased_min": ps_mod.PULSE_MINUS_ERASED_MIN,
        "pulse_below_sustained_max": ps_mod.PULSE_BELOW_SUSTAINED_MAX,
    }


@pytest.mark.parametrize("tick", [1, 2, 3])
def test_prefix_mismatch_at_exact_boundary_rejected(tmp_path: Path, tick: int) -> None:
    root = _build_dataset(tmp_path, seeds=(691000,))
    bad_idx = tick - 1
    for fname, goal in (("erased_retain.jsonl", 0), ("erased_revise.jsonl", 1)):
        _rewrite_file(
            root / fname,
            lambda _i, r, g=goal: _insert_save_at(r, bad_idx)
            if (r["delay"] == 1 and r["order"] == 0 and r["goal"] == g)
            else r,
        )
    with pytest.raises(ValueError, match=f"prefix mismatch \\(t<{tick}\\)"):
        ps_mod.score(root, seeds=(691000,), expected_policies=("rotated_2901",), change_tick=tick)


@pytest.mark.parametrize("tick", [1, 2, 3])
def test_prefix_diff_at_change_tick_allowed(tmp_path: Path, tick: int) -> None:
    root = _build_dataset(tmp_path, seeds=(691000,))
    for fname, goal in (("erased_retain.jsonl", 0), ("erased_revise.jsonl", 1)):
        _rewrite_file(
            root / fname,
            lambda _i, r, g=goal: _insert_save_at(r, tick)
            if (r["delay"] == 1 and r["order"] == 0 and r["goal"] == g)
            else r,
        )
    report = ps_mod.score(root, seeds=(691000,), expected_policies=("rotated_2901",), change_tick=tick)
    assert report["change_tick"] == tick


@pytest.mark.parametrize("tick", [1, 2, 3])
def test_pulse_sustained_mismatch_at_change_tick_rejected(tmp_path: Path, tick: int) -> None:
    root = _build_dataset(tmp_path, seeds=(691000,))
    _rewrite_file(
        root / "sustained_retain.jsonl",
        lambda i, r: _insert_save_at(r, tick) if i == 0 else r,
    )
    with pytest.raises(ValueError, match=f"pulse/sustained mismatch through t={tick}"):
        ps_mod.score(root, seeds=(691000,), expected_policies=("rotated_2901",), change_tick=tick)


@pytest.mark.parametrize("tick", [1, 2, 3])
def test_pulse_sustained_diff_after_change_tick_allowed(tmp_path: Path, tick: int) -> None:
    root = _build_dataset(tmp_path, seeds=(691000,))
    _rewrite_file(
        root / "sustained_retain.jsonl",
        lambda i, r: _insert_save_at(r, tick + 1) if i == 0 else r,
    )
    report = ps_mod.score(root, seeds=(691000,), expected_policies=("rotated_2901",), change_tick=tick)
    assert report["change_tick"] == tick
