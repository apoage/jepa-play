"""Tests for J321 independent gate replay checker (pure stdlib, mocked records)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest

from experiments import gate_replay as gr


def _make_records(
    choice_fn: Callable[[str, int, int, int, int, int, int, str], int] | None = None,
    margin: float = 1.5,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for arm in gr.ARMS:
        for fit in gr.FITS:
            for seed in gr.SEEDS:
                for d1 in gr.DELAYS:
                    for d2 in gr.DELAYS:
                        for goal in gr.GOALS:
                            for order in gr.ORDERS:
                                for mode in gr.MODES:
                                    target = gr.derive_target_action(goal, order, mode)
                                    if choice_fn is None:
                                        choice = target
                                    else:
                                        choice = choice_fn(
                                            arm, fit, seed, d1, d2, goal, order, mode
                                        )
                                    records.append(
                                        {
                                            "arm": arm,
                                            "fit": fit,
                                            "seed": seed,
                                            "d1": d1,
                                            "d2": d2,
                                            "goal": goal,
                                            "order": order,
                                            "mode": mode,
                                            "choice": choice,
                                            "correct": choice == target,
                                            "margin": margin,
                                        }
                                    )
    return records


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return path


def _make_closed_vs_controls(
    closed_quartets_per_fit: Dict[int, int],
    control_quartets_per_fit: Dict[str, Dict[int, int]],
) -> List[Dict[str, Any]]:
    """Build records where each (arm, fit) solves exactly the first N quartets."""
    all_q = [
        (seed, d1, d2, goal)
        for seed in gr.SEEDS
        for d1 in gr.DELAYS
        for d2 in gr.DELAYS
        for goal in gr.GOALS
    ]
    pass_sets: Dict[tuple[str, int], set[tuple[int, int, int, int]]] = {}
    for fit in gr.FITS:
        pass_sets[("closed", fit)] = set(all_q[: closed_quartets_per_fit[fit]])
        for ctrl in gr.CONTROL_ARMS:
            pass_sets[(ctrl, fit)] = set(all_q[: control_quartets_per_fit[ctrl][fit]])

    def choice_fn(arm, fit, seed, d1, d2, goal, order, mode):
        target = gr.derive_target_action(goal, order, mode)
        if (seed, d1, d2, goal) in pass_sets[(arm, fit)]:
            return target
        return 0

    return _make_records(choice_fn=choice_fn)


def test_controls_and_full_pass_cli(tmp_path: Path) -> None:
    def choice_fn(arm, fit, seed, d1, d2, goal, order, mode):
        target = gr.derive_target_action(goal, order, mode)
        return target if arm == "closed" else 0

    traces_path = _write_jsonl(tmp_path / "traces.jsonl", _make_records(choice_fn))
    script = Path(gr.__file__)
    proc = subprocess.run(
        [sys.executable, str(script), str(traces_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["records_validated"] == 12288
    assert report["controls"]["script"]["quartets_passed"] == 256
    assert report["controls"]["first_only"]["quartets_passed"] == 0
    assert report["controls"]["reply_only"]["quartets_passed"] == 0
    assert report["gate"]["passed"] is True
    for ctrl in gr.CONTROL_ARMS:
        assert report["paired_vs_closed"][ctrl]["corrected"] == 768
        assert report["paired_vs_closed"][ctrl]["lost"] == 0
        assert report["paired_vs_closed"][ctrl]["net"] == 768


def test_gate_boundaries() -> None:
    # Exact pass boundary: 231/256 per fit (693 pooled), controls at 205/205/206 -> 616 pooled => net 77.
    ctrl_616 = {2501: 205, 2502: 205, 2503: 206}
    rec_pass = _make_closed_vs_controls(
        {2501: 231, 2502: 231, 2503: 231},
        {c: ctrl_616 for c in gr.CONTROL_ARMS},
    )
    assert gr.replay_records(rec_pass)["gate"]["passed"] is True

    # Fail gain boundary: net 76 (ctrl 617 pooled).
    ctrl_617 = {2501: 205, 2502: 206, 2503: 206}
    rec_fail_gain = _make_closed_vs_controls(
        {2501: 231, 2502: 231, 2503: 231},
        {c: ctrl_617 for c in gr.CONTROL_ARMS},
    )
    rep_gain = gr.replay_records(rec_fail_gain)
    assert rep_gain["gate"]["passed"] is False
    assert all(not v for v in rep_gain["gate"]["pooled_gains_ok"].values())

    # Fail single weak fit: 230 in fit 2502 even with huge net gain.
    rec_fail_fit = _make_closed_vs_controls(
        {2501: 256, 2502: 230, 2503: 256},
        {c: {2501: 0, 2502: 0, 2503: 0} for c in gr.CONTROL_ARMS},
    )
    rep_fit = gr.replay_records(rec_fail_fit)
    assert rep_fit["gate"]["passed"] is False
    assert rep_fit["gate"]["closed_fits_ok"] == {"2501": True, "2502": False, "2503": True}


def test_rejects_missing_duplicate_swapped_and_wrong_target() -> None:
    base = _make_records()

    # Missing record
    with pytest.raises(gr.ReplayError, match="missing"):
        gr.replay_records(base[:-1])

    # Duplicate record
    with pytest.raises(gr.ReplayError, match="duplicate"):
        gr.replay_records(base + [base[0]])

    # Swapped action / wrong target
    swapped = [dict(r) for r in base]
    swapped[0]["choice"] = 2 if swapped[0]["choice"] == 1 else 1
    # Keep recorded correct bit stale -> mismatch
    with pytest.raises(gr.ReplayError, match="correct bit mismatch"):
        gr.replay_records(swapped)

    # Wrong target bit explicitly flipped
    wrong_bit = [dict(r) for r in base]
    wrong_bit[0]["correct"] = not wrong_bit[0]["correct"]
    with pytest.raises(gr.ReplayError, match="correct bit mismatch"):
        gr.replay_records(wrong_bit)


def test_rejects_malformed_fields_and_cli_error(tmp_path: Path) -> None:
    base = _make_records()

    # Out-of-range action id
    bad_choice = [dict(r) for r in base]
    bad_choice[0]["choice"] = 7
    with pytest.raises(gr.ReplayError, match="action choice"):
        gr.replay_records(bad_choice)

    # Negative or NaN margin
    bad_margin = [dict(r) for r in base]
    bad_margin[0]["margin"] = -0.1
    with pytest.raises(gr.ReplayError, match="margin"):
        gr.replay_records(bad_margin)

    nan_margin = [dict(r) for r in base]
    nan_margin[0]["margin"] = math.nan
    with pytest.raises(gr.ReplayError, match="margin"):
        gr.replay_records(nan_margin)

    # Malformed JSON via CLI
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text("{not json\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(Path(gr.__file__)), str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "malformed JSON" in proc.stderr
