"""DEV unit tests for experiments.error_locus (J332-error-locus)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pytest

from experiments import error_locus, revision_eval, revision_world
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1
from jepa_play.read_action import READ

DEV_SEED = 1402
SMALL_DELAYS: Tuple[Tuple[int, int], ...] = ((1, 1),)
SMALL_FITS: Tuple[int, ...] = (2501,)


def _make_record(
    policy: str,
    seed: int,
    d1: int,
    d2: int,
    order: int,
    goal: int,
    mode: str,
    *,
    actions: Sequence[int] | None = None,
    success: bool | None = None,
    unsupported: bool = False,
    reads: int | None = None,
    termination: str | None = None,
    at_goal: bool | None = None,
    fork_choice: int | None = None,
) -> Dict[str, Any]:
    demo = list(revision_world.demo_actions(d1, d2, order, goal, mode))
    acts = demo if actions is None else list(actions)
    if success is None:
        success = acts == demo and not unsupported
    if reads is None:
        reads = acts.count(READ)
    if termination is None:
        if mode in revision_eval.ABSTAIN_MODES:
            termination = "ANSWER" if unsupported else "ABSTAIN"
        else:
            termination = "ANSWER"
    if at_goal is None:
        at_goal = mode in revision_eval.ANSWER_MODES and not unsupported
    return {
        "policy": policy,
        "seed": seed,
        "d1": d1,
        "d2": d2,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": acts,
        "outcomes": [0] * len(acts),
        "success": success,
        "unsupported": unsupported,
        "reads": reads,
        "scans": len(acts),
        "invalid": 0,
        "termination": termination,
        "at_goal": at_goal,
        "fork_choice": fork_choice,
    }


def _write_dir(
    root: Path,
    records: List[Dict[str, Any]],
    *,
    seeds: Sequence[int] = (DEV_SEED,),
    delay_pairs: Sequence[Tuple[int, int]] = SMALL_DELAYS,
    fit_seeds: Sequence[int] = SMALL_FITS,
    unchanged: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    fps = {str(fs): f"fp-{fs}" for fs in fit_seeds}
    summary = {
        "seeds": list(seeds),
        "delay_pairs": [list(p) for p in delay_pairs],
        "fingerprints": {
            "before": fps,
            "after": fps if unchanged else {k: v + "-diff" for k, v in fps.items()},
            "unchanged": unchanged,
        },
    }
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with (root / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return root


def _build_all_records(
    *,
    seeds: Sequence[int] = (DEV_SEED,),
    delay_pairs: Sequence[Tuple[int, int]] = SMALL_DELAYS,
    fit_seeds: Sequence[int] = SMALL_FITS,
    overrides: Dict[Tuple[str, int, int, int, int, int, str], Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    overrides = overrides or {}
    policies = [f"fit_{fs}" for fs in fit_seeds] + list(revision_eval.SCRIPT_VARIANTS)
    records: List[Dict[str, Any]] = []
    for p in policies:
        for s in seeds:
            for d1, d2 in delay_pairs:
                for o in error_locus.ORDERS:
                    for g in error_locus.GOALS:
                        for m in error_locus.MODES:
                            key = (p, s, d1, d2, o, g, m)
                            kwargs = overrides.get(key, {})
                            records.append(_make_record(p, s, d1, d2, o, g, m, **kwargs))
    return records


def test_classify_trace_all_phases() -> None:
    d1, d2 = 1, 1
    demo_flip = list(revision_world.demo_actions(d1, d2, 0, 0, "flip"))
    assert error_locus.classify_trace(demo_flip, demo_flip, d1=d1, d2=d2, mode="flip")["phase"] == "no_deviation"

    before_q = demo_flip.copy()
    before_q[2] = INSPECT_1
    assert error_locus.classify_trace(before_q, demo_flip, d1=d1, d2=d2, mode="flip")["phase"] == "before_q"

    q_skip = demo_flip.copy()
    q_skip[d1 + 3] = INSPECT_0
    assert error_locus.classify_trace(q_skip, demo_flip, d1=d1, d2=d2, mode="flip")["phase"] == "q_read_skipped"

    reply = demo_flip.copy()
    reply[d1 + 4] = INSPECT_1
    assert error_locus.classify_trace(reply, demo_flip, d1=d1, d2=d2, mode="flip")["phase"] == "reply"

    post_q = demo_flip.copy()
    post_q[d1 + 5] = INSPECT_1
    assert error_locus.classify_trace(post_q, demo_flip, d1=d1, d2=d2, mode="flip")["phase"] == "post_query_neutral"

    fork_idx = d1 + d2 + 5
    fork_wrong = demo_flip.copy()
    fork_wrong[fork_idx] = INSPECT_0 if demo_flip[fork_idx] == INSPECT_1 else INSPECT_1
    res_fw = error_locus.classify_trace(fork_wrong, demo_flip, d1=d1, d2=d2, mode="flip")
    assert res_fw["phase"] == "fork"
    assert res_fw["fork_subtype"] == "wrong_inspect"

    fork_other = demo_flip.copy()
    fork_other[fork_idx] = ABSTAIN
    res_fo = error_locus.classify_trace(fork_other, demo_flip, d1=d1, d2=d2, mode="flip")
    assert res_fo["phase"] == "fork"
    assert res_fo["fork_subtype"] == "other_action"

    final_ans = demo_flip.copy()
    final_ans[-1] = ABSTAIN
    assert error_locus.classify_trace(final_ans, demo_flip, d1=d1, d2=d2, mode="flip")["phase"] == "final_answer"


def test_classify_offline_uncertain_absent_and_ambiguities() -> None:
    d1, d2 = 1, 1
    demo_off = list(revision_world.demo_actions(d1, d2, 0, 0, "offline_uncertain"))
    bad_off = demo_off.copy()
    bad_off[-1] = INSPECT_0
    assert error_locus.classify_trace(bad_off, demo_off, d1=d1, d2=d2, mode="offline_uncertain")["phase"] == "q_other"

    demo_abs = list(revision_world.demo_actions(d1, d2, 0, 0, "absent"))
    bad_abs = demo_abs.copy()
    bad_abs[-1] = INSPECT_0
    assert error_locus.classify_trace(bad_abs, demo_abs, d1=d1, d2=d2, mode="absent")["phase"] == "reply"

    trunc = error_locus.classify_trace(demo_abs[:-1], demo_abs, d1=d1, d2=d2, mode="absent")
    assert trunc["ambiguity"] == "truncation"

    over = error_locus.classify_trace(demo_abs + [ANSWER], demo_abs, d1=d1, d2=d2, mode="absent")
    assert over["ambiguity"] == "overrun"

    tout = error_locus.classify_trace(bad_abs, demo_abs, d1=d1, d2=d2, mode="absent", termination="TIMEOUT")
    assert tout["ambiguity"] == "timeout"


def test_analyze_dir_decision_and_counts(tmp_path: Path) -> None:
    d1, d2 = 1, 1
    demo_flip = list(revision_world.demo_actions(d1, d2, 0, 0, "flip"))
    fork_idx = d1 + d2 + 5
    wrong_fork = demo_flip.copy()
    wrong_fork[fork_idx] = INSPECT_0 if demo_flip[fork_idx] == INSPECT_1 else INSPECT_1

    overrides = {
        ("fit_2501", DEV_SEED, d1, d2, 0, 0, "flip"): {
            "actions": wrong_fork,
            "unsupported": True,
            "success": False,
            "at_goal": False,
            "fork_choice": 0 if demo_flip[fork_idx] == INSPECT_1 else 1,
        }
    }
    records = _build_all_records(overrides=overrides)
    d = _write_dir(tmp_path / "run", records)

    res = error_locus.analyze_dir(
        d, expected_seeds=(DEV_SEED,), delay_pairs=SMALL_DELAYS, fit_seeds=SMALL_FITS
    )
    assert res["decision_pooled"] == "investigate_recurrent_decision_use"
    fit = res["by_fit"]["fit_2501"]
    assert fit["episodes"] == 24
    assert fit["successful_episodes"] == 23
    assert fit["unsupported"] == 1
    assert fit["exact_groups"] == 0
    assert fit["by_phase_unsupported"]["fork"] == 1
    assert fit["fork_subtypes_unsupported"]["wrong_inspect"] == 1
    assert fit["exact_prefork_unsupported"] == 1
    assert fit["required_read_through_fork_unsupported"] == 1


def test_analyze_dir_acquisition_decision(tmp_path: Path) -> None:
    d1, d2 = 1, 1
    demo_flip = list(revision_world.demo_actions(d1, d2, 0, 0, "flip"))
    q_skip = demo_flip.copy()
    q_skip[d1 + 3] = INSPECT_0
    overrides = {
        ("fit_2501", DEV_SEED, d1, d2, 0, 0, "flip"): {
            "actions": q_skip,
            "unsupported": True,
            "success": False,
            "at_goal": False,
        }
    }
    records = _build_all_records(overrides=overrides)
    d = _write_dir(tmp_path / "acq", records)
    res = error_locus.analyze_dir(
        d, expected_seeds=(DEV_SEED,), delay_pairs=SMALL_DELAYS, fit_seeds=SMALL_FITS
    )
    assert res["decision_pooled"] == "prioritize_evidence_acquisition"
    assert res["pooled"]["by_phase_unsupported"]["q_read_skipped"] == 1


def test_analyze_dir_malformed_cases(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        error_locus.analyze_dir(
            tmp_path / "missing", expected_seeds=(DEV_SEED,), delay_pairs=SMALL_DELAYS, fit_seeds=SMALL_FITS
        )

    # Changed fingerprints
    d_fp = _write_dir(tmp_path / "fp", _build_all_records(), unchanged=False)
    with pytest.raises(ValueError, match="fingerprints"):
        error_locus.analyze_dir(
            d_fp, expected_seeds=(DEV_SEED,), delay_pairs=SMALL_DELAYS, fit_seeds=SMALL_FITS
        )

    # Duplicate key
    recs = _build_all_records()
    recs.append(dict(recs[0]))
    d_dup = _write_dir(tmp_path / "dup", recs)
    with pytest.raises(ValueError, match="Duplicate"):
        error_locus.analyze_dir(
            d_dup, expected_seeds=(DEV_SEED,), delay_pairs=SMALL_DELAYS, fit_seeds=SMALL_FITS
        )

    # Missing key
    recs_miss = _build_all_records()[:-1]
    d_miss = _write_dir(tmp_path / "miss", recs_miss)
    with pytest.raises(ValueError, match="coverage"):
        error_locus.analyze_dir(
            d_miss, expected_seeds=(DEV_SEED,), delay_pairs=SMALL_DELAYS, fit_seeds=SMALL_FITS
        )

    # Script mismatch
    overrides = {
        ("script", DEV_SEED, 1, 1, 0, 0, "flip"): {
            "actions": [INSPECT_0],
            "success": False,
        }
    }
    d_scr = _write_dir(tmp_path / "scr", _build_all_records(overrides=overrides))
    with pytest.raises(ValueError, match="Script actions"):
        error_locus.analyze_dir(
            d_scr, expected_seeds=(DEV_SEED,), delay_pairs=SMALL_DELAYS, fit_seeds=SMALL_FITS
        )

    # Bad field type (bool instead of int)
    recs_bad = _build_all_records()
    recs_bad[0]["reads"] = True
    d_bad = _write_dir(tmp_path / "bad", recs_bad)
    with pytest.raises(ValueError, match="reads"):
        error_locus.analyze_dir(
            d_bad, expected_seeds=(DEV_SEED,), delay_pairs=SMALL_DELAYS, fit_seeds=SMALL_FITS
        )


def test_cli_outputs_json_for_default_contract_error(tmp_path: Path) -> None:
    d = _write_dir(tmp_path / "small", _build_all_records())
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.error_locus", str(d)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Unexpected seeds" in proc.stderr
