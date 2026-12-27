"""Unit tests for J445-combination-eval (no GPU, no real fits)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

from experiments import combination_eval
from experiments import composed_score


def _make_row(
    policy: str,
    variant: str,
    i: int,
    d: int,
    s: int,
    mode: str,
    actions: List[int],
) -> Dict[str, Any]:
    key = [i, d, s, mode]
    sim = composed_score.simulate_case(key, actions)
    return {
        "policy": policy,
        "variant": variant,
        "key": key,
        "actions": list(actions),
        "outcomes": sim["outcomes"],
        "terminated_by": sim["terminated_by"],
        "reads": sim["reads"],
        "scans": sim["scans"],
        "invalid": sim["invalid"],
        "at_goal": sim["at_goal"],
    }


def _build_archive(
    *,
    model_action_fn: Callable[[int, int, str], List[int]],
    script_override: Optional[Callable[[str, int, int, str], List[int]]] = None,
    n: int = 32,
    delays: tuple[int, ...] = (1, 2, 3),
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in combination_eval.EXPECTED_POLICIES:
        for i in range(n):
            for d in delays:
                for s in (0, 1):
                    for m in combination_eval.MODES:
                        rows.append(
                            _make_row(p, "feedback", i, d, s, m, model_action_fn(d, s, m))
                        )
    for sv in combination_eval.SCRIPT_VARIANTS:
        for i in range(n):
            for d in delays:
                for s in (0, 1):
                    for m in combination_eval.MODES:
                        if script_override is not None:
                            acts = script_override(sv, d, s, m)
                        elif sv == "selective":
                            acts = composed_score.expected_sequence(d, s, m)
                        elif sv == "never":
                            acts = composed_score.expected_prefix(d, s) + [
                                composed_score.RETURN,
                                2 - s,
                                composed_score.ABSTAIN,
                            ]
                        else:
                            acts = composed_score.expected_prefix(d, s) + [
                                composed_score.RETURN,
                                2 - s,
                                composed_score.READ,
                                composed_score.INSPECT_0,
                                composed_score.ABSTAIN,
                            ]
                        rows.append(_make_row("script", sv, i, d, s, m, acts))
    return rows


def _fail_conflict(d: int, s: int, mode: str) -> List[int]:
    if mode == "conflict":
        return composed_score.expected_prefix(d, s) + [
            composed_score.RETURN,
            2 - s,
            composed_score.READ,
            composed_score.INSPECT_0,
            composed_score.ANSWER,
        ]
    return composed_score.expected_sequence(d, s, mode)


def test_run_eval_arm_forwards_exact_args(tmp_path: Path) -> None:
    calls: Dict[str, Any] = {}

    def fake_load_all(root: Path, arm: str) -> Dict[str, Any]:
        calls["load_root"] = root
        calls["load_arm"] = arm
        return {"rotated_2901": {}, "rotated_2902": {}, "rotated_2903": {}}

    def fake_run_eval(policies: Any, **kwargs: Any) -> int:
        calls["policies"] = sorted(policies.keys())
        calls["kwargs"] = kwargs
        return 123

    out_path = tmp_path / "out.jsonl"
    count = combination_eval.run_eval_arm(
        root=tmp_path / "fit",
        arm="mixed",
        out_path=out_path,
        load_all_fn=fake_load_all,
        run_eval_fn=fake_run_eval,
    )
    assert count == 123
    assert calls["load_root"] == tmp_path / "fit"
    assert calls["load_arm"] == "mixed"
    assert calls["policies"] == ["rotated_2901", "rotated_2902", "rotated_2903"]
    assert calls["kwargs"]["seed"] == 445000
    assert calls["kwargs"]["n"] == 32
    assert calls["kwargs"]["delays"] == (1, 2, 3)
    assert calls["kwargs"]["arms"] == ("feedback",)
    assert calls["kwargs"]["script_variants"] == ("selective", "never", "eager")
    assert calls["kwargs"]["out_path"] == out_path


def test_run_eval_arm_refuses_overwrite(tmp_path: Path) -> None:
    out_path = tmp_path / "existing.jsonl"
    out_path.write_text("", encoding="utf-8")
    with pytest.raises(FileExistsError):
        combination_eval.run_eval_arm(
            root=tmp_path,
            arm="separate",
            out_path=out_path,
            load_all_fn=lambda r, a: {},
            run_eval_fn=lambda p, **k: 0,
        )


def test_score_archives_pass_full_grid() -> None:
    mixed = _build_archive(model_action_fn=composed_score.expected_sequence)
    separate = _build_archive(model_action_fn=_fail_conflict)
    report = combination_eval.score_archives(mixed, separate, held_out=True)

    assert report["selective_ceiling_ok"] is True
    assert report["all_seeds_pass"] is True
    for policy in combination_eval.EXPECTED_POLICIES:
        gate = report["combination_gates"][policy]
        assert gate["pass"] is True
        assert gate["diagnosis"] == "pass"
        assert gate["conflict_gain_vs_separate"] == pytest.approx(1.0)
        assert gate["conflict_exact_ge_90_each_delay"] is True
        assert gate["delay_complete_ge_95"] is True
        assert gate["offline_efficient_ge_99"] is True
        assert gate["zero_unsupported"] is True
        assert report["per_delay_by_mode"][f"{policy}:aligned"]["1"]["conflict"]["exact"] == 64


def test_score_archives_evidence_verification_diagnosis() -> None:
    mixed = _build_archive(model_action_fn=_fail_conflict)
    separate = _build_archive(model_action_fn=_fail_conflict)
    report = combination_eval.score_archives(mixed, separate, held_out=True)

    assert report["all_seeds_pass"] is False
    for policy in combination_eval.EXPECTED_POLICIES:
        gate = report["combination_gates"][policy]
        assert gate["pass"] is False
        assert gate["diagnosis"] == "evidence_verification"


def test_score_archives_rejects_script_mismatch() -> None:
    mixed = _build_archive(model_action_fn=composed_score.expected_sequence)
    separate = _build_archive(
        model_action_fn=_fail_conflict,
        script_override=lambda sv, d, s, m: (
            _fail_conflict(d, s, m)
            if sv == "selective"
            else composed_score.expected_sequence(d, s, m)
        ),
    )
    with pytest.raises(ValueError, match="Script mismatch"):
        combination_eval.score_archives(mixed, separate, held_out=True)


def test_score_archives_rejects_missing_or_wrong_variant() -> None:
    mixed = _build_archive(model_action_fn=composed_score.expected_sequence)
    separate = _build_archive(model_action_fn=_fail_conflict)
    with pytest.raises(ValueError, match="missing 1 script rows"):
        combination_eval.score_archives(mixed[:-1], separate, held_out=True)

    bad = list(mixed)
    bad[0] = dict(bad[0], variant="aligned")
    with pytest.raises(ValueError, match="unexpected row"):
        combination_eval.score_archives(bad, separate, held_out=True)


def test_cli_score_mode_and_refuse_overwrite(tmp_path: Path) -> None:
    mixed = _build_archive(model_action_fn=composed_score.expected_sequence)
    separate = _build_archive(model_action_fn=_fail_conflict)
    mixed_p = tmp_path / "mixed.jsonl"
    sep_p = tmp_path / "separate.jsonl"
    rep_p = tmp_path / "report.json"

    mixed_p.write_text("\n".join(json.dumps(r) for r in mixed) + "\n", encoding="utf-8")
    sep_p.write_text("\n".join(json.dumps(r) for r in separate) + "\n", encoding="utf-8")

    rc = combination_eval.main(
        ["--mixed", str(mixed_p), "--separate", str(sep_p), "--report", str(rep_p), "--held-out"]
    )
    assert rc == 0
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["all_seeds_pass"] is True

    with pytest.raises(FileExistsError):
        combination_eval.main(
            [
                "--mixed",
                str(mixed_p),
                "--separate",
                str(sep_p),
                "--report",
                str(rep_p),
                "--held-out",
            ]
        )


def test_rejects_shared_broken_ceiling():
    broken = _build_archive(
        model_action_fn=composed_score.expected_sequence,
        script_override=lambda sv, d, s, m: _fail_conflict(d, s, m),
    )
    with pytest.raises(ValueError, match="ceiling"):
        combination_eval.score_archives(broken, broken)
