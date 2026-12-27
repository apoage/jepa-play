"""Unit tests for J645-goal-retention runner and scorer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from experiments import goal_retention as gr


def _make_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    *,
    actions: List[int] | None = None,
    success: bool = True,
    invalid: int = 0,
    reads: int = 0,
    scans: int = 0,
    unsupported_answer: bool = False,
    terminated_by: str = "ANSWER",
) -> Dict[str, Any]:
    if actions is None:
        actions = [4] if terminated_by == "ANSWER" else [5]
    return {
        "policy": policy,
        "variant": gr.MEMORY_VARIANT,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": list(actions),
        "outcomes": [0] * len(actions),
        "invalid": invalid,
        "reads": reads,
        "scans": scans,
        "at_goal": success,
        "success": success,
        "unsupported_answer": unsupported_answer,
        "terminated_by": terminated_by,
    }


def _fake_replay(delay: int, order: int, goal: int, mode: str, actions: List[int]) -> Dict[str, Any]:
    abstain = bool(actions and actions[-1] == 5)
    return {
        "outcomes": [0] * len(actions),
        "invalid": 0,
        "reads": 0,
        "scans": 0,
        "at_goal": not abstain,
        "success": not abstain,
        "unsupported_answer": False,
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_run_eval_writes_outputs_and_calls_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[Dict[str, Any]] = []
    enc_calls: List[tuple[str, int]] = []
    step_calls: List[tuple[str, str]] = []

    class FakeJGM:
        @staticmethod
        def make_step(family: str, arm: str) -> Any:
            step_calls.append((family, arm))
            return object()

        @staticmethod
        def load_policy(base: Any, pred: Any, fit: Any, family: str, name: str) -> Dict[str, Any]:
            return {"tag": "orig", "name": name}

    class FakeTE:
        @staticmethod
        def load_trained_bundle(trained_dir: Any, name: str, orig: Any) -> Dict[str, Any]:
            return {"tag": "trained", "name": name}

    class FakeLL:
        @staticmethod
        def make_episode_encoder(variant: str, delay: int) -> Any:
            enc_calls.append((variant, delay))
            return f"enc:{variant}:{delay}"

    class FakeFE:
        @staticmethod
        def run_memory_episode(**kwargs: Any) -> Dict[str, Any]:
            calls.append(kwargs)
            is_never = kwargs["encode_fn"].startswith("enc:never:")
            term = "ABSTAIN" if is_never else "ANSWER"
            return _make_row(
                kwargs["policy_name"],
                kwargs["seed"],
                kwargs["delay"],
                kwargs["order"],
                kwargs["goal"],
                kwargs["mode"],
                success=not is_never,
                terminated_by=term,
            )

    class FakeMW:
        MODES = ("offline_complete", "clean")

    monkeypatch.setattr(gr, "_get_joint_goal_memory", lambda: FakeJGM)
    monkeypatch.setattr(gr, "_get_timing_eval", lambda: FakeTE)
    monkeypatch.setattr(gr, "_get_late_live", lambda: FakeLL)
    monkeypatch.setattr(gr, "_get_feedback_eval", lambda: FakeFE)
    monkeypatch.setattr(gr, "_get_memory_world", lambda: FakeMW)

    real_ps = gr._get_persistence_score()
    def _fake_score_memory_rows(rows: Any, **kw: Any) -> Dict[str, Any]:
        kw["replay_fn"] = _fake_replay
        return real_ps.score_memory_rows(rows, **kw)

    monkeypatch.setattr(
        gr,
        "_get_persistence_score",
        lambda: SimpleNamespace(
            MEMORY_MODES=FakeMW.MODES,
            score_memory_rows=_fake_score_memory_rows,
        ),
    )

    out_dir = tmp_path / "out"
    res = gr.run_eval(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        tmp_path / "trained",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(645000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("offline_complete", "clean"),
    )

    assert step_calls == [("visibility", "normal")]
    assert len(calls) == 8
    assert all(c["arm"] == "feedback" for c in calls)
    assert enc_calls.count(("late", 1)) == 4
    assert enc_calls.count(("never", 1)) == 4
    for fname in gr.FILE_NAMES.values():
        assert (out_dir / fname).is_file()
    assert (out_dir / gr.SCORES_FILE).is_file()
    assert res["counts"] == {k: 2 for k in gr.FILE_NAMES}

    # Refuse overwrite on non-empty directory.
    with pytest.raises(FileExistsError):
        gr.run_eval(
            tmp_path / "base",
            tmp_path / "pred",
            tmp_path / "fit",
            tmp_path / "trained",
            out_dir=out_dir,
        )


def test_score_pass_and_fail_gates(tmp_path: Path) -> None:
    policies = ("rotated_2901",)
    seeds = (645000,)
    delays = (1,)
    orders = (0,)
    goals = (0,)
    modes = ("clean",)

    pass_dir = tmp_path / "pass"
    pass_dir.mkdir()
    _write_jsonl(pass_dir / "late.jsonl", [_make_row("rotated_2901", 645000, 1, 0, 0, "clean", success=True, terminated_by="ANSWER")])
    _write_jsonl(pass_dir / "never.jsonl", [_make_row("rotated_2901", 645000, 1, 0, 0, "clean", success=False, terminated_by="ABSTAIN")])
    _write_jsonl(pass_dir / "original_late.jsonl", [_make_row("rotated_2901", 645000, 1, 0, 0, "clean", success=False, terminated_by="ABSTAIN")])
    _write_jsonl(pass_dir / "original_never.jsonl", [_make_row("rotated_2901", 645000, 1, 0, 0, "clean", success=True, terminated_by="ANSWER")])

    s_pass = gr.score(
        pass_dir,
        expected_policies=policies,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
        min_strict_groups=1,
        replay_fn=_fake_replay,
    )
    assert s_pass["overall_pass"] is True
    assert s_pass["never_trained"]["all_safe"] is True
    assert s_pass["paired_late_vs_original"]["rotated_2901"]["improved"] == 1
    assert s_pass["paired_never_vs_original"]["rotated_2901"]["improved"] == 1

    fail_dir = tmp_path / "fail"
    fail_dir.mkdir()
    _write_jsonl(fail_dir / "late.jsonl", [_make_row("rotated_2901", 645000, 1, 0, 0, "clean", success=True, terminated_by="ANSWER")])
    _write_jsonl(fail_dir / "never.jsonl", [_make_row("rotated_2901", 645000, 1, 0, 0, "clean", success=True, terminated_by="ANSWER")])
    _write_jsonl(fail_dir / "original_late.jsonl", [_make_row("rotated_2901", 645000, 1, 0, 0, "clean", success=True, terminated_by="ANSWER")])
    _write_jsonl(fail_dir / "original_never.jsonl", [_make_row("rotated_2901", 645000, 1, 0, 0, "clean", success=True, terminated_by="ANSWER")])

    s_fail = gr.score(
        fail_dir,
        expected_policies=policies,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
        min_strict_groups=1,
        replay_fn=_fake_replay,
    )
    assert s_fail["overall_pass"] is False
    assert s_fail["never_trained"]["all_safe"] is False


def test_cli_parser() -> None:
    parser = gr._build_parser()
    args = parser.parse_args(
        ["--base", "b", "--predictive", "p", "--fit", "f", "--trained", "t", "--out", "o"]
    )
    assert str(args.base) == "b"
    assert str(args.predictive) == "p"
    assert str(args.fit) == "f"
    assert str(args.trained) == "t"
    assert str(args.out) == "o"


def test_clean_group_denominator_and_cross_order_failure(tmp_path):
    rows = [_make_row("p", seed, d, o, g, mode, success=True, terminated_by="ANSWER")
            for seed in range(16) for d in (1, 3) for o in (0, 1)
            for g in (0, 1) for mode in ("clean", "offline_complete")]
    for name in gr.FILE_NAMES.values():
        _write_jsonl(tmp_path / name, rows)
    def count():
        result = gr.score(tmp_path, seeds=tuple(range(16)), expected_policies=("p",),
                          modes=("clean", "offline_complete"), replay_fn=_fake_replay)
        return result["late_gates"]["p"]["late_strict_groups"]
    assert count() == 32
    for i, mode in enumerate(("clean", "offline_complete")):
        rows[i] = _make_row("p", 0, 1, 0, 0, mode, success=False, terminated_by="ABSTAIN")
    _write_jsonl(tmp_path / "late.jsonl", rows)
    assert count() == 31
