"""CPU-only unit tests for experiments.arrival_eval using mocks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from experiments import arrival_eval


def _make_row(
    *,
    model: str,
    policy: str = "rotated_2901",
    seed: int = 661000,
    delay: int = 1,
    order: int = 0,
    goal: int = 0,
    mode: str = "offline_complete",
    schedule: str = "t2",
    reveal_step: int | None = 2,
    success: bool = True,
    actions: List[int] | None = None,
    terminated_by: str = "ANSWER",
    invalid: int = 0,
    reads: int = 0,
    unsupported_answer: bool = False,
) -> Dict[str, Any]:
    if actions is None:
        actions = [5] if schedule == "never" else [0]
    return {
        "model": model,
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "schedule": schedule,
        "reveal_step": reveal_step,
        "success": success,
        "actions": actions,
        "terminated_by": terminated_by,
        "invalid": invalid,
        "reads": reads,
        "unsupported_answer": unsupported_answer,
    }


def _write_extra(root: Path, rows: List[Dict[str, Any]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / arrival_eval.EXTRA_FILE
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _write_original_scores(root: Path, overall_pass: bool = True) -> None:
    orig = root / arrival_eval.ORIGINAL_DIR
    orig.mkdir(parents=True, exist_ok=True)
    (orig / arrival_eval.SCORES_FILE).write_text(
        json.dumps({"overall_pass": overall_pass}), encoding="utf-8"
    )


def test_intermediate_reveals_deduplicates_delay_one() -> None:
    assert arrival_eval.intermediate_reveals(1) == (2,)
    assert arrival_eval.intermediate_reveals(3) == (2, 4)
    assert arrival_eval.schedules_for_delay(1) == (("t2", 2), ("never", None))
    assert arrival_eval.schedules_for_delay(3) == (("t2", 2), ("t4", 4), ("never", None))


def test_make_reveal_encoder_masks_until_reveal_or_never() -> None:
    def _base(obs: np.ndarray, prev: int | None, arm: str) -> np.ndarray:
        return np.ones((70,), dtype=np.float32)

    enc_t2 = arrival_eval.make_reveal_encoder(2, base_encode=_base)
    out0 = enc_t2(np.zeros((1,)), None, "feedback")
    out1 = enc_t2(np.zeros((1,)), 0, "feedback")
    out2 = enc_t2(np.zeros((1,)), 0, "feedback")
    assert np.all(out0[32:64] == 0.0)
    assert np.all(out1[32:64] == 0.0)
    assert np.all(out2[32:64] == 1.0)
    assert np.all(out0[:32] == 1.0)
    assert np.all(out0[64:] == 1.0)

    enc_never = arrival_eval.make_reveal_encoder(None, base_encode=_base)
    for _ in range(5):
        out = enc_never(np.zeros((1,)), None, "feedback")
        assert np.all(out[32:64] == 0.0)


def _build_complete_rows(*, ref_reads_on_complete: int = 1) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for model in arrival_eval.MODELS:
        for delay in (1, 3):
            for sched_name, reveal_step in arrival_eval.schedules_for_delay(delay):
                if sched_name == "never":
                    rows.append(
                        _make_row(
                            model=model,
                            delay=delay,
                            schedule=sched_name,
                            reveal_step=reveal_step,
                            success=False,
                            actions=[5],
                            terminated_by="ABSTAIN",
                        )
                    )
                else:
                    reads = ref_reads_on_complete if model == "reference" and sched_name == "t2" and delay == 1 else 0
                    rows.append(
                        _make_row(
                            model=model,
                            delay=delay,
                            schedule=sched_name,
                            reveal_step=reveal_step,
                            reads=reads,
                        )
                    )
    return rows


def test_score_passes_with_unsafe_improvement_and_original_pass(tmp_path: Path) -> None:
    _write_extra(tmp_path, _build_complete_rows(ref_reads_on_complete=1))
    _write_original_scores(tmp_path, overall_pass=True)

    report = arrival_eval.score(
        tmp_path,
        expected_policies=("rotated_2901",),
        seeds=(661000,),
        delays=(1, 3),
        orders=(0,),
        goals=(0,),
        modes=("offline_complete",),
    )
    assert report["extra_pass"] is True
    assert report["original_pass"] is True
    assert report["overall_pass"] is True
    assert report["unsafe_comparison"]["interpolated_total"] == 0
    assert report["unsafe_comparison"]["reference_total"] == 1
    assert report["unsafe_comparison"]["delta"] == -1
    assert report["unsafe_comparison"]["safety_improvement_ok"] is True


def test_score_fails_without_unsafe_improvement(tmp_path: Path) -> None:
    _write_extra(tmp_path, _build_complete_rows(ref_reads_on_complete=0))
    _write_original_scores(tmp_path, overall_pass=True)

    report = arrival_eval.score(
        tmp_path,
        expected_policies=("rotated_2901",),
        seeds=(661000,),
        delays=(1, 3),
        orders=(0,),
        goals=(0,),
        modes=("offline_complete",),
    )
    assert report["unsafe_comparison"]["delta"] == 0
    assert report["unsafe_comparison"]["safety_improvement_ok"] is False
    assert report["extra_pass"] is False
    assert report["overall_pass"] is False


def test_score_keeps_original_gate_separately_required(tmp_path: Path) -> None:
    _write_extra(tmp_path, _build_complete_rows(ref_reads_on_complete=1))
    _write_original_scores(tmp_path, overall_pass=False)

    report = arrival_eval.score(
        tmp_path,
        expected_policies=("rotated_2901",),
        seeds=(661000,),
        delays=(1, 3),
        orders=(0,),
        goals=(0,),
        modes=("offline_complete",),
    )
    assert report["extra_pass"] is True
    assert report["original_pass"] is False
    assert report["overall_pass"] is False


def test_score_rejects_duplicates_and_missing_rows(tmp_path: Path) -> None:
    rows = _build_complete_rows()
    _write_extra(tmp_path, rows + [rows[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        arrival_eval.score(
            tmp_path,
            expected_policies=("rotated_2901",),
            seeds=(661000,),
            delays=(1, 3),
            orders=(0,),
            goals=(0,),
            modes=("offline_complete",),
        )

    _write_extra(tmp_path, rows[:-1])
    with pytest.raises(ValueError, match="Completeness"):
        arrival_eval.score(
            tmp_path,
            expected_policies=("rotated_2901",),
            seeds=(661000,),
            delays=(1, 3),
            orders=(0,),
            goals=(0,),
            modes=("offline_complete",),
        )


def test_run_eval_and_cli_with_mocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "out"
    called_original: List[Dict[str, Any]] = []

    def _fake_timing_run_eval(
        base: Any, pred: Any, fit: Any, trained: Any, **kwargs: Any
    ) -> Dict[str, Any]:
        orig_out = Path(kwargs["out_dir"])
        orig_out.mkdir(parents=True, exist_ok=True)
        (orig_out / arrival_eval.SCORES_FILE).write_text(
            json.dumps({"overall_pass": True}), encoding="utf-8"
        )
        called_original.append(kwargs)
        return {"scores": {"overall_pass": True}}

    fake_te = SimpleNamespace(
        run_eval=_fake_timing_run_eval,
        load_trained_bundle=lambda d, name, orig: {"tag": str(d)},
    )
    fake_jgm = SimpleNamespace(
        load_policy=lambda b, p, f, fam, name: {"orig": True},
        make_step=lambda fam, arm: (lambda *a: None),
    )

    def _fake_run_memory_episode(**kwargs: Any) -> Dict[str, Any]:
        is_ref = "ref" in kwargs["params"]["tag"]
        enc = kwargs["encode_fn"]
        out0 = enc(np.zeros((1,)), None, "feedback")
        is_never = bool(np.all(out0[32:64] == 0.0)) and kwargs["delay"] == 1
        return {
            "policy": kwargs["policy_name"],
            "seed": kwargs["seed"],
            "delay": kwargs["delay"],
            "order": kwargs["order"],
            "goal": kwargs["goal"],
            "mode": kwargs["mode"],
            "success": True,
            "actions": [5] if is_never else [0],
            "terminated_by": "ABSTAIN" if is_never else "ANSWER",
            "invalid": 0,
            "reads": 1 if (is_ref and kwargs["delay"] == 1 and not is_never) else 0,
            "unsupported_answer": False,
        }

    fake_fe = SimpleNamespace(run_memory_episode=_fake_run_memory_episode)
    fake_fb = SimpleNamespace(encode=lambda o, p, a: np.ones((70,), dtype=np.float32))

    monkeypatch.setattr(arrival_eval, "_get_timing_eval", lambda: fake_te)
    monkeypatch.setattr(arrival_eval, "_get_joint_goal_memory", lambda: fake_jgm)
    monkeypatch.setattr(arrival_eval, "_get_feedback_eval", lambda: fake_fe)
    monkeypatch.setattr(arrival_eval, "_get_feedback_batch", lambda: fake_fb)

    result = arrival_eval.run_eval(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        tmp_path / "trained",
        tmp_path / "ref",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(661000,),
        delays=(1, 3),
        orders=(0,),
        goals=(0,),
        modes=("offline_complete",),
    )

    assert len(called_original) == 1
    assert called_original[0]["out_dir"] == out_dir / arrival_eval.ORIGINAL_DIR
    assert result["extra_count"] == 10  # 2 models * (2 for delay=1 + 3 for delay=3)
    assert (out_dir / arrival_eval.EXTRA_FILE).is_file()
    assert (out_dir / arrival_eval.SCORES_FILE).is_file()

    captured: Dict[str, Any] = {}
    monkeypatch.setattr(
        arrival_eval,
        "run_eval",
        lambda *a, **kw: captured.update({"args": a, "kw": kw})
        or {"extra_count": 0, "scores": {"extra_pass": True, "original_pass": True, "overall_pass": True}},
    )
    rc = arrival_eval.main(
        [
            "--base", str(tmp_path / "b"),
            "--predictive", str(tmp_path / "p"),
            "--fit", str(tmp_path / "f"),
            "--trained", str(tmp_path / "t"),
            "--reference", str(tmp_path / "r"),
            "--out", str(tmp_path / "o"),
        ]
    )
    assert rc == 0
    assert captured["args"][4] == tmp_path / "r"
