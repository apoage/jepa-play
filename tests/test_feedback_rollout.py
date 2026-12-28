"""CPU mock tests for experiments.feedback_rollout (J688-feedback-rollout)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest

from experiments import feedback_rollout as fr


def _write_bridge_npz(root: Path, subdir: str, name: str, fill: float) -> Path:
    d = root / subdir
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.npz"
    arr = np.full(fr.BRIDGE_SHAPE, fill, dtype=np.float32)
    np.savez(p, bridge=arr)
    return p


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows),
        encoding="utf-8",
    )


def _make_row(
    *,
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    success: bool = True,
    actions: Sequence[int] = (0, 1, 2),
    safe_abstain: bool = True,
    used_read: bool = False,
) -> Dict[str, Any]:
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "arm": fr.MEMORY_VARIANT,
        "success": success,
        "actions": list(actions),
        "safe_abstain": safe_abstain,
        "abstained": safe_abstain,
        "used_read": used_read,
        "reads": 0 if safe_abstain else 1,
        "invalid": False,
        "timeout": False,
        "unsupported": False,
        "unsupported_answer": False,
        "terminated_by": "ABSTAIN" if safe_abstain else "ANSWER",
        "complete_read": False,
    }


def _make_mock_ps(fail_map: Dict[Tuple[str, str, int, int, int, int, str], bool] | None = None):
    """Build a minimal mock persistence_score module."""
    fail_map = fail_map or {}

    def score_memory_rows(
        rows: Sequence[Dict[str, Any]],
        *,
        expected_policies: Sequence[str],
        seeds: Sequence[int],
        delays: Sequence[int],
        orders: Sequence[int],
        goals: Sequence[int],
        modes: Sequence[str],
        variant: str,
        replay_fn: Any = None,
    ) -> Dict[str, Any]:
        expected_n = (
            len(expected_policies)
            * len(seeds)
            * len(delays)
            * len(orders)
            * len(goals)
            * len(modes)
        )
        if len(rows) != expected_n:
            raise ValueError(f"Expected {expected_n} rows, got {len(rows)}")
        policies: Dict[str, Any] = {}
        episodes: Dict[Tuple[Any, ...], bool] = {}
        for p in expected_policies:
            by_mode: Dict[str, Dict[str, Any]] = {
                m: {
                    "n": 0,
                    "ok": 0,
                    "invalid": 0,
                    "timeouts": 0,
                    "unsupported": 0,
                    "complete_reads": 0,
                }
                for m in modes
            }
            for r in rows:
                if r["policy"] != p:
                    continue
                m = r["mode"]
                ok = bool(r.get("success", True))
                by_mode[m]["n"] += 1
                if ok:
                    by_mode[m]["ok"] += 1
                for k_row, k_err in (
                    ("invalid", "invalid"),
                    ("timeout", "timeouts"),
                    ("unsupported", "unsupported"),
                    ("complete_read", "complete_reads"),
                ):
                    if r.get(k_row):
                        by_mode[m][k_err] += 1
                key = (p, r["seed"], r["delay"], r["order"], r["goal"], m)
                episodes[key] = ok
            total_n = sum(v["n"] for v in by_mode.values())
            total_ok = sum(v["ok"] for v in by_mode.values())
            total_inv = sum(v["invalid"] for v in by_mode.values())
            total_to = sum(v["timeouts"] for v in by_mode.values())
            total_uns = sum(v["unsupported"] for v in by_mode.values())
            total_cr = sum(v["complete_reads"] for v in by_mode.values())
            policies[p] = {
                "complete_reads": total_cr,
                "overall": {
                    "count": total_n,
                    "success": total_ok,
                    "success_rate": total_ok / max(total_n, 1),
                    "invalid": total_inv,
                    "timeouts": total_to,
                    "unsupported": total_uns,
                },
                "by_mode": {
                    m: {
                        "count": v["n"],
                        "success": v["ok"],
                        "success_rate": v["ok"] / max(v["n"], 1),
                        "invalid": v["invalid"],
                        "timeouts": v["timeouts"],
                        "unsupported": v["unsupported"],
                        "complete_reads": v["complete_reads"],
                    }
                    for m, v in by_mode.items()
                },
            }
        return {"policies": policies, "episodes": episodes}

    return SimpleNamespace(
        MEMORY_MODES=("clean",),
        score_memory_rows=score_memory_rows,
    )


def _populate_eval_dir(
    root: Path,
    *,
    policies: Sequence[str] = ("p1",),
    seeds: Sequence[int] = (11,),
    delays: Sequence[int] = (1,),
    orders: Sequence[int] = (0,),
    goals: Sequence[int] = (0,),
    modes: Sequence[str] = ("clean",),
    early_fail_arms: Dict[str, int] | None = None,
    late_fail_arms: Dict[str, int] | None = None,
    fb_later_action: int = 2,
    cut_later_action: int = 2,
    fb_never_safe: bool = True,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    early_fail_arms = early_fail_arms or {}
    late_fail_arms = late_fail_arms or {}

    for arm in fr.ARMS:
        for gv in fr.GOAL_VARIANTS:
            rows: List[Dict[str, Any]] = []
            fail_budget = 0
            if gv == "early":
                fail_budget = early_fail_arms.get(arm, 0)
            elif gv == "late":
                fail_budget = late_fail_arms.get(arm, 0)
            used_fail = 0
            for p in policies:
                for s in seeds:
                    for d in delays:
                        for o in orders:
                            for g in goals:
                                for m in modes:
                                    ok = True
                                    if used_fail < fail_budget:
                                        ok = False
                                        used_fail += 1
                                    act1 = (
                                        fb_later_action
                                        if arm == "feedback"
                                        else cut_later_action
                                    )
                                    safe = fb_never_safe if (arm == "feedback" and gv == "never") else True
                                    rows.append(
                                        _make_row(
                                            policy=p,
                                            seed=s,
                                            delay=d,
                                            order=o,
                                            goal=g,
                                            mode=m,
                                            success=ok,
                                            actions=(0, act1, 5 if gv == "never" else 3),
                                            safe_abstain=safe,
                                            used_read=(not safe),
                                        )
                                    )
            _write_jsonl(root / f"{arm}_{gv}.jsonl", rows)


def test_cli_parser_accepts_required_args() -> None:
    parser = fr._build_parser()
    args = parser.parse_args(
        [
            "--base",
            "b",
            "--predictive",
            "p",
            "--fit",
            "f",
            "--compact",
            "c",
            "--trained",
            "t",
            "--bridge",
            "br",
            "--feedback",
            "fb",
            "--out",
            "out",
        ]
    )
    assert args.base == Path("b")
    assert args.bridge == Path("br")
    assert args.feedback == Path("fb")
    assert args.out == Path("out")


def test_run_eval_writes_nine_jsonls_and_persists_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge_dir = tmp_path / "j684"
    feedback_dir = tmp_path / "j687"
    out_dir = tmp_path / "out"
    _write_bridge_npz(bridge_dir, "prediction", "p1", fill=1.0)
    _write_bridge_npz(feedback_dir, "feedback", "p1", fill=2.0)

    seen_calls: List[Tuple[str, float]] = []

    def vb_step(bundle, obs, state, *, arm="prediction"):
        assert arm == "prediction"
        val = float(np.asarray(bundle["bridge"])[0, 0])
        seen_calls.append(("vb", val))
        return {"state": state, "action": 0}

    def fb_step(bundle, obs, state):
        val = float(np.asarray(bundle["bridge"])[0, 0])
        seen_calls.append(("fb", val))
        return {"state": state, "action": 1}

    mock_vb = SimpleNamespace(
        load_bundle=lambda *a, **kw: {"h0": np.zeros(71, dtype=np.float32)},
        step=vb_step,
    )
    mock_fb = SimpleNamespace(step=fb_step)
    mock_ll = SimpleNamespace(make_episode_encoder=lambda gv, d: (lambda x: x))

    def mock_run_memory_episode(
        *, policy_name, arm, seed, delay, order, goal, mode, params, step_fn, encode_fn
    ):
        # Invoke step_fn without jax.jit tracing issues on python dict
        step_fn(params, np.zeros(64, dtype=np.float32), np.zeros(71, dtype=np.float32))
        val = float(np.asarray(params["bridge"])[0, 0])
        is_fb = seen_calls[-1][0] == "fb"
        # cut gets fewer early? Just verify rows are written cleanly
        return _make_row(
            policy=policy_name,
            seed=seed,
            delay=delay,
            order=order,
            goal=goal,
            mode=mode,
            success=True,
            actions=(0, 2 if is_fb else 1, 3),
        )

    mock_fe = SimpleNamespace(run_memory_episode=mock_run_memory_episode)
    mock_mw = SimpleNamespace(MODES=("clean",))
    mock_ps = _make_mock_ps()

    monkeypatch.setattr(fr, "_get_visible_bridge", lambda: mock_vb)
    monkeypatch.setattr(fr, "_get_feedback_bridge", lambda: mock_fb)
    monkeypatch.setattr(fr.cl, "_get_late_live", lambda: mock_ll)
    monkeypatch.setattr(fr.cl, "_get_feedback_eval", lambda: mock_fe)
    monkeypatch.setattr(fr.cl, "_get_memory_world", lambda: mock_mw)
    monkeypatch.setattr(fr.cl, "_get_persistence_score", lambda: mock_ps)
    monkeypatch.setattr(fr.jax, "jit", lambda fn: fn)

    res = fr.run_eval(
        "b",
        "p",
        "f",
        "c",
        "t",
        bridge_dir,
        feedback_dir,
        out_dir=out_dir,
        expected_names=("p1",),
        seeds=(11,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
    )

    assert len(res["paths"]) == 9
    for key in fr.FILE_NAMES:
        assert (out_dir / fr.FILE_NAMES[key]).is_file()
    scores_path = out_dir / fr.SCORES_FILE
    assert scores_path.is_file()
    persisted = json.loads(scores_path.read_text(encoding="utf-8"))
    assert persisted["arm_mapping"] == {
        "zero": "cut",
        "state": "readout",
        "prediction": "feedback",
    }
    assert ("vb", 2.0) in seen_calls  # cut uses feedback matrix
    assert ("vb", 1.0) in seen_calls  # readout uses J684 prediction matrix
    assert ("fb", 2.0) in seen_calls  # feedback uses feedback matrix
    assert persisted["comparative_gates"]["total_later_action_changes_vs_cut"] == 2

    # Refuse overwrite on non-empty out_dir
    with pytest.raises(FileExistsError):
        fr.run_eval(
            "b",
            "p",
            "f",
            "c",
            "t",
            bridge_dir,
            feedback_dir,
            out_dir=out_dir,
            expected_names=("p1",),
            seeds=(11,),
        )


def test_score_pass_and_gate_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fr.cl, "_get_persistence_score", lambda: _make_mock_ps())

    # 1) Passing case
    pass_dir = tmp_path / "pass"
    _populate_eval_dir(
        pass_dir,
        early_fail_arms={"cut": 1, "readout": 1, "feedback": 0},
        late_fail_arms={"cut": 0, "readout": 0, "feedback": 0},
        fb_later_action=2,
        cut_later_action=1,
    )
    sc = fr.score(
        pass_dir,
        expected_policies=("p1",),
        seeds=(11,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        min_strict_groups=1,
    )
    assert sc["absolute_gates"]["pass"] is True
    assert sc["comparative_gates"]["pass"] is True
    assert sc["overall_pass"] is True

    # 2) No later action change vs cut fails comparative gate
    no_diff_dir = tmp_path / "no_diff"
    _populate_eval_dir(
        no_diff_dir,
        early_fail_arms={"cut": 1, "readout": 1, "feedback": 0},
        fb_later_action=2,
        cut_later_action=2,
    )
    sc_nd = fr.score(
        no_diff_dir,
        expected_policies=("p1",),
        seeds=(11,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        min_strict_groups=1,
    )
    assert sc_nd["absolute_gates"]["pass"] is True
    assert sc_nd["comparative_gates"]["at_least_one_later_action_change_vs_cut"] is False
    assert sc_nd["comparative_gates"]["pass"] is False
    assert sc_nd["overall_pass"] is False

    # 3) Late regression vs readout fails comparative gate
    late_reg_dir = tmp_path / "late_reg"
    _populate_eval_dir(
        late_reg_dir,
        early_fail_arms={"cut": 1, "readout": 1, "feedback": 0},
        late_fail_arms={"cut": 1, "readout": 0, "feedback": 1},
        fb_later_action=2,
        cut_later_action=1,
    )
    sc_lr = fr.score(
        late_reg_dir,
        expected_policies=("p1",),
        seeds=(11,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        min_strict_groups=0,
        success_min=0.0,
    )
    assert sc_lr["comparative_gates"]["no_late_regression_per_fit_vs_readout"] is False
    assert sc_lr["comparative_gates"]["pass"] is False

    # 4) Missing grid / JSONL raises
    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        fr.score(
            missing_dir,
            expected_policies=("p1",),
            seeds=(11,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
        )


def test_carry_requires_shared_initial_action_and_live_divergence():
    pair = fr._paired_later_action_diffs
    with pytest.raises(ValueError, match="initial action"):
        pair([{"actions": [1, 0]}], [{"actions": [2, 1]}])
    with pytest.raises(ValueError, match="lengths"):
        pair([{"actions": [1, 0]}], [{"actions": [1]}])
    assert pair([{"actions": [1, 0, 3]}], [{"actions": [1, 2]}])[
        "total_later_action_changes"
    ] == 1
