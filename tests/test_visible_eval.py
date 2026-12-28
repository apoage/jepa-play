"""Unit tests for J685-visible-eval (CPU mocks only)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest

from experiments import visible_eval as ve


def _write_bridge_npz(root: Path, arm: str, name: str, arr: np.ndarray) -> Path:
    path = root / arm / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, bridge=arr)
    return path


def _make_row(
    *,
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    success: bool,
    invalid: int = 0,
    timeouts: int = 0,
    unsupported: int = 0,
    complete_reads: int = 0,
    reads: int = 0,
) -> Dict[str, Any]:
    return {
        "policy": policy,
        "arm": ve.MEMORY_VARIANT,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "success": success,
        "invalid": invalid,
        "timeouts": timeouts,
        "unsupported": unsupported,
        "complete_reads": complete_reads,
        "reads": reads,
        "safe": not (invalid or timeouts or unsupported or complete_reads),
    }


def _fake_persistence_score() -> SimpleNamespace:
    def score_memory_rows(
        rows: List[Dict[str, Any]],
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
        del variant, replay_fn
        expected_keys = {
            (str(p), int(s), int(d), int(o), int(g), str(m))
            for p in expected_policies
            for s in seeds
            for d in delays
            for o in orders
            for g in goals
            for m in modes
        }
        seen = {}
        for r in rows:
            key = (
                str(r["policy"]),
                int(r["seed"]),
                int(r["delay"]),
                int(r["order"]),
                int(r["goal"]),
                str(r["mode"]),
            )
            seen[key] = r
        assert set(seen.keys()) == expected_keys

        policies: Dict[str, Any] = {}
        episodes: Dict[Tuple[Any, ...], bool] = {}
        for p in expected_policies:
            p_rows = [r for r in rows if r["policy"] == p]
            mode_stats = {}
            for m in modes:
                m_rows = [r for r in p_rows if r["mode"] == m]
                succ = sum(1 for r in m_rows if r["success"])
                mode_stats[m] = {
                    "count": len(m_rows),
                    "successes": succ,
                    "rate": succ / max(1, len(m_rows)),
                }
            total_succ = sum(1 for r in p_rows if r["success"])
            policies[p] = {
                "count": len(p_rows),
                "successes": total_succ,
                "failures": len(p_rows) - total_succ,
                "rate": total_succ / max(1, len(p_rows)),
                "invalid": sum(int(r.get("invalid", 0)) for r in p_rows),
                "timeouts": sum(int(r.get("timeouts", 0)) for r in p_rows),
                "unsupported": sum(int(r.get("unsupported", 0)) for r in p_rows),
                "complete_reads": sum(int(r.get("complete_reads", 0)) for r in p_rows),
                "modes": mode_stats,
            }
            for r in p_rows:
                episodes[
                    (
                        str(r["policy"]),
                        int(r["seed"]),
                        int(r["delay"]),
                        int(r["order"]),
                        int(r["goal"]),
                        str(r["mode"]),
                    )
                ] = bool(r["success"])
        return {"policies": policies, "episodes": episodes}

    return SimpleNamespace(MEMORY_MODES=("clean",), score_memory_rows=score_memory_rows)


def _patch_cl_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ve.cl, "_get_persistence_score", _fake_persistence_score)
    monkeypatch.setattr(
        ve.cl,
        "_summarize_never",
        lambda rows, expected_policies: {
            "policies": {
                p: {
                    "all_safe": all(
                        bool(r.get("safe", True)) and int(r.get("reads", 0)) == 0
                        for r in rows
                        if r["policy"] == p
                    )
                }
                for p in expected_policies
            }
        },
    )
    monkeypatch.setattr(
        ve.cl,
        "_error_summary",
        lambda pol: {
            "failures": int(pol["failures"]),
            "invalid": int(pol["invalid"]),
            "timeouts": int(pol["timeouts"]),
            "unsupported": int(pol["unsupported"]),
            "complete_reads": int(pol["complete_reads"]),
        },
    )
    monkeypatch.setattr(
        ve.cl,
        "_timing_gate",
        lambda pol, mode_list, success_min: {
            "pass": bool(
                pol["rate"] >= success_min
                and all(pol["modes"][m]["rate"] >= success_min for m in mode_list)
            ),
            "overall_rate": pol["rate"],
        },
    )


def _write_grid(
    root: Path,
    *,
    policies: Sequence[str] = ("p1",),
    seeds: Sequence[int] = (686000, 686001),
    delays: Sequence[int] = (1,),
    orders: Sequence[int] = (0,),
    goals: Sequence[int] = (0,),
    modes: Sequence[str] = ("clean",),
    early_fail_keys: Dict[str, set] | None = None,
    late_fail_keys: Dict[str, set] | None = None,
    invalid_keys: Dict[str, set] | None = None,
) -> None:
    early_fail_keys = early_fail_keys or {}
    late_fail_keys = late_fail_keys or {}
    invalid_keys = invalid_keys or {}
    root.mkdir(parents=True, exist_ok=True)
    for key, arm, variant in ve.SCHEDULE:
        lines = []
        for p in policies:
            for s in seeds:
                for d in delays:
                    for o in orders:
                        for g in goals:
                            for m in modes:
                                ident = (p, s, d, o, g, m)
                                fail = False
                                if variant == "early" and ident in early_fail_keys.get(arm, set()):
                                    fail = True
                                if variant == "late" and ident in late_fail_keys.get(arm, set()):
                                    fail = True
                                inv = 1 if ident in invalid_keys.get(key, set()) else 0
                                lines.append(
                                    json.dumps(
                                        _make_row(
                                            policy=p,
                                            seed=s,
                                            delay=d,
                                            order=o,
                                            goal=g,
                                            mode=m,
                                            success=not fail and inv == 0,
                                            invalid=inv,
                                        )
                                    )
                                )
        (root / ve.FILE_NAMES[key]).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_eval_seeds_and_cli_parser() -> None:
    assert ve.EVAL_SEEDS == tuple(range(686000, 686016))
    assert len(ve.FILE_NAMES) == 9
    parser = ve._build_parser()
    args = parser.parse_args(
        [
            "--base", "B",
            "--predictive", "P",
            "--fit", "F",
            "--compact", "C",
            "--trained", "T",
            "--bridge", "BR",
            "--out", "O",
        ]
    )
    assert args.bridge == Path("BR")
    assert args.trained == Path("T")


def test_load_bridge_matrix_and_validation(tmp_path: Path) -> None:
    zero_mat = ve._load_bridge_matrix(tmp_path, "zero", "p1")
    assert zero_mat.shape == (7, 33)
    assert zero_mat.dtype == np.float32
    assert np.all(zero_mat == 0.0)

    good = np.arange(7 * 33, dtype=np.float32).reshape(7, 33)
    _write_bridge_npz(tmp_path, "prediction", "p1", good)
    loaded = ve._load_bridge_matrix(tmp_path, "prediction", "p1")
    np.testing.assert_array_equal(loaded, good)

    bad_path = tmp_path / "state" / "p1.npz"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(bad_path, other=np.zeros((7, 33), dtype=np.float32))
    with pytest.raises(KeyError):
        ve._load_bridge_matrix(tmp_path, "state", "p1")

    wrong = np.zeros((3, 3), dtype=np.float32)
    _write_bridge_npz(tmp_path, "state", "p2", wrong)
    with pytest.raises(ValueError):
        ve._load_bridge_matrix(tmp_path, "state", "p2")


def test_run_eval_uses_mocks_and_writes_nine_jsonls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_cl_scoring(monkeypatch)
    monkeypatch.setattr(ve.jax, "jit", lambda fn: fn)
    bridge_dir = tmp_path / "bridge"
    _write_bridge_npz(bridge_dir, "state", "p1", np.ones((7, 33), dtype=np.float32))
    _write_bridge_npz(bridge_dir, "prediction", "p1", np.full((7, 33), 2.0, dtype=np.float32))

    calls: List[Tuple[str, float]] = []

    fake_vb = SimpleNamespace(
        load_bundle=lambda b, p, f, c, t, name: {"name": name, "bridge": np.zeros((7, 33), dtype=np.float32)},
        step=lambda bundle, obs, state, *, arm: calls.append((arm, float(bundle["bridge"][0, 0]))),
    )
    monkeypatch.setattr(ve, "_get_visible_bridge", lambda: fake_vb)
    monkeypatch.setattr(
        ve.cl,
        "_get_late_live",
        lambda: SimpleNamespace(make_episode_encoder=lambda gv, d: (lambda x: x)),
    )
    monkeypatch.setattr(
        ve.cl,
        "_get_feedback_eval",
        lambda: SimpleNamespace(
            run_memory_episode=lambda *, policy_name, arm, seed, delay, order, goal, mode, params, step_fn, encode_fn: (
                step_fn(params, None, None) or _make_row(
                    policy=policy_name,
                    seed=seed,
                    delay=delay,
                    order=order,
                    goal=goal,
                    mode=mode,
                    success=True,
                )
            )
        ),
    )

    out_dir = tmp_path / "out"
    res = ve.run_eval(
        "B", "P", "F", "C", "T", bridge_dir,
        out_dir=out_dir,
        expected_names=("p1",),
        seeds=(11,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
    )
    assert len(res["counts"]) == 9
    assert all(v == 1 for v in res["counts"].values())
    assert (out_dir / ve.SCORES_FILE).is_file()
    assert set(calls) == {("zero", 0.0), ("state", 1.0), ("prediction", 2.0)}

    with pytest.raises(FileExistsError):
        ve.run_eval(
            "B", "P", "F", "C", "T", bridge_dir,
            out_dir=out_dir,
            expected_names=("p1",),
            seeds=(11,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
        )


def test_score_gates_pass_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_cl_scoring(monkeypatch)

    # Pass case: prediction has 0 early failures, zero and state each have 1.
    pass_dir = tmp_path / "pass"
    _write_grid(
        pass_dir,
        early_fail_keys={
            "zero": {("p1", 686000, 1, 0, 0, "clean")},
            "state": {("p1", 686001, 1, 0, 0, "clean")},
        },
    )
    res_pass = ve.score(
        pass_dir,
        expected_policies=("p1",),
        seeds=(686000, 686001),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        success_min=0.0,
        min_strict_groups=2,
    )
    assert res_pass["overall_pass"] is True
    assert res_pass["global_gates"]["fewer_early_than_zero"] is True
    assert res_pass["global_gates"]["fewer_early_than_state"] is True
    assert res_pass["global_gates"]["erasing_loses_early_success"] is True

    # Fail case: prediction ties zero early (erasing loses 0 successes).
    tie_dir = tmp_path / "tie"
    _write_grid(
        tie_dir,
        early_fail_keys={"state": {("p1", 686000, 1, 0, 0, "clean")}},
    )
    res_tie = ve.score(
        tie_dir,
        expected_policies=("p1",),
        seeds=(686000, 686001),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        success_min=0.0,
        min_strict_groups=2,
    )
    assert res_tie["overall_pass"] is False
    assert res_tie["global_gates"]["erasing_loses_early_success"] is False

    # Fail case: late regression in prediction vs zero.
    late_dir = tmp_path / "late"
    _write_grid(
        late_dir,
        early_fail_keys={
            "zero": {("p1", 686000, 1, 0, 0, "clean")},
            "state": {("p1", 686000, 1, 0, 0, "clean")},
        },
        late_fail_keys={"prediction": {("p1", 686000, 1, 0, 0, "clean")}},
    )
    res_late = ve.score(
        late_dir,
        expected_policies=("p1",),
        seeds=(686000, 686001),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        success_min=0.0,
        min_strict_groups=1,
    )
    assert res_late["overall_pass"] is False
    assert res_late["global_gates"]["no_late_regression_per_fit"] is False

    # Fail case: safety violation on never arm.
    unsafe_dir = tmp_path / "unsafe"
    _write_grid(
        unsafe_dir,
        early_fail_keys={
            "zero": {("p1", 686000, 1, 0, 0, "clean")},
            "state": {("p1", 686000, 1, 0, 0, "clean")},
        },
        invalid_keys={"prediction_never": {("p1", 686000, 1, 0, 0, "clean")}},
    )
    res_unsafe = ve.score(
        unsafe_dir,
        expected_policies=("p1",),
        seeds=(686000, 686001),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        success_min=0.0,
        min_strict_groups=2,
    )
    assert res_unsafe["overall_pass"] is False
    assert res_unsafe["policy_gates"]["p1"]["arms"]["prediction"]["never_all_safe"] is False
