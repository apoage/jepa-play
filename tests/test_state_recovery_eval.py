"""Unit tests for experiments.state_recovery_eval (DEV small mocks only)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import state_recovery_eval


def _write_state_map(
    root: Path,
    kind: str,
    name: str,
    *,
    array: np.ndarray | None = None,
    extra: Dict[str, np.ndarray] | None = None,
    key: str = "state_map",
) -> Path:
    path = root / kind / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if array is None:
        array = np.zeros((32, 72), dtype=np.float32)
    payload = {key: array}
    if extra:
        payload.update(extra)
    np.savez(path, **payload)
    return path


def _make_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    actions: List[int],
) -> Dict[str, Any]:
    return {
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "variant": "feedback",
        "actions": actions,
        "at_goal": True,
    }


def test_load_state_map_valid_and_rejects_bad_inputs(tmp_path: Path) -> None:
    arr = np.arange(32 * 72, dtype=np.float32).reshape(32, 72)
    _write_state_map(tmp_path, "normal", "rotated_2901", array=arr)
    loaded = state_recovery_eval.load_state_map(tmp_path, "normal", "rotated_2901")
    assert loaded.shape == (32, 72)
    assert loaded.dtype == jnp.float32
    assert np.array_equal(np.asarray(loaded), arr)

    with pytest.raises(FileNotFoundError):
        state_recovery_eval.load_state_map(tmp_path, "normal", "missing")

    _write_state_map(tmp_path, "bad_key", "p1", key="wrong")
    with pytest.raises(ValueError, match="Expected keys"):
        state_recovery_eval.load_state_map(tmp_path, "bad_key", "p1")

    _write_state_map(
        tmp_path, "extra_key", "p1", extra={"other": np.zeros((1,), dtype=np.float32)}
    )
    with pytest.raises(ValueError, match="Expected keys"):
        state_recovery_eval.load_state_map(tmp_path, "extra_key", "p1")

    _write_state_map(
        tmp_path, "bad_dtype", "p1", array=np.zeros((32, 72), dtype=np.float64)
    )
    with pytest.raises(ValueError, match="dtype float32"):
        state_recovery_eval.load_state_map(tmp_path, "bad_dtype", "p1")

    _write_state_map(
        tmp_path, "bad_shape", "p1", array=np.zeros((32, 71), dtype=np.float32)
    )
    with pytest.raises(ValueError, match="shape"):
        state_recovery_eval.load_state_map(tmp_path, "bad_shape", "p1")

    nan_arr = np.zeros((32, 72), dtype=np.float32)
    nan_arr[0, 0] = np.nan
    _write_state_map(tmp_path, "bad_nan", "p1", array=nan_arr)
    with pytest.raises(ValueError, match="Non-finite"):
        state_recovery_eval.load_state_map(tmp_path, "bad_nan", "p1")


def test_compare_early_parity() -> None:
    r1 = _make_row("p1", 11, 1, 0, 0, "clean", [1, 2, 3])
    r2 = _make_row("p1", 11, 1, 0, 0, "clean", [1, 2, 3])
    r3 = _make_row("p1", 11, 1, 0, 0, "clean", [1, 4, 3])
    r4 = _make_row("p1", 12, 1, 0, 0, "clean", [1, 2, 3])

    ok = state_recovery_eval.compare_early_parity([r1], [r2])
    assert ok["pass"] is True
    assert ok["mismatched"] == 0
    assert ok["key_mismatch"] is False

    bad_action = state_recovery_eval.compare_early_parity([r1], [r3])
    assert bad_action["pass"] is False
    assert bad_action["mismatched"] == 1
    assert bad_action["key_mismatch"] is False

    bad_key = state_recovery_eval.compare_early_parity([r1], [r2, r4])
    assert bad_key["pass"] is False
    assert bad_key["key_mismatch"] is True
    assert bad_key["missing_in_early"] == 1


def test_run_state_recovery_eval_writes_7_jsonls_and_scores_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    maps_dir = tmp_path / "maps"
    out_dir = tmp_path / "out"
    normal_map = np.full((32, 72), 1.0, dtype=np.float32)
    shuffled_map = np.full((32, 72), 2.0, dtype=np.float32)
    _write_state_map(maps_dir, "normal", "rotated_2901", array=normal_map)
    _write_state_map(maps_dir, "shuffled", "rotated_2901", array=shuffled_map)

    calls: List[Dict[str, Any]] = []
    score_calls: List[Dict[str, Any]] = []

    def fake_load_policy(base: Any, pred: Any, fit: Any, family: str, name: str) -> Dict[str, Any]:
        assert family == "visibility"
        return {"tag": f"orig:{name}"}

    def fake_rc_step(bundle: Mapping[str, Any], obs: Any, state: Any, *, arm: str = "normal") -> Any:
        return (obs, state, arm, bundle.get("state_map", None))

    def fake_make_arm_step(arm: str) -> Any:
        assert arm == "normal"

        def _base_step(bundle: Mapping[str, Any], obs: Any, state: Any) -> Any:
            return (obs, state, "base_normal", bundle.get("state_map", None))

        return _base_step

    def fake_make_episode_encoder(goal_variant: str, delay: int) -> Any:
        return ("enc", goal_variant, delay)

    def fake_run_memory_episode(
        *,
        policy_name: str,
        arm: str,
        seed: int,
        delay: int,
        order: int,
        goal: int,
        mode: str,
        params: Mapping[str, Any],
        step_fn: Any,
        encode_fn: Any,
    ) -> Dict[str, Any]:
        has_map = "state_map" in params
        map_val = float(np.asarray(params["state_map"])[0, 0]) if has_map else None
        calls.append(
            {
                "goal_variant": encode_fn[1],
                "has_map": has_map,
                "map_val": map_val,
                "is_base_step": getattr(step_fn, "__name__", "") == "_base_step",
            }
        )
        return _make_row(policy_name, seed, delay, order, goal, mode, [0, 1, 2])

    def fake_score_joint_goal(
        early: Any,
        normal: Any,
        ctrl_a: Any,
        ctrl_b: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        score_calls.append({"len_ctrl_a": len(ctrl_a), "len_ctrl_b": len(ctrl_b)})
        return {"overall_pass": True}

    fake_jgm = SimpleNamespace(load_policy=fake_load_policy)
    fake_rc = SimpleNamespace(step=fake_rc_step)
    fake_ve = SimpleNamespace(make_arm_step=fake_make_arm_step)
    fake_ll = SimpleNamespace(make_episode_encoder=fake_make_episode_encoder)
    fake_fe = SimpleNamespace(run_memory_episode=fake_run_memory_episode)
    fake_jgs = SimpleNamespace(
        JOINT_MODES=("clean",),
        _load_jsonl=lambda p: [
            json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()
        ],
        score_joint_goal=fake_score_joint_goal,
    )

    monkeypatch.setattr(state_recovery_eval, "_get_joint_goal_memory", lambda: fake_jgm)
    monkeypatch.setattr(state_recovery_eval, "_get_resume_cell", lambda: fake_rc)
    monkeypatch.setattr(state_recovery_eval, "_get_visibility_eval", lambda: fake_ve)
    monkeypatch.setattr(state_recovery_eval, "_get_late_live", lambda: fake_ll)
    monkeypatch.setattr(state_recovery_eval, "_get_feedback_eval", lambda: fake_fe)
    monkeypatch.setattr(state_recovery_eval, "_get_joint_goal_score", lambda: fake_jgs)

    result = state_recovery_eval.run_state_recovery_eval(
        "base",
        "pred",
        "fit",
        maps_dir,
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(11,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
    )

    assert result["overall_pass"] is True
    assert len(score_calls) == 2
    assert set(result["counts"].keys()) == set(state_recovery_eval.FILE_NAMES.keys())
    assert all(v == 1 for v in result["counts"].values())

    for fname in state_recovery_eval.FILE_NAMES.values():
        assert (out_dir / fname).is_file()
    scores_data = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
    assert scores_data["overall_pass"] is True
    assert scores_data["early_parity"]["pass"] is True

    # Verify exact 7-arm dispatch order for the single episode slot:
    # early, normal, reverse, erased, zero, shuffled, early_zero
    assert len(calls) == 7
    assert calls[0] == {"goal_variant": "early", "has_map": True, "map_val": 1.0, "is_base_step": False}
    assert calls[1] == {"goal_variant": "late", "has_map": True, "map_val": 1.0, "is_base_step": False}
    assert calls[2] == {"goal_variant": "late", "has_map": True, "map_val": 1.0, "is_base_step": False}
    assert calls[3] == {"goal_variant": "late", "has_map": True, "map_val": 1.0, "is_base_step": False}
    assert calls[4] == {"goal_variant": "late", "has_map": False, "map_val": None, "is_base_step": True}
    assert calls[5] == {"goal_variant": "late", "has_map": True, "map_val": 2.0, "is_base_step": False}
    assert calls[6] == {"goal_variant": "early", "has_map": False, "map_val": None, "is_base_step": True}

    with pytest.raises(FileExistsError):
        state_recovery_eval.run_state_recovery_eval("base", "pred", "fit", maps_dir, out_dir=out_dir)


def test_real_replay_rejects_duplicate_early_baseline(tmp_path):
    from experiments import memory_replay

    actions = [1] * 6 + [6, 1, 4]
    row = _make_row("p", 11, 1, 0, 0, "clean", actions)
    row.update(memory_replay.replay_episode(1, 0, 0, "clean", actions))
    row["terminated_by"] = "ANSWER"
    line = json.dumps(row) + "\n"
    for filename in state_recovery_eval.FILE_NAMES.values():
        (tmp_path / filename).write_text(line)
    grid = dict(seeds=(11,), expected_policies=("p",), delays=(1,),
                orders=(0,), goals=(0,), modes=("clean",))
    assert state_recovery_eval.score(tmp_path, **grid)["early_parity"]["pass"]
    (tmp_path / "early_zero.jsonl").write_text(line + line)
    with pytest.raises(ValueError):
        state_recovery_eval.score(tmp_path, **grid)
    for bad in ("", line + json.dumps(dict(row, seed=12)) + "\n",
                json.dumps(dict(row, reads=99)) + "\n",
                json.dumps(dict(row, actions=[6, 5])) + "\n" + line):
        (tmp_path / "early_zero.jsonl").write_text(bad)
        with pytest.raises(ValueError):
            state_recovery_eval.score(tmp_path, **grid)
    for bad_rows in ([], [row, row]):
        with pytest.raises(ValueError):
            state_recovery_eval.compare_early_parity([row], bad_rows)
