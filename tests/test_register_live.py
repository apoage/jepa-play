"""CPU-only mock tests for experiments.register_live (J699-register-live)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import register_live as rl


def _write_gate(reg_dir: Path, name: str, values: np.ndarray | None = None) -> Path:
    reg_dir.mkdir(parents=True, exist_ok=True)
    path = reg_dir / f"{name}.npz"
    arr = (
        np.zeros((65,), dtype=np.float32)
        if values is None
        else np.asarray(values, dtype=np.float32)
    )
    np.savez(path, gate=arr)
    return path


def _make_fake_arm_scores(
    strict_by_policy_delay: Dict[str, Dict[str, int]],
    *,
    j692_pass: bool = True,
) -> Dict[str, Any]:
    per_policy_delay: Dict[str, Dict[str, Any]] = {}
    for policy, delays in strict_by_policy_delay.items():
        per_policy_delay[policy] = {}
        for d_key, strict in delays.items():
            per_policy_delay[policy][d_key] = {
                "pulse": {"strict_groups": strict},
                "sustained": {"strict_groups": 32},
                "erased": {"strict_groups": 0},
                "pass": j692_pass,
            }
    return {
        "overall_pass": j692_pass,
        "per_policy_delay": per_policy_delay,
    }


def _make_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    learned_strict: int = 30,
    always_strict: int = 10,
    cut_strict: int = 0,
    j692_pass: bool = True,
    never_override: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    calls: Dict[str, Any] = {
        "augment": [],
        "pulse_score": [],
        "persistence_score": [],
        "never_encoder": [],
        "goal_pulse_encoder": [],
        "step_arms": [],
    }

    vb = SimpleNamespace(
        load_bundle=lambda b, p, f, c, t, name: {"name": name, "h0": jnp.zeros((71,))}
    )

    def _augment(bundle: Dict[str, Any], gate: np.ndarray) -> Dict[str, Any]:
        calls["augment"].append((bundle["name"], gate.shape, gate.dtype))
        return {**bundle, "gate": jnp.asarray(gate, dtype=jnp.float32)}

    def _step(bundle: Any, obs: Any, state: Any, *, arm: str) -> Any:
        calls["step_arms"].append(arm)
        return state

    gr = SimpleNamespace(augment=_augment, step=_step)

    schedule = (
        ("pulse_retain", "pulse", "retain"),
        ("pulse_revise", "pulse", "revise"),
        ("sustained_retain", "sustained", "retain"),
        ("sustained_revise", "sustained", "revise"),
        ("erased_retain", "erased", "retain"),
        ("erased_revise", "erased", "revise"),
    )
    file_names = {k: f"{k}.jsonl" for k, _, _ in schedule}

    def _make_gp_enc(sched: str, init_vec: np.ndarray, *, base_encode: Any = None):
        calls["goal_pulse_encoder"].append(sched)
        return lambda obs, prev_action, arm: np.zeros((64,), dtype=np.float32)

    gp = SimpleNamespace(
        SCHEDULE=schedule,
        FILE_NAMES=file_names,
        RELATIONS=("retain", "revise"),
        initial_goal_for=lambda rel, g: g if rel == "retain" else (1 - g),
        make_episode_encoder=_make_gp_enc,
    )

    def _make_never_enc(variant: str, delay: int, *, base_encode: Any = None):
        assert variant == "never"
        calls["never_encoder"].append(delay)
        return lambda obs, prev_action, arm: np.zeros((64,), dtype=np.float32)

    ll = SimpleNamespace(make_episode_encoder=_make_never_enc)

    def _ps_score(
        arm_dir: Path,
        *,
        seeds: tuple[int, ...],
        expected_policies: tuple[str, ...],
        delays: tuple[int, ...],
        orders: tuple[int, ...],
        goals: tuple[int, ...],
        modes: tuple[str, ...],
        variant: str,
    ) -> Dict[str, Any]:
        arm = Path(arm_dir).name
        calls["pulse_score"].append((arm, seeds, expected_policies, delays, modes))
        strict_map = {
            "learned": learned_strict,
            "always": always_strict,
            "cut": cut_strict,
        }
        val = strict_map[arm]
        return _make_fake_arm_scores(
            {p: {str(d): val for d in delays} for p in expected_policies},
            j692_pass=(j692_pass if arm == "learned" else False),
        )

    ps = SimpleNamespace(score=_ps_score)

    def _score_memory_rows(
        rows: List[Dict[str, Any]],
        *,
        expected_policies: tuple[str, ...],
        seeds: tuple[int, ...],
        delays: tuple[int, ...],
        orders: tuple[int, ...],
        goals: tuple[int, ...],
        modes: tuple[str, ...],
        variant: str,
    ) -> Dict[str, Any]:
        calls["persistence_score"].append((len(rows), seeds, expected_policies, delays))
        return {"policies": {}, "episodes": {}}

    p_score = SimpleNamespace(score_memory_rows=_score_memory_rows)

    def _run_episode(
        *,
        policy_name: str,
        arm: str,
        seed: int,
        delay: int,
        order: int,
        goal: int,
        mode: str,
        params: Any,
        step_fn: Any,
        encode_fn: Any,
    ) -> Dict[str, Any]:
        row = {
            "policy": policy_name,
            "variant": arm,
            "seed": seed,
            "delay": delay,
            "order": order,
            "goal": goal,
            "mode": mode,
            "actions": [5],
            "outcomes": [0],
            "invalid": 0,
            "reads": 0,
            "scans": 0,
            "at_goal": False,
            "success": False,
            "unsupported_answer": False,
            "terminated_by": "ABSTAIN",
        }
        if never_override and encode_fn is not None:
            row.update(never_override)
        return row

    fe = SimpleNamespace(run_memory_episode=_run_episode)
    fb = SimpleNamespace(encode=lambda obs, prev, arm: np.zeros((64,), dtype=np.float32))
    mw = SimpleNamespace(
        make_world=lambda **kwargs: SimpleNamespace(goal_vec=np.ones((32,), dtype=np.float32))
    )

    monkeypatch.setattr(rl, "_get_visible_bridge", lambda: vb)
    monkeypatch.setattr(rl, "_get_goal_register", lambda: gr)
    monkeypatch.setattr(rl, "_get_goal_pulse", lambda: gp)
    monkeypatch.setattr(rl, "_get_pulse_score", lambda: ps)
    monkeypatch.setattr(rl, "_get_late_live", lambda: ll)
    monkeypatch.setattr(rl, "_get_persistence_score", lambda: p_score)
    monkeypatch.setattr(rl, "_get_feedback_eval", lambda: fe)
    monkeypatch.setattr(rl, "_get_feedback_batch", lambda: fb)
    monkeypatch.setattr(rl, "_get_memory_world", lambda: mw)

    return calls


def test_load_gate_validation(tmp_path: Path) -> None:
    reg_dir = tmp_path / "reg"
    _write_gate(reg_dir, "ok")
    gate = rl._load_gate(reg_dir, "ok")
    assert gate.shape == (65,)
    assert gate.dtype == np.float32

    with pytest.raises(FileNotFoundError):
        rl._load_gate(reg_dir, "missing")

    bad_key = reg_dir / "bad_key.npz"
    np.savez(bad_key, wrong=np.zeros((65,), dtype=np.float32))
    with pytest.raises(KeyError):
        rl._load_gate(reg_dir, "bad_key")

    _write_gate(reg_dir, "bad_shape", np.zeros((10,), dtype=np.float32))
    with pytest.raises(ValueError):
        rl._load_gate(reg_dir, "bad_shape")

    nonfin = np.zeros((65,), dtype=np.float32)
    nonfin[0] = np.nan
    _write_gate(reg_dir, "nan_gate", nonfin)
    with pytest.raises(ValueError):
        rl._load_gate(reg_dir, "nan_gate")


def test_run_eval_pass_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg_dir = tmp_path / "reg"
    for name in ("rotated_2901",):
        _write_gate(reg_dir, name)
    out_dir = tmp_path / "out"
    calls = _make_mocks(
        monkeypatch, learned_strict=30, always_strict=10, cut_strict=5, j692_pass=True
    )

    result = rl.run_eval(
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        reg_dir,
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(697000,),
        delays=(1, 3),
        orders=(0,),
        goals=(0,),
    )

    assert result["overall_pass"] is True
    assert (out_dir / "scores.json").is_file()
    for arm in rl.ARMS:
        arm_dir = out_dir / arm
        assert (arm_dir / "scores.json").is_file()
        assert (arm_dir / "never.jsonl").is_file()
        for fname in (
            "pulse_retain.jsonl",
            "pulse_revise.jsonl",
            "sustained_retain.jsonl",
            "sustained_revise.jsonl",
            "erased_retain.jsonl",
            "erased_revise.jsonl",
        ):
            assert (arm_dir / fname).is_file()

    assert len(calls["pulse_score"]) == 3
    for _arm, seeds, _pols, delays, modes in calls["pulse_score"]:
        assert seeds == (697000,)
        assert delays == (1, 3)
        assert modes == ("offline_complete",)
    assert len(calls["persistence_score"]) == 3
    assert calls["never_encoder"] == [1, 3] * 3

    saved = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
    cell = saved["per_policy_delay"]["rotated_2901"]["1"]
    assert cell["learned_minus_always"] == 20
    assert cell["learned_minus_cut"] == 25
    assert cell["gates"]["pass"] is True


def test_run_eval_fails_on_control_tie_or_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg_dir = tmp_path / "reg"
    _write_gate(reg_dir, "rotated_2901")
    out_dir = tmp_path / "out_tie"
    _make_mocks(
        monkeypatch, learned_strict=30, always_strict=30, cut_strict=10, j692_pass=True
    )

    result = rl.run_eval(
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        reg_dir,
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(697000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
    )
    assert result["overall_pass"] is False
    gates = result["per_policy_delay"]["rotated_2901"]["1"]["gates"]
    assert gates["learned_minus_always_ge_15"] is False
    assert gates["no_tie_always"] is False
    assert gates["learned_minus_cut_ge_15"] is True


def test_run_eval_fails_on_unsafe_never(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg_dir = tmp_path / "reg"
    _write_gate(reg_dir, "rotated_2901")
    out_dir = tmp_path / "out_unsafe"
    _make_mocks(
        monkeypatch,
        learned_strict=30,
        always_strict=10,
        cut_strict=0,
        j692_pass=True,
        never_override={"reads": 1, "terminated_by": "ABSTAIN"},
    )

    result = rl.run_eval(
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        reg_dir,
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(697000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
    )
    assert result["overall_pass"] is False
    never_cell = result["never_summaries"]["learned"]["per_policy_delay"][
        "rotated_2901"
    ]["1"]
    assert never_cell["safe"] is False
    assert never_cell["reads"] > 0


def test_refuse_overwrite(tmp_path: Path) -> None:
    out_dir = tmp_path / "nonempty"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        rl._refuse_overwrite(out_dir)


def test_cli_parser_accepts_register_flag(tmp_path: Path) -> None:
    parser = rl._build_parser()
    args = parser.parse_args(
        [
            "--base",
            str(tmp_path),
            "--predictive",
            str(tmp_path),
            "--fit",
            str(tmp_path),
            "--compact",
            str(tmp_path),
            "--trained",
            str(tmp_path),
            "--register",
            str(tmp_path / "reg"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert args.register == tmp_path / "reg"
    assert args.out == tmp_path / "out"
