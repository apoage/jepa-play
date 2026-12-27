"""CPU-only unit tests for experiments.timing_eval using synthetic arrays and mocks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import timing_eval


def _make_orig_bundle() -> Dict[str, Any]:
    return {
        "h0": jnp.zeros((145,), dtype=jnp.float32),
        "base": {
            "w1": jnp.ones((4, 3), dtype=jnp.float32),
            "b1": jnp.full((4,), 0.5, dtype=jnp.float32),
        },
        "params": {"p": jnp.zeros((2,), dtype=jnp.float32)},
        "target": {"t": jnp.zeros((2,), dtype=jnp.float32)},
        "read_map": jnp.zeros((7, 66), dtype=jnp.float32),
    }


def _save_trained_npz(path: Path, **overrides: Any) -> None:
    arrays: Dict[str, Any] = {
        "w1": np.ones((4, 3), dtype=np.float32),
        "b1": np.full((4,), 0.5, dtype=np.float32),
        "read_map": np.full((7, 66), 0.25, dtype=np.float32),
    }
    arrays.update(overrides)
    np.savez(path, **arrays)


def test_load_trained_bundle_valid_and_recomputes_h0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig = _make_orig_bundle()
    _save_trained_npz(tmp_path / "rotated_2901.npz")

    called: List[Any] = []

    def _fake_initial_state(base: Any, params: Any) -> jnp.ndarray:
        called.append((base, params))
        return jnp.full((145,), 0.125, dtype=jnp.float32)

    fake_cell = SimpleNamespace(initial_state=_fake_initial_state)
    monkeypatch.setattr(timing_eval, "_get_visibility_cell", lambda: fake_cell)

    bundle = timing_eval.load_trained_bundle(tmp_path, "rotated_2901", orig)
    assert len(called) == 1
    assert bundle["h0"].shape == (145,)
    assert float(bundle["h0"][0]) == pytest.approx(0.125)
    assert np.allclose(np.asarray(bundle["base"]["w1"]), 1.0)
    assert np.allclose(np.asarray(bundle["read_map"]), 0.25)
    assert bundle["params"] is orig["params"]
    assert bundle["target"] is orig["target"]


@pytest.mark.parametrize(
    "case,overrides",
    [
        ("extra_key", {"extra": np.zeros((1,), dtype=np.float32)}),
        ("bad_dtype", {"b1": np.zeros((4,), dtype=np.float64)}),
        ("bad_shape", {"read_map": np.zeros((7, 65), dtype=np.float32)}),
        ("non_finite", {"w1": np.full((4, 3), np.nan, dtype=np.float32)}),
        ("changed_alignment", {"w1": np.zeros((4, 3), dtype=np.float32)}),
    ],
)
def test_load_trained_bundle_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    overrides: Dict[str, Any],
) -> None:
    orig = _make_orig_bundle()
    _save_trained_npz(tmp_path / "rotated_2901.npz", **overrides)
    fake_cell = SimpleNamespace(
        initial_state=lambda base, params: jnp.zeros((145,), dtype=jnp.float32)
    )
    monkeypatch.setattr(timing_eval, "_get_visibility_cell", lambda: fake_cell)

    with pytest.raises(ValueError):
        timing_eval.load_trained_bundle(tmp_path, "rotated_2901", orig)


def test_load_trained_bundle_rejects_missing_key(tmp_path: Path) -> None:
    orig = _make_orig_bundle()
    np.savez(
        tmp_path / "rotated_2901.npz",
        w1=np.ones((4, 3), dtype=np.float32),
        read_map=np.zeros((7, 66), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Key mismatch"):
        timing_eval.load_trained_bundle(tmp_path, "rotated_2901", orig)


def _fake_jgs_report(
    *,
    overall_pass: bool = True,
    early_rate: float = 1.0,
    early_mode_rate: float = 1.0,
    unsupported: int = 0,
    invalid: int = 0,
    timeouts: int = 0,
    complete_reads: int = 0,
    policies: tuple[str, ...] = ("rotated_2901",),
    modes: tuple[str, ...] = ("clean",),
) -> Dict[str, Any]:
    return {
        "overall_pass": overall_pass,
        "policies": {
            p: {
                "conditions": {
                    "early": {
                        "overall": {
                            "success_rate": early_rate,
                            "unsupported": unsupported,
                            "invalid": invalid,
                            "timeouts": timeouts,
                        },
                        "by_mode": {m: {"success_rate": early_mode_rate} for m in modes},
                        "complete_reads": complete_reads,
                    }
                }
            }
            for p in policies
        },
    }


def test_score_calls_joint_goal_score_twice_and_checks_early_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, fname in timing_eval.FILE_NAMES.items():
        (tmp_path / fname).write_text(json.dumps({"tag": key}) + "\n", encoding="utf-8")

    calls: List[tuple[str, str, str, str]] = []

    def _fake_score_joint_goal(
        early_rows: Any,
        normal_rows: Any,
        reverse_rows: Any,
        erased_rows: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        tags = (
            list(early_rows)[0]["tag"],
            list(normal_rows)[0]["tag"],
            list(reverse_rows)[0]["tag"],
            list(erased_rows)[0]["tag"],
        )
        calls.append(tags)
        return _fake_jgs_report()

    fake_jgs = SimpleNamespace(
        JOINT_MODES=("clean",),
        _load_jsonl=lambda p: [json.loads(p.read_text(encoding="utf-8").strip())],
        score_joint_goal=_fake_score_joint_goal,
    )
    monkeypatch.setattr(timing_eval, "_get_joint_goal_score", lambda: fake_jgs)

    report = timing_eval.score(
        tmp_path,
        expected_policies=("rotated_2901",),
        seeds=(642000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
    )
    assert calls == [
        ("early", "normal", "reverse", "erased"),
        ("untrained_early", "normal", "untrained", "erased"),
    ]
    assert report["overall_pass"] is True
    assert report["early_gates"]["rotated_2901"]["early_pass"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"early_rate": 0.98},
        {"early_mode_rate": 0.98},
        {"unsupported": 1},
        {"invalid": 1},
        {"timeouts": 1},
        {"complete_reads": 1},
    ],
)
def test_score_early_gate_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kwargs: Dict[str, Any]
) -> None:
    for key, fname in timing_eval.FILE_NAMES.items():
        (tmp_path / fname).write_text(json.dumps({"tag": key}) + "\n", encoding="utf-8")

    fake_jgs = SimpleNamespace(
        JOINT_MODES=("clean",),
        _load_jsonl=lambda p: [json.loads(p.read_text(encoding="utf-8").strip())],
        score_joint_goal=lambda *a, **k: _fake_jgs_report(**kwargs),
    )
    monkeypatch.setattr(timing_eval, "_get_joint_goal_score", lambda: fake_jgs)

    report = timing_eval.score(
        tmp_path,
        expected_policies=("rotated_2901",),
        seeds=(642000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
    )
    assert report["overall_pass"] is False
    assert report["early_gates"]["rotated_2901"]["early_pass"] is False


def test_run_eval_writes_six_jsonls_and_scores_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig = _make_orig_bundle()
    trained_dir = tmp_path / "trained"
    trained_dir.mkdir()
    _save_trained_npz(trained_dir / "rotated_2901.npz")

    out_dir = tmp_path / "out"
    seen: List[tuple[str, str, bool]] = []

    fake_jgm = SimpleNamespace(
        load_policy=lambda b, p, f, fam, name: orig,
        make_step=lambda fam, arm: (lambda *a: arm),
    )
    fake_cell = SimpleNamespace(
        initial_state=lambda base, params: jnp.zeros((145,), dtype=jnp.float32)
    )
    fake_ll = SimpleNamespace(make_episode_encoder=lambda gv, d: (gv, d))

    def _fake_run_memory_episode(**kwargs: Any) -> Dict[str, Any]:
        is_trained = float(kwargs["params"]["read_map"][0, 0]) != 0.0
        seen.append((kwargs["encode_fn"][0], kwargs["step_fn"](), is_trained))
        return {"policy": kwargs["policy_name"], "seed": kwargs["seed"]}

    fake_fe = SimpleNamespace(run_memory_episode=_fake_run_memory_episode)
    fake_jgs = SimpleNamespace(
        JOINT_MODES=("clean",),
        _load_jsonl=lambda p: [
            json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line
        ],
        score_joint_goal=lambda *a, **k: _fake_jgs_report(),
    )

    monkeypatch.setattr(timing_eval, "_get_joint_goal_memory", lambda: fake_jgm)
    monkeypatch.setattr(timing_eval, "_get_visibility_cell", lambda: fake_cell)
    monkeypatch.setattr(timing_eval, "_get_late_live", lambda: fake_ll)
    monkeypatch.setattr(timing_eval, "_get_feedback_eval", lambda: fake_fe)
    monkeypatch.setattr(timing_eval, "_get_joint_goal_score", lambda: fake_jgs)

    result = timing_eval.run_eval(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        trained_dir,
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(642000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
    )

    assert set(result["counts"].keys()) == set(timing_eval.FILE_NAMES.keys())
    assert all(v == 1 for v in result["counts"].values())
    assert (out_dir / timing_eval.SCORES_FILE).is_file()
    assert seen == [
        ("early", "normal", True),
        ("late", "normal", True),
        ("late", "reverse", True),
        ("late", "erased", True),
        ("late", "normal", False),
        ("early", "normal", False),
    ]

    with pytest.raises(FileExistsError):
        timing_eval.run_eval(
            tmp_path / "base",
            tmp_path / "pred",
            tmp_path / "fit",
            trained_dir,
            out_dir=out_dir,
            expected_names=("rotated_2901",),
            seeds=(642000,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
        )


def test_cli_main_invokes_run_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: Dict[str, Any] = {}

    def _fake_run_eval(base: Any, pred: Any, fit: Any, trained: Any, *, out_dir: Any) -> Dict[str, Any]:
        captured["args"] = (base, pred, fit, trained, out_dir)
        return {"counts": {"early": 1}, "scores": {"overall_pass": True}}

    monkeypatch.setattr(timing_eval, "run_eval", _fake_run_eval)
    rc = timing_eval.main(
        [
            "--base",
            str(tmp_path / "b"),
            "--predictive",
            str(tmp_path / "p"),
            "--fit",
            str(tmp_path / "f"),
            "--trained",
            str(tmp_path / "t"),
            "--out",
            str(tmp_path / "o"),
        ]
    )
    assert rc == 0
    assert captured["args"] == (
        tmp_path / "b",
        tmp_path / "p",
        tmp_path / "f",
        tmp_path / "t",
        tmp_path / "o",
    )
