"""Mock unit tests for experiments/consult_eval.py (J672-consult-eval)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import consult_eval as ce


def _make_orig_bundle() -> Dict[str, Any]:
    return {
        "h0": jnp.zeros((145,), dtype=jnp.float32),
        "base": {
            "w1": jnp.arange(68 * 4, dtype=jnp.float32).reshape(68, 4),
            "b1": jnp.arange(68, dtype=jnp.float32),
            "w2": jnp.ones((4, 7), dtype=jnp.float32),
        },
        "params": {"p": jnp.ones((2,), dtype=jnp.float32)},
        "target": {"t": jnp.ones((2,), dtype=jnp.float32)},
        "read_map": jnp.zeros((7, 66), dtype=jnp.float32),
    }


def _write_trained_npz(
    trained_dir: Path,
    kind: str,
    name: str,
    orig_bundle: Mapping[str, Any],
    *,
    read_map: np.ndarray | None = None,
    gate_w: np.ndarray | None = None,
    w1_override: np.ndarray | None = None,
    extra_key: bool = False,
) -> Path:
    out_dir = trained_dir / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.npz"
    arrays: Dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=np.float32).copy()
        for k, v in orig_bundle["base"].items()
    }
    if w1_override is not None:
        arrays["w1"] = w1_override
    arrays["read_map"] = (
        np.zeros((7, 66), dtype=np.float32) if read_map is None else read_map
    )
    arrays["gate_w"] = (
        np.zeros((33, 2), dtype=np.float32) if gate_w is None else gate_w
    )
    if extra_key:
        arrays["unexpected"] = np.zeros((1,), dtype=np.float32)
    np.savez(path, **arrays)
    return path


def _install_mock_consult_cell(monkeypatch: pytest.MonkeyPatch) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    mod = types.ModuleType("experiments.consult_cell")

    def initial_state(base: Any, params: Any) -> Any:
        return jnp.zeros((144,), dtype=jnp.float32)

    def step(
        base: Any,
        params: Any,
        target: Any,
        read_map: Any,
        gate_w: Any,
        observation: Any,
        state: Any,
        *,
        arm: str = "normal",
        constant: bool = False,
    ) -> Tuple[Any, Any]:
        calls.append({"arm": arm, "constant": constant})
        return jnp.zeros((7,), dtype=jnp.float32), state

    mod.initial_state = initial_state
    mod.step = step
    monkeypatch.setattr(ce, "_get_consult_cell", lambda: mod)
    return calls


def _make_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    *,
    success: bool = True,
    invalid: bool = False,
    timeout: bool = False,
    unsupported: bool = False,
    reads: int = 0,
) -> Dict[str, Any]:
    return {
        "policy": policy,
        "variant": "feedback",
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "success": success,
        "invalid": invalid,
        "actions": [int(success), reads, 5],
        "terminated_by": "ABSTAIN",
        "outcomes": [],
        "at_goal": False,
        "scans": 0,
        "timeout": timeout,
        "unsupported_answer": unsupported,
        "reads": reads,
    }


def _mock_replay(delay, order, goal, mode, actions):
    return dict(success=bool(actions[0]), reads=actions[1], invalid=0,
                unsupported_answer=False, scans=0, outcomes=[], at_goal=False)


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_load_trained_bundle_validates_and_recomputes_h0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_mock_consult_cell(monkeypatch)
    orig = _make_orig_bundle()
    _write_trained_npz(tmp_path, "learned", "rotated_2901", orig)

    bundle = ce.load_trained_bundle(tmp_path, "learned", "rotated_2901", orig)
    assert bundle["h0"].shape == (144,)
    assert bundle["read_map"].shape == (7, 66)
    assert bundle["gate_w"].shape == (33, 2)

    bad_w1 = np.asarray(orig["base"]["w1"], dtype=np.float32).copy()
    bad_w1[0, 0] += 1.0
    _write_trained_npz(
        tmp_path, "learned", "rotated_2902", orig, w1_override=bad_w1
    )
    with pytest.raises(ValueError, match="Frozen alignment rows changed"):
        ce.load_trained_bundle(tmp_path, "learned", "rotated_2902", orig)

    _write_trained_npz(
        tmp_path,
        "learned",
        "rotated_2903",
        orig,
        gate_w=np.zeros((33, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Shape mismatch for 'gate_w'"):
        ce.load_trained_bundle(tmp_path, "learned", "rotated_2903", orig)


def test_score_checks_violations_never_and_clean_delay_margins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policies = ("rotated_2901",)
    seeds = tuple(range(672000, 672016))
    delays = (1, 3)
    orders = (0, 1)
    goals = (0, 1)
    modes = ("clean", "online_complete")

    def _grid(success_fn, **kwargs) -> List[Dict[str, Any]]:
        return [
            _make_row(
                p, s, d, o, g, m, success=success_fn(s, d, m), **kwargs
            )
            for p in policies
            for s in seeds
            for d in delays
            for o in orders
            for g in goals
            for m in modes
        ]

    for fname, rows in (
        ("early.jsonl", _grid(lambda s, d, m: True)),
        ("normal.jsonl", _grid(lambda s, d, m: True)),
        ("reverse.jsonl", _grid(lambda s, d, m: m != "clean")),
        ("erased.jsonl", _grid(lambda s, d, m: m != "clean")),
        ("untrained.jsonl", _grid(lambda s, d, m: m != "clean")),
        ("untrained_early.jsonl", _grid(lambda s, d, m: True)),
        ("never.jsonl", _grid(lambda s, d, m: True, reads=0)),
        ("constant.jsonl", _grid(lambda s, d, m: m != "clean")),
    ):
        _write_jsonl(tmp_path / fname, rows)

    timing_mod = types.ModuleType("experiments.timing_eval")

    def _mock_timing_score(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        return {
            "overall_pass": True,
            "trained_vs_controls": {
                "policies": {
                    "rotated_2901": {
                        "conditions": {
                            "early": {
                                "overall": {
                                    "invalid": 0,
                                    "timeouts": 0,
                                    "unsupported": 0,
                                },
                                "complete_reads": 0,
                            },
                            "normal": {
                                "overall": {
                                    "invalid": 0,
                                    "timeouts": 0,
                                    "unsupported": 0,
                                },
                                "complete_reads": 0,
                            },
                        }
                    }
                }
            },
        }

    timing_mod.score = _mock_timing_score
    monkeypatch.setattr(ce, "_get_timing_eval", lambda: timing_mod)

    res = ce.score(
        tmp_path,
        expected_policies=policies,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
        replay_fn=_mock_replay,
    )
    assert res["overall_pass"] is True
    assert res["clean_delay_margins"]["rotated_2901"]["1"]["vs_constant"] == 16
    assert res["clean_delay_margins"]["rotated_2901"]["3"]["vs_erased"] == 16

    rows = _grid(lambda s, d, m: True)
    rows[0]["actions"][-1] = 4
    rows[0]["terminated_by"] = "ANSWER"
    _write_jsonl(tmp_path / "never.jsonl", rows)
    answered = ce.score(tmp_path, expected_policies=policies, seeds=seeds,
                        delays=delays, orders=orders, goals=goals, modes=modes,
                        replay_fn=_mock_replay)
    assert not answered["gates"]["never_safe_abstain_ok"]

    # Failing never (has a read) must fail overall_pass.
    _write_jsonl(tmp_path / "never.jsonl", _grid(lambda s, d, m: True, reads=1))
    res_fail = ce.score(
        tmp_path,
        expected_policies=policies,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
        replay_fn=_mock_replay,
    )
    assert res_fail["gates"]["never_safe_abstain_ok"] is False
    assert res_fail["overall_pass"] is False


def test_run_eval_writes_eight_files_and_scores_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_mock_consult_cell(monkeypatch)
    orig = _make_orig_bundle()
    trained_dir = tmp_path / "trained"
    out_dir = tmp_path / "out"
    _write_trained_npz(trained_dir, "learned", "rotated_2901", orig)
    _write_trained_npz(trained_dir, "constant", "rotated_2901", orig)

    jgm = types.ModuleType("experiments.joint_goal_memory")
    jgm.load_policy = lambda base, pred, fit, fam, name: orig
    jgm.make_step = lambda fam, arm: (lambda bundle, obs, state: (jnp.zeros((7,)), state))
    monkeypatch.setattr(ce, "_get_joint_goal_memory", lambda: jgm)

    ll = types.ModuleType("experiments.late_live")
    ll.make_episode_encoder = lambda variant, delay: (lambda obs, goal, mode: obs)
    monkeypatch.setattr(ce, "_get_late_live", lambda: ll)

    fe = types.ModuleType("experiments.feedback_eval")

    def _run_ep(**kwargs: Any) -> Dict[str, Any]:
        return _make_row(
            kwargs["policy_name"],
            kwargs["seed"],
            kwargs["delay"],
            kwargs["order"],
            kwargs["goal"],
            kwargs["mode"],
        )

    fe.run_memory_episode = _run_ep
    monkeypatch.setattr(ce, "_get_feedback_eval", lambda: fe)

    monkeypatch.setattr(
        ce,
        "score",
        lambda root, **kwargs: {"overall_pass": True, "mocked": True},
    )

    result = ce.run_eval(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        trained_dir,
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(672000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
    )
    assert set(result["counts"].keys()) == set(ce.FILE_NAMES.keys())
    assert all(c == 1 for c in result["counts"].values())
    assert (out_dir / "scores.json").is_file()
    saved = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
    assert saved["counts"] == result["counts"]
