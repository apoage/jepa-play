"""DEV tests for experiments.alias_score (J440-alias-score)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from experiments import alias_score
from experiments.memory_eval import _check_evidence
from experiments.memory_script import MEM_REPLY_SLOT, MemoryScript
from experiments.memory_world import MODES, MemoryEnv, make_world


def _make_unit_inputs(seed: int = 1402, *, separable: bool = True) -> np.ndarray:
    """Create mocked (16, 2, 2, 384) float32 unit teacher embeddings."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((16, 2, 2, 384), dtype=np.float32)
    for p in range(16):
        for e in range(2):
            base = rng.standard_normal(384).astype(np.float32)
            base /= np.linalg.norm(base)
            arr[p, e, 0] = base
            if separable:
                noise = rng.standard_normal(384).astype(np.float32) * 0.05
                syn = base + noise
                arr[p, e, 1] = syn / np.linalg.norm(syn)
            else:
                # Random independent vector -> ~50% cosine accuracy.
                syn = rng.standard_normal(384).astype(np.float32)
                arr[p, e, 1] = syn / np.linalg.norm(syn)
    return arr


def _make_episode_row(
    *,
    policy: str = "rotated_2901",
    variant: str = "aligned",
    condition: str = "exact",
    seed: int = 439000,
    delay: int = 1,
    order: int = 0,
    goal: int = 0,
    mode: str = "clean",
    strategy: str = "selective",
) -> Dict[str, Any]:
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    obs = env.reset()
    script = MemoryScript(strategy=strategy)  # type: ignore[arg-type]

    actions: List[int] = []
    outcomes: List[int] = []
    replies: List[bool] = []
    nodes_after: List[int] = []
    done = False
    while not done:
        action = int(script.act(obs))
        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))
        replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
        nodes_after.append(int(env._cursor_node))

    terminated_by = str(env._terminated_by)
    success, unsupported_answer, error_reason = _check_evidence(
        mode=mode,
        order=order,
        goal=goal,
        actions=actions,
        outcomes=outcomes,
        replies=replies,
        nodes_after=nodes_after,
        terminated_by=terminated_by,
        reads=int(env.reads),
        scans=int(env.scans),
        invalid=int(env.invalid),
        at_goal=bool(env.at_goal),
    )
    return {
        "policy": policy,
        "variant": variant,
        "condition": condition,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        "outcomes": outcomes,
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "terminated_by": terminated_by,
        "success": bool(success),
        "unsupported_answer": bool(unsupported_answer),
        "error_reason": error_reason,
    }


def _make_abstain_row(
    *,
    policy: str,
    variant: str,
    condition: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
) -> Dict[str, Any]:
    """Build a valid row that immediately abstains (ABSTAIN=5)."""
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    env.reset()
    obs, outcome, done = env.step(5)
    assert done
    terminated_by = str(env._terminated_by)
    success, unsupported_answer, error_reason = _check_evidence(
        mode=mode,
        order=order,
        goal=goal,
        actions=[5],
        outcomes=[int(outcome)],
        replies=[bool(obs[MEM_REPLY_SLOT] > 0.5)],
        nodes_after=[int(env._cursor_node)],
        terminated_by=terminated_by,
        reads=int(env.reads),
        scans=int(env.scans),
        invalid=int(env.invalid),
        at_goal=bool(env.at_goal),
    )
    return {
        "policy": policy,
        "variant": variant,
        "condition": condition,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": [5],
        "outcomes": [int(outcome)],
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "terminated_by": terminated_by,
        "success": bool(success),
        "unsupported_answer": bool(unsupported_answer),
        "error_reason": error_reason,
    }


def _make_small_grid(
    *,
    swapped_abstain: bool = True,
    alias_abstain: bool = False,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for policy in ("rotated_2901",):
        for variant in ("control", "aligned"):
            for condition in ("original", "exact", "alias", "swapped"):
                abstain = (condition == "swapped" and swapped_abstain) or (
                    condition == "alias" and alias_abstain
                )
                for seed in (439000,):
                    for delay in (1,):
                        for order in (0, 1):
                            for goal in (0, 1):
                                for mode in MODES:
                                    if abstain:
                                        rows.append(
                                            _make_abstain_row(
                                                policy=policy,
                                                variant=variant,
                                                condition=condition,
                                                seed=seed,
                                                delay=delay,
                                                order=order,
                                                goal=goal,
                                                mode=mode,
                                            )
                                        )
                                    else:
                                        rows.append(
                                            _make_episode_row(
                                                policy=policy,
                                                variant=variant,
                                                condition=condition,
                                                seed=seed,
                                                delay=delay,
                                                order=order,
                                                goal=goal,
                                                mode=mode,
                                                strategy="selective",
                                            )
                                        )
    return rows


def test_load_and_project_inputs(tmp_path: Path) -> None:
    arr = _make_unit_inputs(seed=1402, separable=True)
    p = tmp_path / "inputs.npy"
    np.save(p, arr)

    loaded = alias_score.load_raw_inputs(p)
    assert loaded.dtype == np.float32
    assert loaded.shape == (16, 2, 2, 384)

    proj = alias_score.project_embeddings(loaded)
    assert proj.dtype == np.float32
    assert proj.shape == (16, 2, 2, 32)
    norms = np.linalg.norm(proj, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Validation failures
    bad_shape = tmp_path / "bad_shape.npy"
    np.save(bad_shape, arr[:4])
    with pytest.raises(ValueError, match="shape"):
        alias_score.load_raw_inputs(bad_shape)

    bad_dtype = tmp_path / "bad_dtype.npy"
    np.save(bad_dtype, arr.astype(np.float64))
    with pytest.raises(ValueError, match="float32"):
        alias_score.load_raw_inputs(bad_dtype)

    bad_norm = tmp_path / "bad_norm.npy"
    np.save(bad_norm, arr * 2.0)
    with pytest.raises(ValueError, match="unit-normalized"):
        alias_score.load_raw_inputs(bad_norm)

    bad_nan = tmp_path / "bad_nan.npy"
    arr_nan = arr.copy()
    arr_nan[0, 0, 0, 0] = np.nan
    np.save(bad_nan, arr_nan)
    with pytest.raises(ValueError, match="non-finite"):
        alias_score.load_raw_inputs(bad_nan)


def test_cosine_diagnostic_ties_count_wrong() -> None:
    arr = np.zeros((16, 2, 2, 4), dtype=np.float32)
    # Canonical vectors along orthogonal axes 0 and 1.
    arr[:, 0, 0, 0] = 1.0
    arr[:, 1, 0, 1] = 1.0
    # Synonyms tied between axis 0 and axis 1.
    arr[:, :, 1, 0] = 1.0 / np.sqrt(2.0)
    arr[:, :, 1, 1] = 1.0 / np.sqrt(2.0)

    diag = alias_score.cosine_diagnostic(arr)
    assert diag["total"] == 32
    assert diag["correct"] == 0
    assert diag["ties"] == 32
    assert diag["accuracy"] == 0.0


def test_replay_row_all_modes_and_mismatch() -> None:
    for mode in MODES:
        row = _make_episode_row(mode=mode)
        rec = alias_score.replay_row(row)
        assert rec["success"] is True
        assert rec["unsupported_answer"] is False

    bad = _make_episode_row(mode="clean")
    bad["success"] = False
    with pytest.raises(ValueError, match="Replay mismatch"):
        alias_score.replay_row(bad)

    short = _make_episode_row(mode="clean")
    short["actions"] = short["actions"][:-1]
    with pytest.raises(ValueError, match="did not terminate"):
        alias_score.replay_row(short)


def test_score_rows_gates_and_diagnosis() -> None:
    arr_good = _make_unit_inputs(seed=1402, separable=True)
    rows = _make_small_grid(swapped_abstain=True, alias_abstain=False)
    report = alias_score.score_rows(
        rows,
        arr_good,
        policies=("rotated_2901",),
        seeds=(439000,),
        delays=(1,),
    )
    assert report["cosine_384"]["accuracy"] == 1.0
    assert report["cosine_32"]["accuracy"] == 1.0
    assert report["front_end_inconclusive"] is False
    assert report["all_aligned_pass"] is True
    assert report["diagnosis"] == "passed"
    g = report["gates"]["rotated_2901"]
    assert g["passed_all"] is True
    assert g["swapped_advantage_pp"] == pytest.approx(100.0)

    # Front-end inconclusive when projected cosine < 90%
    arr_bad = _make_unit_inputs(seed=1403, separable=False)
    report_inc = alias_score.score_rows(
        rows,
        arr_bad,
        policies=("rotated_2901",),
        seeds=(439000,),
        delays=(1,),
    )
    assert report_inc["front_end_inconclusive"] is True
    assert report_inc["diagnosis"] == "front_end_inconclusive"
    assert report_inc["all_aligned_pass"] is False

    # Controller fails while front-end passes
    rows_fail = _make_small_grid(swapped_abstain=False, alias_abstain=True)
    report_fail = alias_score.score_rows(
        rows_fail,
        arr_good,
        policies=("rotated_2901",),
        seeds=(439000,),
        delays=(1,),
    )
    assert report_fail["front_end_inconclusive"] is False
    assert report_fail["diagnosis"] == "controller_failed_inspect_exact_match"
    assert report_fail["all_aligned_pass"] is False


def test_score_rows_grid_validation() -> None:
    arr = _make_unit_inputs(seed=1402, separable=True)
    rows = _make_small_grid()

    with pytest.raises(ValueError, match="Missing"):
        alias_score.score_rows(
            rows[:-1],
            arr,
            policies=("rotated_2901",),
            seeds=(439000,),
            delays=(1,),
        )

    with pytest.raises(ValueError, match="Duplicate"):
        alias_score.score_rows(
            rows + [rows[0]],
            arr,
            policies=("rotated_2901",),
            seeds=(439000,),
            delays=(1,),
        )


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "score.json"
    out.write_text("{}", encoding="utf-8")
    inputs = tmp_path / "inputs.npy"
    rows = tmp_path / "rows.jsonl"
    np.save(inputs, _make_unit_inputs())
    rows.write_text("", encoding="utf-8")
    with pytest.raises(FileExistsError):
        alias_score.main(
            [
                "--rows",
                str(rows),
                "--inputs",
                str(inputs),
                "--out",
                str(out),
                "--held-out",
            ]
        )
