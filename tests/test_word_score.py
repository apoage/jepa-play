"""DEV tests for experiments.word_score (seeds 1402/1403, fake inputs only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from experiments.memory_eval import _check_evidence
from experiments.memory_script import MEM_REPLY_SLOT
from experiments.memory_world import MODES, MemoryEnv, make_world
from experiments.word_score import (
    ARMS,
    CONDITIONS,
    EXPECTED_GRID_ROWS,
    POLICIES,
    VARIANTS,
    main,
    score_rows,
)


def _make_fake_inputs(seed: int = 1402, *, separable: bool = True) -> np.ndarray:
    """Create unit-normalized (16, 2, 2, 384) fake embeddings."""
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal((16, 2, 2, 384)).astype(np.float32)
    if separable:
        for p in range(16):
            for e in range(2):
                base = rng.standard_normal(384).astype(np.float32)
                base /= np.linalg.norm(base)
                noise = rng.standard_normal(384).astype(np.float32) * 0.05
                arr[p, e, 0] = base
                syn = base + noise
                arr[p, e, 1] = syn / np.linalg.norm(syn)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / norms).astype(np.float32)


def _make_episode_row(
    *,
    policy: str,
    arm: str,
    condition: str,
    seed: int = 439000,
    delay: int = 1,
    order: int = 0,
    goal: int = 0,
    mode: str = "clean",
    succeed: bool = True,
) -> Dict[str, Any]:
    """Run a valid minimal episode in MemoryEnv so replay_row always succeeds."""
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    env.reset()
    # Simple deterministic action sequence: try valid action until done, or stop (action 5).
    actions: List[int] = []
    outcomes: List[int] = []
    replies: List[bool] = []
    nodes_after: List[int] = []
    done = False
    step = 0
    while not done and step < 12:
        if succeed:
            # 0/1/2/3/4 are movement/read/scan; 5/6 are terminal in MemoryEnv.
            action = 5 if step == 0 and mode != "clean" else (step % 4)
        else:
            action = 5
        obs, outcome, done = env.step(action)
        actions.append(int(action))
        outcomes.append(int(outcome))
        replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
        nodes_after.append(int(env._cursor_node))
        step += 1
    if not done:
        obs, outcome, done = env.step(5)
        actions.append(5)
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
        "variant": "aligned",
        "arm": arm,
        "condition": condition,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        "outcomes": outcomes,
        "reads": int(env.reads),
        "scans": int(env.scans),
        "invalid": int(env.invalid),
        "at_goal": bool(env.at_goal),
        "terminated_by": terminated_by,
        "success": bool(success),
        "unsupported_answer": bool(unsupported_answer),
        "error_reason": error_reason,
    }


def _build_mini_grid(
    *,
    policies: tuple[str, ...] = ("rotated_2901",),
    seeds: tuple[int, ...] = (439000,),
    delays: tuple[int, ...] = (1,),
    orders: tuple[int, ...] = (0,),
    goals: tuple[int, ...] = (0,),
    modes: tuple[str, ...] = ("clean", "absent"),
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in policies:
        for arm in ARMS:
            for cond in CONDITIONS:
                for s in seeds:
                    for d in delays:
                        for o in orders:
                            for g in goals:
                                for m in modes:
                                    rows.append(
                                        _make_episode_row(
                                            policy=p,
                                            arm=arm,
                                            condition=cond,
                                            seed=s,
                                            delay=d,
                                            order=o,
                                            goal=g,
                                            mode=m,
                                        )
                                    )
    return rows


def test_expected_grid_count() -> None:
    assert len(POLICIES) * len(VARIANTS) * len(ARMS) * len(CONDITIONS) * 16 * 3 * 2 * 2 * len(MODES) == EXPECTED_GRID_ROWS


def test_score_rows_mini_grid_and_cosine_diagnostic() -> None:
    raw = _make_fake_inputs(seed=1402, separable=True)
    rows = _build_mini_grid()
    report = score_rows(
        rows,
        raw,
        policies=("rotated_2901",),
        seeds=(439000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean", "absent"),
    )
    assert report["rows_validated"] == len(rows)
    assert report["cosine_384"]["accuracy"] == 1.0
    assert report["cosine_32"]["accuracy"] >= 0.90
    assert report["front_end_inconclusive"] is False
    assert "rotated_2901" in report["gates"]
    assert "rotated_2901" in report["hard_comparison"]
    assert "claim_benefit_over_hard" in report["hard_comparison"]["rotated_2901"]


def test_score_rows_front_end_inconclusive() -> None:
    raw = _make_fake_inputs(seed=1403, separable=False)
    rows = _build_mini_grid()
    report = score_rows(
        rows,
        raw,
        policies=("rotated_2901",),
        seeds=(439000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean", "absent"),
    )
    assert report["cosine_32"]["accuracy"] < 0.90
    assert report["front_end_inconclusive"] is True
    assert report["diagnosis"] == "front_end_inconclusive"
    assert report["all_learned_pass"] is False
    assert report["claim_benefit_over_hard"] is False


def test_score_rows_rejects_duplicate_and_missing_and_unexpected() -> None:
    raw = _make_fake_inputs(seed=1402, separable=True)
    rows = _build_mini_grid()

    with pytest.raises(ValueError, match="Duplicate row key"):
        score_rows(
            rows + [rows[0]],
            raw,
            policies=("rotated_2901",),
            seeds=(439000,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean", "absent"),
        )

    with pytest.raises(ValueError, match="Missing 1 grid rows"):
        score_rows(
            rows[:-1],
            raw,
            policies=("rotated_2901",),
            seeds=(439000,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean", "absent"),
        )

    bad = dict(rows[0])
    bad["arm"] = "bogus"
    with pytest.raises(ValueError, match="Unexpected row key"):
        score_rows(
            [bad] + rows[1:],
            raw,
            policies=("rotated_2901",),
            seeds=(439000,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean", "absent"),
        )


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    out.write_text("{}", encoding="utf-8")
    inp = tmp_path / "inputs.npy"
    np.save(inp, _make_fake_inputs(seed=1402))
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text(json.dumps({"a": 1}) + "\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        main(["--rows", str(rows_file), "--inputs", str(inp), "--out", str(out), "--held-out"])


def test_inclusive_gain_uses_counts_before_rounding():
    from experiments.word_score import _gain_at_least

    def bucket(k, n):
        return {"answerable_success": k, "answerable_episodes": n}

    assert _gain_at_least(bucket(19, 20), bucket(3, 4), 20)
    assert not _gain_at_least(bucket(949, 1000), bucket(3, 4), 20)
    assert not _gain_at_least(bucket(19, 20), bucket(0, 0), 20)
