"""Unit tests for J483 matched-wait scorer (synthetic fixtures, no weights)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from experiments import revisit_score, wait_score
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, RETURN, SAVE
from jepa_play.read_action import READ


class _FakeWorld:
    def __init__(self, delay: int, side: int, mode: str, repeat: bool = False) -> None:
        self.delay = delay
        self.side = side
        self.mode = mode
        self.repeat = repeat


class _FakeFeedback:
    @staticmethod
    def encode(obs: np.ndarray, prev_action: Any, mode: str) -> np.ndarray:
        return np.asarray(obs, dtype=np.float32)


class _FakeEnv:
    def __init__(self, world: _FakeWorld) -> None:
        self.world = world
        self.t = 0
        self.invalid = 0
        self.reads = 0
        self.scans = 0
        self.at_goal = False
        self._terminated_by = ""
        self._route = revisit_score.expected_route(world.delay, world.side, world.mode)

    def _obs(self) -> np.ndarray:
        vec = np.zeros(8, dtype=np.float32)
        if self.world.mode == "bridge_miss" and self.t in (self.world.delay + 5, self.world.delay + 10):
            vec[0] = 1.0
        else:
            vec[0] = float(self.t + 1)
            vec[1] = float(self.world.delay)
            if self.world.mode == "branch_hit" and self.t >= self.world.delay + 5:
                vec[2] = 1.0
            elif self.world.mode == "bridge_hit" and self.t >= self.world.delay + 7:
                vec[2] = 2.0
        return vec

    def reset(self) -> np.ndarray:
        self.t = 0
        return self._obs()

    def step(self, action: int) -> Tuple[np.ndarray, int, bool]:
        if action == READ:
            self.reads += 1
        self.t += 1
        done = False
        if action == ANSWER:
            done = True
            self._terminated_by = "answer"
            self.at_goal = self.world.mode != "bridge_miss" and self.t >= len(self._route)
        elif action == ABSTAIN:
            done = True
            self._terminated_by = "abstain"
            self.at_goal = False
        elif self.t >= self.world.delay + 13:
            done = True
            self._terminated_by = "timeout"
        return self._obs(), 1, done


def _fake_cases(seed: int, n: int, delays: Tuple[int, ...], *, repeat: bool = False):
    for i in range(n):
        for d in delays:
            for s in (0, 1):
                for mode in revisit_score.MODES:
                    yield (i, d, s, mode), _FakeWorld(d, s, mode, repeat=repeat)


def _make_row(policy: str, variant: str, key: Tuple[int, int, int, str], actions: List[int]) -> Dict[str, Any]:
    env = _FakeEnv(_FakeWorld(key[1], key[2], key[3]))
    env.reset()
    outcomes: List[int] = []
    for a in actions:
        _obs, o, _done = env.step(a)
        outcomes.append(o)
    return {
        "policy": policy,
        "variant": variant,
        "key": list(key),
        "actions": actions,
        "outcomes": outcomes,
        "invalid": env.invalid,
        "reads": env.reads,
        "scans": env.scans,
        "at_goal": env.at_goal,
        "terminated_by": env._terminated_by,
        "states": [] if policy == "script" else ["0" * 64] * len(actions),
    }


def _write_archive(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_paired_group_stats_equal_marginals() -> None:
    # Equal marginals (50% vs 50%), but one gain and one loss -> net 0, not zero churn.
    short = {(0, 0): True, (0, 1): False}
    long_ = {(0, 0): False, (0, 1): True}
    st = wait_score._paired_group_stats(short, long_)
    assert st["short_rate"] == 0.5
    assert st["long_rate"] == 0.5
    assert st["rate_diff_short_minus_long"] == 0.0
    assert st["gains"] == 1
    assert st["losses"] == 1
    assert st["both_ok"] == 0
    assert st["neither_ok"] == 0
    assert st["net"] == 0
    assert st["loses_more_than_gain"] is False


def test_score_directory_stability_and_divergence_histogram(tmp_path: Path) -> None:
    n = 1
    policies = ("rotated_2901", "rotated_2902", "rotated_2903")
    nat_rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []

    for p in policies:
        for key, _w in _fake_cases(1402, n, (1, 6), repeat=False):
            _i, d, s, mode = key
            route = revisit_score.expected_route(d, s, mode)
            if d == 6 and p in ("rotated_2901", "rotated_2902"):
                # Early ANSWER at step d + 0 -> strict divergence at rel=0
                bad = route[:d] + [ANSWER]
                nat_rows.append(_make_row(p, "feedback", key, bad))
                rep_rows.append(_make_row(p, "feedback", key, bad))
            else:
                nat_rows.append(_make_row(p, "feedback", key, route))
                rep_rows.append(_make_row(p, "feedback", key, route))

    for sv in ("explore", "probe"):
        for key, _w in _fake_cases(1402, n, (1, 6), repeat=False):
            _i, d, s, mode = key
            route = revisit_score.expected_route(d, s, mode)
            nat_rows.append(_make_row("script", sv, key, route))
            rep_rows.append(_make_row("script", sv, key, route))

    _write_archive(tmp_path / "natural.jsonl", nat_rows)
    _write_archive(tmp_path / "repeat.jsonl", rep_rows)

    report = wait_score.score_directory(
        tmp_path,
        seed=1402,
        n=n,
        policies=policies,
        cases_fn=_fake_cases,
        memory_env_cls=_FakeEnv,
        feedback_batch_mod=_FakeFeedback,
    )
    assert report["decision"] == "prioritize_stability"
    assert report["short_traces_identical"]["passed"] is True
    assert report["paired"]["natural_long"]["pooled"]["losses"] == 4
    assert report["paired"]["repeat_long"]["pooled"]["losses"] == 4
    assert report["paired"]["natural_long"]["threshold"]["fits_lose_more_than_gain"] == 2
    assert report["first_divergences"]["natural_long"]


def test_score_directory_detects_short_trace_mismatch(tmp_path: Path) -> None:
    n = 1
    policies = ("rotated_2901",)
    nat_rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []
    for p in policies:
        for key, _w in _fake_cases(1402, n, (1, 6), repeat=False):
            _i, d, s, mode = key
            route = revisit_score.expected_route(d, s, mode)
            nat_rows.append(_make_row(p, "feedback", key, route))
            if d == 1 and s == 0:
                rep_rows.append(_make_row(p, "feedback", key, [ANSWER]))
            else:
                rep_rows.append(_make_row(p, "feedback", key, route))

    for sv in ("explore", "probe"):
        for key, _w in _fake_cases(1402, n, (1, 6), repeat=False):
            _i, d, s, mode = key
            route = revisit_score.expected_route(d, s, mode)
            nat_rows.append(_make_row("script", sv, key, route))
            rep_rows.append(_make_row("script", sv, key, route))

    _write_archive(tmp_path / "natural.jsonl", nat_rows)
    _write_archive(tmp_path / "repeat.jsonl", rep_rows)

    with pytest.raises(ValueError, match="Short trace mismatch"):
        wait_score.score_directory(
            tmp_path,
            seed=1402,
            n=n,
            policies=policies,
            cases_fn=_fake_cases,
            memory_env_cls=_FakeEnv,
            feedback_batch_mod=_FakeFeedback,
        )


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "existing.json"
    out.write_text("{}", encoding="utf-8")
    rc = wait_score.main(["--root", str(tmp_path), "--out", str(out)])
    assert rc == 2


def test_exact_five_point_drop_is_inclusive():
    from experiments import wait_score

    stats = wait_score._paired_group_stats(
        {(i, 0): i < 19 for i in range(20)},
        {(i, 0): i < 18 for i in range(20)},
    )
    assert stats["rate_diff_short_minus_long"] == 0.05
    assert wait_score._evaluate_arm_threshold(
        stats, {"one": stats}, num_policies=1
    )["qualifies"]
