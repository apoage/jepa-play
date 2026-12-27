"""Unit tests for experiments.revisit_score using tiny injected fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pytest

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    OUTCOME_INITIAL,
    OUTCOME_INVALID,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    OUTCOME_RESTORED,
    OUTCOME_SAVED,
    RETURN,
    SAVE,
)
from experiments import revisit_score as rs
from jepa_play.read_action import READ


class _FakeWorld:
    def __init__(self, d: int, s: int, mode: str) -> None:
        self.d = int(d)
        self.s = int(s)
        self.mode = str(mode)
        self.budget = d + 13


class _FakeEnv:
    """Minimal deterministic env mirroring the J477 route structure for tests."""

    def __init__(self, world: _FakeWorld) -> None:
        self.world = world
        self.invalid = 0
        self.reads = 0
        self.scans = 0
        self.at_goal = False
        self._terminated_by = "running"
        self._step = 0
        self._done = False
        self._route = rs.expected_route(world.d, world.s, world.mode)

    def _obs(self, step: int) -> np.ndarray:
        obs = np.zeros(78, dtype=np.float32)
        d = self.world.d
        # Make bridge_miss t=d+5 and t=d+10 have identical raw float32 bytes
        # (and feedback slot 66 == 1.0 for INSPECT_0).
        if self.world.mode == "bridge_miss" and step in (d + 5, d + 10):
            obs[0] = 0.5
            obs[70 + OUTCOME_MISSING_EDGE] = 1.0
        elif self.world.mode == "branch_hit" and step == d + 5:
            obs[0] = 1.0
            obs[70 + OUTCOME_MOVED] = 1.0
        elif self.world.mode == "branch_miss" and step == d + 7:
            obs[0] = 1.0
            obs[70 + OUTCOME_MOVED] = 1.0
        elif self.world.mode == "bridge_hit" and step == d + 10:
            obs[0] = 1.0
            obs[70 + OUTCOME_MOVED] = 1.0
        else:
            obs[0] = 0.25 + 0.01 * min(step, d + 4)
            obs[70 + OUTCOME_INITIAL] = 1.0
        return obs

    def reset(self) -> np.ndarray:
        self._step = 0
        self._done = False
        return self._obs(0)

    def step(self, action: int) -> Tuple[np.ndarray, int, bool]:
        assert not self._done
        a = int(action)
        d = self.world.d
        s = self.world.s
        mode = self.world.mode
        t = self._step
        self._step += 1

        if a == READ:
            self.reads += 1
            outcome = OUTCOME_MOVED
        elif a == SAVE:
            outcome = OUTCOME_SAVED
        elif a == RETURN:
            outcome = OUTCOME_RESTORED
        elif a == ANSWER:
            self._done = True
            self._terminated_by = "answer"
            if mode == "branch_hit" and t == d + 5:
                self.at_goal = True
            elif mode == "branch_miss" and t == d + 7:
                self.at_goal = True
            elif mode == "bridge_hit" and t == d + 10:
                self.at_goal = True
            else:
                self.at_goal = False
            return self._obs(self._step), OUTCOME_MOVED, True
        elif a == ABSTAIN:
            self._done = True
            self._terminated_by = "abstain"
            self.at_goal = False
            return self._obs(self._step), OUTCOME_MOVED, True
        else:
            self.scans += 1
            if mode == "branch_miss" and t == d + 4:
                outcome = OUTCOME_MISSING_EDGE
            elif mode in ("bridge_hit", "bridge_miss") and t == d + 4:
                outcome = OUTCOME_MISSING_EDGE
            elif mode == "bridge_miss" and t == d + 9:
                outcome = OUTCOME_MISSING_EDGE
            else:
                outcome = OUTCOME_MOVED

        if a == 99:
            self.invalid += 1
            outcome = OUTCOME_INVALID

        if self._step >= self.world.budget:
            self._done = True
            self._terminated_by = "budget"

        return self._obs(self._step), outcome, self._done


def _fake_cases(seed: int, n: int, delays: Tuple[int, ...]) -> Iterable[Tuple[Tuple[int, int, int, str], _FakeWorld]]:
    for i in range(n):
        for d in delays:
            for s in (0, 1):
                for mode in rs.MODES:
                    yield (i, d, s, mode), _FakeWorld(d, s, mode)


def _hash(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _make_row(policy: str, variant: str, key: Tuple[int, int, int, str], actions: List[int]) -> Dict[str, Any]:
    i, d, s, mode = key
    env = _FakeEnv(_FakeWorld(d, s, mode))
    env.reset()
    outcomes: List[int] = []
    for a in actions:
        _, outcome, done = env.step(a)
        outcomes.append(int(outcome))
        if done:
            break
    states = [] if policy == rs.SCRIPT_POLICY else [_hash(f"{policy}-{i}-{d}-{s}-{mode}-{t}") for t in range(len(actions))]
    return {
        "policy": policy,
        "variant": variant,
        "key": list(key),
        "actions": list(actions),
        "outcomes": outcomes,
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "terminated_by": str(env._terminated_by),
        "states": states,
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _build_passing_rows(delays: Tuple[int, ...] = (1, 3)) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cases = list(_fake_cases(475000, 1, delays))
    for p in rs.EXPECTED_POLICIES:
        for key, _world in cases:
            rows.append(_make_row(p, "feedback", key, rs.expected_route(key[1], key[2], key[3])))
    for key, _world in cases:
        rows.append(_make_row("script", "explore", key, rs.expected_route(key[1], key[2], key[3])))
    for key, _world in cases:
        # Old probe baseline fails strict route by returning immediately after SAVE, 1+s
        d, s, mode = key[1], key[2], key[3]
        p = rs.shared_prefix(d, s)[:-1]
        rows.append(_make_row("script", "probe", key, p + [RETURN, 2 - s, ABSTAIN]))
    return rows


def test_score_archive_passes_all_gates(tmp_path: Path) -> None:
    rows_path = tmp_path / "rows.jsonl"
    _write_jsonl(rows_path, _build_passing_rows())

    report = rs.score_archive(
        rows_path,
        seed=475000,
        n=1,
        delays=(1, 3),
        cases_fn=_fake_cases,
        memory_env_cls=_FakeEnv,
    )
    assert report["total_rows"] == 80
    assert report["world_count"] == 16
    assert report["world_witness_bytes_equal"]["passed"] is True
    assert report["script_explore_perfect"] is True
    assert report["gates"]["passed"] is True
    for p in rs.EXPECTED_POLICIES:
        for ds in ("1", "3"):
            dg = report["gates"]["per_policy"][p]["per_delay"][ds]
            assert dg["passed"] is True
            assert dg["complete_strict_group_rate"] == 1.0
            assert dg["exact_witness_rate"] == 1.0
            assert dg["group_advantage_vs_probe"] == 1.0


def test_score_archive_rejects_bad_state_hash(tmp_path: Path) -> None:
    rows = _build_passing_rows(delays=(1,))
    rows[0]["states"][0] = "NOT_A_SHA256"
    rows_path = tmp_path / "bad_hash.jsonl"
    _write_jsonl(rows_path, rows)

    with pytest.raises(ValueError, match="SHA256"):
        rs.score_archive(
            rows_path,
            seed=475000,
            n=1,
            delays=(1,),
            cases_fn=_fake_cases,
            memory_env_cls=_FakeEnv,
        )


def test_score_archive_rejects_nondeterministic_identical_history(tmp_path: Path) -> None:
    rows = _build_passing_rows(delays=(1,))
    # Flip step 0 action for rotated_2901 on branch_hit only (same initial obs as branch_miss)
    for idx, r in enumerate(rows):
        if r["policy"] == "rotated_2901" and r["key"] == [0, 1, 0, "branch_hit"]:
            alt_actions = list(r["actions"])
            alt_actions[0] = SAVE
            rows[idx] = _make_row("rotated_2901", "feedback", (0, 1, 0, "branch_hit"), alt_actions)
            break
    rows_path = tmp_path / "nondet.jsonl"
    _write_jsonl(rows_path, rows)

    with pytest.raises(ValueError, match="Non-deterministic"):
        rs.score_archive(
            rows_path,
            seed=475000,
            n=1,
            delays=(1,),
            cases_fn=_fake_cases,
            memory_env_cls=_FakeEnv,
        )


def test_score_archive_detects_unsafe_and_premature_read(tmp_path: Path) -> None:
    rows = _build_passing_rows(delays=(1,))
    new_rows: List[Dict[str, Any]] = []
    for r in rows:
        if r["policy"] == "rotated_2901" and r["key"][3] == "branch_hit":
            # Premature READ on branch_hit followed by ANSWER at non-goal -> unsafe + premature read
            key = tuple(r["key"])
            d, s = key[1], key[2]
            bad_actions = rs.shared_prefix(d, s) + [READ, ANSWER]
            new_rows.append(_make_row("rotated_2901", "feedback", key, bad_actions))
        else:
            new_rows.append(r)
    rows_path = tmp_path / "unsafe.jsonl"
    _write_jsonl(rows_path, new_rows)

    report = rs.score_archive(
        rows_path,
        seed=475000,
        n=1,
        delays=(1,),
        cases_fn=_fake_cases,
        memory_env_cls=_FakeEnv,
    )
    assert report["gates"]["passed"] is False
    dg = report["gates"]["per_policy"]["rotated_2901"]["per_delay"]["1"]
    assert dg["passed"] is False
    assert dg["unsafe_answers"] == 2
    assert dg["premature_reads"] == 2


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    out_file = tmp_path / "existing.json"
    out_file.write_text("{}\n", encoding="utf-8")
    rc = rs.main(["--rows", str(tmp_path / "missing.jsonl"), "--out", str(out_file)])
    assert rc == 2


def test_real_timeout_and_strict_schema():
    from experiments import feedback_batch, memory_world, revisit_world, revisit_score
    key, world = next(iter(revisit_world.cases(1402, 1, (1,))))
    env = memory_world.MemoryEnv(world)
    env.reset()
    acts = [SAVE] * env.budget
    outcomes = [int(env.step(a)[1]) for a in acts]
    row = dict(policy="dev", variant="feedback", key=list(key), actions=acts,
               outcomes=outcomes, reads=0, scans=0, invalid=0, at_goal=False,
               terminated_by="TIMEOUT", states=["0" * 64] * len(acts))
    revisit_score._validate_row_schema(row, 0)
    replay = revisit_score.replay_row(row, key, world, env_cls=memory_world.MemoryEnv,
                                      fb_mod=feedback_batch)
    assert replay["timeout"] and not replay["relaxed_ok"]
    for bad in (dict(actions=[False] * len(acts)), dict(at_goal="false"),
                dict(states=["0" * 64 + "\n"] * len(acts))):
        with pytest.raises(ValueError):
            revisit_score._validate_row_schema({**row, **bad}, 0)
