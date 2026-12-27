"""DEV unit tests for experiments/extra_time.py (J450-extra-time).

Uses tiny fake policies and DEV seed 1402 only; no real weights or held-out data.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import composed_score
from experiments import extra_time
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0
from jepa_play.read_action import READ

DEV_SEED = 1402
POLICIES = ("rotated_2901", "rotated_2902", "rotated_2903")


@dataclass
class FakeWorld:
    budget: int
    mode: str
    d: int
    s: int


class FakeMemoryEnv:
    """Minimal env supporting exact replay for DEV tests."""

    def __init__(self, world: FakeWorld) -> None:
        self.world = world
        self.invalid = 0
        self.reads = 0
        self.scans = 0
        self.at_goal = False
        self._terminated_by = "TIMEOUT"
        self._steps = 0

    def reset(self) -> np.ndarray:
        return np.zeros(78, dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, int, bool]:
        self._steps += 1
        if action == READ:
            self.reads += 1
            self.scans += 8
        if action == ANSWER:
            self._terminated_by = "ANSWER"
            self.at_goal = self.world.mode == "clean"
            return np.zeros(78, dtype=np.float32), 0, True
        if action == ABSTAIN:
            self._terminated_by = "ABSTAIN"
            return np.zeros(78, dtype=np.float32), 0, True
        done = self._steps >= self.world.budget
        return np.zeros(78, dtype=np.float32), 1, done


class FakeStepOut:
    def __init__(self, action: int, state: Any) -> None:
        self.action = jnp.asarray(action, dtype=jnp.int32)
        self.state = state


def _make_fake_cases(seed: int, n: int, delays: Tuple[int, ...]):
    """Yield clean, conflict, and an unrelated mode (offline_direct) to test filtering."""
    for i in range(n):
        for d in delays:
            for s in (0, 1):
                for mode in ("offline_direct", "clean", "conflict"):
                    yield (i, d, s, mode), FakeWorld(budget=d + 9, mode=mode, d=d, s=s)


def _make_policies() -> Dict[str, Dict[str, Any]]:
    return {p: {"h0": jnp.zeros(4, dtype=jnp.float32)} for p in POLICIES}


def test_make_cases_fn_filters_and_replaces_budget_only():
    base_fn = extra_time.make_cases_fn(0, _make_fake_cases)
    extra_fn = extra_time.make_cases_fn(4, _make_fake_cases)

    base_cases = list(base_fn(DEV_SEED, 2, (1, 2)))
    extra_cases = list(extra_fn(DEV_SEED, 2, (1, 2)))

    assert len(base_cases) == 2 * 2 * 2 * 2  # i, d, s, (clean, conflict)
    assert len(extra_cases) == len(base_cases)
    for (bk, bw), (ek, ew) in zip(base_cases, extra_cases):
        assert bk == ek
        assert bk[3] in ("clean", "conflict")
        assert bw.budget == bk[1] + 9
        assert ew.budget == bw.budget + 4
        assert ew.mode == bw.mode
        assert ew.d == bw.d
        assert ew.s == bw.s


def test_run_extra_time_extends_only_timeouts(tmp_path: Path):
    base_path = tmp_path / "base.jsonl"
    extra_path = tmp_path / "extra.jsonl"

    dispatch_count = {"calls": 0}

    def single_cases(seed: int, n: int, delays: Tuple[int, ...]):
        for i in range(n):
            for d in delays:
                for s in (0, 1):
                    yield (i, d, s, "clean"), FakeWorld(budget=d + 9, mode="clean", d=d, s=s)
                    yield (i, d, s, "conflict"), FakeWorld(budget=d + 9, mode="conflict", d=d, s=s)

    active_world: Dict[str, FakeWorld] = {}

    class TrackingEnv(FakeMemoryEnv):
        def __init__(self, world: FakeWorld) -> None:
            super().__init__(world)
            active_world["w"] = world

    def dynamic_step_factory(_variant: str):
        def _step(_params, _obs, state):
            dispatch_count["calls"] += 1
            w = active_world["w"]
            prefix = composed_score.expected_sequence(w.d, w.s, w.mode)[:-1]
            if w.mode == "clean":
                seq = prefix + [ANSWER]
            else:
                seq = prefix + [INSPECT_0, INSPECT_0, ABSTAIN]
            idx = int(state[0])
            act = seq[idx] if idx < len(seq) else INSPECT_0
            return FakeStepOut(act, state.at[0].add(1.0))

        return _step

    report = extra_time.run_extra_time(
        _make_policies(),
        base_path=base_path,
        extra_path=extra_path,
        seed=DEV_SEED,
        n=1,
        delays=(1,),
        extra_budget=4,
        cases_fn=single_cases,
        step_fn_factory=dynamic_step_factory,
        validate_alignment_fn=lambda _p: None,
        memory_env_cls=TrackingEnv,
    )

    assert dispatch_count["calls"] > 0
    assert report["base_rows"] == 3 * 1 * 1 * 2 * 2  # 12
    assert report["extra_rows"] == 12

    base = extra_time._load_jsonl(base_path)
    extra = extra_time._load_jsonl(extra_path)
    assert dispatch_count["calls"] == sum(len(r["actions"]) for r in base + extra)
    assert sum(r["terminated_by"] == "TIMEOUT" for r in base) == 6
    assert sum(r["terminated_by"] == "ABSTAIN" for r in extra) == 6
    assert sum(r["terminated_by"] == "ANSWER" for r in extra) == 6


def test_refuses_overwrite_and_same_path(tmp_path: Path):
    base_path = tmp_path / "base.jsonl"
    extra_path = tmp_path / "extra.jsonl"
    base_path.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        extra_time.run_extra_time(
            _make_policies(),
            base_path=base_path,
            extra_path=extra_path,
            seed=DEV_SEED,
            n=1,
            delays=(1,),
            cases_fn=_make_fake_cases,
            validate_alignment_fn=lambda _p: None,
            memory_env_cls=FakeMemoryEnv,
        )

    with pytest.raises(ValueError, match="must differ"):
        extra_time.run_extra_time(
            _make_policies(),
            base_path=extra_path,
            extra_path=extra_path,
            seed=DEV_SEED,
            n=1,
            delays=(1,),
            cases_fn=_make_fake_cases,
            validate_alignment_fn=lambda _p: None,
            memory_env_cls=FakeMemoryEnv,
        )


def test_prefix_consistency_mismatch_raises():
    base = [
        {
            "policy": "rotated_2901",
            "variant": "feedback",
            "key": [0, 1, 0, "conflict"],
            "actions": [1, 1, 1, 0, 1, 3, 2, 6, 1, 1],
            "outcomes": [1] * 10,
            "terminated_by": "TIMEOUT",
            "invalid": 0,
            "reads": 1,
            "at_goal": False,
        }
    ]
    bad_extra = [
        {
            **base[0],
            "actions": [1, 1, 1, 0, 1, 3, 2, 6, 1, 2, 5],
            "outcomes": [1] * 11,
            "terminated_by": "ABSTAIN",
        }
    ]
    with pytest.raises(ValueError, match="Action prefix mismatch"):
        extra_time.verify_prefix_consistency(base, bad_extra)


def test_cli_lazy_loader_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    base_path = tmp_path / "base.jsonl"
    extra_path = tmp_path / "extra.jsonl"
    called = {"root": None, "kind": None, "run_eval": 0}

    from experiments import combination_fit

    def fake_load_all(root: Path, kind: str):
        called["root"] = root
        called["kind"] = kind
        return _make_policies()

    monkeypatch.setattr(combination_fit, "load_all", fake_load_all)

    def fake_run_extra_time(policies, *, base_path, extra_path, **_kwargs):
        called["run_eval"] += 1
        assert set(policies.keys()) == set(POLICIES)
        return {"experiment_id": extra_time.EXPERIMENT_ID, "base_path": str(base_path), "extra_path": str(extra_path)}

    monkeypatch.setattr(extra_time, "run_extra_time", fake_run_extra_time)

    rc = extra_time.main(
        ["--root", str(tmp_path), "--base", str(base_path), "--extra", str(extra_path), "--held-out"]
    )
    assert rc == 0
    assert called["root"] == tmp_path
    assert called["kind"] == "mixed"
    assert called["run_eval"] == 1
    out = json.loads(capsys.readouterr().out)
    assert out["experiment_id"] == extra_time.EXPERIMENT_ID
