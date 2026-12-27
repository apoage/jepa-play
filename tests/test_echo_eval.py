"""Unit tests for experiments.echo_eval using DEV seed 1402 and mocks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_eval
from jepa_play import read_action, recurrent

DEV_SEED = 1402


class MockEchoEpisode:
    """Minimal closed-loop mock implementing the echo_world.Episode contract."""

    def __init__(self, seed: int, d: int, order: int, goal: int):
        self.seed = int(seed)
        self.d = int(d)
        self.order = int(order)
        self.goal = int(goal)
        self._frames = self._build_frames(self.seed, self.d, self.order, self.goal)
        self._t = 0
        self._done = False
        self.started = False

    @staticmethod
    def _unit_vec(rng: np.random.Generator) -> np.ndarray:
        v = rng.standard_normal(32).astype(np.float32)
        return v / np.linalg.norm(v)

    @classmethod
    def _build_frames(cls, seed: int, d: int, order: int, goal: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        a = cls._unit_vec(rng)
        b = cls._unit_vec(rng)
        dists = [cls._unit_vec(rng) for _ in range(3)]
        left = a if order == 0 else b
        req = a if goal == 0 else b
        # Length is d + 2: cue (0), d distractors (1..d), echo (d+1) = copy of frame d.
        out = np.zeros((d + 2, 78), dtype=np.float32)
        out[0, :32] = left
        out[0, 32:64] = req
        for i in range(d):
            out[1 + i, :32] = dists[i]
            out[1 + i, 32:64] = req
        out[-1] = out[-2]
        return out

    def start(self) -> np.ndarray:
        assert not self.started
        self.started = True
        self._t = 0
        return self._frames[0].copy()

    def act(self, action: int) -> Tuple[int, Optional[np.ndarray]]:
        assert self.started and not self._done
        a = int(action)
        echo_step = self.d + 1
        if self._t < echo_step:
            if a == echo_eval.ACTION_ADVANCE:
                self._t += 1
                return 1, self._frames[self._t].copy()
            self._done = True
            return 0, None
        target = echo_eval.INSPECT_0 if (self.order ^ self.goal) == 0 else echo_eval.INSPECT_1
        self._done = True
        return (1 if a == target else 0), None


class MockEchoWorld:
    Episode = MockEchoEpisode


def _make_mock_params(seed: int) -> Dict[str, jax.Array]:
    key = jax.random.PRNGKey(seed)
    base = {}
    for name, shape in recurrent.PARAM_SHAPES.items():
        key, sub = jax.random.split(key)
        base[name] = (0.05 * jax.random.normal(sub, shape, dtype=jnp.float32)).astype(jnp.float32)
    base["h0"] = jnp.clip(base["h0"], -1.0, 1.0)
    return read_action.upgrade(base)


class MockEchoFit:
    def __init__(self, fit_seeds=(2501,)):
        self.params = {int(fs): _make_mock_params(int(fs)) for fs in fit_seeds}

    def load_frozen(self, root: Path) -> Mapping[int, Mapping[str, jax.Array]]:
        return self.params


def test_evaluate_dev_seed_coverage_schema_and_scripts(tmp_path: Path):
    root = tmp_path / "run"
    root.mkdir()
    out = tmp_path / "out"
    fit_seeds = (2501,)
    delays = (1, 2, 3)
    seeds = (DEV_SEED,)

    summary = echo_eval.evaluate(
        root,
        out,
        seeds=seeds,
        delays=delays,
        fit_seeds=fit_seeds,
        echo_world=MockEchoWorld,
        echo_fit=MockEchoFit(fit_seeds=fit_seeds),
    )

    assert (out / "meta.json").exists()
    assert (out / "traces.jsonl").exists()
    assert (out / "summary.json").exists()

    assert summary["fingerprints_unchanged"] is True
    assert summary["shared_prefix_check"]["passed"] is True
    assert summary["expected_cases_per_policy"] == 12
    assert summary["total_traces"] == 12 * 4  # fit-2501, reset-2501, script, fixed
    assert set(summary["policies"].keys()) == {"fit-2501", "reset-2501", "script", "fixed"}

    # Echo script solves every delay and the joint group.
    assert summary["policies"]["script"]["joint_groups"] == 1
    for d in ("1", "2", "3"):
        assert summary["policies"]["script"]["by_delay"][d]["passed_groups"] == 1
        assert summary["policies"]["script"]["by_delay"][d]["invalid_actions"] == 0
        assert summary["policies"]["script"]["by_delay"][d]["decision_margins"] is None

    # Fixed-2 script inspects on 4th observation (index 3): passes d=2 only, 0 joint groups.
    assert summary["policies"]["fixed"]["joint_groups"] == 0
    assert summary["policies"]["fixed"]["by_delay"]["1"]["passed_groups"] == 0
    assert summary["policies"]["fixed"]["by_delay"]["2"]["passed_groups"] == 1
    assert summary["policies"]["fixed"]["by_delay"]["3"]["passed_groups"] == 0
    assert summary["policies"]["fixed"]["by_delay"]["1"]["advance_on_echo"] == 4
    assert summary["policies"]["fixed"]["by_delay"]["3"]["premature_non_advance"] == 4

    # Check traces.jsonl exact schema.
    rows = [json.loads(line) for line in (out / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 48
    expected_fields = set(echo_eval.TRACE_KEYS)
    for row in rows:
        assert set(row.keys()) == expected_fields
        assert 1 <= len(row["actions"]) <= echo_eval.MAX_CALLS
        assert len(row["packets"]) == len(row["actions"])
        if row["policy"] in ("script", "fixed"):
            assert row["margins"] is None
        else:
            assert isinstance(row["margins"], list)
            assert len(row["margins"]) == len(row["actions"])

    # Exclusive output directory.
    with pytest.raises(FileExistsError):
        echo_eval.evaluate(
            root,
            out,
            seeds=seeds,
            delays=delays,
            fit_seeds=fit_seeds,
            echo_world=MockEchoWorld,
            echo_fit=MockEchoFit(fit_seeds=fit_seeds),
        )


def test_replay_validation_detects_mismatch():
    bad_trace = {
        "policy": "fit-2501",
        "seed": DEV_SEED,
        "d": 1,
        "order": 0,
        "goal": 0,
        "actions": [0, 0, 1],
        "packets": [1, 1, 0],  # should be 1 at echo with matching inspect
        "margins": [0.1, 0.2, 0.3],
    }
    with pytest.raises(RuntimeError, match="Replay packet mismatch"):
        echo_eval._validate_trace_replay(bad_trace)


def test_reset_control_identical_actions_on_same_frame():
    params = _make_mock_params(2501)
    meta = [(DEV_SEED, 2, 0, 0), (DEV_SEED, 2, 1, 0)]
    traces = echo_eval._run_neural_closed_loop(
        "reset-2501", params, meta, MockEchoWorld, reset_every_frame=True
    )
    # After cue frame (t=0), frame 1 is identical distractor; reset policy must match at t=1.
    if len(traces[0]["actions"]) > 1 and len(traces[1]["actions"]) > 1:
        assert traces[0]["actions"][1] == traces[1]["actions"][1]


@pytest.mark.parametrize("factor", ["fit_seeds", "delays", "seeds"])
def test_empty_evaluation_cannot_pass(tmp_path: Path, factor: str):
    with pytest.raises(ValueError, match="nonempty"):
        echo_eval.evaluate(tmp_path / "root", tmp_path / "out", **{factor: ()})


def test_real_echo_frames_and_untrained_cell(tmp_path):
    from types import SimpleNamespace
    from experiments import memory_fit

    loader = SimpleNamespace(load_frozen=lambda _: {DEV_SEED: memory_fit.init_memory_params(DEV_SEED)})
    echo_eval.evaluate(tmp_path, tmp_path / "out", seeds=(DEV_SEED,),
                       fit_seeds=(DEV_SEED,), echo_fit=loader)
    assert len((tmp_path / "out" / "traces.jsonl").read_text().splitlines()) == 48
