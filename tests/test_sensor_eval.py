"""Unit tests for experiments.sensor_eval using DEV seed 1402 and mocks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import sensor_eval
from jepa_play import read_action, recurrent

DEV_SEED = 1402


class MockSensorWorld:
    """Minimal deterministic mock implementing the sensor_world contract."""

    @staticmethod
    def _unit_vec(rng: np.random.Generator) -> np.ndarray:
        v = rng.standard_normal(32).astype(np.float32)
        return v / np.linalg.norm(v)

    @classmethod
    def _vecs(cls, seed: int):
        rng = np.random.default_rng(seed)
        a = cls._unit_vec(rng)
        b = cls._unit_vec(rng)
        dists = [cls._unit_vec(rng) for _ in range(3)]
        return a, b, dists

    @classmethod
    def frames(cls, seed: int, d: int, order: int, goal: int) -> np.ndarray:
        a, b, dists = cls._vecs(seed)
        left = a if order == 0 else b
        req = a if goal == 0 else b
        out = np.zeros((d + 2, 78), dtype=np.float32)
        out[0, :32] = left
        out[0, 32:64] = req
        for i in range(d):
            out[1 + i, :32] = dists[i % len(dists)]
            out[1 + i, 32:64] = req
        out[-1, 0] = 1.0
        out[-1, 32:64] = req
        return out

    @staticmethod
    def response(seed: int, order: int, goal: int, action: int) -> int:
        target = sensor_eval.INSPECT_0 if order == goal else sensor_eval.INSPECT_1
        return 1 if action == target else 0

    @staticmethod
    def script(frames: np.ndarray) -> int:
        left = frames[0, :32]
        req = frames[0, 32:64]
        return sensor_eval.INSPECT_0 if np.allclose(left, req, atol=1e-5) else sensor_eval.INSPECT_1


def _make_mock_params(seed: int) -> Dict[str, jax.Array]:
    key = jax.random.PRNGKey(seed)
    base = {}
    for name, shape in recurrent.PARAM_SHAPES.items():
        key, sub = jax.random.split(key)
        base[name] = (0.05 * jax.random.normal(sub, shape, dtype=jnp.float32)).astype(jnp.float32)
    base["h0"] = jnp.clip(base["h0"], -1.0, 1.0)
    return read_action.upgrade(base)


class MockSensorFit:
    def __init__(self, fit_seeds=(2501,)):
        self.params = {
            "observed": {fs: _make_mock_params(fs) for fs in fit_seeds},
            "shuffled": {fs: _make_mock_params(fs + 100) for fs in fit_seeds},
        }

    def load_frozen(self, root: Path, arm: str) -> Mapping[int, Mapping[str, jax.Array]]:
        return self.params[arm]


def test_evaluate_dev_seed_coverage_and_schema(tmp_path: Path):
    root = tmp_path / "run"
    root.mkdir()
    fit_seeds = (2501,)
    delays = (1, 2, 3)
    seeds = (DEV_SEED,)

    summary = sensor_eval.evaluate(
        root,
        seeds=seeds,
        delays=delays,
        fit_seeds=fit_seeds,
        sensor_world=MockSensorWorld,
        sensor_fit=MockSensorFit(fit_seeds=fit_seeds),
    )

    assert summary["fingerprints_unchanged"] is True
    assert summary["expected_cases_per_policy"] == 12
    assert summary["total_traces"] == 12 * 5  # observed, shuffled, reset, script, left
    assert set(summary["policies"].keys()) == {
        "observed-2501",
        "shuffled-2501",
        "reset-2501",
        "script",
        "left",
    }

    # Reference script should solve every group; fixed left should solve 0 groups.
    for d in ("1", "2", "3"):
        assert summary["policies"]["script"][d]["passed_groups"] == 1
        assert summary["policies"]["script"][d]["invalid_choices"] == 0
        assert summary["policies"]["script"][d]["brier"] is None
        assert summary["policies"]["left"][d]["passed_groups"] == 0
        assert summary["policies"]["observed-2501"][d]["brier"] is not None

    assert set(summary["d3_summary"].keys()) == set(summary["policies"].keys())

    # Check traces.jsonl schema.
    traces_path = root / "eval" / "traces.jsonl"
    assert traces_path.exists()
    rows = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 60
    expected_fields = {"policy", "seed", "d", "order", "goal", "action", "packet", "probs", "margin"}
    for row in rows:
        assert set(row.keys()) == expected_fields
        if row["policy"] in ("script", "left"):
            assert row["probs"] is None
            assert row["margin"] is None
        else:
            assert isinstance(row["probs"], list) and len(row["probs"]) == 7
            assert isinstance(row["margin"], float)

    # Check exclusive output directory.
    with pytest.raises(FileExistsError):
        sensor_eval.evaluate(
            root,
            seeds=seeds,
            delays=delays,
            fit_seeds=fit_seeds,
            sensor_world=MockSensorWorld,
            sensor_fit=MockSensorFit(fit_seeds=fit_seeds),
        )


def test_reset_control_ignores_past_frames():
    params = _make_mock_params(2501)
    fr_a = MockSensorWorld.frames(DEV_SEED, 2, 0, 0)
    fr_b = MockSensorWorld.frames(DEV_SEED, 2, 1, 0)  # same final frame, different first frame
    batch = np.stack([fr_a, fr_b], axis=0)

    logits, actions, margins = sensor_eval._run_batch_final_step(
        params, batch, reset_before_final=True
    )
    assert np.allclose(logits[0], logits[1], atol=1e-6)
    assert actions[0] == actions[1]
    assert np.isclose(margins[0], margins[1], atol=1e-6)


@pytest.mark.parametrize("factor", ["fit_seeds", "delays", "seeds"])
def test_empty_evaluation_cannot_pass(tmp_path, factor):
    with pytest.raises(ValueError, match="nonempty"):
        sensor_eval.evaluate(tmp_path, **{factor: ()})
