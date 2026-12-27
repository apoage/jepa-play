"""Unit tests for J349-probe-rollout using mock weights and DEV seeds 1402/1403."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import probe_rollout, sensor_world
from jepa_play import read_action

DEV_SEEDS = (1402,)
MOCK_FIT_SEEDS = (2501,)
EXPECTED_TRACE_KEYS = {
    "policy",
    "seed",
    "order1",
    "goal1",
    "order2",
    "goal2",
    "actions",
    "packets",
    "margins",
}
EXPECTED_META_KEYS = {
    "fingerprints_before",
    "fingerprints_after",
    "seeds",
    "policies",
    "total_traces",
}


def _make_mock_params(seed: int) -> Dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    params: Dict[str, jax.Array] = {}
    for key, shape in read_action.PARAM_SHAPES.items():
        if key == "h0":
            arr = rng.uniform(-0.2, 0.2, size=shape).astype(np.float32)
        elif key == "read_b":
            arr = np.array([-5.0], dtype=np.float32)
        else:
            arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        params[key] = jnp.asarray(arr, dtype=jnp.float32)
    read_action.validate_params(params)
    return params


class _MockPair:
    """Mock J348 Pair that delegates to sensor_world.frames/response (d=2)."""

    instances: List["_MockPair"] = []

    def __init__(self, seed: int, order1: int, goal1: int, order2: int, goal2: int):
        self.seed = int(seed)
        self.order1 = int(order1)
        self.goal1 = int(goal1)
        self.order2 = int(order2)
        self.goal2 = int(goal2)
        self.stage = 0
        self.start_calls = 0
        self.act_calls = 0
        self.received_actions: List[int] = []
        _MockPair.instances.append(self)

    def start(self) -> np.ndarray:
        assert self.stage == 0, "start() called twice"
        self.start_calls += 1
        self.stage = 1
        return sensor_world.frames(self.seed, 2, self.order1, self.goal1)

    def act(self, action: int) -> Tuple[int, np.ndarray | None]:
        self.act_calls += 1
        self.received_actions.append(int(action))
        if self.stage == 1:
            pkt = sensor_world.response(self.seed, self.order1, self.goal1, int(action))
            if pkt == 1:
                self.stage = 2
                return 1, sensor_world.frames(self.seed + 1, 2, self.order2, self.goal2)
            self.stage = 3
            return 0, None
        if self.stage == 2:
            pkt = sensor_world.response(self.seed + 1, self.order2, self.goal2, int(action))
            self.stage = 3
            return int(pkt), None
        raise AssertionError(f"act() called in invalid stage {self.stage}")


def _sequential_two_stage(
    params: Dict[str, jax.Array],
    fr1: np.ndarray,
    fr2: np.ndarray,
    *,
    reset_between_stages: bool,
):
    with jax.default_matmul_precision("highest"):
        h = params["h0"]
        for t in range(fr1.shape[0]):
            out1 = read_action.step(params, jnp.asarray(fr1[t]), h)
            h = out1.state
        h2 = params["h0"] if reset_between_stages else h
        for t in range(fr2.shape[0]):
            out2 = read_action.step(params, jnp.asarray(fr2[t]), h2)
            h2 = out2.state
    return (
        int(out1.action),
        float(out1.margin),
        int(out2.action),
        float(out2.margin),
    )


def test_rollout_schema_fingerprints_alignment_and_controls(tmp_path: Path) -> None:
    _MockPair.instances.clear()
    obs_params = _make_mock_params(1402)
    shuf_params = _make_mock_params(1403)
    # Give stage-2 a stronger difference between continuous and reset states.
    obs_params["wh"] = jnp.asarray(
        np.random.default_rng(14020).standard_normal(obs_params["wh"].shape) * 0.4,
        dtype=jnp.float32,
    )
    obs_params["h0"] = jnp.asarray(
        np.random.default_rng(14021).uniform(-0.8, 0.8, size=obs_params["h0"].shape),
        dtype=jnp.float32,
    )

    mock_sf = SimpleNamespace(
        load_frozen=lambda _root, arm: {2501: obs_params if arm == "observed" else shuf_params}
    )
    mock_pp = SimpleNamespace(Pair=_MockPair)
    out_dir = tmp_path / "out"

    meta = probe_rollout.rollout(
        tmp_path / "root",
        out_dir,
        seeds=DEV_SEEDS,
        fit_seeds=MOCK_FIT_SEEDS,
        probe_pair=mock_pp,
        sensor_fit=mock_sf,
        sensor_world=sensor_world,
    )

    # Exclusive output: second call must fail.
    with pytest.raises(FileExistsError):
        probe_rollout.rollout(
            tmp_path / "root",
            out_dir,
            seeds=DEV_SEEDS,
            fit_seeds=MOCK_FIT_SEEDS,
            probe_pair=mock_pp,
            sensor_fit=mock_sf,
            sensor_world=sensor_world,
        )

    assert set(meta.keys()) == EXPECTED_META_KEYS
    assert meta["seeds"] == list(DEV_SEEDS)
    assert meta["policies"] == [
        "observed-2501",
        "shuffled-2501",
        "reset-2501",
        "script",
        "repeat",
    ]
    expected_fp_keys = {"observed-2501", "shuffled-2501"}
    assert set(meta["fingerprints_before"].keys()) == expected_fp_keys
    assert set(meta["fingerprints_after"].keys()) == expected_fp_keys
    assert meta["fingerprints_before"] == meta["fingerprints_after"]

    meta_disk = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta_disk == meta

    lines = (out_dir / "traces.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == meta["total_traces"] == 5 * len(DEV_SEEDS) * 16

    traces = [json.loads(line) for line in lines]
    by_policy: Dict[str, List[dict]] = {}
    for tr in traces:
        assert set(tr.keys()) == EXPECTED_TRACE_KEYS
        by_policy.setdefault(tr["policy"], []).append(tr)
        if tr["policy"] in ("script", "repeat"):
            assert tr["margins"] is None
        else:
            assert isinstance(tr["margins"], list)
            assert len(tr["margins"]) == len(tr["actions"])
        assert len(tr["actions"]) == len(tr["packets"])
        if tr["packets"][0] == 0:
            assert len(tr["actions"]) == 1
        else:
            assert len(tr["actions"]) == 2

    # Script must be perfect (length 2, packets [1, 1]).
    for tr in by_policy["script"]:
        assert tr["packets"] == [1, 1]

    # Repeat always repeats first action; wrong on changed-side cases.
    for tr in by_policy["repeat"]:
        assert tr["packets"][0] == 1
        assert tr["actions"][1] == tr["actions"][0]
        changed = (tr["order1"] ^ tr["goal1"]) != (tr["order2"] ^ tr["goal2"])
        assert tr["packets"][1] == (0 if changed else 1)

    # No double processing on any Pair instance.
    for inst in _MockPair.instances:
        assert inst.start_calls == 1
        assert inst.act_calls in (1, 2)

    # Check continuous vs reset handoff matches sequential execution for survivors.
    for pname, reset_flag in (("observed-2501", False), ("reset-2501", True)):
        expected_order = [
            (s, o1, g1, o2, g2)
            for s in DEV_SEEDS
            for o1 in (0, 1)
            for g1 in (0, 1)
            for o2 in (0, 1)
            for g2 in (0, 1)
        ]
        actual_order = [
            (t["seed"], t["order1"], t["goal1"], t["order2"], t["goal2"])
            for t in by_policy[pname]
        ]
        assert actual_order == expected_order

        for tr in by_policy[pname]:
            if tr["packets"][0] == 1:
                fr1 = sensor_world.frames(tr["seed"], 2, tr["order1"], tr["goal1"])
                fr2 = sensor_world.frames(tr["seed"] + 1, 2, tr["order2"], tr["goal2"])
                a1, m1, a2, m2 = _sequential_two_stage(
                    obs_params, fr1, fr2, reset_between_stages=reset_flag
                )
                assert tr["actions"] == [a1, a2]
                assert tr["margins"][0] == pytest.approx(m1, abs=1e-5)
                assert tr["margins"][1] == pytest.approx(m2, abs=1e-5)


def test_real_pair_survivors_and_score(tmp_path):
    from experiments import probe_score

    params = _make_mock_params(1402)
    params["ba"] = params["ba"].at[1].set(10.0)
    loader = SimpleNamespace(load_frozen=lambda root, arm: {2501: params})
    out = tmp_path / "out"
    probe_rollout.rollout(tmp_path, out, seeds=(1402,), fit_seeds=(2501,), sensor_fit=loader)
    report = probe_score.score_dir(out, seeds=(1402,), fit_seeds=(2501,))
    assert report["total_traces"] == 80
    assert report["metrics"]["script"]["groups_passed"] == 1
    assert report["metrics"]["repeat"]["changed_side_successes"] == 0
    observed = report["metrics"]["observed-2501"]
    assert observed["first_successes"] == observed["second_conditional_total"] == 8
    assert observed["second_successes"] == 4
    with pytest.raises(probe_score.VerificationError, match="nonempty"):
        probe_score.score_dir(out, seeds=(1402,), fit_seeds=())
