"""DEV tests for experiments.echo_circuit_eval (J361) and the integrated circuit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_env, echo_circuit_eval, echo_world
from jepa_play import read_action

DEV_SEED = 1402


def _mock_params(*, disconnected: bool) -> Dict[str, jax.Array]:
    """Build valid zero-initialized read_action params with a simple action bias."""
    params: Dict[str, jax.Array] = {}
    for key, shape in read_action.PARAM_SHAPES.items():
        params[key] = jnp.zeros(shape, dtype=jnp.float32)
    # Biased to ADVANCE (0) when connected, INSPECT_0 (1) when disconnected.
    ba = np.zeros(read_action.NUM_ACTIONS - 1, dtype=np.float32)
    if disconnected:
        ba[1] = 2.0
    else:
        ba[0] = 2.0
    params["ba"] = jnp.asarray(ba, dtype=jnp.float32)
    return params


def test_build_frames_d6_and_stress() -> None:
    f3 = echo_circuit_eval._build_frames(
        DEV_SEED, 3, 0, 1, stress=False, echo_world=echo_world, branch_env=branch_env
    )
    f6 = echo_circuit_eval._build_frames(
        DEV_SEED, 6, 0, 1, stress=False, echo_world=echo_world, branch_env=branch_env
    )
    assert f3.shape == (5, read_action.OBS_DIM)
    assert f6.shape == (8, read_action.OBS_DIM)
    # Shared prefix [cue, d1, d2, d3] identical.
    assert np.array_equal(f3[:4], f6[:4])
    # Goal preserved on extra distractors and echo copies final distractor.
    assert np.array_equal(f6[4, 32:], f6[3, 32:])
    assert np.array_equal(f6[5, 32:], f6[3, 32:])
    assert np.array_equal(f6[6, 32:], f6[3, 32:])
    assert np.array_equal(f6[7], f6[6])
    # Verify sequential RNG matches single rng(seed + 1000000).
    rng = np.random.default_rng(DEV_SEED + 1000000)
    for idx in (4, 5, 6):
        expected = branch_env._unit_vec(rng, 32)
        assert np.array_equal(f6[idx, :32], expected)

    # Alias stress: d=2 only, second distractor has [:32] coords 14..31 negated.
    fs = echo_circuit_eval._build_frames(
        DEV_SEED, 2, 1, 0, stress=True, echo_world=echo_world, branch_env=branch_env
    )
    assert fs.shape == (4, read_action.OBS_DIM)
    assert np.array_equal(fs[2, :14], fs[1, :14])
    assert np.array_equal(fs[2, 14:32], -fs[1, 14:32])
    assert np.isclose(np.linalg.norm(fs[2, :32]), 1.0, atol=1e-5)
    assert not np.array_equal(fs[2], fs[1])
    assert np.array_equal(fs[3], fs[2])

    with pytest.raises(ValueError):
        echo_circuit_eval._build_frames(
            DEV_SEED, 3, 0, 0, stress=True, echo_world=echo_world, branch_env=branch_env
        )


def test_evaluate_with_mock_build(tmp_path: Path) -> None:
    out_dir = tmp_path / "eval_out"
    calls = []

    def mock_build(*, disconnected: bool = False) -> Dict[str, jax.Array]:
        calls.append(disconnected)
        return _mock_params(disconnected=disconnected)

    summary = echo_circuit_eval.evaluate(out_dir, seeds=(DEV_SEED,), build=mock_build)
    assert calls == [False, True]
    assert summary["fingerprints_unchanged"] is True
    assert summary["shared_prefix_check"]["passed"] is True

    # Expected cases per policy: 4 delays * 4 (order,goal) + 4 stress = 20
    assert summary["expected_cases_per_policy"] == 20
    assert summary["total_traces"] == 80

    # Script must be perfect on normal and stress, including d=6 (8 calls).
    script_sum = summary["policies"]["script"]
    assert script_sum["joint_groups"] == 1
    assert script_sum["stress"]["passed_groups"] == 1
    assert script_sum["by_delay"]["6"]["calls"] == 4 * 8

    # Fixed clock must have zero joint groups.
    assert summary["policies"]["fixed"]["joint_groups"] == 0

    # Verify exclusive output dir.
    with pytest.raises(FileExistsError):
        echo_circuit_eval.evaluate(out_dir, seeds=(DEV_SEED,), build=mock_build)

    # Verify files and exact trace schema.
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["fingerprints_before"] == meta["fingerprints_after"]

    lines = (out_dir / "traces.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 80
    expected_keys = set(echo_circuit_eval.TRACE_KEYS)
    for line in lines:
        tr = json.loads(line)
        assert set(tr.keys()) == expected_keys
        assert isinstance(tr["stress"], bool)
        assert isinstance(tr["margins"], list)
        assert len(tr["margins"]) == len(tr["actions"])
        if tr["policy"] in ("script", "fixed"):
            assert all(m is None for m in tr["margins"])
        else:
            assert all(isinstance(m, (int, float)) for m in tr["margins"])


def test_real_circuit_and_alias(tmp_path):
    out = tmp_path / "dev"
    echo_circuit_eval.evaluate(out, seeds=(DEV_SEED,))
    summary = json.loads((out / "summary.json").read_text())
    policies = summary["policies"]
    assert policies["authored"]["joint_groups"] == 1
    assert policies["disconnected"]["joint_groups"] == 0
    assert policies["authored"]["stress"]["passed_groups"] == 0
    assert policies["script"]["stress"]["passed_groups"] == 1
