"""Unit tests for J418-history-run using mocks and untrained init (no J417)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import history_run
from jepa_play import read_action


DEV_SEEDS = (1402, 1403)


def _mock_params(seed: int) -> dict[str, jax.Array]:
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, len(read_action.PARAM_SHAPES))
    params: dict[str, jax.Array] = {}
    for k, (name, shape) in zip(keys, read_action.PARAM_SHAPES.items()):
        if name == "h0":
            params[name] = jnp.clip(jax.random.normal(k, shape, dtype=jnp.float32) * 0.1, -1.0, 1.0)
        elif name == "read_b":
            params[name] = jnp.zeros(shape, dtype=jnp.float32)
        else:
            params[name] = jax.random.normal(k, shape, dtype=jnp.float32) * 0.2
    return params


def _mock_make_pair(seed: int, delay: int, order: int, goal: int):
    rng = np.random.default_rng(seed * 100 + delay * 10 + order * 2 + goal)
    t_len = delay + 7
    shared_suffix = rng.standard_normal((2, read_action.OBS_DIM)).astype(np.float32)
    clean_obs = rng.standard_normal((t_len, read_action.OBS_DIM)).astype(np.float32)
    conflict_obs = rng.standard_normal((t_len, read_action.OBS_DIM)).astype(np.float32)
    clean_obs[-2:] = shared_suffix
    conflict_obs[-2:] = shared_suffix
    prefix_actions = [1] * (delay + 3) + [1 + (order ^ goal), 1, 6, 1]
    conflict_actions = [1] * (delay + 3) + [1 + (1 - (order ^ goal)), 1, 6, 1]
    clean = {
        "actions": prefix_actions,
        "outcomes": [0] * len(prefix_actions),
        "obs": clean_obs,
        "witness": 4,
    }
    conflict = {
        "actions": conflict_actions,
        "outcomes": [0] * len(conflict_actions),
        "obs": conflict_obs,
        "witness": 5,
    }
    return clean, conflict


def test_suffix_hash_matches_contiguous_little_endian_fp32():
    obs = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    expected = hashlib.sha256(np.ascontiguousarray(obs[-2:], dtype="<f4").tobytes()).hexdigest()
    assert history_run.suffix_hash(obs) == expected


def test_eval_episode_reset_timing_just_before_obs_minus_2():
    params = _mock_params(DEV_SEEDS[0])
    clean, conflict = _mock_make_pair(DEV_SEEDS[0], 1, 0, 1)

    c_logits, c_reset = history_run.eval_episode(params, clean["obs"])
    k_logits, k_reset = history_run.eval_episode(params, conflict["obs"])

    assert len(c_logits) == 7 and all(np.isfinite(c_logits))
    assert len(c_reset) == 7 and all(np.isfinite(c_reset))
    # Identical final two observations => identical reset logits.
    np.testing.assert_array_equal(np.asarray(c_reset, dtype=np.float32), np.asarray(k_reset, dtype=np.float32))
    # Divergent earlier history => distinct full logits.
    assert not np.allclose(c_logits, k_logits)

    # Verify reset happens strictly before obs[-2]: stepping h0 on obs[-2], obs[-1].
    s = params["h0"]
    s = read_action.step(params, jnp.asarray(clean["obs"][-2], dtype=jnp.float32), s).state
    out = read_action.step(params, jnp.asarray(clean["obs"][-1], dtype=jnp.float32), s)
    np.testing.assert_allclose(np.asarray(c_reset, dtype=np.float32), np.asarray(out.logits, dtype=np.float32), atol=1e-6)


def test_run_eval_writes_expected_schema_and_refuses_overwrite(tmp_path: Path):
    out_path = tmp_path / "rows.jsonl"
    policies = {
        "plain_1402": _mock_params(DEV_SEEDS[0]),
        "stable_1403": _mock_params(DEV_SEEDS[1]),
    }
    count = history_run.run_eval(
        policies,
        out_path=out_path,
        seeds=DEV_SEEDS,
        delays=(1, 2),
        orders=(0,),
        goals=(1,),
        make_pair_fn=_mock_make_pair,
    )
    assert count == 2 * 2 * 2 * 1 * 1 * 2  # 16 rows
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == count

    required_keys = {
        "policy",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "actions",
        "outcomes",
        "witness",
        "logits",
        "reset_logits",
        "suffix_hash",
    }
    for line in lines:
        row = json.loads(line)
        assert set(row.keys()) == required_keys
        assert row["mode"] in ("clean", "conflict")
        assert len(row["logits"]) == 7
        assert len(row["reset_logits"]) == 7
        assert len(row["suffix_hash"]) == 64

    with pytest.raises(FileExistsError):
        history_run.run_eval(
            policies,
            out_path=out_path,
            seeds=DEV_SEEDS,
            delays=(1,),
            orders=(0,),
            goals=(0,),
            make_pair_fn=_mock_make_pair,
        )
