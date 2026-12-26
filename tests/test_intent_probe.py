"""Focused unit tests for J302-intent-probe (DEV seed 1402 only, no real fits)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import intent_probe
from experiments import natural_errors
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1, VEC_DIM
from experiments.route_pairs import make_pair

DEV_SEED = 1402


@dataclass(frozen=True)
class _MockStepOut:
    action: jax.Array
    margin: jax.Array
    state: jax.Array


def _make_mock_params(dim: int = 32) -> dict[str, jax.Array]:
    return {"h0": jnp.zeros((dim,), dtype=jnp.float32)}


def _make_recording_step(default_action: int = ABSTAIN):
    """Return a mock step that records incoming observations and encodes preview bit into state."""
    calls: list[int] = []

    def _step(params: Mapping[str, jax.Array], obs: jax.Array, state: jax.Array) -> _MockStepOut:
        t = len(calls)
        calls.append(t)
        # Keep a simple deterministic state update: store (preview == goal) sign in slot 0 at t=1
        # and keep it through leaf step.
        next_state = state
        if float(jnp.linalg.norm(obs[:VEC_DIM])) > 0.0:
            eq = jnp.array_equal(obs[:VEC_DIM], obs[VEC_DIM : 2 * VEC_DIM])
            # Only latch at the first preview (when slot 0 is still 0)
            bit = jnp.where(eq, jnp.float32(-1.0), jnp.float32(1.0))
            next_state = jnp.where(state[0] == 0.0, state.at[0].set(bit), state)
        return _MockStepOut(
            action=jnp.asarray(default_action, dtype=jnp.int32),
            margin=jnp.asarray(0.5, dtype=jnp.float32),
            state=next_state,
        )

    return _step, calls


def test_direct_tie_and_threshold():
    assert intent_probe.predict_from_score(0.0) == -1
    assert intent_probe.predict_from_score(-1e-6) == -1
    assert intent_probe.predict_from_score(1e-6) == 1
    assert intent_probe.predict_from_score(2.5) == 1


def test_analytic_toy_ridge_decoder():
    # X has mean offset (not centered) and non-unit scale to verify unstandardized centering.
    X = np.array(
        [
            [10.0, 1.0],
            [12.0, 1.0],
            [10.0, 3.0],
            [12.0, 3.0],
        ],
        dtype=np.float32,
    )
    y = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float32)

    alpha = 1e-3
    probe = intent_probe.fit_ridge_probe(X, y, alpha=alpha)

    # Analytic solution: Xc = [[-1,-1],[1,-1],[-1,1],[1,1]], Xc.T @ Xc = 4*I, Xc.T @ yc = [4, 0]
    expected_w0 = 4.0 / (4.0 + alpha)
    expected_b = -11.0 * expected_w0

    assert probe.weights.dtype == jnp.float32
    assert probe.bias.dtype == jnp.float32
    assert np.isclose(float(probe.weights[0]), expected_w0, atol=1e-5)
    assert np.isclose(float(probe.weights[1]), 0.0, atol=1e-5)
    assert np.isclose(float(probe.bias), expected_b, atol=1e-5)

    assert intent_probe.predict_from_score(intent_probe.score_state(probe, X[0])) == -1
    assert intent_probe.predict_from_score(intent_probe.score_state(probe, X[1])) == 1


def test_forced_prefix_vs_natural_step():
    clean_world, _ = make_pair(seed=DEV_SEED, delay=3, order=0, goal=0, kind="intention")
    params = _make_mock_params()
    prefix = natural_errors._expected_canonical_prefix(order=0, goal=0)

    # Forced prefix overrides model proposal (ABSTAIN) for t=0..9, still calls base_step.
    base_step, calls = _make_recording_step(default_action=ABSTAIN)
    forced_step = intent_probe.make_forced_prefix_step(base_step, prefix)
    forced_trace = natural_errors.rollout_episode(params, clean_world, forced_step)

    assert forced_trace["actions"][:10] == prefix
    assert forced_trace["actions"][10] == ABSTAIN
    assert len(calls) == len(forced_trace["actions"])
    assert natural_errors._is_canonical_prefix(forced_trace, order=0, goal=0)

    # Natural step does NOT force prefix.
    nat_step, _ = _make_recording_step(default_action=ABSTAIN)
    nat_trace = natural_errors.rollout_episode(params, clean_world, nat_step)
    assert nat_trace["actions"][0] == ABSTAIN
    assert not natural_errors._is_canonical_prefix(nat_trace, order=0, goal=0)


def test_label_from_obs_t1():
    obs_match = np.zeros((2 * VEC_DIM,), dtype=np.float32)
    obs_match[:VEC_DIM] = 1.0
    obs_match[VEC_DIM : 2 * VEC_DIM] = 1.0
    assert intent_probe.label_from_obs_t1(obs_match) == -1.0

    obs_diff = np.zeros((2 * VEC_DIM,), dtype=np.float32)
    obs_diff[:VEC_DIM] = 1.0
    obs_diff[VEC_DIM : 2 * VEC_DIM] = -1.0
    assert intent_probe.label_from_obs_t1(obs_diff) == 1.0


def test_pair_selector_and_end_to_end_inconclusive():
    params = _make_mock_params()

    def _canonical_step(params, obs, state):
        # Always follow the canonical prefix for order=0, goal=0 (fork=INSPECT_0), then ANSWER.
        prefix = natural_errors._expected_canonical_prefix(order=0, goal=0)
        # Track step index in state[1]
        t = int(np.asarray(state[1]))
        next_state = state.at[1].set(jnp.float32(t + 1))
        if t == 1:
            eq = jnp.array_equal(obs[:VEC_DIM], obs[VEC_DIM : 2 * VEC_DIM])
            bit = jnp.where(eq, jnp.float32(-1.0), jnp.float32(1.0))
            next_state = next_state.at[0].set(bit)
        action = prefix[t] if t < len(prefix) else ANSWER
        return _MockStepOut(
            action=jnp.asarray(action, dtype=jnp.int32),
            margin=jnp.asarray(1.0, dtype=jnp.float32),
            state=next_state,
        )

    summary, pair_rows = intent_probe.run_evaluation(
        {2501: params},
        pair_fn=make_pair,
        step_fn=_canonical_step,
        calib_seeds=(DEV_SEED,),
        test_seeds=(DEV_SEED,),
        orders=(0,),
        goals=(0,),
        delay=3,
    )

    assert summary["status"] == "INCONCLUSIVE"
    assert summary["support"]["eligible_pairs_pooled"] == 1
    assert summary["support"]["distinct_seeds_pooled"] == 1
    assert summary["pooled"]["last_obs_both_correct"] == 0
    assert summary["pooled"]["fork_action_both_correct"] == 0
    assert len(pair_rows) == 1
    row = pair_rows[0]
    assert row["eligible"] is True
    assert row["last_obs_equal"] is True
    assert row["fork_action_equal"] is True
    assert "_fork_state" not in row and "_leaf_state" not in row


def test_alignment_guard_and_exclusive_output(tmp_path: Path):
    clean_hashes = ["a"] * 11
    conflict_hashes = ["a"] * 11
    conflict_hashes[1] = "b"
    conflict_hashes[2] = "c"
    ok, err = natural_errors._check_obs_alignment(clean_hashes, conflict_hashes)
    assert ok is True and err is None

    bad_hashes = list(conflict_hashes)
    bad_hashes[10] = "different_leaf"
    ok, err = natural_errors._check_obs_alignment(clean_hashes, bad_hashes)
    assert ok is False and err == "obs_mismatch_outside_preview"

    out_dir = tmp_path / "out"
    intent_probe.write_outputs(out_dir, {"status": "INCONCLUSIVE"}, [{"eligible": False}])
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "pairs.jsonl").exists()
    parsed = json.loads((out_dir / "pairs.jsonl").read_text(encoding="utf-8").strip())
    assert parsed["eligible"] is False

    with pytest.raises(FileExistsError):
        intent_probe.write_outputs(out_dir, {"status": "INCONCLUSIVE"}, [])
