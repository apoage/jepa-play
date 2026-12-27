"""Unit tests for experiments.active_live using synthetic DEV fixtures only."""

from __future__ import annotations

import itertools
import json

import jax.numpy as jnp
import pytest

from experiments import active_live
from jepa_play import recurrent

DEV_PRICE_QUARTER = 0.25
DEV_PRICE_HALF = 0.5


def _make_mock_params(h0_val: float = 0.0) -> dict[str, jnp.ndarray]:
    return {
        "h0": jnp.full((recurrent.STATE_DIM,), h0_val, dtype=jnp.float32),
    }


def _make_state_tracking_step(seen_states: list[float]):
    """Mock step_fn that records state[0], increments state by 1, and picks action=int(state[0]) % 7."""

    def step_fn(params, obs, state):
        s0 = float(state[0])
        seen_states.append(s0)
        next_state = state + 1.0
        action = jnp.int32(int(round(s0)) % recurrent.NUM_ACTIONS)
        logits = jnp.zeros((recurrent.NUM_ACTIONS,), dtype=jnp.float32).at[action].set(1.0)
        return recurrent.StepOutput(
            state=next_state,
            logits=logits,
            action=action,
            margin=jnp.float32(1.0),
            segment_latent=next_state,
        )

    return step_fn


def test_evaluate_orders_16_worlds_and_is_json_safe():
    params = _make_mock_params(0.0)
    seen_bits: list[tuple[int, ...]] = []
    seen_states: list[float] = []

    def mock_play(bits, price, choose):
        seen_bits.append(bits)
        obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
        a0 = choose(obs)
        return {
            "actions": [a0],
            "depth": 0,
            "utility": float(price - 0.1),
            "illegal": False,
        }

    records = active_live.evaluate(
        params,
        DEV_PRICE_QUARTER,
        mock_play,
        reset=False,
        step_fn=_make_state_tracking_step(seen_states),
    )

    expected_worlds = list(itertools.product((0, 1), repeat=4))
    assert seen_bits == expected_worlds
    assert len(records) == 16

    # Must be strictly JSON-safe.
    dumped = json.dumps(records)
    reloaded = json.loads(dumped)
    assert reloaded == records

    for rec, bits in zip(records, expected_worlds):
        assert rec["bits"] == list(bits)
        assert rec["price"] == DEV_PRICE_QUARTER
        assert rec["actions"] == [0]
        assert rec["depth"] == 0
        assert rec["illegal"] is False
        assert isinstance(rec["utility"], float)


def test_evaluate_carries_state_and_isolates_episodes():
    params = _make_mock_params(1.0)
    seen_states: list[float] = []

    def mock_play(bits, price, choose):
        obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
        actions = [choose(obs) for _ in range(3)]
        return {
            "actions": actions,
            "depth": 2,
            "utility": float(sum(bits) - price),
            "illegal": False,
        }

    records = active_live.evaluate(
        params,
        DEV_PRICE_HALF,
        mock_play,
        reset=False,
        step_fn=_make_state_tracking_step(seen_states),
    )

    # Each of 16 episodes must start fresh at h0=1.0 and carry 1.0 -> 2.0 -> 3.0.
    assert seen_states == [1.0, 2.0, 3.0] * 16
    assert all(rec["actions"] == [1, 2, 3] for rec in records)


def test_evaluate_reset_resets_before_every_action():
    params = _make_mock_params(2.0)
    seen_states: list[float] = []

    def mock_play(bits, price, choose):
        obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
        actions = [choose(obs) for _ in range(3)]
        return {
            "actions": actions,
            "depth": 2,
            "utility": 0.0,
            "illegal": False,
        }

    records = active_live.evaluate(
        params,
        DEV_PRICE_QUARTER,
        mock_play,
        reset=True,
        step_fn=_make_state_tracking_step(seen_states),
    )

    # With reset=True, every action sees h0=2.0.
    assert seen_states == [2.0] * (3 * 16)
    assert all(rec["actions"] == [2, 2, 2] for rec in records)


def test_evaluate_rejects_mismatched_actions():
    params = _make_mock_params(0.0)
    seen_states: list[float] = []

    def bad_play(bits, price, choose):
        obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
        a0 = choose(obs)
        return {
            "actions": [a0 + 1],  # tampered action
            "depth": 0,
            "utility": 0.0,
            "illegal": False,
        }

    with pytest.raises(ValueError, match="returned actions"):
        active_live.evaluate(
            params,
            DEV_PRICE_HALF,
            bad_play,
            reset=False,
            step_fn=_make_state_tracking_step(seen_states),
        )
