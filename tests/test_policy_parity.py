"""Tests for J497-policy-parity."""

from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import answer_skip, policy_parity
from jepa_play import read_action, recurrent

DEV_SEED = 1402


def _make_params(seed: int = DEV_SEED) -> dict:
    return read_action.upgrade(recurrent.init_params(seed))


def _make_episodes(seed: int = DEV_SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [
        rng.normal(size=(3, recurrent.OBS_DIM)).astype(np.float32),
        rng.normal(size=(5, recurrent.OBS_DIM)).astype(np.float32),
    ]


def _ref_candidate(params, observation, state):
    return answer_skip.step(params, observation, state, variant="aligned")


def test_archived_aligned_matches_itself():
    params = _make_params()
    episodes = _make_episodes()
    result = policy_parity.compare(params, episodes, candidate=_ref_candidate)
    assert result == {"episodes": 2, "steps": 8}
    assert json.loads(json.dumps(result)) == result


def test_altered_state_fails():
    params = _make_params()
    episodes = _make_episodes()

    def bad_state(p, obs, st):
        out = _ref_candidate(p, obs, st)
        return out._replace(state=out.state.at[0].add(jnp.float32(1e-6)))

    with pytest.raises(ValueError, match="state"):
        policy_parity.compare(params, episodes, candidate=bad_state)


def test_altered_logits_fails():
    params = _make_params()
    episodes = _make_episodes()

    def bad_logits(p, obs, st):
        out = _ref_candidate(p, obs, st)
        return out._replace(logits=out.logits.at[4].add(jnp.float32(1e-6)))

    with pytest.raises(ValueError, match="logits"):
        policy_parity.compare(params, episodes, candidate=bad_logits)


def test_altered_margin_fails():
    params = _make_params()
    episodes = _make_episodes()

    def bad_margin(p, obs, st):
        out = _ref_candidate(p, obs, st)
        return out._replace(margin=out.margin + jnp.float32(1e-6))

    with pytest.raises(ValueError, match="margin"):
        policy_parity.compare(params, episodes, candidate=bad_margin)


def test_altered_segment_latent_fails():
    params = _make_params()
    episodes = _make_episodes()

    def bad_seg(p, obs, st):
        out = _ref_candidate(p, obs, st)
        return out._replace(
            segment_latent=out.segment_latent.at[0].add(jnp.float32(1e-6))
        )

    with pytest.raises(ValueError, match="segment_latent"):
        policy_parity.compare(params, episodes, candidate=bad_seg)


def test_altered_action_fails():
    params = _make_params()
    episodes = _make_episodes()

    def bad_action(p, obs, st):
        out = _ref_candidate(p, obs, st)
        return out._replace(action=(out.action + 1) % read_action.NUM_ACTIONS)

    with pytest.raises(ValueError, match="Action mismatch"):
        policy_parity.compare(params, episodes, candidate=bad_action)


def test_bare_read_action_control_fails():
    params = _make_params()
    episodes = _make_episodes()

    with pytest.raises(ValueError, match="logits"):
        policy_parity.compare(params, episodes, candidate=read_action.step)


def test_empty_episodes_fails():
    params = _make_params()
    with pytest.raises(ValueError, match="non-empty"):
        policy_parity.compare(params, [], candidate=_ref_candidate)


def test_empty_episode_fails():
    params = _make_params()
    empty_ep = np.zeros((0, recurrent.OBS_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="non-empty"):
        policy_parity.compare(params, [empty_ep], candidate=_ref_candidate)


def test_bad_episode_shape_fails():
    params = _make_params()
    bad_ep = np.zeros((3, recurrent.OBS_DIM - 1), dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        policy_parity.compare(params, [bad_ep], candidate=_ref_candidate)


def test_bad_episode_dtype_fails():
    params = _make_params()
    bad_ep = np.zeros((3, recurrent.OBS_DIM), dtype=np.float64)
    with pytest.raises(ValueError, match="dtype"):
        policy_parity.compare(params, [bad_ep], candidate=_ref_candidate)


def test_nonfinite_episode_fails():
    params = _make_params()
    bad_ep = _make_episodes()[0].copy()
    bad_ep[1, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        policy_parity.compare(params, [bad_ep], candidate=_ref_candidate)


def test_nonfinite_candidate_output_fails():
    params = _make_params()
    episodes = _make_episodes()

    def nan_logits(p, obs, st):
        out = _ref_candidate(p, obs, st)
        return out._replace(logits=out.logits.at[0].set(jnp.nan))

    with pytest.raises(ValueError, match="non-finite"):
        policy_parity.compare(params, episodes, candidate=nan_logits)
