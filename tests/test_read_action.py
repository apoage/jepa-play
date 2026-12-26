"""Tests for jepa_play.read_action (J291)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jepa_play import read_action, recurrent

DEV_SEED = 1402


def _make_legacy_obs(key: jax.Array, shape: tuple[int, ...] = ()) -> np.ndarray:
    arr = np.array(
        jax.random.uniform(key, shape + (recurrent.OBS_DIM,), minval=-1.0, maxval=1.0),
        dtype=np.float32,
        copy=True,
    )
    arr[..., 64:70] = 0.0
    arr[..., 77] = 0.0
    return arr


def test_constants() -> None:
    assert read_action.READ == 6
    assert read_action.TOTAL_PARAMS == 15727


def test_with_memory_immutability_and_slots() -> None:
    base = _make_legacy_obs(jax.random.PRNGKey(DEV_SEED))
    orig = base.copy()

    out = read_action.with_memory(base, available=True, reply=False)
    assert out.shape == (78,)
    assert out.dtype == np.float32
    assert out is not base
    assert out[64] == 1.0
    assert out[65] == 0.0
    assert np.array_equal(base, orig)

    out2 = read_action.with_memory(base, available=False, reply=True)
    assert out2[64] == 0.0
    assert out2[65] == 1.0
    assert np.all(out2[66:70] == 0.0)
    assert out2[77] == 0.0


@pytest.mark.parametrize(
    "bad_obs",
    [
        np.zeros((77,), dtype=np.float32),
        np.zeros((2, 78), dtype=np.float32),
        np.array([np.nan] + [0.0] * 77, dtype=np.float32),
        np.array([np.inf] + [0.0] * 77, dtype=np.float32),
        np.eye(1, 78, k=64, dtype=np.float32)[0],
        np.eye(1, 78, k=69, dtype=np.float32)[0],
        np.eye(1, 78, k=77, dtype=np.float32)[0],
    ],
)
def test_with_memory_rejects_invalid(bad_obs: np.ndarray) -> None:
    with pytest.raises(ValueError):
        read_action.with_memory(bad_obs)


def test_upgrade_validate_and_fingerprint() -> None:
    legacy = recurrent.init_params(DEV_SEED)
    upgraded = read_action.upgrade(legacy)
    read_action.validate_params(upgraded)

    assert set(upgraded.keys()) == set(recurrent.PARAM_SHAPES.keys()) | {
        "read_w",
        "read_b",
    }
    assert upgraded["read_w"].shape == (32,)
    assert upgraded["read_b"].shape == (1,)
    assert np.all(np.asarray(upgraded["read_w"]) == 0.0)
    assert float(upgraded["read_b"][0]) < 0.0

    fp1 = read_action.param_fingerprint(upgraded)
    modified = {**upgraded, "read_b": upgraded["read_b"] + 0.25}
    fp2 = read_action.param_fingerprint(modified)
    assert fp1 != fp2

    modified_w = {
        **upgraded,
        "read_w": upgraded["read_w"].at[0].set(0.1),
    }
    fp3 = read_action.param_fingerprint(modified_w)
    assert fp1 != fp3

    bad_h0 = {**legacy, "h0": jnp.full((32,), 1.5, dtype=jnp.float32)}
    with pytest.raises(ValueError, match="h0"):
        read_action.upgrade(bad_h0)

    bad_upgraded = {**upgraded, "read_w": jnp.zeros((31,), dtype=jnp.float32)}
    with pytest.raises(ValueError):
        read_action.validate_params(bad_upgraded)

    bad_nan = {**upgraded, "read_b": jnp.array([jnp.nan], dtype=jnp.float32)}
    with pytest.raises(ValueError):
        read_action.validate_params(bad_nan)


def test_scalar_and_batched_parity() -> None:
    legacy = recurrent.init_params(DEV_SEED)
    upgraded = read_action.upgrade(legacy)

    key = jax.random.PRNGKey(DEV_SEED + 1)
    k_s, k_b = jax.random.split(key)

    obs_s = jnp.asarray(_make_legacy_obs(k_s))
    state_s = upgraded["h0"]
    ref_s = recurrent.step(legacy, obs_s, state_s)
    got_s = read_action.step(upgraded, obs_s, state_s)

    assert got_s.logits.shape == (7,)
    assert np.array_equal(np.asarray(got_s.state), np.asarray(ref_s.state))
    assert np.array_equal(np.asarray(got_s.logits[:6]), np.asarray(ref_s.logits))
    assert int(got_s.action) == int(ref_s.action)
    assert float(got_s.margin) == float(ref_s.margin)
    assert float(got_s.logits[read_action.READ]) < float(jnp.min(got_s.logits[:6]))

    obs_b = jnp.asarray(_make_legacy_obs(k_b, shape=(2, 3)))
    state_b = jnp.broadcast_to(upgraded["h0"], (2, 3, recurrent.STATE_DIM))
    ref_b = recurrent.step(legacy, obs_b, state_b)
    got_b = read_action.step(upgraded, obs_b, state_b)

    assert got_b.logits.shape == (2, 3, 7)
    assert np.array_equal(np.asarray(got_b.state), np.asarray(ref_b.state))
    assert np.array_equal(np.asarray(got_b.logits[..., :6]), np.asarray(ref_b.logits))
    assert np.array_equal(np.asarray(got_b.action), np.asarray(ref_b.action))
    assert np.array_equal(np.asarray(got_b.margin), np.asarray(ref_b.margin))


def test_16_step_jit_replay_parity() -> None:
    legacy = recurrent.init_params(DEV_SEED)
    upgraded = read_action.upgrade(legacy)
    obs_seq = jnp.asarray(_make_legacy_obs(jax.random.PRNGKey(DEV_SEED + 2), shape=(16,)))

    @jax.jit
    def run_legacy(params, h0, obs):
        def body(state, o):
            out = recurrent.step(params, o, state)
            return out.state, (out.action, out.margin, out.segment_latent)

        _, outs = jax.lax.scan(body, h0, obs)
        return outs

    @jax.jit
    def run_read(params, h0, obs):
        def body(state, o):
            out = read_action.step(params, o, state)
            return out.state, (out.action, out.margin, out.segment_latent)

        _, outs = jax.lax.scan(body, h0, obs)
        return outs

    act_l, mar_l, lat_l = run_legacy(legacy, legacy["h0"], obs_seq)
    act_r, mar_r, lat_r = run_read(upgraded, upgraded["h0"], obs_seq)

    assert np.array_equal(np.asarray(act_r), np.asarray(act_l))
    assert np.array_equal(np.asarray(mar_r), np.asarray(mar_l))
    assert np.array_equal(np.asarray(lat_r), np.asarray(lat_l))


def test_read_can_win_and_gradients_flow_with_detached_latent() -> None:
    legacy = recurrent.init_params(DEV_SEED)
    upgraded = read_action.upgrade(legacy)
    obs = jnp.asarray(_make_legacy_obs(jax.random.PRNGKey(DEV_SEED + 3)))
    state = upgraded["h0"]

    # Perturb read_b so READ wins.
    high_b = {**upgraded, "read_b": jnp.array([10.0], dtype=jnp.float32)}
    out_b = read_action.step(high_b, obs, state)
    assert int(out_b.action) == read_action.READ

    # Perturb read_w along next_state direction so READ wins.
    base_state = out_b.state
    w_dir = base_state / (jnp.sum(base_state**2) + 1e-6) * 20.0
    high_w = {
        **upgraded,
        "read_w": w_dir,
        "read_b": jnp.array([0.0], dtype=jnp.float32),
    }
    out_w = read_action.step(high_w, obs, state)
    assert int(out_w.action) == read_action.READ

    # Gradients flow into read_w and read_b from READ logit.
    def read_loss(p):
        return read_action.step(p, obs, state).logits[read_action.READ]

    grads = jax.grad(read_loss)(upgraded)
    assert float(grads["read_b"][0]) == pytest.approx(1.0)
    assert float(jnp.linalg.norm(grads["read_w"])) > 0.0

    # segment_latent is detached from parameters.
    def latent_loss(p):
        return jnp.sum(read_action.step(p, obs, state).segment_latent)

    latent_grads = jax.grad(latent_loss)(upgraded)
    for key, g in latent_grads.items():
        assert np.all(np.asarray(g) == 0.0), f"Non-zero gradient into {key}"
