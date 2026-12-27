"""CPU unit tests for J414 experiments.answer_skip."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import answer_skip
from jepa_play import read_action, recurrent


def _make_aligned_params(seed: int = 1402) -> dict[str, jax.Array]:
    base = recurrent.init_params(seed, kind="glorot")
    w1_rows, b1_rows = answer_skip.canonical_alignment_rows()
    base["w1"] = base["w1"].at[: answer_skip.ALIGNED_ROWS, :].set(
        jnp.asarray(w1_rows, dtype=jnp.float32)
    )
    base["b1"] = base["b1"].at[: answer_skip.ALIGNED_ROWS].set(
        jnp.asarray(b1_rows, dtype=jnp.float32)
    )
    return read_action.upgrade(base)


def _make_obs(seed: int, batch_shape: tuple[int, ...] = ()) -> jax.Array:
    key = jax.random.PRNGKey(seed)
    return jax.random.normal(key, (*batch_shape, recurrent.OBS_DIM), dtype=jnp.float32)


def _make_state(seed: int, batch_shape: tuple[int, ...] = ()) -> jax.Array:
    key = jax.random.PRNGKey(seed)
    return jax.random.normal(key, (*batch_shape, recurrent.STATE_DIM), dtype=jnp.float32) * 0.1


def test_validate_alignment_accepts_canonical() -> None:
    params = _make_aligned_params(1402)
    answer_skip.validate_alignment(params)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: {k: v for k, v in p.items() if k != "w1"},
        lambda p: {k: v for k, v in p.items() if k != "b1"},
        lambda p: {**p, "w1": p["w1"].at[0, 0].set(0.5)},
        lambda p: {**p, "w1": p["w1"].at[32, 32].set(0.0)},
        lambda p: {**p, "w1": p["w1"].at[0, 77].set(1e-5)},
        lambda p: {**p, "b1": p["b1"].at[0].set(1e-5)},
        lambda p: {**p, "w1": p["w1"].at[0, 0].set(jnp.nan)},
        lambda p: {**p, "b1": p["b1"].at[10].set(jnp.inf)},
        lambda p: {**p, "w1": p["w1"].astype(jnp.float16)},
        lambda p: {**p, "b1": p["b1"].astype(jnp.float16)},
        lambda p: {**p, "w1": p["w1"][:64, :]},
        lambda p: {**p, "b1": p["b1"][:64]},
    ],
)
def test_validate_alignment_rejects_malformed(mutator) -> None:
    params = _make_aligned_params(1402)
    bad = mutator(params)
    with pytest.raises(ValueError):
        answer_skip.validate_alignment(bad)


def test_invalid_variant_raises() -> None:
    params = _make_aligned_params(1402)
    obs = _make_obs(1402)
    state = _make_state(1403)
    with pytest.raises(ValueError, match="Unsupported variant"):
        answer_skip.step(params, obs, state, variant="unknown")


def test_control_matches_read_action_exact() -> None:
    params = _make_aligned_params(1402)
    obs = _make_obs(1402)
    state = _make_state(1403)
    ref = read_action.step(params, obs, state)
    out = answer_skip.step(params, obs, state, variant="control")

    assert isinstance(out, recurrent.StepOutput)
    for field in ("state", "logits", "action", "margin", "segment_latent"):
        assert np.array_equal(np.asarray(getattr(out, field)), np.asarray(getattr(ref, field)))


def test_constant_and_aligned_single_and_batch_unchanged_fields() -> None:
    params = _make_aligned_params(1402)
    for batch_shape in ((), (4,), (2, 3)):
        obs = _make_obs(1402, batch_shape)
        state = _make_state(1403, batch_shape)
        base = read_action.step(params, obs, state)

        c_out = answer_skip.step(params, obs, state, variant="constant")
        a_out = answer_skip.step(params, obs, state, variant="aligned")

        for out in (c_out, a_out):
            assert out.state.dtype == jnp.float32
            assert out.logits.dtype == jnp.float32
            assert out.margin.dtype == jnp.float32
            assert np.array_equal(np.asarray(out.state), np.asarray(base.state))
            assert np.array_equal(
                np.asarray(out.segment_latent), np.asarray(base.segment_latent)
            )
            for idx in range(read_action.NUM_ACTIONS):
                if idx != answer_skip.ANSWER_INDEX:
                    assert np.array_equal(
                        np.asarray(out.logits[..., idx]),
                        np.asarray(base.logits[..., idx]),
                    )

        # Constant subtracts exactly 6.0 from ANSWER logit.
        np.testing.assert_allclose(
            np.asarray(c_out.logits[..., answer_skip.ANSWER_INDEX]),
            np.asarray(base.logits[..., answer_skip.ANSWER_INDEX] - 6.0),
            rtol=0.0,
            atol=1e-6,
        )

        # Aligned subtracts exact L1(current, goal) for canonical weights.
        l1 = np.sum(
            np.abs(np.asarray(obs[..., :32]) - np.asarray(obs[..., 32:64])),
            axis=-1,
        )
        np.testing.assert_allclose(
            np.asarray(a_out.logits[..., answer_skip.ANSWER_INDEX]),
            np.asarray(base.logits[..., answer_skip.ANSWER_INDEX]) - l1,
            rtol=0.0,
            atol=1e-5,
        )


def test_aligned_zero_penalty_when_current_equals_goal() -> None:
    params = _make_aligned_params(1402)
    vec = jax.random.normal(jax.random.PRNGKey(1402), (32,), dtype=jnp.float32)
    obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
    obs = obs.at[:32].set(vec).at[32:64].set(vec)
    state = _make_state(1403)

    base = read_action.step(params, obs, state)
    out = answer_skip.step(params, obs, state, variant="aligned")
    assert np.array_equal(np.asarray(out.logits), np.asarray(base.logits))
    assert np.array_equal(np.asarray(out.action), np.asarray(base.action))
    assert np.array_equal(np.asarray(out.margin), np.asarray(base.margin))


def test_jit_matches_eager() -> None:
    params = _make_aligned_params(1403)
    obs = _make_obs(1402, (5,))
    state = _make_state(1403, (5,))

    for variant in answer_skip.VARIANTS:
        eager = answer_skip.step(params, obs, state, variant=variant)
        jitted = jax.jit(
            lambda p, o, s: answer_skip.step(p, o, s, variant=variant)
        )(params, obs, state)
        for field in ("state", "logits", "action", "margin", "segment_latent"):
            np.testing.assert_allclose(
                np.asarray(getattr(jitted, field)),
                np.asarray(getattr(eager, field)),
                rtol=0.0,
                atol=1e-6,
            )


def test_decision_and_margin_including_ties() -> None:
    params = _make_aligned_params(1402)
    # Zero out output head so we control base logits cleanly via ba.
    params["wa"] = jnp.zeros_like(params["wa"])
    params["read_w"] = jnp.zeros_like(params["read_w"])
    params["read_b"] = jnp.asarray([-10.0], dtype=jnp.float32)

    # Set ba so ANSWER (4) starts at 6.0 and action 1 is at 0.0 (tie after constant -6.0).
    ba = jnp.asarray([-5.0, 0.0, -5.0, -5.0, 6.0, -5.0], dtype=jnp.float32)
    params["ba"] = ba

    obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
    state = jnp.zeros((recurrent.STATE_DIM,), dtype=jnp.float32)

    base = answer_skip.step(params, obs, state, variant="control")
    assert int(base.action) == 4
    assert float(base.margin) == pytest.approx(6.0)

    c_out = answer_skip.step(params, obs, state, variant="constant")
    assert int(c_out.action) == 1  # argmax tie breaks to lowest index
    assert float(c_out.margin) == pytest.approx(0.0)

    # With L1 distance = 6.0, aligned ties identically at action 1 with margin 0.0.
    obs_l1 = obs.at[0].set(6.0)
    a_out = answer_skip.step(params, obs_l1, state, variant="aligned")
    assert int(a_out.action) == 1
    assert float(a_out.margin) == pytest.approx(0.0)

    # With L1 distance = 2.0, ANSWER remains top with margin 4.0.
    obs_small = obs.at[0].set(2.0)
    a_small = answer_skip.step(params, obs_small, state, variant="aligned")
    assert int(a_small.action) == 4
    assert float(a_small.margin) == pytest.approx(4.0)
