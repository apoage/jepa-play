"""Parity and gradient-isolation tests for jepa_play/recurrent.py (J272)."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import recurrent_policy as ref
from experiments import written_controller
from jepa_play import recurrent as pkg

SEED = 1722
NUM_STEPS = 16
BATCH_SIZE = 4


def _make_perturbed_params(rng: np.random.Generator) -> dict[str, jax.Array]:
    base = pkg.init_params(SEED, kind="glorot")
    perturbed: dict[str, jax.Array] = {}
    for key in sorted(pkg.PARAM_SHAPES.keys()):
        delta = rng.normal(loc=0.0, scale=0.05, size=pkg.PARAM_SHAPES[key]).astype(
            np.float32
        )
        perturbed[key] = jnp.asarray(np.asarray(base[key]) + delta, dtype=jnp.float32)
    pkg.validate_params(perturbed)
    return perturbed


def _fixture_params(fixture: str) -> dict[str, jax.Array]:
    if fixture == "glorot":
        return pkg.init_params(SEED, kind="glorot")
    if fixture == "orthogonal":
        return pkg.init_params(SEED, kind="orthogonal")
    if fixture == "j261_authored":
        return written_controller.build_params()
    if fixture == "perturbed_loaded":
        rng = np.random.default_rng(SEED)
        return _make_perturbed_params(rng)
    raise ValueError(f"Unknown fixture: {fixture!r}")


def test_no_experiments_import_in_package_module() -> None:
    src = Path(pkg.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("experiments")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("experiments")


def test_constants_shapes_and_fingerprint_match_reference() -> None:
    assert pkg.OBS_DIM == ref.OBS_DIM == 78
    assert pkg.STATE_DIM == ref.STATE_DIM == 32
    assert pkg.INPUT_DIM == ref.INPUT_DIM == 110
    assert pkg.HIDDEN_DIM == ref.HIDDEN_DIM == 88
    assert pkg.NUM_ACTIONS == ref.NUM_ACTIONS == 6
    assert pkg.PARAM_SHAPES == ref.PARAM_SHAPES
    assert pkg.TOTAL_PARAMS == ref.TOTAL_PARAMS == 15694

    for fixture in ("glorot", "orthogonal", "j261_authored", "perturbed_loaded"):
        params = _fixture_params(fixture)
        pkg.validate_params(params)
        ref.validate_params(params)
        assert pkg.param_fingerprint(params) == ref.param_fingerprint(params)
        if fixture in ("glorot", "orthogonal"):
            ref_params = ref.init_params(SEED, kind=fixture)
            assert pkg.param_fingerprint(params) == ref.param_fingerprint(ref_params)


@pytest.mark.parametrize(
    "fixture", ["glorot", "orthogonal", "j261_authored", "perturbed_loaded"]
)
@pytest.mark.parametrize("mode", ["eager", "jit"])
@pytest.mark.parametrize("batched", [False, True])
def test_exact_same_device_parity_16_steps(
    fixture: str, mode: str, batched: bool
) -> None:
    rng = np.random.default_rng(SEED)
    params = _fixture_params(fixture)
    fp_before = pkg.param_fingerprint(params)
    h0_before = np.asarray(params["h0"]).copy()

    if batched:
        obs_seq = jnp.asarray(
            rng.standard_normal((NUM_STEPS, BATCH_SIZE, pkg.OBS_DIM)).astype(np.float32)
        )
        state_pkg = jnp.broadcast_to(params["h0"], (BATCH_SIZE, pkg.STATE_DIM))
        state_ref = jnp.broadcast_to(params["h0"], (BATCH_SIZE, ref.STATE_DIM))
    else:
        obs_seq = jnp.asarray(
            rng.standard_normal((NUM_STEPS, pkg.OBS_DIM)).astype(np.float32)
        )
        state_pkg = params["h0"]
        state_ref = params["h0"]

    step_pkg = jax.jit(pkg.step) if mode == "jit" else pkg.step
    step_ref = jax.jit(ref.step) if mode == "jit" else ref.step

    steps_run = 0
    for t in range(NUM_STEPS):
        out_pkg = step_pkg(params, obs_seq[t], state_pkg)
        out_ref = step_ref(params, obs_seq[t], state_ref)
        steps_run += 1

        assert np.array_equal(np.asarray(out_pkg.state), np.asarray(out_ref.state))
        assert np.array_equal(np.asarray(out_pkg.logits), np.asarray(out_ref.logits))
        assert np.array_equal(np.asarray(out_pkg.action), np.asarray(out_ref.action))
        assert np.array_equal(np.asarray(out_pkg.margin), np.asarray(out_ref.margin))
        assert np.array_equal(
            np.asarray(out_pkg.segment_latent), np.asarray(out_ref.segment_latent)
        )
        assert np.array_equal(
            np.asarray(out_pkg.segment_latent), np.asarray(out_pkg.state)
        )

        state_pkg = out_pkg.state
        state_ref = out_ref.state

    assert steps_run == NUM_STEPS
    assert np.array_equal(np.asarray(params["h0"]), h0_before)
    assert pkg.param_fingerprint(params) == fp_before


def test_gradients_nonzero_policy_zero_expression_no_updates() -> None:
    rng = np.random.default_rng(SEED)
    params = pkg.init_params(SEED, kind="glorot")
    fp_before = pkg.param_fingerprint(params)
    obs = jnp.asarray(rng.standard_normal((pkg.OBS_DIM,)).astype(np.float32))
    state = jnp.asarray(rng.standard_normal((pkg.STATE_DIM,)).astype(np.float32))

    def policy_loss(p):
        out = pkg.step(p, obs, state)
        return jnp.sum(out.logits**2)

    policy_grads = jax.grad(policy_loss)(params)
    assert float(jnp.linalg.norm(policy_grads["wa"])) > 0.0
    assert float(jnp.linalg.norm(policy_grads["w1"])) > 0.0

    def expression_loss(p):
        out = pkg.step(p, obs, state)
        return jnp.sum(out.segment_latent**2)

    expr_grads = jax.grad(expression_loss)(params)
    for key, g in expr_grads.items():
        assert np.all(np.asarray(g) == 0.0), f"Non-zero expression grad for {key}"

    assert pkg.param_fingerprint(params) == fp_before


def test_validate_params_negative_checks() -> None:
    params = pkg.init_params(SEED, kind="glorot")

    missing = {k: v for k, v in params.items() if k != "h0"}
    with pytest.raises(ValueError, match="key mismatch"):
        pkg.validate_params(missing)

    extra = dict(params)
    extra["extra"] = jnp.zeros((1,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="key mismatch"):
        pkg.validate_params(extra)

    bad_shape = dict(params)
    bad_shape["ba"] = jnp.zeros((pkg.NUM_ACTIONS + 1,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="shape"):
        pkg.validate_params(bad_shape)

    bad_dtype = dict(params)
    bad_dtype["ba"] = jnp.zeros((pkg.NUM_ACTIONS,), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="dtype"):
        pkg.validate_params(bad_dtype)

    bad_finite = dict(params)
    bad_finite["ba"] = jnp.full((pkg.NUM_ACTIONS,), jnp.nan, dtype=jnp.float32)
    with pytest.raises(ValueError, match="non-finite"):
        pkg.validate_params(bad_finite)

    with pytest.raises(ValueError, match="Unsupported init kind"):
        pkg.init_params(SEED, kind="invalid")
