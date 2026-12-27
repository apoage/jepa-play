"""Unit tests for J556-reveal-fit gradient isolation, masking, and CLI output."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from experiments import reveal_fit
from jepa_play import policy_step, read_action, recurrent


def _make_mock_params(seed: int = 0):
    rng = np.random.default_rng(seed)
    params = {}
    for k, shape in recurrent.PARAM_SHAPES.items():
        params[k] = jnp.asarray(rng.normal(0.0, 0.05, size=shape), dtype=jnp.float32)
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    params["w1"] = params["w1"].at[:64, :].set(jnp.asarray(canon_w1, dtype=jnp.float32))
    params["b1"] = params["b1"].at[:64].set(jnp.asarray(canon_b1, dtype=jnp.float32))
    return read_action.upgrade(params)


def _make_mock_batch(batch_size: int = 4, time_steps: int = 8, seed: int = 1):
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(0.0, 0.5, size=(batch_size, time_steps, recurrent.INPUT_DIM - 32)).astype(
            np.float32
        ),
        "actions": rng.integers(0, 7, size=(batch_size, time_steps), dtype=np.int32),
        "valid": np.ones((batch_size, time_steps), dtype=bool),
        "target": rng.normal(0.0, 1.0, size=(batch_size, 32)).astype(np.float32),
    }


def test_gradient_isolation_joint_vs_detached():
    params = _make_mock_params(0)
    batch = _make_mock_batch(batch_size=4, time_steps=8, seed=1)
    obs = jnp.asarray(batch["obs"])
    actions = jnp.asarray(batch["actions"])
    valid = jnp.asarray(batch["valid"])
    target = jnp.asarray(batch["target"])

    # Non-zero head so auxiliary gradient flows to policy in joint arm.
    head_w = jnp.asarray(np.random.default_rng(2).normal(0.0, 0.2, size=(32, 32)), dtype=jnp.float32)

    def ce_only_loss(p):
        states, logits = reveal_fit.scan_policy(p, obs)
        valid_f = valid.astype(jnp.float32)
        ce = jnp.sum(
            jax.vmap(lambda l, a: jax.nn.log_softmax(l)[jnp.arange(l.shape[0]), a])(logits, actions)
            * -valid_f
        ) / jnp.maximum(jnp.sum(valid_f), 1.0)
        return ce

    grads_ce = jax.grad(ce_only_loss)(params)

    def make_loss(detach: bool):
        def _loss(p, h):
            total, _ = reveal_fit.compute_loss(
                p, h, obs, actions, valid, target, detach_head_input=detach
            )
            return total

        return _loss

    grads_p_joint, grads_h_joint = jax.grad(make_loss(False), argnums=(0, 1))(params, head_w)
    grads_p_detached, grads_h_detached = jax.grad(make_loss(True), argnums=(0, 1))(params, head_w)

    # Head gradients must match between joint and detached.
    np.testing.assert_allclose(grads_h_joint, grads_h_detached, rtol=1e-5, atol=1e-6)
    assert float(jnp.linalg.norm(grads_h_joint)) > 0.0

    # Detached policy gradients must equal pure CE gradients (no aux leakage into policy).
    for k in params:
        np.testing.assert_allclose(grads_p_detached[k], grads_ce[k], rtol=1e-5, atol=1e-5)

    # Joint policy gradients must differ from detached (aux gradient flows into policy).
    diffs = [float(jnp.linalg.norm(grads_p_joint[k] - grads_p_detached[k])) for k in params]
    assert max(diffs) > 1e-4


def test_run_fit_saves_flat_params_and_metrics_with_frozen_rows(tmp_path: Path):
    params = _make_mock_params(3)
    batch = _make_mock_batch(batch_size=4, time_steps=8, seed=4)
    mock_checkpoints = {"rotated_2901": params}
    out_dir = tmp_path / "out"

    with mock.patch("experiments.reverse_fit.load_all", return_value=mock_checkpoints):
        result = reveal_fit.run_fit(
            tmp_path / "fit",
            out_dir,
            batch=batch,
            steps=2,
            lr=0.001,
            log_steps=(0, 2),
        )

    assert result["batch_hash"] == reveal_fit.batch_hash(batch)
    assert (out_dir / "metrics.json").is_file()
    saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["batch_hash"] == result["batch_hash"]

    for arm in ("joint", "detached"):
        npz_path = out_dir / arm / "rotated_2901.npz"
        assert npz_path.is_file()
        loaded = np.load(npz_path)
        assert set(loaded.files) == set(read_action.PARAM_SHAPES.keys())
        # Canonical comparison rows w1[:64] and b1[:64] must be byte-identical.
        np.testing.assert_array_equal(loaded["w1"][:64], np.asarray(params["w1"][:64]))
        np.testing.assert_array_equal(loaded["b1"][:64], np.asarray(params["b1"][:64]))
        # Metrics recorded at requested steps.
        assert "0" in saved_metrics["metrics"][arm]["rotated_2901"]
        assert "2" in saved_metrics["metrics"][arm]["rotated_2901"]
        for step_key in ("0", "2"):
            entry = saved_metrics["metrics"][arm]["rotated_2901"][step_key]
            assert set(entry.keys()) == {"loss", "ce", "aux", "fork_acc"}


def test_scan_uses_live_initial_state_and_preserves_its_gradient():
    params = _make_mock_params(11)
    obs = jnp.asarray(_make_mock_batch(seed=12)["obs"])
    h0 = jnp.full((32,), 0.25, dtype=jnp.float32)

    def direct(h):
        state = jnp.broadcast_to(h, (len(obs), 32))
        states = []
        for t in range(obs.shape[1]):
            state = policy_step.step(dict(params, h0=h), obs[:, t], state).state
            states.append(state)
        return jnp.stack(states, axis=1)

    def scanned(h):
        return reveal_fit.scan_policy(dict(params, h0=h), obs)[0]

    np.testing.assert_allclose(scanned(h0), direct(h0), atol=1e-6)
    expected = jax.grad(lambda h: direct(h).sum())(h0)
    assert float(jnp.linalg.norm(expected)) > 0
    np.testing.assert_allclose(jax.grad(lambda h: scanned(h).sum())(h0), expected, atol=1e-5)
