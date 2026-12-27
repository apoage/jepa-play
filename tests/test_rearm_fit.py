"""CPU tests for J374-rearm-fit using DEV seed 1402 and mocks only."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments import echo_circuit
from experiments import echo_rearm
from experiments import rearm_fit
from jepa_play import read_action


def _write_mock_run(root: Path) -> dict:
    """Create a valid synthetic frozen manifest and npz files with no optimizer updates."""
    root.mkdir(parents=True, exist_ok=True)
    num_examples = (
        len(rearm_fit.TRAIN_SEEDS)
        * len(rearm_fit.TRAIN_SCHEDULES)
        * len(rearm_fit.BINARY_PAIRS)
    )
    expected_updates = rearm_fit.DEFAULT_EPOCHS * (
        num_examples // rearm_fit.DEFAULT_BATCH_SIZE
    )
    base_params = echo_circuit.build(disconnected=False)
    checkpoints = {}
    fits = {}

    for arm in rearm_fit.ARMS:
        for seed in rearm_fit.FIT_SEEDS:
            init_th = rearm_fit.initial_theta(seed, arm)
            init_th_fp = rearm_fit.theta_fingerprint(init_th)
            init_p = rearm_fit.assemble_params(init_th, arm=arm, base_params=base_params)
            init_fp = read_action.param_fingerprint(init_p)

            # Use a distinct valid final theta (no optimizer update)
            final_th = init_th.copy()
            final_th[0] = np.float32(final_th[0] + 0.01)
            if arm == "blind":
                final_th[rearm_fit.TIMING_INDEX] = np.float32(0.0)
            final_th_fp = rearm_fit.theta_fingerprint(final_th)
            final_p = rearm_fit.assemble_params(final_th, arm=arm, base_params=base_params)
            final_fp = read_action.param_fingerprint(final_p)

            key = rearm_fit._entry_key(arm, seed)
            filename = rearm_fit._ckpt_filename(arm, seed)
            rearm_fit._save_theta_npz(root / filename, final_th, arm=arm)
            sched_fp = rearm_fit.schedule_fingerprint(
                seed, rearm_fit.DEFAULT_EPOCHS, num_examples
            )

            checkpoints[key] = {
                "arm": arm,
                "fit_seed": seed,
                "path": filename,
                "schedule_fingerprint": sched_fp,
                "initial_theta_fingerprint": init_th_fp,
                "theta_fingerprint": final_th_fp,
                "initial_fingerprint": init_fp,
                "fingerprint": final_fp,
            }
            fits[key] = {
                "arm": arm,
                "fit_seed": seed,
                "schedule_fingerprint": sched_fp,
                "initial_theta_fingerprint": init_th_fp,
                "final_theta_fingerprint": final_th_fp,
                "initial_fingerprint": init_fp,
                "final_fingerprint": final_fp,
                "frozen_constants_byte_equal": True,
                "finite_loss": True,
                "finite_updates": True,
                "update_count": expected_updates,
                "history": [
                    {"epoch": float(e), "bce_loss": 0.5}
                    for e in range(rearm_fit.DEFAULT_EPOCHS)
                ],
            }

    manifest = {
        "experiment": rearm_fit.EXPERIMENT_ID,
        "frozen": True,
        "protocol": dict(rearm_fit.PROTOCOL),
        "config_fingerprint": rearm_fit.config_fingerprint(),
        "arms": list(rearm_fit.ARMS),
        "train_seeds": list(rearm_fit.TRAIN_SEEDS),
        "schedules": [list(s) for s in rearm_fit.TRAIN_SCHEDULES],
        "fit_seeds": list(rearm_fit.FIT_SEEDS),
        "epochs": rearm_fit.DEFAULT_EPOCHS,
        "batch_size": rearm_fit.DEFAULT_BATCH_SIZE,
        "lr": rearm_fit.DEFAULT_LR,
        "num_train_examples": num_examples,
        "total_params": int(read_action.TOTAL_PARAMS),
        "theta_size": rearm_fit.THETA_SIZE,
        "dataset_hash": "a" * 64,
        "checkpoints": checkpoints,
        "fits": fits,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def test_initial_theta_and_blind_clamp():
    seed = 2701
    expected = np.random.default_rng(seed).normal(0.0, 0.02, 32).astype(np.float32)
    expected[14] = np.float32(expected[14] + np.float32(0.5))

    th_conn = rearm_fit.initial_theta(seed, "connected")
    th_blind = rearm_fit.initial_theta(seed, "blind")

    assert th_conn.dtype == np.float32
    assert th_conn.shape == (32,)
    assert np.array_equal(th_conn, expected)

    assert th_blind[16] == np.float32(0.0)
    mask = np.ones(32, dtype=bool)
    mask[16] = False
    assert np.array_equal(th_blind[mask], th_conn[mask])


def test_assemble_and_frozen_constants_byte_equal():
    base = echo_circuit.build(disconnected=False)
    th = rearm_fit.initial_theta(2702, "connected")
    p_conn = rearm_fit.assemble_params(th, arm="connected", base_params=base)
    p_blind = rearm_fit.assemble_params(th, arm="blind", base_params=base)

    assert rearm_fit.verify_frozen_constants_byte_equal(base, p_conn)
    assert rearm_fit.verify_frozen_constants_byte_equal(base, p_blind)
    assert float(p_blind["w1"][30, 78 + 16]) == 0.0

    # Mutating a frozen parameter must fail verification
    bad = dict(p_conn)
    bad["b1"] = bad["b1"].at[0].add(jnp.float32(1e-5))
    assert not rearm_fit.verify_frozen_constants_byte_equal(base, bad)


def test_schedule_permutations_deterministic():
    p1 = rearm_fit.epoch_permutations(2701, 3, 64)
    p2 = rearm_fit.epoch_permutations(2701, 3, 64)
    for a, b in zip(p1, p2, strict=True):
        assert np.array_equal(a, b)
    assert rearm_fit.schedule_fingerprint(2701, 3, 64) == rearm_fit.schedule_fingerprint(
        2701, 3, 64
    )
    assert rearm_fit.schedule_fingerprint(2701, 3, 64) != rearm_fit.schedule_fingerprint(
        2702, 3, 64
    )


def test_build_dataset_dev_seed_1402():
    data = rearm_fit.build_dataset(
        seeds=rearm_fit.DEV_SEEDS,
        schedules=rearm_fit.TRAIN_SCHEDULES,
    )
    # 1 seed * 3 schedules * 16 pairs = 48
    assert data["obs"].shape == (48, 8, 78)
    assert data["obs"].dtype == np.float32
    assert data["echo_steps"].shape == (48, 2)
    assert data["targets"].shape == (48, 2, 2)
    assert data["meta"].shape == (48, 7)

    # First row: seed 1402, schedule (1, 3), o1=0, g1=0, o2=0, g2=0
    assert tuple(data["meta"][0]) == (1402, 1, 3, 0, 0, 0, 0)
    assert tuple(data["echo_steps"][0]) == (2, 7)
    # target 1 + (0^0) = 1 -> [1, 0]
    assert np.array_equal(data["targets"][0], np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32))

    # Hash deterministic
    assert rearm_fit.dataset_hash(data) == rearm_fit.dataset_hash(data)


def test_compute_echo_bce_loss_matches_manual_unroll():
    data = rearm_fit.build_dataset(
        seeds=rearm_fit.DEV_SEEDS,
        schedules=((1, 3),),
    )
    obs_b = jnp.asarray(data["obs"][:2], dtype=jnp.float32)
    echo_b = jnp.asarray(data["echo_steps"][:2], dtype=jnp.int32)
    tgt_b = jnp.asarray(data["targets"][:2], dtype=jnp.float32)

    params = rearm_fit.assemble_params(
        rearm_fit.initial_theta(2701, "connected"), arm="connected"
    )
    loss = float(rearm_fit.compute_echo_bce_loss(params, obs_b, echo_b, tgt_b))
    assert np.isfinite(loss)

    manual_losses = []
    for i in range(2):
        state = params["h0"]
        logits_all = []
        for t in range(8):
            out = read_action.step(params, obs_b[i, t], state)
            state = out.state
            logits_all.append(out.logits)
        for e in range(2):
            e_t = int(echo_b[i, e])
            l12 = logits_all[e_t][1:3]
            manual_losses.append(optax.sigmoid_binary_cross_entropy(l12, tgt_b[i, e]))
    expected = float(jnp.mean(jnp.stack(manual_losses)))
    assert np.isclose(loss, expected, atol=1e-5)


def test_load_frozen_and_validation_guards(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rearm_fit, "_canonical_dataset_hash", lambda: "a" * 64)
    run_dir = tmp_path / "frozen"
    _write_mock_run(run_dir)

    # Load initial and final for both arms
    for arm in rearm_fit.ARMS:
        for seed in rearm_fit.FIT_SEEDS:
            p_init = rearm_fit.load_frozen(run_dir, arm, seed, initial=True)
            p_final = rearm_fit.load_frozen(run_dir, arm, seed, initial=False)
            assert p_init["w1"].shape == (88, 110)
            assert p_final["w1"].shape == (88, 110)
            if arm == "blind":
                assert float(p_init["w1"][30, 78 + 16]) == 0.0
                assert float(p_final["w1"][30, 78 + 16]) == 0.0

    # Refuse overwrite
    with pytest.raises(FileExistsError):
        rearm_fit.run_fit(run_dir, train_seeds=rearm_fit.DEV_SEEDS)

    # Stale config fingerprint rejected
    manifest_path = run_dir / "manifest.json"
    orig_text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(orig_text)
    for bad in ("z" * 64, "b" * 64):
        manifest_path.write_text(json.dumps(dict(manifest, dataset_hash=bad)))
        with pytest.raises(ValueError, match="dataset_hash"):
            rearm_fit.load_frozen(run_dir, "connected", 2701)
    manifest["config_fingerprint"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="config_fingerprint"):
        rearm_fit.load_frozen(run_dir, "connected", 2701)
    manifest_path.write_text(orig_text, encoding="utf-8")

    # Corrupt blind npz (non-zero index 16) rejected
    blind_path = run_dir / rearm_fit._ckpt_filename("blind", 2701)
    th_bad = rearm_fit.initial_theta(2701, "blind")
    th_bad[16] = np.float32(0.1)
    np.savez(blind_path, theta=th_bad)
    with pytest.raises(ValueError, match="Blind arm"):
        rearm_fit.load_frozen(run_dir, "blind", 2701)

    # Corrupt npz with wrong key rejected
    np.savez(run_dir / rearm_fit._ckpt_filename("connected", 2701), wrong=th_bad)
    with pytest.raises(ValueError, match="checkpoint keys"):
        rearm_fit.load_frozen(run_dir, "connected", 2701)
