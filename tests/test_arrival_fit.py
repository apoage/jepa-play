"""CPU-only unit tests for experiments.arrival_fit using synthetic arrays and mocks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import arrival_fit, timing_fit


def _make_paired_timing_batch(
    *,
    n_seeds: int = 1,
    delays=(1, 2),
    n_orders: int = 1,
    n_goals: int = 1,
    n_modes: int = 1,
    seq_len: int = 8,
    obs_dim: int = 78,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_early = n_seeds * len(delays) * n_orders * n_goals * n_modes
    n_rows = n_early * 2

    obs = np.zeros((n_rows, seq_len, obs_dim), dtype=np.float32)
    actions = np.zeros((n_rows, seq_len), dtype=np.int32)
    valid = np.zeros((n_rows, seq_len), dtype=bool)

    idx = 0
    for _ in range(n_seeds):
        for delay in delays:
            reveal_late = delay + 3
            for _ in range(n_orders * n_goals * n_modes):
                ep_len = max(reveal_late + 2, seq_len - 1)
                ep_obs = rng.normal(0.0, 1.0, size=(ep_len, obs_dim)).astype(np.float32)
                # Ensure goal slice is distinctly non-zero in early rows.
                ep_obs[:, 32:64] = rng.uniform(0.5, 2.0, size=(ep_len, 32)).astype(np.float32)
                ep_act = rng.integers(0, 7, size=(ep_len,), dtype=np.int32)

                # Early row
                obs[idx, :ep_len] = ep_obs
                actions[idx, :ep_len] = ep_act
                valid[idx, :ep_len] = True

                # Late row
                obs[idx + 1, :ep_len] = ep_obs
                obs[idx + 1, :reveal_late, 32:64] = 0.0
                actions[idx + 1, :ep_len] = ep_act
                valid[idx + 1, :ep_len] = True

                idx += 2

    return {"obs": obs, "actions": actions, "valid": valid}


def _make_synthetic_bundle(seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        "h0": jnp.zeros((5,), dtype=jnp.float32),
        "base": {
            "h0": jnp.asarray(rng.uniform(-0.5, 0.5, size=(4,)), dtype=jnp.float32),
            "w1": jnp.asarray(rng.normal(0.0, 0.1, size=(80, 4)), dtype=jnp.float32),
            "b1": jnp.asarray(rng.normal(0.0, 0.1, size=(80,)), dtype=jnp.float32),
            "w2": jnp.asarray(rng.normal(0.0, 0.1, size=(4, 7)), dtype=jnp.float32),
        },
        "params": {"p": jnp.ones((2,), dtype=jnp.float32)},
        "target": {"t": jnp.ones((2,), dtype=jnp.float32)},
        "read_map": jnp.asarray(rng.normal(0.0, 0.05, size=(7, 6)), dtype=jnp.float32),
    }


def test_build_arrival_batch_masking_and_preservation():
    base = _make_paired_timing_batch(
        n_seeds=2, delays=(1, 2), n_orders=1, n_goals=1, n_modes=1, seq_len=8
    )
    arr = arrival_fit.build_arrival_batch(
        base, delays=(1, 2), n_orders=1, n_goals=1, n_modes=1
    )

    n_base = base["obs"].shape[0]
    n_early = n_base // 2
    assert arr["obs"].shape[0] == 2 * n_base
    assert arr["actions"].shape[0] == 2 * n_base
    assert arr["valid"].shape[0] == 2 * n_base

    # Original early and late rows preserved verbatim.
    assert np.array_equal(arr["obs"][:n_base], base["obs"])
    assert np.array_equal(arr["actions"][:n_base], base["actions"])
    assert np.array_equal(arr["valid"][:n_base], base["valid"])

    early_obs = base["obs"][0::2]
    early_act = base["actions"][0::2]
    early_val = base["valid"][0::2]

    # Variant 1: reveal at t=1.
    v1_obs = arr["obs"][n_base : n_base + n_early]
    assert np.array_equal(arr["actions"][n_base : n_base + n_early], early_act)
    assert np.array_equal(arr["valid"][n_base : n_base + n_early], early_val)
    assert np.all(v1_obs[:, 0, 32:64] == 0.0)
    assert np.array_equal(v1_obs[:, 1:, 32:64], early_obs[:, 1:, 32:64])
    assert np.array_equal(v1_obs[:, :, :32], early_obs[:, :, :32])
    assert np.array_equal(v1_obs[:, :, 64:], early_obs[:, :, 64:])

    # Variant 2: reveal at t=delay+2.
    v2_obs = arr["obs"][n_base + n_early :]
    assert np.array_equal(arr["actions"][n_base + n_early :], early_act)
    assert np.array_equal(arr["valid"][n_base + n_early :], early_val)
    expected_delays = [1, 2, 1, 2]
    for i, delay in enumerate(expected_delays):
        rev = delay + 2
        assert np.all(v2_obs[i, :rev, 32:64] == 0.0)
        assert np.array_equal(v2_obs[i, rev:, 32:64], early_obs[i, rev:, 32:64])
        assert np.array_equal(v2_obs[i, :, :32], early_obs[i, :, :32])
        assert np.array_equal(v2_obs[i, :, 64:], early_obs[i, :, 64:])


def test_verify_timing_batch_pairs_rejects_mismatches():
    base = _make_paired_timing_batch(n_seeds=1, delays=(1, 2))

    bad_act = {**base, "actions": base["actions"].copy()}
    bad_act["actions"][1, 0] = (bad_act["actions"][1, 0] + 1) % 7
    with pytest.raises(ValueError, match="action labels"):
        arrival_fit.build_arrival_batch(bad_act, delays=(1, 2), n_orders=1, n_goals=1, n_modes=1)

    bad_val = {**base, "valid": base["valid"].copy()}
    bad_val["valid"][1, 0] = False
    with pytest.raises(ValueError, match="valid masks"):
        arrival_fit.build_arrival_batch(bad_val, delays=(1, 2), n_orders=1, n_goals=1, n_modes=1)

    bad_leak = {**base, "obs": base["obs"].copy()}
    bad_leak["obs"][1, 0, 32] = 0.5
    with pytest.raises(ValueError, match="non-zero goal before delay\\+3"):
        arrival_fit.build_arrival_batch(bad_leak, delays=(1, 2), n_orders=1, n_goals=1, n_modes=1)


def test_equal_update_count_j641_vs_j660():
    # J641: 3584 rows, bs=64, epochs=8 => 448 updates.
    # J660: 7168 rows, bs=64, epochs=4 => 448 updates.
    j641_updates = timing_fit.EPOCHS * math.ceil(3584 / timing_fit.BATCH_SIZE)
    j660_updates = arrival_fit.EPOCHS * math.ceil(7168 / arrival_fit.BATCH_SIZE)
    assert j641_updates == 448
    assert j660_updates == 448
    assert j660_updates == j641_updates


def test_run_arrival_fit_di_and_outputs(tmp_path: Path):
    base = _make_paired_timing_batch(n_seeds=2, delays=(1, 2))
    seen_calls = []

    def fake_trainer(bundle, batch, *, fit_seed, epochs, batch_size, learning_rate):
        seen_calls.append(
            {
                "fit_seed": fit_seed,
                "n_examples": batch["obs"].shape[0],
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            }
        )
        return (
            bundle["base"],
            bundle["read_map"],
            {"fit_seed": fit_seed, "epochs": epochs, "n_examples": int(batch["obs"].shape[0])},
        )

    out_dir = tmp_path / "out"
    summary = arrival_fit.run_arrival_fit(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        out_dir=out_dir,
        seeds=(640000, 640001),
        epochs=4,
        batch_size=4,
        delays=(1, 2),
        n_orders=1,
        n_goals=1,
        n_modes=1,
        batch_builder=lambda seeds: base,
        policy_loader=lambda b, p, f, fam, name: _make_synthetic_bundle(int(name.split("_")[-1])),
        trainer=fake_trainer,
    )

    assert len(seen_calls) == len(arrival_fit.EXPECTED_POLICIES)
    assert all(c["n_examples"] == 16 for c in seen_calls)
    assert all(c["epochs"] == 4 for c in seen_calls)
    assert summary["n_base_examples"] == 8
    assert summary["n_examples"] == 16
    assert (out_dir / "metrics.json").is_file()
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["experiment_id"] == arrival_fit.EXPERIMENT_ID
    for name in arrival_fit.EXPECTED_POLICIES:
        assert (out_dir / f"{name}.npz").is_file()
