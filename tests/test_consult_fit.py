"""Tiny synthetic mock tests for experiments.consult_fit (J671-consult-fit)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import consult_fit


class _MockConsultCell:
    """Minimal mock matching consult_cell.initial_state / step contract."""

    STATE_DIM = 144
    BASE_DIM = 32
    NUM_ACTIONS = 7

    def initial_state(
        self, base: Dict[str, jax.Array], params: Dict[str, jax.Array]
    ) -> jax.Array:
        del params
        h0 = base["h0"]
        return jnp.concatenate(
            [h0, jnp.zeros((self.STATE_DIM - self.BASE_DIM,), dtype=jnp.float32)],
            axis=0,
        )

    def step(
        self,
        base: Dict[str, jax.Array],
        params: Dict[str, jax.Array],
        target: Dict[str, jax.Array],
        read_map: jax.Array,
        gate_w: jax.Array,
        observation: jax.Array,
        state: jax.Array,
        *,
        arm: str = "normal",
        constant: bool = False,
    ) -> SimpleNamespace:
        del params, target, arm
        obs_2d = observation
        base_state = state[:, : self.BASE_DIM]
        # Simple linear update touching w1, b1, and obs.
        proj = obs_2d @ base["w1"] + base["b1"]
        new_base_state = jnp.tanh(base_state + proj[:, : self.BASE_DIM])
        aug = jnp.concatenate(
            [new_base_state, jnp.ones((new_base_state.shape[0], 1), dtype=jnp.float32)],
            axis=-1,
        )  # [B, 33]
        if constant:
            gates = jnp.full((aug.shape[0], 2), 0.5, dtype=jnp.float32)
        else:
            gates = jax.nn.sigmoid(aug @ gate_w)
        g0, g1 = gates[:, :1], gates[:, 1:]
        feat = jnp.concatenate([g0 * aug, g1 * aug], axis=-1)  # [B, 66]
        logits = feat @ read_map.T
        new_state = jnp.concatenate([new_base_state, state[:, self.BASE_DIM :]], axis=-1)
        return SimpleNamespace(state=new_state, logits=logits)


def _make_mock_base_batch(
    seeds: Sequence[int],
    *,
    delays: Sequence[int] = (1, 2),
    n_orders: int = 1,
    n_goals: int = 1,
    n_modes: int = 1,
    seq_len: int = 8,
    obs_dim: int = 78,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    obs_rows = []
    act_rows = []
    val_rows = []
    for _seed in seeds:
        for delay in delays:
            for _ in range(n_orders * n_goals * n_modes):
                early_obs = rng.normal(size=(seq_len, obs_dim)).astype(np.float32)
                early_obs[:, 32:64] = 1.0  # clearly visible goal
                late_obs = early_obs.copy()
                reveal_late = delay + 3
                late_obs[:reveal_late, 32:64] = 0.0
                act = rng.integers(0, 7, size=(seq_len,), dtype=np.int32)
                val = np.ones((seq_len,), dtype=bool)
                obs_rows.extend([early_obs, late_obs])
                act_rows.extend([act, act])
                val_rows.extend([val, val])
    return {
        "obs": np.stack(obs_rows, axis=0),
        "actions": np.stack(act_rows, axis=0),
        "valid": np.stack(val_rows, axis=0),
    }


def _make_mock_bundle(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "base": {
            "h0": jnp.zeros((32,), dtype=jnp.float32),
            "w1": jnp.asarray(rng.normal(scale=0.1, size=(78, 32)), dtype=jnp.float32),
            "b1": jnp.asarray(rng.normal(scale=0.1, size=(32,)), dtype=jnp.float32),
        },
        "params": {"p": jnp.zeros((4,), dtype=jnp.float32)},
        "target": {"t": jnp.zeros((4,), dtype=jnp.float32)},
        "read_map": jnp.asarray(rng.normal(scale=0.1, size=(7, 66)), dtype=jnp.float32),
    }


def test_train_policy_learned_and_constant_freeze_rules() -> None:
    cell = _MockConsultCell()
    bundle = _make_mock_bundle(12)
    batch = _make_mock_base_batch(seeds=(11, 12))

    # Learned mode updates gate_w, keeps w1[:64] and b1[:64] frozen.
    base_l, rm_l, gw_l, metrics_l = consult_fit.train_policy(
        bundle,
        batch,
        fit_seed=2901,
        constant=False,
        epochs=2,
        batch_size=4,
        learning_rate=1e-2,
        cell=cell,
    )
    assert gw_l.shape == (33, 2)
    assert not jnp.allclose(gw_l, jnp.zeros((33, 2), dtype=jnp.float32))
    assert jnp.allclose(base_l["w1"][:64], bundle["base"]["w1"][:64])
    assert jnp.allclose(base_l["b1"][:64], bundle["base"]["b1"][:64])
    assert not jnp.allclose(base_l["w1"][64:], bundle["base"]["w1"][64:])
    assert not jnp.allclose(rm_l, bundle["read_map"])
    assert jnp.all(jnp.abs(base_l["h0"]) <= 1.0)
    assert metrics_l["mode"] == "learned"
    assert metrics_l["constant"] is False

    # Constant mode keeps gate_w fixed at zeros.
    base_c, rm_c, gw_c, metrics_c = consult_fit.train_policy(
        bundle,
        batch,
        fit_seed=2901,
        constant=True,
        epochs=2,
        batch_size=4,
        learning_rate=1e-2,
        cell=cell,
    )
    assert gw_c.shape == (33, 2)
    assert jnp.allclose(gw_c, jnp.zeros((33, 2), dtype=jnp.float32))
    assert jnp.allclose(base_c["w1"][:64], bundle["base"]["w1"][:64])
    assert not jnp.allclose(rm_c, bundle["read_map"])
    assert metrics_c["mode"] == "constant"
    assert metrics_c["constant"] is True


def test_run_consult_fit_saves_both_modes_and_metrics(tmp_path: Path) -> None:
    cell = _MockConsultCell()
    out_dir = tmp_path / "out"

    summary = consult_fit.run_consult_fit(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        out_dir=out_dir,
        expected_names=("rotated_2901", "rotated_2902", "rotated_2903"),
        seeds=(11, 12, 13),
        epochs=1,
        batch_size=4,
        learning_rate=1e-2,
        delays=(1, 2),
        n_orders=1,
        n_goals=1,
        n_modes=1,
        batch_builder=lambda seeds: _make_mock_base_batch(seeds),
        policy_loader=lambda _b, _p, _f, _fam, name: _make_mock_bundle(
            int(name.rsplit("_", 1)[-1])
        ),
        cell=cell,
    )

    assert summary["experiment_id"] == "J671-consult-fit"
    assert summary["n_train_seeds"] == 3
    assert summary["n_base_examples"] == 12
    assert summary["n_arrival_examples"] == 24
    assert summary["n_examples"] == 24
    assert summary["n_replaced_examples"] == 6
    assert summary["n_unchanged_examples"] == 18

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.is_file()
    loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(loaded_metrics["modes"].keys()) == {"learned", "constant"}

    for mode in ("learned", "constant"):
        for name in ("rotated_2901", "rotated_2902", "rotated_2903"):
            npz_path = out_dir / mode / f"{name}.npz"
            assert npz_path.is_file()
            with np.load(npz_path, allow_pickle=False) as data:
                assert {"h0", "w1", "b1", "read_map", "gate_w"}.issubset(data.files)
                assert data["gate_w"].shape == (33, 2)
                assert data["gate_w"].dtype == np.float32
                assert np.all(np.isfinite(data["gate_w"]))


def test_run_consult_fit_refuses_non_empty_out_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        consult_fit.run_consult_fit(
            tmp_path / "base",
            tmp_path / "pred",
            tmp_path / "fit",
            out_dir=out_dir,
            batch_builder=lambda seeds: _make_mock_base_batch(seeds),
            policy_loader=lambda _b, _p, _f, _fam, _name: _make_mock_bundle(1),
            cell=_MockConsultCell(),
        )
