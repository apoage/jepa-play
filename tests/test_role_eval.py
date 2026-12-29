"""CPU tiny stub tests for experiments.role_eval (J871)."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest

from experiments import role_eval, role_fit
from experiments import role_operator as op


def _write_stub_fits(fits_dir: Path, seed: int = 11) -> None:
    fits_dir.mkdir(parents=True, exist_ok=True)
    k_init = jax.random.split(jax.random.PRNGKey(seed))[0]
    base = op.init(k_init)
    authored = role_fit.authored(base)
    ema = op.initial_ema(base)
    losses = np.array([1.0, 0.5], dtype=np.float32)

    for arm, params in (
        ("jepa", authored),
        ("shuffled", base),
        ("supervised", authored),
        ("authored-jepa", authored),
    ):
        payload = {
            "losses": losses,
            **{k: np.asarray(v, dtype=np.float32) for k, v in params.items()},
            **{f"ema_{k}": np.asarray(v, dtype=np.float32) for k, v in ema.items()},
        }
        with (fits_dir / f"{arm}-{seed}.npz").open("xb") as f:
            np.savez(f, **payload)


def test_load_online_params_excludes_ema_and_losses(tmp_path: Path) -> None:
    fits_dir = tmp_path / "fits"
    _write_stub_fits(fits_dir, seed=11)
    loaded = role_eval.load_online_params(fits_dir / "jepa-11.npz")
    assert "losses" not in loaded
    assert not any(k.startswith("ema_") for k in loaded)
    assert set(loaded.keys()) == set(op.ENCODER_KEYS) | set(op.SCORER_KEYS)


def test_authored_solves_dev_worlds_and_stop_is_identity() -> None:
    rng = np.random.default_rng(11)
    x, flags, correct = role_fit.worlds(rng, batch=4, slots=3, steps=4)
    controls = role_eval.make_control_params(11)
    authored = controls["authored"]

    with jax.default_matmul_precision("highest"):
        res = role_eval.eval_arm_world(authored, x, flags, correct, depths=(1, 4))

    for depth in (1, 4):
        r = res[depth]
        assert not r["nonfinite"]
        assert r["assign_correct"] == 4
        assert r["action_correct"] == 4
        assert r["win_count"] == 4
        assert r["median_rel_err"] < 0.1
        assert r["mean_ch_std"] > 0.1


def test_evaluate_dev_saves_outputs_and_guards_overwrite(tmp_path: Path) -> None:
    fits_dir = tmp_path / "fits"
    out_dir = tmp_path / "out"
    _write_stub_fits(fits_dir, seed=11)

    with jax.default_matmul_precision("highest"):
        summary = role_eval.evaluate(
            fits_dir,
            out_dir,
            dev=True,
            seeds=(11,),
            slots_list=(3,),
            depths=(1, 4),
        )

    assert summary["dev"] is True
    assert summary["rng_seed"] == 11
    assert summary["batch"] == 4
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "raw.npz").exists()

    loaded_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    key = "jepa-s11-n3-d4"
    assert key in loaded_summary["cells"]
    assert key in loaded_summary["gates"]

    with np.load(out_dir / "raw.npz") as raw:
        for suffix in ("pred_assign", "selected_action", "truth", "true_action", "rel_err", "ch_std", "wins"):
            assert f"{key}__{suffix}" in raw.files
        assert raw[f"{key}__pred_assign"].shape == (4, 3)
        assert raw[f"{key}__selected_action"].shape == (4, 3)
        assert raw[f"{key}__rel_err"].shape == (4,)

    with pytest.raises(FileExistsError):
        role_eval.evaluate(fits_dir, out_dir, dev=True, seeds=(11,), slots_list=(3,), depths=(1, 4))
