"""Mock CPU unit tests for experiments.contrast_live (J577)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import experiments
from experiments import contrast_live
from jepa_play import policy_step, read_action, recurrent


def _make_valid_dense_params() -> Dict[str, np.ndarray]:
    params: Dict[str, np.ndarray] = {}
    for key, shape in read_action.PARAM_SHAPES.items():
        params[key] = np.zeros(shape, dtype=np.float32)
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    params["w1"][: policy_step.ALIGNED_ROWS, :] = canon_w1
    params["b1"][: policy_step.ALIGNED_ROWS] = canon_b1
    return params


def _write_dense_dir(fit_dir: Path, names=contrast_live.EXPECTED_POLICIES) -> None:
    fit_dir.mkdir(parents=True, exist_ok=True)
    params = _make_valid_dense_params()
    for name in names:
        np.savez(fit_dir / f"{name}.npz", **params)


def _install_mock_contrast_cell(monkeypatch: pytest.MonkeyPatch, calls: list[str]):
    mod = types.ModuleType("experiments.contrast_cell")

    def init(params: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
        out = dict(params)
        base_h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
        ext = jnp.zeros((contrast_live.STATE_DIM - base_h0.shape[0],), dtype=jnp.float32)
        out["h0"] = jnp.concatenate([base_h0, ext], axis=0)
        return out

    def step(
        params: Mapping[str, jax.Array],
        observation: jax.Array,
        state: jax.Array,
        *,
        arm: str,
    ) -> recurrent.StepOutput:
        calls.append(arm)
        arm_offset = {"normal": 0.0, "reverse": 1.0, "erased": 2.0}[arm]
        logits = jnp.zeros((read_action.NUM_ACTIONS,), dtype=jnp.float32).at[0].set(arm_offset)
        new_state = state + 0.0
        action = jnp.argmax(logits, axis=-1)
        return recurrent.StepOutput(
            state=new_state,
            logits=logits,
            action=action,
            margin=jnp.float32(0.0),
            segment_latent=new_state[: recurrent.STATE_DIM],
        )

    mod.init = init
    mod.step = step
    monkeypatch.setitem(sys.modules, "experiments.contrast_cell", mod)
    monkeypatch.setattr(experiments, "contrast_cell", mod, raising=False)
    return mod


def test_load_dense_policies_valid_and_missing(tmp_path: Path) -> None:
    fit_dir = tmp_path / "dense"
    _write_dense_dir(fit_dir)

    policies = contrast_live.load_dense_policies(fit_dir)
    assert tuple(policies.keys()) == contrast_live.EXPECTED_POLICIES
    for params in policies.values():
        read_action.validate_params(params)
        policy_step.validate_alignment(params)

    # Missing file raises
    (fit_dir / "rotated_2903.npz").unlink()
    with pytest.raises(FileNotFoundError):
        contrast_live.load_dense_policies(fit_dir)


def test_load_dense_policy_rejects_bad_alignment(tmp_path: Path) -> None:
    bad_path = tmp_path / "rotated_2901.npz"
    params = _make_valid_dense_params()
    params["w1"][0, 0] = 0.5
    np.savez(bad_path, **params)
    with pytest.raises(ValueError, match="canonical"):
        contrast_live.load_dense_policy(bad_path)


def test_run_live_writes_all_arms_with_67_h0_and_static_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit_dir = tmp_path / "dense"
    out_dir = tmp_path / "out"
    _write_dense_dir(fit_dir)

    traced_arms: list[str] = []
    _install_mock_contrast_cell(monkeypatch, traced_arms)

    captured: Dict[str, Any] = {}
    late_mod = types.ModuleType("experiments.late_live")

    def fake_run_eval(
        policies: Mapping[str, Mapping[str, jax.Array]],
        *,
        out_dir: Path,
        seeds,
        delays,
        orders,
        goals,
        variants,
        step_fn,
    ) -> int:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        # Verify 67-dim h0 and closed-loop callability of JIT step_fn
        obs = jnp.zeros((recurrent.OBS_DIM,), dtype=jnp.float32)
        for name, params in policies.items():
            h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
            assert h0.shape == (contrast_live.STATE_DIM,)
            out = step_fn(params, obs, h0)
            assert tuple(out.state.shape) == (contrast_live.STATE_DIM,)
            assert tuple(out.logits.shape) == (read_action.NUM_ACTIONS,)
        arm_name = out_path.name
        captured[arm_name] = {
            "seeds": list(seeds),
            "delays": list(delays),
            "orders": list(orders),
            "goals": list(goals),
            "variants": list(variants),
        }
        ep = out_path / "episodes.jsonl"
        ep.write_text(json.dumps({"arm": arm_name}) + "\n", encoding="utf-8")
        return 1

    late_mod.run_eval = fake_run_eval
    monkeypatch.setitem(sys.modules, "experiments.late_live", late_mod)
    monkeypatch.setattr(experiments, "late_live", late_mod, raising=False)

    rc = contrast_live.main(["--fit", str(fit_dir), "--out", str(out_dir)])
    assert rc == 0
    assert set(traced_arms) == set(contrast_live.ARMS)
    for arm in contrast_live.ARMS:
        ep = out_dir / arm / "episodes.jsonl"
        assert ep.is_file()
        assert captured[arm]["seeds"] == list(range(576000, 576032))
        assert captured[arm]["delays"] == [1, 3]
        assert captured[arm]["orders"] == [0, 1]
        assert captured[arm]["goals"] == [0, 1]
        assert captured[arm]["variants"] == ["early", "late", "never"]

    # Refuse overwriting existing output directory
    with pytest.raises(FileExistsError):
        contrast_live.main(["--fit", str(fit_dir), "--out", str(out_dir)])
