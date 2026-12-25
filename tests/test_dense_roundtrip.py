"""CPU tests for J177 dense roundtrip diagnostic (no training, no GPU)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import dense_roundtrip as dr
from experiments import identity_precision as ip
from jepa_play import core

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "notes" / "results" / "dense-roundtrip.json"


def _indep_eval_gates(payload: dict) -> dict[str, bool]:
    """Independent replay of all J177 gates from saved JSON metric arrays."""
    seeds = payload["seeds"]
    assert [s["seed"] for s in seeds] == [1760, 1761, 1762]

    arms = {"f32_ortho", "promoted_f64_ortho", "native_f64_ortho", "f64_eye", "native_f64_rank4"}
    rollout_arms = arms | {"no_proj"}

    all_finite = True
    cast_ok = True
    f32_exceeds = True
    no_proj_ok = True
    native_f64_id_ok = True
    rank4_ref_ok = True
    rank4_change_ok = True

    for s in seeds:
        assert type(s["native_cast_matches_j176"]) is bool
        rvf = s["rollout_vs_free"]
        svi = s["standalone_vs_input"]
        svr = s["standalone_native_rank4_vs_ref"]

        assert set(rvf) == rollout_arms
        assert set(svi) == arms
        for block in (*rvf.values(), *svi.values(), svr):
            assert block["finite"] is True
            assert 0 <= block["rms"] <= block["max_abs"] < math.inf
        for block in rvf.values():
            m, r = block["per_step_max_abs"], block["per_step_rms"]
            assert len(m) == len(r) == 8
            assert all(0 <= y <= x < math.inf for x, y in zip(m, r))
            assert block["max_abs"] == max(m)
            assert math.isclose(block["rms"], math.sqrt(sum(x * x for x in r) / 8), rel_tol=1e-12)

        if not s["native_cast_matches_j176"]:
            cast_ok = False
        if max(rvf["f32_ortho"]["per_step_max_abs"]) <= 1e-4:
            f32_exceeds = False
        if rvf["no_proj"]["max_abs"] > 1e-6:
            no_proj_ok = False
        if (
            max(rvf["native_f64_ortho"]["per_step_max_abs"]) > 1e-4
            or max(rvf["f64_eye"]["per_step_max_abs"]) > 1e-4
            or svi["native_f64_ortho"]["max_abs"] > 1e-4
            or svi["f64_eye"]["max_abs"] > 1e-4
        ):
            native_f64_id_ok = False
        if svr["max_abs"] > 1e-5:
            rank4_ref_ok = False
        if max(rvf["native_f64_rank4"]["per_step_max_abs"]) <= 0.1:
            rank4_change_ok = False

    passed = (
        all_finite
        and cast_ok
        and f32_exceeds
        and no_proj_ok
        and native_f64_id_ok
        and rank4_ref_ok
        and rank4_change_ok
    )
    return {
        "all_finite": all_finite,
        "native_cast_matches_j176": cast_ok,
        "f32_ortho_feedback_gt_1e4": f32_exceeds,
        "no_proj_matches_free_le_1e6": no_proj_ok,
        "native_f64_ortho_and_eye_le_1e4": native_f64_id_ok,
        "native_rank4_standalone_ref_le_1e5": rank4_ref_ok,
        "native_rank4_feedback_changes_gt_01": rank4_change_ok,
        "passed": passed,
    }


def test_projection_dtype_and_no_global_change() -> None:
    before_x64 = jax.config.jax_enable_x64
    before_prec = jax.config.jax_default_matmul_precision

    x_np = ip.make_inputs(1760, n=16, dim=16)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    q64_np = dr.make_ortho_basis_f64(1760, dim=16)
    q32_np = ip.make_ortho_basis(1760, dim=16)
    assert np.array_equal(q64_np.astype(np.float32), q32_np)

    with jax.enable_x64():
        q64 = jnp.asarray(q64_np, dtype=jnp.float64)
        out = dr.project_roundtrip_f64(x, q64)
        assert out.dtype == jnp.float32
        np.testing.assert_allclose(np.asarray(out), x_np, atol=1e-6)

        rank4 = jnp.asarray(q64_np[:4], dtype=jnp.float64)
        out_r4 = dr.project_roundtrip_f64(x, rank4)
        assert out_r4.dtype == jnp.float32
        ref = (x_np.astype(np.float64) @ q64_np[:4].T) @ q64_np[:4]
        np.testing.assert_allclose(np.asarray(out_r4), ref, atol=1e-5)

    assert jax.config.jax_enable_x64 == before_x64
    assert jax.config.jax_default_matmul_precision == before_prec


def test_rollout_f64_dtype_and_controls() -> None:
    before_x64 = jax.config.jax_enable_x64
    model = core.Core(core.Config(state=16), jax.random.key(0))
    x = jnp.asarray(ip.make_inputs(1761, n=8, dim=16), dtype=jnp.float32)
    free = jax.vmap(lambda z: model.think(z, 4))(x)

    with jax.enable_x64():
        eye = jnp.eye(16, dtype=jnp.float64)
        no_proj = dr.rollout_proj_step_f64(model, x, eye, horizon=4, use_projection=False)
        eye_out = dr.rollout_proj_step_f64(model, x, eye, horizon=4, use_projection=True)
        rank4 = jnp.asarray(dr.make_ortho_basis_f64(1761, dim=16)[:4], dtype=jnp.float64)
        r4_out = dr.rollout_proj_step_f64(model, x, rank4, horizon=4, use_projection=True)

    assert no_proj.dtype == jnp.float32
    assert eye_out.dtype == jnp.float32
    assert r4_out.dtype == jnp.float32
    np.testing.assert_allclose(no_proj, free, atol=1e-6)
    np.testing.assert_allclose(eye_out, free, atol=1e-5)
    assert float(jnp.max(jnp.abs(r4_out - free))) > 0.1
    assert jax.config.jax_enable_x64 == before_x64


def test_saved_json_replay() -> None:
    if not OUT_JSON.exists():
        pytest.skip("notes/results/dense-roundtrip.json not yet generated")
    raw = OUT_JSON.read_text()
    assert "/home/" not in raw
    assert "/run/media/" not in raw

    payload = json.loads(raw)
    assert [s["seed"] for s in payload["seeds"]] == [1760, 1761, 1762]
    assert _indep_eval_gates(payload) == payload["gates"]
    assert dr.evaluate_gates(payload["seeds"]) == payload["gates"]


@pytest.mark.parametrize("damage", [
    lambda rows: rows.pop(),
    lambda rows: rows[1].update(seed=1760),
    lambda rows: rows[0]["rollout_vs_free"].pop("native_f64_ortho"),
    lambda rows: rows[0]["rollout_vs_free"].pop("promoted_f64_ortho"),
    lambda rows: rows[0]["standalone_vs_input"].pop("f64_eye"),
    lambda rows: rows[0]["rollout_vs_free"]["f32_ortho"].pop("per_step_max_abs"),
    lambda rows: rows[0]["rollout_vs_free"]["f32_ortho"].pop("per_step_rms"),
    lambda rows: rows[0]["standalone_vs_input"]["native_f64_ortho"].update(finite=False),
    lambda rows: rows[0]["standalone_native_rank4_vs_ref"].update(rms=float("nan")),
    lambda rows: rows[0]["rollout_vs_free"]["f64_eye"].update(rms=1.0),
    lambda rows: rows[0].update(native_cast_matches_j176="yes"),
])
def test_bad_records(damage) -> None:
    if not OUT_JSON.exists():
        pytest.skip("notes/results/dense-roundtrip.json not yet generated")
    payload = json.loads(OUT_JSON.read_text())
    damage(payload["seeds"])
    assert dr.evaluate_gates(payload["seeds"]) == {"all_finite": False, "passed": False}
    with pytest.raises((AssertionError, KeyError)):
        _indep_eval_gates(payload)


def test_scan_dot_precision():
    model = core.Core(core.Config(state=16), jax.random.key(0))
    x = jnp.asarray(ip.make_inputs(1760, n=8, dim=16))
    with jax.enable_x64():
        graph = jax.make_jaxpr(lambda z, q: dr.rollout_proj_step_f64(model, z, q))(
            x, jnp.eye(16, dtype=jnp.float64)
        )
    scan, = [eq for eq in graph.jaxpr.eqns if eq.primitive.name == "scan"]
    dots = [eq for eq in scan.params["jaxpr"].jaxpr.eqns if eq.primitive.name == "dot_general"]
    # Two predictor layers, then both legs of the projection.
    assert [eq.outvars[0].aval.dtype for eq in dots] == [np.float32]*2 + [np.float64]*2
