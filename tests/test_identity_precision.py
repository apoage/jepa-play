"""CPU tests for J176 identity precision diagnostic (no training, no GPU)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import identity_precision as ip
from experiments import subspace
from jepa_play import core

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "notes" / "results" / "identity-precision.json"


def _indep_eval_gates(payload: dict) -> dict[str, bool]:
    """Independent replay of all J176 gates from saved JSON metric arrays."""
    seeds = payload["seeds"]
    assert [s["seed"] for s in seeds] == [1760, 1761, 1762]
    all_finite = True
    j174_eye_exceeds = True
    matched_agrees = True
    no_proj_ok = True
    highest_id_ok = True
    rank4_ref_ok = True
    rank4_change_ok = True

    for s in seeds:
        rvf = s["rollout_vs_free"]
        mvj = s["matched_default_vs_j174"]
        svi = s["standalone_vs_input"]
        svr = s["standalone_rank4_vs_ref"]

        assert set(svi) == {"eye_default", "eye_highest", "ortho_default", "ortho_highest",
                            "rank4_default", "rank4_highest"}
        assert set(svr) == {"rank4_default", "rank4_highest"}
        assert set(rvf) == {"matched_" + k for k in svi} | {"matched_no_proj", "j174_eye_default"}
        for block in (*rvf.values(), mvj, *svi.values(), *svr.values()):
            assert block["finite"] is True
            assert 0 <= block["rms"] <= block["max_abs"] < math.inf
        for block in (*rvf.values(), mvj):
            m, r = block["per_step_max_abs"], block["per_step_rms"]
            assert len(m) == len(r) == 8
            assert all(0 <= y <= x < math.inf for x, y in zip(m, r))
            assert block["max_abs"] == max(m)
            assert math.isclose(block["rms"], math.sqrt(sum(x*x for x in r)/8), rel_tol=1e-12)

        if max(rvf["j174_eye_default"]["per_step_max_abs"]) <= 1e-4:
            j174_eye_exceeds = False
        if mvj["max_abs"] > 1e-6:
            matched_agrees = False
        if rvf["matched_no_proj"]["max_abs"] > 1e-6:
            no_proj_ok = False
        if (
            max(rvf["matched_eye_highest"]["per_step_max_abs"]) > 1e-4
            or max(rvf["matched_ortho_highest"]["per_step_max_abs"]) > 1e-4
            or svi["eye_highest"]["max_abs"] > 1e-4
            or svi["ortho_highest"]["max_abs"] > 1e-4
        ):
            highest_id_ok = False
        if svr["rank4_highest"]["max_abs"] > 1e-5:
            rank4_ref_ok = False
        if max(rvf["matched_rank4_highest"]["per_step_max_abs"]) <= 0.1:
            rank4_change_ok = False

    passed = (
        all_finite
        and j174_eye_exceeds
        and matched_agrees
        and no_proj_ok
        and highest_id_ok
        and rank4_ref_ok
        and rank4_change_ok
    )
    return {
        "all_finite": all_finite,
        "j174_eye_default_exceeds_1e4": j174_eye_exceeds,
        "matched_default_agrees_j174_le_1e6": matched_agrees,
        "no_proj_matches_free_le_1e6": no_proj_ok,
        "highest_eye_and_ortho_le_1e4": highest_id_ok,
        "highest_rank4_standalone_ref_le_1e5": rank4_ref_ok,
        "rank4_feedback_changes_gt_01": rank4_change_ok,
        "passed": passed,
    }


def test_projection_helper_identity_nonidentity_ranks() -> None:
    before_prec = jax.config.jax_default_matmul_precision
    x_np = ip.make_inputs(1760, n=16, dim=16)
    x = jnp.asarray(x_np)
    eye = jnp.eye(16, dtype=jnp.float32)
    ortho_np = ip.make_ortho_basis(1760, dim=16)
    ortho = jnp.asarray(ortho_np)
    rank4_np = ortho_np[:4]
    rank4 = jnp.asarray(rank4_np)

    # Identity and orthogonal preserve input
    np.testing.assert_allclose(ip.project_roundtrip(x, eye, jax.lax.Precision.HIGHEST), x_np, atol=1e-5)
    np.testing.assert_allclose(ip.project_roundtrip(x, ortho, jax.lax.Precision.HIGHEST), x_np, atol=1e-5)

    # Nonidentity rank-4 matches numpy float64 reference and changes input
    ref = (x_np.astype(np.float64) @ rank4_np.astype(np.float64).T) @ rank4_np.astype(np.float64)
    got = np.asarray(ip.project_roundtrip(x, rank4, jax.lax.Precision.HIGHEST))
    np.testing.assert_allclose(got, ref, atol=1e-5)
    assert np.max(np.abs(got - x_np)) > 0.1

    # No global precision change
    assert jax.config.jax_default_matmul_precision == before_prec


def test_rollout_helper_matches_j174_and_no_proj() -> None:
    model = core.Core(core.Config(state=16), jax.random.key(0))
    x = jnp.asarray(ip.make_inputs(1761, n=8, dim=16))
    eye = jnp.eye(16, dtype=jnp.float32)
    rank4 = jnp.asarray(ip.make_ortho_basis(1761, dim=16)[:4])

    free = jax.vmap(lambda z: model.think(z, 4))(x)
    no_proj = ip.rollout_proj_step_precision(model, x, eye, horizon=4, precision=None, use_projection=False)
    np.testing.assert_allclose(no_proj, free, atol=1e-6)

    j174_out = subspace.rollout_proj_step(model, x, rank4, horizon=4)
    matched_out = ip.rollout_proj_step_precision(model, x, rank4, horizon=4, precision=None, use_projection=True)
    np.testing.assert_allclose(matched_out, j174_out, atol=1e-6)

    # Rank-4 feedback materially changes states vs free
    matched_hi = ip.rollout_proj_step_precision(
        model, x, rank4, horizon=4, precision=jax.lax.Precision.HIGHEST, use_projection=True
    )
    assert float(jnp.max(jnp.abs(matched_hi - free))) > 0.1


def test_saved_json_replay_and_tamper_rejection() -> None:
    if not OUT_JSON.exists():
        pytest.skip("notes/results/identity-precision.json not yet generated")
    raw = OUT_JSON.read_text()
    assert "/home/" not in raw
    assert "/run/media/" not in raw

    payload = json.loads(raw)
    assert [s["seed"] for s in payload["seeds"]] == [1760, 1761, 1762]
    assert _indep_eval_gates(payload) == payload["gates"]

    assert ip.evaluate_gates(payload["seeds"]) == payload["gates"]


@pytest.mark.parametrize("damage", [
    lambda rows: rows.pop(),
    lambda rows: rows[1].update(seed=1760),
    lambda rows: rows[0]["rollout_vs_free"].pop("matched_rank4_default"),
    lambda rows: rows[0]["matched_default_vs_j174"].pop("per_step_max_abs"),
    lambda rows: rows[0]["matched_default_vs_j174"].pop("per_step_rms"),
    lambda rows: rows[0]["standalone_vs_input"]["eye_highest"].update(finite=False),
    lambda rows: rows[0]["standalone_vs_input"]["eye_highest"].update(rms=float("nan")),
    lambda rows: rows[0]["matched_default_vs_j174"].update(rms=1),
    lambda rows: rows[0]["rollout_vs_free"]["matched_rank4_default"].update(rms=0),
    lambda rows: [s["rollout_vs_free"]["matched_ortho_highest"].update(per_step_max_abs=[0]*8)
                  for s in rows],
])
def test_bad_records(damage):
    payload = json.loads(OUT_JSON.read_text())
    damage(payload["seeds"])
    assert ip.evaluate_gates(payload["seeds"]) == {"all_finite": False, "passed": False}
    with pytest.raises((AssertionError, KeyError)):
        _indep_eval_gates(payload)


def test_identity_threshold_can_flip():
    payload = json.loads(OUT_JSON.read_text())
    for row in payload["seeds"]:
        rv = row["rollout_vs_free"]
        rv["matched_ortho_highest"] = copy.deepcopy(rv["matched_eye_highest"])
    assert _indep_eval_gates(payload)["passed"] and ip.evaluate_gates(payload["seeds"])["passed"]
    rv["matched_eye_highest"].update(max_abs=0.01, per_step_max_abs=[0.01]*8,
                                     rms=0.001, per_step_rms=[0.001]*8)
    gates = ip.evaluate_gates(payload["seeds"])
    assert gates == _indep_eval_gates(payload)
    assert not gates["highest_eye_and_ortho_le_1e4"] and not gates["passed"]
