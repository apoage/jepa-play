"""Unit tests for J283-bias-rollout (mocks and DEV seed 1402 only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import bias_rollout as j283
from experiments import branch_env as j257
from experiments import joint_route as j280
from jepa_play import recurrent as j272

DEV_SEED = 1402


def _make_dummy_params(seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        name: jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype=jnp.float32)
        for name, shape in j272.PARAM_SHAPES.items()
    }


def test_apply_bias_edit_isolated_and_immutable() -> None:
    src = _make_dummy_params(1)
    fp_orig = j272.param_fingerprint(src)
    ba_orig = np.array(src["ba"], copy=True)

    edited, meta = j283.apply_bias_edit(src, 0.5)
    assert meta["isolated"] is True
    assert meta["source_unchanged"] is True
    assert meta["shapes_match"] is True
    assert meta["max_other_diff"] == 0.0
    assert meta["exact_deltas"] is True
    assert meta["fp_before"] == fp_orig
    assert meta["fp_after"] != fp_orig
    assert j272.param_fingerprint(src) == fp_orig
    np.testing.assert_array_equal(np.asarray(src["ba"]), ba_orig)

    assert np.isclose(
        float(edited["ba"][j257.INSPECT_0] - ba_orig[j257.INSPECT_0]),
        -0.25,
        atol=1e-6,
    )
    assert np.isclose(
        float(edited["ba"][j257.INSPECT_1] - ba_orig[j257.INSPECT_1]),
        +0.25,
        atol=1e-6,
    )

    rev, rev_meta = j283.apply_bias_edit(src, -0.5)
    assert rev_meta["isolated"] is True
    assert np.isclose(
        float(rev["ba"][j257.INSPECT_0] - ba_orig[j257.INSPECT_0]),
        +0.25,
        atol=1e-6,
    )
    assert np.isclose(
        float(rev["ba"][j257.INSPECT_1] - ba_orig[j257.INSPECT_1]),
        -0.25,
        atol=1e-6,
    )


def test_load_midpoints_validation(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"aligned_s2501": 0.1, "aligned_s2502": -0.2, "aligned_s2503": 0.0}))
    assert j283.load_midpoints(good)["aligned_s2502"] == -0.2

    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"aligned_s2501": 0.1}))
    with pytest.raises(ValueError, match="Missing midpoint keys"):
        j283.load_midpoints(missing)

    bad_bool = tmp_path / "bool.json"
    bad_bool.write_text(json.dumps({"aligned_s2501": True}))
    with pytest.raises(ValueError, match="finite float"):
        j283.load_midpoints(bad_bool, expected_keys=("aligned_s2501",))

    bad_nan = tmp_path / "nan.json"
    bad_nan.write_text('{"aligned_s2501": NaN}')
    with pytest.raises(ValueError, match="finite"):
        j283.load_midpoints(bad_nan, expected_keys=("aligned_s2501",))


def test_paired_quartet_diff() -> None:
    base = {"g1": True, "g2": False, "g3": True, "g4": False}
    edit = {"g1": True, "g2": True, "g3": False, "g4": False}
    diff = j283.paired_quartet_diff(edit, base)
    assert diff == {
        "n_quartets": 4,
        "gained": 1,
        "lost": 1,
        "net": 0,
        "both_pass": 1,
        "both_fail": 1,
    }


def _mock_gate_inputs(
    *,
    script_ok: bool = True,
    isolated: bool = True,
    d1_base: float = 0.95,
    d1_edit: float = 0.94,
    d2_base: float = 0.95,
    d2_edit: float = 0.94,
    d3_base: float = 0.85,
    d3_edit: float = 0.92,
    d3_rev: float = 0.80,
    leg_base: float = 0.96,
    leg_edit: float = 0.95,
) -> Dict[str, Any]:
    controls = {
        f"d{d}": {
            "script": {"all_four_rate": 1.0 if script_ok else 0.5},
            "fixed_0": {"episode_accuracy": 0.5, "order_pair_rate": 0.0},
            "fixed_1": {"episode_accuracy": 0.5, "order_pair_rate": 0.0},
        }
        for d in (1, 2, 3)
    }
    legacy_script = {"all_eight_rate": 1.0}
    fits = {
        "aligned_s2501": {
            "edit_meta": {
                "edited": {"isolated": isolated},
                "reverse": {"isolated": isolated},
            },
            "preview_by_delay": {
                "d1": {"baseline": {"all_four_rate": d1_base}, "edited": {"all_four_rate": d1_edit}, "reverse": {"all_four_rate": 0.5}},
                "d2": {"baseline": {"all_four_rate": d2_base}, "edited": {"all_four_rate": d2_edit}, "reverse": {"all_four_rate": 0.5}},
                "d3": {"baseline": {"all_four_rate": d3_base}, "edited": {"all_four_rate": d3_edit}, "reverse": {"all_four_rate": d3_rev}},
            },
            "legacy": {
                "baseline": {"all_eight_rate": leg_base},
                "edited": {"all_eight_rate": leg_edit},
                "reverse": {"all_eight_rate": 0.5},
            },
        }
    }
    return {"controls": controls, "legacy_script": legacy_script, "fits": fits}


def test_evaluate_gates_pass_fail_inconclusive() -> None:
    assert j283.evaluate_gates(**_mock_gate_inputs())["status"] == "PASS"
    assert j283.evaluate_gates(**_mock_gate_inputs(script_ok=False))["status"] == "INCONCLUSIVE"
    assert j283.evaluate_gates(**_mock_gate_inputs(isolated=False))["status"] == "INCONCLUSIVE"
    # Familiar delay drop > 2pp -> FAIL
    assert j283.evaluate_gates(**_mock_gate_inputs(d1_base=0.98, d1_edit=0.95))["status"] == "FAIL"
    # Legacy < 90% -> FAIL
    assert j283.evaluate_gates(**_mock_gate_inputs(leg_edit=0.89))["status"] == "FAIL"
    # Pooled delay3 gain < 5pp vs baseline -> FAIL
    assert j283.evaluate_gates(**_mock_gate_inputs(d3_base=0.90, d3_edit=0.93))["status"] == "FAIL"
    # Pooled delay3 gain < 5pp vs reverse -> FAIL
    assert j283.evaluate_gates(**_mock_gate_inputs(d3_rev=0.90, d3_edit=0.92))["status"] == "FAIL"


def test_score_smoke_dev_seed_no_weights_saved(tmp_path: Path) -> None:
    midpoints_path = tmp_path / "midpoints.json"
    midpoints_path.write_text(json.dumps({"aligned_s2501": 0.05}))
    out_dir = tmp_path / "out"

    dummy_params = _make_dummy_params(DEV_SEED)

    report = j283.score(
        tmp_path,
        midpoints_path,
        out_dir,
        fit_keys=("aligned_s2501",),
        delays=(1, 2, 3),
        preview_seed=DEV_SEED,
        n_quartets=2,
        legacy_seed=DEV_SEED,
        n_legacy_groups=2,
        load_frozen_fn=lambda _: {"aligned_s2501": dummy_params},
        tagged_fn=j280.tagged,
        tagged_policy_cls=j280.TaggedPolicy,
    )

    assert report["schema"] == j283.SCHEMA
    assert report["gates"]["controls_ok"] is True
    assert report["gates"]["edits_isolated"] is True
    assert (out_dir / "report.json").is_file()
    assert not list(out_dir.rglob("*.npz"))
    assert not list(out_dir.rglob("*.npy"))
    # Fresh-only output directory
    with pytest.raises(FileExistsError):
        j283.score(
            tmp_path,
            midpoints_path,
            out_dir,
            fit_keys=("aligned_s2501",),
            preview_seed=DEV_SEED,
            n_quartets=2,
            legacy_seed=DEV_SEED,
            n_legacy_groups=2,
            load_frozen_fn=lambda _: {"aligned_s2501": dummy_params},
            tagged_fn=j280.tagged,
            tagged_policy_cls=j280.TaggedPolicy,
        )
