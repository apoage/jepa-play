"""Synthetic DEV tests for J608 partner_test_eval (seeds 11..13 only)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np

from experiments import mixed_world, partner_test_eval
from jepa_play import predictive


def _write_fake_checkpoint(path: Path, seed: int) -> None:
    params = predictive.init(jax.random.PRNGKey(seed))
    target = predictive.initial_target(params)
    payload = {f"p__{k}": np.asarray(v, dtype=np.float32) for k, v in params.items()}
    payload.update({f"t__{k}": np.asarray(v, dtype=np.float32) for k, v in target.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)


def test_build_partner_swap_cases_keeps_own_preview_and_swaps_opposite() -> None:
    ds = mixed_world.build([11, 12, 13], [1, 3], [0, 1])
    cases = partner_test_eval.build_partner_swap_cases(ds)

    assert cases["x_orig"].shape == ds["x"].shape
    assert cases["x_changed"].shape == (ds["x"].shape[0], 2, ds["x"].shape[1], ds["x"].shape[2])

    for i in range(ds["x"].shape[0]):
        l = int(cases["layout"][i])
        for a in (0, 1):
            opp = 1 - a
            pos_a = partner_test_eval.preview_position(l, a)
            pos_opp = partner_test_eval.preview_position(l, opp)
            # Own preview stays fixed; opposite preview changes.
            assert np.array_equal(cases["x_changed"][i, a, pos_a], cases["x_orig"][i, pos_a])
            assert not np.array_equal(cases["x_changed"][i, a, pos_opp], cases["x_orig"][i, pos_opp])
            # Outcomes match mix_pair(own, opp).
            expected_orig = mixed_world.mix_pair(cases["x_orig"][i, pos_a], cases["x_orig"][i, pos_opp])
            expected_ch = mixed_world.mix_pair(cases["x_orig"][i, pos_a], cases["x_changed"][i, a, pos_opp])
            assert np.allclose(cases["raw_orig"][i, a], expected_orig)
            assert np.allclose(cases["raw_changed"][i, a], expected_ch)


def test_score_cell_controls() -> None:
    rng = np.random.default_rng(11)
    tgt_orig = rng.normal(size=(6, 2, 32)).astype(np.float32)
    tgt_changed = tgt_orig + rng.normal(scale=1.0, size=(6, 2, 32)).astype(np.float32)
    seeds = np.array([11, 11, 12, 12, 13, 13], dtype=np.int32)

    m = partner_test_eval.score_cell(tgt_orig, tgt_changed, tgt_orig, tgt_changed, seeds)
    assert m["total_groups"] == 3
    assert m["model_groups"] == 3
    assert m["exact_groups"] == 3
    assert m["repeated_groups"] == 0
    assert m["reversed_groups"] == 0
    assert m["margin_over_repeated"] == 3


def test_cli_writes_scores_and_audit(tmp_path: Path) -> None:
    fit_dir = tmp_path / "fit"
    out_dir = tmp_path / "out"
    _write_fake_checkpoint(fit_dir / "jepa" / "11.npz", 11)

    res = partner_test_eval.evaluate_fit(
        fit_dir,
        out_dir,
        model_seeds=(11,),
        test_seeds=(11, 12, 13),
        delays=(1, 3),
        layouts=(0, 1),
    )

    assert (out_dir / "scores.json").is_file()
    assert (out_dir / "audit.npz").is_file()
    loaded = json.loads((out_dir / "scores.json").read_text())
    assert loaded["all_finite"] is True
    assert set(loaded["seeds"]["11"].keys()) == {"d1_l0", "d1_l1", "d3_l0", "d3_l1"}
    assert res["all_finite"] is True

    with np.load(out_dir / "audit.npz", allow_pickle=False) as audit:
        assert "jepa_s11__pred_orig" in audit.files
        assert "jepa_s11__pred_changed" in audit.files
        assert np.all(np.isfinite(audit["jepa_s11__pred_orig"]))
        assert np.all(np.isfinite(audit["jepa_s11__pred_changed"]))


def test_reject_incomplete_cell_or_missing_marker(tmp_path, monkeypatch):
    import pytest

    ds = mixed_world.build([11, 12], [1], [0])
    partial = {k: v[1:] for k, v in ds.items()}
    with pytest.raises(ValueError, match="both orders"):
        partner_test_eval.build_partner_swap_cases({k: v[::2] for k, v in ds.items()})
    monkeypatch.setattr(mixed_world, "build", lambda *_: partial)
    with pytest.raises(ValueError, match="both orders"):
        partner_test_eval.evaluate_fit(
            tmp_path, tmp_path / "out", test_seeds=(11, 12), delays=(1,), layouts=(0,)
        )
    ds["x"][0, 0] = 0
    with pytest.raises(ValueError, match="marker"):
        partner_test_eval.build_partner_swap_cases(ds)


def test_find_previews_after_marker_moves():
    ds = mixed_world.build([11, 12], [1], [0])
    ds["x"][:, :4] = ds["x"][:, [3, 0, 1, 2]]
    cases = partner_test_eval.build_partner_swap_cases(ds)
    np.testing.assert_allclose(cases["raw_orig"], ds["future"])


def test_donor_marker_position_is_independent_of_recipient():
    ds = mixed_world.build([11, 12, 13], [1], [0])
    reference = partner_test_eval.build_partner_swap_cases(ds)
    moved = ds["seed"] == 12
    ds["x"][moved, :4] = ds["x"][moved][:, [3, 0, 1, 2]]
    result = partner_test_eval.build_partner_swap_cases(ds)
    for key in ("raw_orig", "raw_changed"):
        np.testing.assert_array_equal(result[key], reference[key])
    for action in (0, 1):
        donor = np.flatnonzero(moved)
        rows = np.flatnonzero(ds["seed"] == 11)
        np.testing.assert_array_equal(
            result["x_changed"][rows, action, 2 - action],
            ds["x"][donor, 3 - action],
        )
