"""Tests for J38 fit-error-aware endpoint calibration (no scored fit in tests)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import pytest

from experiments.fit_error import (
    ARM_NAMES,
    DIM,
    N_LOCAL_PER_MAP,
    SEEDS,
    compute_leverage_thresholds,
)
from experiments.horizon import ABSTAIN, TIE
from experiments.near_miss import QUERY_CLASSES
from experiments.repeat_goal import apply_endpoint_veto


@pytest.fixture(autouse=True)
def _scoped_x64():
    prev = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_leverage_formula_and_boundaries():
    q = 0.08
    t = compute_leverage_thresholds(q, dim=DIM, n_local=N_LOCAL_PER_MAP)
    h_ref = DIM / (N_LOCAL_PER_MAP - DIM - 1)
    scale_ref = math.sqrt((0.25 + 3.0 * h_ref) / (1.0 + h_ref))
    assert math.isclose(t["h"], h_ref, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(t["scale"], scale_ref, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(t["leverage_veto"], q * scale_ref, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(t["base_q95_veto"], q, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(t["half_q95_veto"], 0.5 * q, rel_tol=0.0, abs_tol=1e-15)
    assert t["half_q95_veto"] < t["leverage_veto"] < t["base_q95_veto"]

    # Boundary: equal residual is kept; strictly greater residual is vetoed
    thr = t["leverage_veto"]
    assert apply_endpoint_veto("L0-E0-L1", thr, thr) == "L0-E0-L1"
    assert apply_endpoint_veto("L0-E0-L1", math.nextafter(thr, math.inf), thr) == ABSTAIN


def test_veto_never_revives_refusals():
    for refusal in (ABSTAIN, TIE):
        assert apply_endpoint_veto(refusal, 0.0, 1.0) == refusal
        assert apply_endpoint_veto(refusal, 0.5, 0.1) == refusal


def test_saved_fit_error_json_independent_reconstruction():
    json_path = Path("notes/results/fit-error.json")
    assert json_path.exists(), "Run experiments.fit_error before running saved-result checks"
    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["seeds"] == list(SEEDS)
    assert len(data["results"]) == len(SEEDS)

    for r in data["results"]:
        q = float(r["base_q95_rad"])
        h_ref = DIM / (N_LOCAL_PER_MAP - DIM - 1)
        scale_ref = math.sqrt((0.25 + 3.0 * h_ref) / (1.0 + h_ref))
        expected_thr = {
            "leverage_veto": q * scale_ref,
            "base_q95_veto": q,
            "half_q95_veto": 0.5 * q,
        }
        for arm in ARM_NAMES:
            assert math.isclose(
                r["thresholds"][arm], expected_thr[arm], rel_tol=0.0, abs_tol=1e-15
            )

        rows = r["rows"]
        assert len(rows) == 144

        # Independently reconstruct post-picks, counts, gates, and paired diffs vs base_q95_veto
        for row in rows:
            pre = row["obs4_raw_pick"]
            res = float(row["obs4_res"])
            for arm in ARM_NAMES:
                expected_pick = (
                    pre if (pre in (ABSTAIN, TIE) or res <= expected_thr[arm]) else ABSTAIN
                )
                assert row[f"{arm}_pick"] == expected_pick
                if pre in (ABSTAIN, TIE):
                    assert row[f"{arm}_pick"] == pre

        total_obs4_calls = sum(int(row["obs4_calls"]) for row in rows)
        assert total_obs4_calls == int(r["calls"]["obs4_early_calls"])

        for arm in ARM_NAMES:
            arm_saved = r["arms"][arm]
            total_wrong = 0
            for cname in QUERY_CLASSES:
                sub = [row for row in rows if row["class"] == cname]
                exact = sum(1 for row in sub if row[f"{arm}_pick"] == row["truth"])
                refused = sum(1 for row in sub if row[f"{arm}_pick"] in (ABSTAIN, TIE))
                wrong = sum(
                    1
                    for row in sub
                    if row[f"{arm}_pick"] not in (ABSTAIN, TIE, row["truth"])
                )
                total_wrong += wrong
                bc = arm_saved["by_class"][cname]
                assert bc["total"] == len(sub) == 48
                assert bc["exact"] == exact
                assert bc["refused"] == refused
                assert bc["wrong"] == wrong

            expected_pass = (
                arm_saved["by_class"]["positive"]["exact"] >= 44
                and arm_saved["by_class"]["far_absent"]["refused"] == 48
                and arm_saved["by_class"]["near_absent"]["refused"] == 48
                and total_wrong == 0
                and bool(r["data_checks_pass"])
                and total_obs4_calls == arm_saved["total_calls"]
            )
            assert arm_saved["pass"] is expected_pass

        for arm in ARM_NAMES:
            if arm == "base_q95_veto":
                continue
            for cname in QUERY_CLASSES:
                sub = [row for row in rows if row["class"] == cname]
                good_fn = (
                    (lambda row: row["truth"])
                    if cname == "positive"
                    else (lambda _row: None)
                )
                gains = losses = 0
                for row in sub:
                    if cname == "positive":
                        before = row["base_q95_veto_pick"] == row["truth"]
                        after = row[f"{arm}_pick"] == row["truth"]
                    else:
                        before = row["base_q95_veto_pick"] in (ABSTAIN, TIE)
                        after = row[f"{arm}_pick"] in (ABSTAIN, TIE)
                    if not before and after:
                        gains += 1
                    elif before and not after:
                        losses += 1
                saved_p = r["paired_vs_base_q95_veto"][arm][cname]
                assert saved_p["gains"] == gains
                assert saved_p["losses"] == losses
