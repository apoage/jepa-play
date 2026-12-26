"""CPU unit tests for J223 missing-coordinate diagnostic."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import missing_coordinate as mc


def test_decide_single_case_ties_and_threshold_boundary() -> None:
    # Exact tie at 0.0 between plan 1 and 2 -> choose 1, sep_gap=0.0 -> ask
    ch, ask, gap = mc.decide_single_case(np.array([1.0, 0.0, 0.0], dtype=np.float64))
    assert ch == 1
    assert ask is True
    assert gap == 0.0

    # Exact threshold boundary: sqrt(0.04^2) - sqrt(0.0) == 0.04 -> ask
    ch, ask, gap = mc.decide_single_case(np.array([0.04**2, 0.0, 1.0], dtype=np.float64))
    assert ch == 1
    assert ask is True
    assert np.isclose(gap, 0.04, rtol=0.0, atol=1e-15)

    # Strictly above threshold -> do not ask
    ch, ask, gap = mc.decide_single_case(np.array([0.0401**2, 0.0, 1.0], dtype=np.float64))
    assert ch == 1
    assert ask is False
    assert gap > 0.04


def test_masked_access_isolation_via_spy() -> None:
    vis_sq = np.array(
        [
            [0.0, 0.001, 1.0],   # gap = sqrt(0.001) ~ 0.0316 <= 0.04 -> ASK
            [0.0, 0.25, 1.0],    # gap = 0.5 > 0.04 -> STOP (choose 0)
            [0.01, 0.01, 1.0],   # tie, gap = 0.0 <= 0.04 -> ASK
        ],
        dtype=np.float64,
    )
    comp_sq = np.array(
        [
            [1.0, 0.0, 2.0],  # combined: [1.0, 0.001, 3.0] -> choose 1
            [99.0, 0.0, 0.0], # must NEVER be read
            [0.5, 0.1, 0.0],  # combined: [0.51, 0.11, 1.0] -> choose 1
        ],
        dtype=np.float64,
    )
    calls: list[int] = []

    def spy_fetch(idx: int) -> np.ndarray:
        assert idx in (0, 2), f"unrequested read for row {idx}"
        calls.append(idx)
        return comp_sq[idx]

    choices, ask_mask, sep_gaps, reads = mc.run_masked_policy(vis_sq, spy_fetch)
    assert calls == [0, 2]
    assert reads == [0, 2]
    assert ask_mask.tolist() == [True, False, True]
    assert choices.tolist() == [1, 0, 1]
    assert sep_gaps[1] == 0.5


def test_residual_matched_tie_breaks_earliest_row() -> None:
    vis_sq = np.array(
        [
            [0.5, 1.0],
            [0.8, 1.0],
            [0.8, 2.0],
            [0.1, 2.0],
        ],
        dtype=np.float64,
    )
    mask = mc.residual_matched_mask(vis_sq, ask_count=1)
    assert mask.tolist() == [False, True, False, False]
    mask2 = mc.residual_matched_mask(vis_sq, ask_count=2)
    assert mask2.tolist() == [False, True, True, False]


def test_saved_result_replay_and_mutations_rejected() -> None:
    out_path = Path("notes/results/missing-coordinate.json")
    assert out_path.exists(), "missing-coordinate.json must be generated first"
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    summary = mc.evaluate_payload(payload)
    assert summary == payload["summary"]

    # Independent check of every archive/seed/view from J222 raw files
    for arch in payload["archives"]:
        j222_path = Path("notes/results") / arch["archive_name"]
        j222_data = json.loads(j222_path.read_text(encoding="utf-8"))
        for sr, jrec in zip(arch["seeds"], j222_data["seeds"]):
            true_sq = np.asarray(jrec["true_sq_dists"], dtype=np.float64)
            rows = np.arange(mc.TEST_TOTAL)
            for view_name, comp_name in (("x_only", "y_only"), ("y_only", "x_only")):
                vr = sr["views"][view_name]
                vis_sq = np.asarray(jrec["views"][view_name]["observed"]["sq_dists"], dtype=np.float64)
                comp_sq = np.asarray(jrec["views"][comp_name]["observed"]["sq_dists"], dtype=np.float64)
                sorted_sq = np.sort(vis_sq, axis=1)
                expected_gaps = np.sqrt(sorted_sq[:, 1]) - np.sqrt(sorted_sq[:, 0])
                expected_ask = expected_gaps <= mc.ASK_THRESHOLD
                expected_ch = np.where(
                    expected_ask,
                    np.argmin(vis_sq + comp_sq, axis=1),
                    np.argmin(vis_sq, axis=1),
                )
                np.testing.assert_array_equal(vr["ask_mask"], expected_ask)
                np.testing.assert_allclose(vr["sep_gaps"], expected_gaps, rtol=0.0, atol=1e-12)
                np.testing.assert_array_equal(vr["policy"]["choices"], expected_ch)
                expected_ok = true_sq[rows, expected_ch] <= mc.TOL_SQ
                np.testing.assert_array_equal(vr["policy"]["ok"], expected_ok)

    # Mutations rejected
    bad_choice = copy.deepcopy(payload)
    bad_choice["archives"][0]["seeds"][0]["views"]["x_only"]["policy"]["choices"][0] = (
        bad_choice["archives"][0]["seeds"][0]["views"]["x_only"]["policy"]["choices"][0] + 1
    ) % mc.NUM_PLANS
    with pytest.raises(ValueError, match="payload mismatch"):
        mc.evaluate_payload(bad_choice)

    bad_summary = copy.deepcopy(payload)
    bad_summary["summary"]["useful_passed"] = not bad_summary["summary"]["useful_passed"]
    with pytest.raises(ValueError, match="inconsistent summary"):
        mc.evaluate_payload(bad_summary)
