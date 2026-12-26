"""Focused CPU tests for J311 regenerative-bit control (DEV seed 1402)."""

from __future__ import annotations

import json
import numpy as np
import pytest

from experiments import regenerative_bit as rb
from jepa_play import read_action

DEV_SEED = 1402


def test_params_validation_and_counts() -> None:
    assert read_action.TOTAL_PARAMS == 15727
    authored = rb.build_params(feedback_weight=rb.STATE_FEEDBACK_WEIGHT)
    ablation = rb.build_params(feedback_weight=0.0)
    read_action.validate_params(authored)
    read_action.validate_params(ablation)

    # Check opposing ReLU rows and matched ablation difference
    assert float(authored["w1"][rb.POS_ROW, 78]) == pytest.approx(3.0)
    assert float(authored["w1"][rb.NEG_ROW, 78]) == pytest.approx(-3.0)
    assert float(ablation["w1"][rb.POS_ROW, 78]) == pytest.approx(0.0)
    assert float(ablation["w1"][rb.NEG_ROW, 78]) == pytest.approx(0.0)
    assert float(authored["bz"][0]) == pytest.approx(np.log(3.0), rel=1e-6)


def test_deterministic_generation_and_structure() -> None:
    d1 = rb.generate_dataset(DEV_SEED)
    d2 = rb.generate_dataset(DEV_SEED)
    for key in d1:
        np.testing.assert_array_equal(d1[key], d2[key])

    assert d1["obs"].shape == (16, rb.STEPS_PER_STREAM, 78)
    # Other observation coordinates are zero
    assert np.all(d1["obs"][:, :, 1:] == 0.0)
    # Alternating first sign starting at -1
    expected_first = np.array([-1.0 if i % 2 == 0 else 1.0 for i in range(16)], dtype=np.float32)
    np.testing.assert_array_equal(d1["first_sign"], expected_first)
    # 3 blocks per stream with >= 64 distractions (64, 256, 1024)
    assert int(np.sum(d1["forced_long_mask"])) == 16 * 3


def test_dev_gate_and_ablation() -> None:
    summary = rb.run(DEV_SEED)
    # JSON-friendly round trip
    roundtrip = json.loads(json.dumps(summary))
    assert roundtrip == summary

    assert summary["total_params"] == 15727
    assert summary["authored"]["errors"] == 0
    assert summary["authored"]["min_signed_state"] >= 0.45
    assert summary["authored"]["min_margin"] >= 0.45
    assert summary["authored"]["forced_long_errors"] == 0

    # Matched ablation without state feedback fails every forced distraction >= 64 steps
    assert (
        summary["no_feedback"]["forced_long_errors"]
        == summary["no_feedback"]["forced_long_total"]
        == 48
    )

    # Shortcuts and script
    assert summary["shortcuts"]["script_errors"] == summary["authored"]["errors"] == 0
    assert summary["shortcuts"]["first_sign_errors"] > 0
    assert summary["shortcuts"]["last_sign_errors"] > 0
    assert summary["gate_passed"] is True
