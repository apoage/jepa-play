"""DEV implementation checks for experiments/authored_count.py (J521)."""

from __future__ import annotations

import jax.numpy as jnp

from experiments import authored_count
from jepa_play import policy_step, read_action


def test_author_valid_shapes_and_alignment() -> None:
    params = authored_count.author()
    read_action.validate_params(params)
    policy_step.validate_alignment(params)
    assert set(params.keys()) == set(read_action.PARAM_SHAPES.keys())
    for key, shape in read_action.PARAM_SHAPES.items():
        assert tuple(params[key].shape) == shape
        assert params[key].dtype == jnp.float32


def test_dev_lengths_1_and_9_at_half() -> None:
    summary = authored_count.dev_check()
    assert summary["all_ok"], f"DEV check failed: {summary}"
    for case in summary["cases"]:
        assert case["action"] == case["expected"]
        assert case["margin"] > 0.0
