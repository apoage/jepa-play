"""DEV tests for J334-protect-operation (mock init 17, seed 1402 only)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import memory_fit, plan_transplant, protect_operation


def test_arms_and_config_shape():
    assert protect_operation.ARMS == ("plastic", "protected", "unrelated")
    assert protect_operation.FRESH_SEEDS == tuple(range(334100, 334132))
    assert len(protect_operation.FRESH_SEEDS) == 32

    plastic_cfg = protect_operation.config("plastic")
    assert plastic_cfg["experiment_id"] == "J334-plastic"
    assert plastic_cfg["project_h0"] is True
    assert "extra_frozen_rows" not in plastic_cfg

    prot_cfg = protect_operation.config("protected")
    assert prot_cfg["experiment_id"] == "J334-protected"
    assert prot_cfg["project_h0"] is True
    assert prot_cfg["extra_frozen_rows"]["w1"] == plan_transplant.W1_B1_ROWS
    assert prot_cfg["extra_frozen_rows"]["h0"] == plan_transplant.STATE_ROWS

    unrel_cfg = protect_operation.config("unrelated")
    assert unrel_cfg["experiment_id"] == "J334-unrelated"
    assert unrel_cfg["extra_frozen_rows"]["w1"] == (78, 79, 80, 81, 82, 83)
    assert unrel_cfg["extra_frozen_rows"]["h0"] == (16, 17, 18)

    with pytest.raises(ValueError):
        protect_operation.config("unknown")


def test_frozen_slot_counts_and_disjointness():
    params = plan_transplant.initialize(plan_transplant.DEV_INIT_SEED, "transfer")
    assert protect_operation.count_slots(params, protect_operation.frozen_rows_for_arm("plastic")) == 0
    prot_count = protect_operation.count_slots(
        params, protect_operation.frozen_rows_for_arm("protected")
    )
    unrel_count = protect_operation.count_slots(
        params, protect_operation.frozen_rows_for_arm("unrelated")
    )
    assert prot_count == 1203
    assert unrel_count == 1203

    # Ensure protected and unrelated rows are disjoint on every tensor.
    for k in protect_operation.PROTECTED_ROWS:
        assert set(protect_operation.PROTECTED_ROWS[k]).isdisjoint(
            set(protect_operation.UNRELATED_ROWS[k])
        )


def test_extra_frozen_mask_and_byte_equality():
    params = plan_transplant.initialize(plan_transplant.DEV_INIT_SEED, "transfer")
    ones_grads = {k: jnp.ones_like(v) for k, v in params.items()}

    prot_rows = protect_operation.frozen_rows_for_arm("protected")
    masked = memory_fit.apply_extra_frozen_mask(ones_grads, prot_rows)
    for k, rows in prot_rows.items():
        arr = np.asarray(masked[k])
        assert np.all(arr[list(rows)] == 0.0)
        other = [i for i in range(arr.shape[0]) if i not in rows]
        assert np.all(arr[other] == 1.0)

    # Identical params pass byte-equality check.
    assert memory_fit.verify_extra_frozen_rows_byte_equal(params, params, prot_rows)

    # Mutating a single frozen slot fails byte-equality check.
    perturbed = dict(params)
    perturbed["h0"] = perturbed["h0"].at[plan_transplant.STATE_ROWS[0]].add(1e-6)
    assert not memory_fit.verify_extra_frozen_rows_byte_equal(params, perturbed, prot_rows)


def test_all_arms_checked_before_any_fit(tmp_path, monkeypatch):
    runner = protect_operation
    monkeypatch.setattr(runner.revision_fit, "FIT_SEEDS", (17,))
    monkeypatch.setattr(runner.revision_fit, "training_batch", lambda: None)
    counts = iter((0, 0, 1))
    monkeypatch.setattr(runner.transplant_score, "precheck", lambda *args: next(counts))
    monkeypatch.setattr(runner.revision_fit, "run_fit", lambda *a, **k: pytest.fail("unexpected fit"))
    with pytest.raises(RuntimeError, match="Initial complete group"):
        runner.fit(tmp_path / "abort")
