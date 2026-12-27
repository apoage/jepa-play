"""CPU-only unit tests for experiments/side_edit.py (J509-side-edit)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import side_edit

HEX64 = re.compile(r"^[0-9a-f]{64}$")
DEV_OLD_SEED = 1402
DEV_MEM_SEED = 2402


def _make_mock_step_fn(
    *,
    fail_prefix_at: int | None = None,
    fail_donor_at_step: int | None = None,
    fail_tail_at_state_val: float | None = None,
):
    """Return a deterministic mock step_fn operating on 32-float state vectors.

    State slot 0 tracks step count inside the episode.
    State slot 1 stores the encoded side bit (+1 for side 0, -1 for side 1)
    by reading a preview observation pattern (goal != current).
    """
    call_counter = {"n": 0}

    def step_fn(params: Any, obs: Any, state: Any) -> Tuple[Any, Any]:
        call_counter["n"] += 1
        s = np.array(state, dtype=np.float32, copy=True)
        x = np.asarray(obs, dtype=np.float32)
        step_idx = int(round(float(s[0])))

        logits = np.full((7,), -5.0, dtype=np.float32)
        # Default action: INSPECT_0 (1)
        action = side_edit.INSPECT_0

        if fail_prefix_at is not None and step_idx == fail_prefix_at:
            action = side_edit.INSPECT_1
        elif fail_donor_at_step is not None and call_counter["n"] == fail_donor_at_step:
            action = side_edit.INSPECT_1
        elif fail_tail_at_state_val is not None and step_idx == int(fail_tail_at_state_val):
            action = side_edit.SAVE if step_idx < 10 else side_edit.INSPECT_1

        # Encode side proxy in slot 1 during preview steps using obs vector sum
        if step_idx in (0, 1, 2):
            s[1] = np.float32(s[1] + (1.0 if float(x[:32].sum()) >= 0.0 else -1.0))

        # Branch proposal: choose INSPECT_0 if s[1] >= 0 else INSPECT_1
        if params.get("propose_by_slot1", False) and step_idx >= 3:
            action = side_edit.INSPECT_0 if float(s[1]) >= 0.0 else side_edit.INSPECT_1

        logits[action] = 5.0
        next_s = s.copy()
        next_s[0] = np.float32(step_idx + 1)
        return jnp.asarray(logits, dtype=jnp.float32), jnp.asarray(next_s, dtype=jnp.float32)

    return step_fn


def test_run_schema_and_equations(tmp_path: Path) -> None:
    out_path = tmp_path / "side_edit.jsonl"
    policies = {"mock_a": {"propose_by_slot1": False, "h0": np.zeros(32, np.float32)}}
    rows = side_edit.run(
        policies,
        out_path,
        old_seed=DEV_OLD_SEED,
        memory_seed=DEV_MEM_SEED,
        n=1,
        step_fn=_make_mock_step_fn(),
    )

    assert out_path.exists()
    # 1 policy * 2 families * 1 index * 2 delays * 2 sides * 7 arms = 56
    assert len(rows) == 56
    file_rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(file_rows) == 56

    for row in file_rows:
        assert tuple(row.keys()) == side_edit.EXPECTED_ROW_FIELDS
        assert row["family"] in side_edit.FAMILIES
        assert row["delay"] in side_edit.DELAYS
        assert row["side"] in side_edit.SIDES
        assert row["arm"] in side_edit.ARMS
        assert isinstance(row["donor_ok"], bool)
        assert row["h0"] is not None and len(row["h0"]) == side_edit.STATE_DIM
        assert all(np.isfinite(x) for x in row["h0"])
        assert row["r"] is not None and len(row["r"]) == side_edit.STATE_DIM
        assert row["used"] is not None and len(row["used"]) == side_edit.STATE_DIM
        assert row["donor_ok"] is True

        # Prefix length: 2 for old, 3 for memory
        exp_prefix_len = 2 if row["family"] == "old" else 3
        assert row["prefix"] == [side_edit.INSPECT_0] * exp_prefix_len

        # Tail hashes are 64 lowercase hex strings, 1 per tail action
        assert len(row["hashes"]) == len(row["tail"])
        assert all(HEX64.match(h) for h in row["hashes"])

        r = np.asarray(row["r"], dtype=np.float32)
        u = np.asarray(row["used"], dtype=np.float32)
        h0 = np.asarray(row["h0"], dtype=np.float32)
        arm = row["arm"]

        if arm == "intact":
            assert row["h_side"] is None and row["h_other"] is None
            np.testing.assert_allclose(u, r)
        elif arm == "reset":
            assert row["h_side"] is None and row["h_other"] is None
            np.testing.assert_allclose(u, h0)
        else:
            assert row["h_side"] is not None and row["h_other"] is not None
            hs = np.asarray(row["h_side"], dtype=np.float32)
            ho = np.asarray(row["h_other"], dtype=np.float32)
            if arm == "zero":
                np.testing.assert_allclose(u, r + (hs - hs))
            elif arm in ("within_plus", "cross_plus"):
                np.testing.assert_allclose(u, r + (ho - hs))
            elif arm in ("within_minus", "cross_minus"):
                np.testing.assert_allclose(u, r - (ho - hs))


def test_failed_receiver_prefix(tmp_path: Path) -> None:
    out_path = tmp_path / "fail_prefix.jsonl"
    rows = side_edit.run(
        {"mock": {"h0": np.zeros(32, np.float32)}},
        out_path,
        old_seed=DEV_OLD_SEED,
        memory_seed=DEV_MEM_SEED,
        n=1,
        step_fn=_make_mock_step_fn(fail_prefix_at=1),
    )
    assert len(rows) == 56
    for row in rows:
        assert row["prefix"] == [side_edit.INSPECT_0, side_edit.INSPECT_1]
        assert row["donor_ok"] is True
        assert row["r"] is None
        assert row["used"] is None
        assert row["h_side"] is None
        assert row["h_other"] is None
        assert row["tail"] == []
        assert row["hashes"] == []


def test_failed_intermediate_tail(tmp_path: Path) -> None:
    out_path = tmp_path / "fail_tail.jsonl"
    rows = side_edit.run(
        {"mock": {"h0": np.zeros(32, np.float32)}},
        out_path,
        old_seed=DEV_OLD_SEED,
        memory_seed=DEV_MEM_SEED,
        n=1,
        step_fn=_make_mock_step_fn(),
    )
    # Default mock emits INSPECT_0 for all steps, so old family fails at SAVE
    # (after `delay` INSPECT_0 steps in the tail).
    old_intact = [r for r in rows if r["family"] == "old" and r["arm"] == "intact"]
    assert len(old_intact) == 4
    for row in old_intact:
        assert row["tail"] == [side_edit.INSPECT_0] * (row["delay"] + 1)
        assert len(row["hashes"]) == len(row["tail"])


def test_refuse_overwrite(tmp_path: Path) -> None:
    out_path = tmp_path / "exists.jsonl"
    out_path.write_text("x\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        side_edit.run(
            {"mock": {"h0": np.zeros(32, np.float32)}},
            out_path,
            old_seed=DEV_OLD_SEED,
            memory_seed=DEV_MEM_SEED,
            n=1,
            step_fn=_make_mock_step_fn(),
        )


def test_real_step_preserves_policy_initial_state(tmp_path):
    from experiments import memory_fit, branch_env
    assert side_edit._tail_required("old", 1) == (branch_env.INSPECT_0, branch_env.SAVE)
    params = dict(memory_fit.init_memory_params(1402))
    params["h0"] = np.full(32, 0.125, dtype=np.float32)
    rows = side_edit.run({"dev": params}, tmp_path / "dev.jsonl",
                         old_seed=1402, memory_seed=2402, n=1)
    assert rows and all(row["h0"] == [0.125] * 32 for row in rows)
