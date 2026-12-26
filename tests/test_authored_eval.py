"""DEV unit tests for J328-authored-eval (seed 1402 only, mock params)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import authored_eval
from experiments import revision_eval
from experiments import revision_world
from experiments import two_updates
from jepa_play import read_action

DEV_SEED: int = 1402


def _mock_params() -> Dict[str, jax.Array]:
    return {
        name: jnp.zeros(shape, dtype=jnp.float32)
        for name, shape in read_action.PARAM_SHAPES.items()
    }


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines]


def _oracle_live_step() -> Any:
    """Step function that mimics RevisionScript via state counter for DEV tests."""
    script = revision_eval.RevisionScript("script")

    def _step(
        params: Any,
        obs: jax.Array,
        state: jax.Array,
    ) -> Any:
        # Reset heuristic: state[0] == 0.0 on first step of episode (h0 is zeroed in mock).
        if float(state[0]) == 0.0:
            script.reset()
        act = script.act(np.asarray(obs, dtype=np.float32))
        logits = jnp.full((7,), -10.0, dtype=jnp.float32).at[act].set(10.0)
        new_state = state.at[0].set(float(state[0]) + 1.0)
        return SimpleNamespace(logits=logits, state=new_state)

    return _step


def _mock_zero_params() -> Dict[str, jax.Array]:
    params = _mock_params()
    params["h0"] = jnp.zeros_like(params["h0"])
    return params


def _oracle_supplied_policy(
    case_map: Dict[Tuple[int, int], List[int]],
) -> Any:
    """No-op helper placeholder; tests use exact-action callback below."""
    return case_map


def test_run_dev_writes_separate_live_and_supplied_outputs(tmp_path: Path) -> None:
    params = _mock_zero_params()
    out_dir = tmp_path / "dev_run"

    def _exact_policy_fn(p: Any, obs_batch: np.ndarray) -> np.ndarray:
        # Return valid 7-way actions (INSPECT_0) of the exact shape [B, T].
        return np.zeros((obs_batch.shape[0], obs_batch.shape[1]), dtype=np.int32)

    summary = authored_eval.run(
        params,
        out_dir,
        seeds=(DEV_SEED,),
        delay_pairs=((1, 1), (1, 3)),
        supplied_delays=(1,),
        make_world_fn=revision_world.make_world,
        iter_cases_fn=two_updates.iter_cases,
        step_fn=_oracle_live_step(),
        policy_fn=_exact_policy_fn,
    )

    assert (out_dir / "summary.json").exists()
    assert (out_dir / "live.jsonl").exists()
    assert (out_dir / "supplied.jsonl").exists()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["experiment_id"] == "J328-authored-eval"
    assert saved["fit"] == 327
    assert saved["seeds"] == [DEV_SEED]
    assert saved["fingerprints"]["unchanged"] is True

    # Live passed with oracle step, matching script exactly.
    assert saved["gates"]["live_pass"] is True
    assert saved["live"]["policies"]["script"]["1,1"]["passed_groups"] == 1
    assert saved["live"]["policies"]["script"]["1,3"]["passed_groups"] == 1
    assert saved["live"]["policies"]["authored"]["1,1"]["passed_groups"] == 1
    assert saved["live"]["policies"]["authored"]["1,1"]["exact_script_groups"] == 1
    assert saved["live"]["policies"]["authored"]["1,1"]["complete_groups_mismatched_script"] == 0
    assert "keep_initial" in saved["live"]["policies"]

    # Supplied failed because mock policy outputs all zeros, kept strictly separate.
    assert saved["gates"]["supplied_pass"] is False
    assert saved["gates"]["both_pass"] is False
    assert saved["supplied"]["fit"] == 327
    assert saved["supplied"]["split"] == "FRESH"
    assert saved["supplied"]["gate_pass"] is False

    live_rows = _read_jsonl(out_dir / "live.jsonl")
    assert len(live_rows) == 2 * 24  # 2 delay pairs * 24 cases
    row = live_rows[0]
    for key in (
        "policy",
        "seed",
        "d1",
        "d2",
        "order",
        "goal",
        "mode",
        "actions",
        "script_actions",
        "exact_script_match",
        "outcomes",
        "success",
        "unsupported",
        "reads",
    ):
        assert key in row
    assert "q_reads" not in row
    assert all(r["exact_script_match"] for r in live_rows)

    supplied_rows = _read_jsonl(out_dir / "supplied.jsonl")
    expected_supplied = 1 * 1 * 2 * (4 + 4 + 8)  # 1 seed, d1=1, 2 goals, single+length+double
    assert len(supplied_rows) == expected_supplied
    for srow in supplied_rows:
        assert srow["fit"] == 327
        assert srow["split"] == "FRESH"
        for key in ("seed", "d1", "goal", "condition", "order", "first", "second", "actions", "fork_correct", "exact"):
            assert key in srow

    assert summary == saved


def test_refuses_non_empty_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")

    with pytest.raises(FileExistsError):
        authored_eval.run(
            _mock_zero_params(),
            out_dir,
            seeds=(DEV_SEED,),
            delay_pairs=((1, 1),),
            supplied_delays=(1,),
            make_world_fn=revision_world.make_world,
            iter_cases_fn=two_updates.iter_cases,
            step_fn=_oracle_live_step(),
        )


def test_live_gate_rejects_mismatched_script_even_when_successful(tmp_path: Path) -> None:
    params = _mock_zero_params()
    out_dir = tmp_path / "mismatch"

    # Script with an extra harmless wait would mismatch; simulate by returning ANSWER early
    # on a clean case (fails success) vs checking our helper directly.
    records = [
        {
            "d1": 1,
            "d2": 1,
            "seed": DEV_SEED,
            "success": True,
            "exact_script_match": False,
        }
    ]
    stats = authored_eval._complete_group_script_stats(
        records,
        seeds=(DEV_SEED,),
        delay_pairs=((1, 1),),
        cases_per_group=1,
    )
    assert stats["1,1"]["complete_groups"] == 1
    assert stats["1,1"]["exact_script_groups"] == 0
    assert stats["1,1"]["complete_groups_mismatched_script"] == 1

    # Also verify end-to-end threshold math for J327 defaults.
    assert authored_eval._live_threshold(32) == 29
    assert authored_eval._supplied_threshold(128) == 116
    assert out_dir.exists() is False
    assert params["h0"].shape == (read_action.STATE_DIM,)


def test_authored_controller_with_real_streams(tmp_path):
    from experiments.authored_revision import build_params

    result = authored_eval.run(build_params(), tmp_path / "dev", seeds=(1402,))
    assert result["fingerprints"]["unchanged"]
    assert result["live"]["num_traces"] == 144
    assert result["supplied"]["num_traces"] == 64
    assert result["gates"]["both_pass"], result["gates"]
