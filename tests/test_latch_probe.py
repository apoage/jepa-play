"""Unit tests for J368-latch-probe (DEV seed 1402 and mocks only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_circuit_eval as j361
from experiments import echo_latch
from experiments import echo_world
from experiments import latch_probe as lp
from jepa_play import read_action

DEV_SEED = 1402

@pytest.fixture(autouse=True)
def only_dev_frames(monkeypatch):
    # Distinct split identifiers, one development world, no scored observations.
    build = j361._build_frames
    monkeypatch.setattr(j361, "_build_frames", lambda seed, *a, **kw: build(DEV_SEED, *a, **kw))



def _make_mock_params(seed: int, disconnected: bool = False) -> Dict[str, jax.Array]:
    return echo_latch.assemble(echo_latch.initial(seed), disconnected=disconnected)


def _mock_loader(root: Path | str) -> Mapping[Tuple[str, int], Mapping[str, jax.Array]]:
    frozen: Dict[Tuple[str, int], Mapping[str, jax.Array]] = {}
    for fs in lp.FIT_SEEDS:
        for arm in lp.ARMS:
            frozen[(arm, fs)] = _make_mock_params(fs, disconnected=(arm == "disconnected"))
    return frozen


def test_collect_dev_seed_mock_loader_and_fingerprints() -> None:
    rows, meta = lp._collect_with_meta(
        "/nonexistent",
        cal_seeds=(DEV_SEED,),
        test_seeds=(DEV_SEED + 1,),
        load_frozen=_mock_loader,
    )

    assert meta["fingerprints_unchanged"] is True
    assert meta["fingerprints_before"] == meta["fingerprints_after"]
    assert meta["shared_prefix_check"]["passed"] is True
    assert meta["shared_prefix_check"]["violations"] == 0

    # 6 policies * (cal: 1*2*4=8 + test: 1*4*4=16) = 144 rows
    assert len(rows) == 6 * (8 + 16)
    assert meta["num_rows"] == len(rows)
    from experiments.latch_probe_score import score
    result = score(rows, cal_seeds=(DEV_SEED,), test_seeds=(DEV_SEED + 1,))
    assert len(result["policies"]) == 6

    for row in rows:
        assert tuple(row.keys()) == lp.ROW_KEYS
        assert row["split"] in ("cal", "test")
        assert isinstance(row["first"], float) and np.isfinite(row["first"])
        assert isinstance(row["echo"], float) and np.isfinite(row["echo"])
        assert isinstance(row["margin"], float) and np.isfinite(row["margin"])
        assert len(row["actions"]) == row["d"] + 2
        assert all(isinstance(a, int) and 0 <= a <= 6 for a in row["actions"])


def test_extract_forced_replay_through_early_exit_and_state_order(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _make_mock_params(2501)
    ew = echo_world
    be = j361._load_branch_env()
    frames = j361._build_frames(DEV_SEED, 3, 1, 0, stress=False, echo_world=ew, branch_env=be)
    cases = [("cal", DEV_SEED, 3, 1, 0, frames)]

    step_calls = 0
    real_step = read_action.step
    recorded_h15 = []
    recorded_margin = []
    recorded_actions = []

    def spy_step(p, obs, h):
        nonlocal step_calls
        assert obs.shape == (1, read_action.OBS_DIM)
        assert h.shape == (1, read_action.STATE_DIM)
        out = real_step(p, obs, h)
        # Force an early-exit action (e.g. 5) on step 0 to prove forced replay continues.
        forced_action = jnp.array([5], dtype=jnp.int32) if step_calls == 0 else out.action
        logits_np = np.asarray(out.logits, dtype=np.float32)
        state_np = np.asarray(out.state, dtype=np.float32)
        recorded_h15.append(float(state_np[0, lp.SIDE_STATE_INDEX]))
        recorded_margin.append(float(logits_np[0, 1]) - float(logits_np[0, 2]))
        recorded_actions.append(int(forced_action[0]))
        step_calls += 1
        return out._replace(action=forced_action)

    monkeypatch.setattr(read_action, "step", spy_step)

    rows = lp._extract_forced_replay("connected-2501", params, cases)
    assert len(rows) == 1
    assert step_calls == 5  # d=3 -> 5 frames total despite early exit action 5 at step 0
    row = rows[0]
    assert row["actions"] == recorded_actions
    assert row["actions"][0] == 5
    assert row["first"] == recorded_h15[0]
    assert row["echo"] == recorded_h15[4]
    assert row["margin"] == recorded_margin[4]


def test_shared_prefix_check_detects_mismatch() -> None:
    good = [
        {"policy": "p", "split": "test", "seed": 1, "d": 1, "order": 0, "goal": 0, "actions": [0, 0, 1]},
        {"policy": "p", "split": "test", "seed": 1, "d": 3, "order": 0, "goal": 0, "actions": [0, 0, 0, 0, 2]},
    ]
    res = lp._check_shared_prefix(good)
    assert res["passed"] is True
    assert res["checked_pairs"] == 1
    assert res["violations"] == 0

    bad = [
        {"policy": "p", "split": "test", "seed": 1, "d": 1, "order": 0, "goal": 0, "actions": [0, 1, 1]},
        {"policy": "p", "split": "test", "seed": 1, "d": 3, "order": 0, "goal": 0, "actions": [0, 0, 0, 0, 2]},
    ]
    res_bad = lp._check_shared_prefix(bad)
    assert res_bad["passed"] is False
    assert res_bad["violations"] == 1


def test_cli_writes_exclusive_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lp, "CAL_SEEDS", (DEV_SEED,))
    monkeypatch.setattr(lp, "TEST_SEEDS", (DEV_SEED + 1,))
    monkeypatch.setattr(lp, "_load_echo_latch_fit_load_frozen", lambda: _mock_loader)

    out_dir = tmp_path / "probe_out"
    rc = lp.main([str(tmp_path), str(out_dir)])
    assert rc == 0
    assert (out_dir / "traces.jsonl").is_file()
    assert (out_dir / "meta.json").is_file()

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["experiment_id"] == lp.EXPERIMENT_ID
    assert meta["fingerprints_unchanged"] is True

    lines = (out_dir / "traces.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == meta["num_rows"]
    sample = json.loads(lines[0])
    assert tuple(sample.keys()) == lp.ROW_KEYS

    with pytest.raises(FileExistsError):
        lp.main([str(tmp_path), str(out_dir)])
