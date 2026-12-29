from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from demos import flagship
from experiments import flagship_replay, late_live
from experiments.branch_env import VEC_DIM


def _make_mock_params(state_dim: int = 8) -> dict[str, jnp.ndarray]:
    return {
        "h0": jnp.zeros((state_dim,), dtype=jnp.float32),
        "w": jnp.ones((state_dim, 4), dtype=jnp.float32),
    }


def _make_mock_step(action_id: int = flagship_replay.ACTION_ABSTAIN):
    def _step(params, obs, state):
        next_state = state + 0.0
        return SimpleNamespace(
            action=jnp.asarray(action_id, dtype=jnp.int32),
            state=next_state,
            segment_latent=next_state,
        )

    return _step


def _mock_render(latent: np.ndarray) -> np.ndarray:
    return np.zeros((4, 4, 3), dtype=np.uint8)


def test_run_replay_full_grid_and_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "replay_out"
    params = _make_mock_params(state_dim=8)
    step_fn = _make_mock_step(action_id=flagship_replay.ACTION_ABSTAIN)

    summary = flagship_replay.run_replay(
        params,
        checkpoint_label="mock_ckpt",
        checkpoint_sha256="deadbeef",
        out_dir=out_dir,
        step_fn=step_fn,
        render_fn=_mock_render,
        warmup_calls=1,
        timed_calls=3,
    )

    episodes_path = out_dir / "episodes.jsonl"
    summary_path = out_dir / "summary.json"
    html_path = out_dir / "replay.html"

    assert episodes_path.exists()
    assert summary_path.exists()
    assert html_path.exists()

    expected_episodes = (
        len(flagship_replay.DEV_SEEDS)
        * len(flagship_replay.DELAYS)
        * len(flagship_replay.ORDERS)
        * len(flagship_replay.GOALS)
        * len(flagship_replay.MODES)
        * len(flagship_replay.VARIANTS)
    )
    rows = [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == expected_episodes == 168

    assert summary["experiment_id"] == "J695-flagship-replay"
    assert summary["checkpoint"] == "mock_ckpt"
    assert summary["checkpoint_sha256"] == "deadbeef"
    assert summary["seeds"] == [11]
    assert summary["active_params"] == 8 + 32
    assert summary["state_size"] == 8
    assert summary["runtime_s"] >= 0.0
    assert summary["decision_latency"]["batch_size"] == 1
    assert summary["decision_latency"]["timed_calls"] == 3
    assert summary["decision_latency"]["median_ms"] >= 0.0
    assert summary["decision_latency"]["p95_ms"] >= 0.0
    assert summary["visual_coverage"]["covered"] is True
    assert summary["visual_coverage"]["total_actions"] == summary["visual_coverage"]["total_tiles"]

    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["metrics"]["overall"]["episodes"] == 168
    assert set(loaded_summary["metrics"]["by_mode"].keys()) == set(flagship_replay.MODES)
    assert set(loaded_summary["metrics"]["by_variant"].keys()) == set(flagship_replay.VARIANTS)
    # Every never-variant episode abstained immediately without reading.
    never_bucket = loaded_summary["metrics"]["by_variant"]["never"]
    assert never_bucket["absent_goal_episodes"] == 56
    assert never_bucket["absent_goal_abstain_without_reads"] == 56
    assert loaded_summary["metrics"]["overall"]["action_counts"] == {"ABSTAIN": 168}

    # Refuses overwrite of non-empty output directory.
    with pytest.raises(FileExistsError):
        flagship_replay.run_replay(
            params,
            checkpoint_label="mock_ckpt",
            checkpoint_sha256="deadbeef",
            out_dir=out_dir,
            step_fn=step_fn,
            render_fn=_mock_render,
        )


def test_fresh_encoder_per_episode_no_leakage() -> None:
    def _base_encode(obs: np.ndarray, prev_action, arm: str) -> np.ndarray:
        return np.ones((2 * VEC_DIM,), dtype=np.float32)

    enc1 = late_live.make_episode_encoder("late", delay=1, base_encode=_base_encode)
    enc2 = late_live.make_episode_encoder("late", delay=1, base_encode=_base_encode)

    # First 4 steps of ep1 have goal slice zeroed (delay + 3 == 4).
    for _ in range(4):
        out1 = enc1(np.zeros((2 * VEC_DIM,), dtype=np.float32), None, "feedback")
        assert np.all(out1[VEC_DIM : 2 * VEC_DIM] == 0.0)
    # Step 5 reveals goal slice.
    out1_reveal = enc1(np.zeros((2 * VEC_DIM,), dtype=np.float32), None, "feedback")
    assert np.all(out1_reveal[VEC_DIM : 2 * VEC_DIM] == 1.0)

    # Fresh encoder for ep2 starts zeroed again.
    out2 = enc2(np.zeros((2 * VEC_DIM,), dtype=np.float32), None, "feedback")
    assert np.all(out2[VEC_DIM : 2 * VEC_DIM] == 0.0)


def test_cli_main_plumbing_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ckpt = tmp_path / "fake.npz"
    fake_ckpt.write_bytes(b"placeholder")
    out_dir = tmp_path / "cli_out"
    captured: dict = {}

    monkeypatch.setattr(flagship, "load_checkpoint", lambda p: _make_mock_params(4))

    def _fake_run_replay(params, **kwargs):
        captured["params"] = params
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(flagship_replay, "run_replay", _fake_run_replay)

    rc = flagship_replay.main(
        ["--checkpoint", str(fake_ckpt), "--out", str(out_dir), "--seeds", "11", "12"]
    )
    assert rc == 0
    assert captured["kwargs"]["checkpoint_label"] == flagship.POLICY_NAME
    assert captured["kwargs"]["checkpoint_sha256"] == flagship.EXPECTED_SHA256
    assert captured["kwargs"]["seeds"] == [11, 12]
    assert Path(captured["kwargs"]["out_dir"]) == out_dir


def test_complete_route_reads_exclude_gap_and_timeout_is_uppercase():
    row = dict(actions=[6, 6], reads=2, success=False, invalid=0,
               unsupported_answer=False, terminated_by="TIMEOUT", goal_timing="never")
    bucket = flagship_replay._aggregate_bucket([
        dict(row, mode="clean"), dict(row, mode="offline_complete")
    ])
    assert bucket["timeouts"] == 2
    assert bucket["complete_reads"] == 2
    assert bucket["absent_goal_abstain_without_reads"] == 0
