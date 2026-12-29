"""Tests for J705-correction-demo (demos/goal_correction.py)."""

from __future__ import annotations

import io
import json
import re
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import jax.numpy as jnp
import numpy as np
import pytest

from demos import goal_correction as gc
from experiments import goal_register
from jepa_play import recurrent


def _fake_goal_vec(goal: int) -> np.ndarray:
    vec = np.zeros((goal_register.GOAL_DIM,), dtype=np.float32)
    vec[0] = 1.0 if int(goal) == 0 else -1.0
    vec[1] = 0.5 if int(goal) == 0 else -0.5
    return vec


def _make_mock_world(
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        seed=seed,
        delay=delay,
        order=order,
        goal=goal,
        mode=mode,
        goal_vec=_fake_goal_vec(goal),
    )


def _mock_encode(obs: np.ndarray, previous_action: int | None, arm: str) -> np.ndarray:
    enc = np.zeros((64,), dtype=np.float32)
    enc[0] = 1.0
    enc[32:64] = obs[32:64]
    return enc


def _mock_step(
    bundle: Mapping[str, Any],
    obs: Any,
    state: Any,
    *,
    arm: str = "learned",
) -> recurrent.StepOutput:
    obs_arr = jnp.asarray(obs, dtype=jnp.float32)
    st_arr = jnp.asarray(state, dtype=jnp.float32)
    raw_goal = obs_arr[32:64]
    has_raw = jnp.sum(raw_goal**2) > 0
    prev_reg = st_arr[goal_register.COMPACT_STATE_SIZE :]
    next_reg = jnp.where(has_raw, raw_goal, prev_reg)
    visible = jnp.where(arm == "cut", has_raw.astype(jnp.float32), jnp.array(1.0, dtype=jnp.float32))
    next_state = jnp.concatenate(
        [st_arr[: goal_register.PRIOR_SIZE], visible[None], next_reg],
        axis=0,
    )
    logits = jnp.array([0.1, 2.0, 0.2, 0.3], dtype=jnp.float32)
    action = jnp.argmax(logits)
    margin = jnp.array(1.7, dtype=jnp.float32)
    return recurrent.StepOutput(
        state=next_state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=next_state,
    )


def _mock_run_episode(
    *,
    policy_name: str,
    arm: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    params: Mapping[str, Any],
    step_fn: Any,
    encode_fn: Any,
) -> Dict[str, Any]:
    state = jnp.asarray(params["h0"], dtype=jnp.float32)
    actions = []
    outcomes = []
    prev_act = None
    n_steps = 4
    goal_vec = _fake_goal_vec(goal)
    for t in range(n_steps):
        obs = np.zeros((64,), dtype=np.float32)
        obs[32:64] = goal_vec
        enc = encode_fn(obs, prev_act, arm)
        out = step_fn(params, enc, state)
        state = out.state
        act = int(np.asarray(out.action))
        actions.append(act)
        outcomes.append(1 if t == n_steps - 1 else 0)
        prev_act = act
    return {
        "policy": policy_name,
        "arm": arm,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        "outcomes": outcomes,
        "success": True,
        "unsupported_answer": (delay == 3 and goal == 1),
        "terminated_by": "STOP",
        "reads": 0,
        "scans": 1,
        "invalid": 0,
    }


def _mock_bundle() -> Dict[str, Any]:
    base = {"h0": np.zeros((goal_register.COMPACT_STATE_SIZE,), dtype=np.float32)}
    gate = np.zeros(goal_register.GATE_SHAPE, dtype=np.float32)
    return goal_register.augment(base, gate)


def test_clip_grid_and_tile_coverage() -> None:
    bundle = _mock_bundle()
    buf = io.StringIO()
    result = gc.run_correction_demo(
        bundle,
        step_fn=_mock_step,
        encode_fn=_mock_encode,
        make_world_fn=_make_mock_world,
        run_episode_fn=_mock_run_episode,
        stdout=buf,
    )

    assert result["total_clips"] == 48
    assert len(result["clips"]) == 48
    assert result["seed"] == 11
    assert result["order"] == 0
    assert result["delays"] == [1, 3]
    assert result["initial_goals"] == [0, 1]
    assert result["latent_dim"] == 103
    assert result["total_actions"] == 48 * 4
    assert result["total_tiles"] == 48 * 4

    seen_combos = set()
    for clip in result["clips"]:
        combo = (
            clip["delay"],
            clip["initial_goal"],
            clip["condition"],
            clip["control"],
        )
        seen_combos.add(combo)
        assert len(clip["steps"]) == len(clip["tiles"]) == 4
        for step_idx, tile in enumerate(clip["tiles"]):
            assert tile.query_id == clip["clip_index"]
            assert tile.segment_index == step_idx
            assert tile.rgb is not None
    assert len(seen_combos) == 48


def test_html_self_contained_metadata_and_no_private_paths() -> None:
    bundle = _mock_bundle()
    result = gc.run_correction_demo(
        bundle,
        step_fn=_mock_step,
        encode_fn=_mock_encode,
        make_world_fn=_make_mock_world,
        run_episode_fn=_mock_run_episode,
        stdout=io.StringIO(),
    )
    html_text = gc.render_html(result)

    assert "RECORDED REPLAY" in html_text
    assert "sticky-controls" in html_text
    assert 'type="range"' in html_text
    assert "Observed goal" in html_text
    assert "Retained goal" in html_text
    assert "UNSUPPORTED ANSWER" in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "/home/" not in html_text
    assert "/run/media/" not in html_text

    match = re.search(
        r'<script id="replay-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["total_clips"] == 48
    assert payload["replay"] is True
    assert payload["latent_dim"] == 103
    assert "gate" not in payload
    assert "h0" not in payload
    for clip in payload["clips"]:
        for step in clip["steps"]:
            assert "segment_latent" not in step
            assert "state" not in step
            assert step["tile_uri"].startswith("data:image/png;base64,")


def test_write_html_refuses_overwrite(tmp_path) -> None:
    out = tmp_path / "replay.html"
    gc.write_html(out, "<html></html>")
    with pytest.raises(FileExistsError):
        gc.write_html(out, "<html>again</html>")


def test_load_gate_validation(tmp_path) -> None:
    good = tmp_path / "gate.npz"
    np.savez(good, gate=np.zeros(goal_register.GATE_SHAPE, dtype=np.float32))
    arr = gc.load_gate(good)
    assert arr.shape == goal_register.GATE_SHAPE
    assert arr.dtype == np.float32

    bad = tmp_path / "bad_gate.npz"
    np.savez(bad, gate=np.zeros((10,), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        gc.load_gate(bad)


def test_cli_main_mocked(tmp_path, monkeypatch) -> None:
    gate_path = tmp_path / "gate.npz"
    out_path = tmp_path / "out.html"
    np.savez(gate_path, gate=np.zeros(goal_register.GATE_SHAPE, dtype=np.float32))

    fake_vb = SimpleNamespace(
        load_bundle=lambda *a, **kw: {
            "h0": np.zeros((goal_register.COMPACT_STATE_SIZE,), dtype=np.float32)
        }
    )
    fake_fe = SimpleNamespace(run_memory_episode=_mock_run_episode)
    fake_fb = SimpleNamespace(encode=_mock_encode)

    monkeypatch.setattr(gc, "_get_visible_bridge", lambda: fake_vb)
    monkeypatch.setattr(gc, "_get_feedback_eval", lambda: fake_fe)
    monkeypatch.setattr(gc, "_get_feedback_batch", lambda: fake_fb)
    monkeypatch.setattr(gc._get_memory_world(), "make_world", _make_mock_world)
    monkeypatch.setattr(goal_register, "step", _mock_step)

    rc = gc.main(
        [
            "--base", str(tmp_path),
            "--predictive", str(tmp_path),
            "--fit", str(tmp_path),
            "--compact", str(tmp_path),
            "--trained", str(tmp_path),
            "--register", str(gate_path),
            "--out", str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    content = out_path.read_text(encoding="utf-8")
    assert "RECORDED REPLAY" in content
    assert "48" in content
