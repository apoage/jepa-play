"""Tests for J726-dual-replay (--dual mode in demos/goal_correction.py)."""

from __future__ import annotations

import io
import json
import re
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import jax.numpy as jnp
import numpy as np

from demos import goal_correction as gc
from experiments import dual_memory, goal_register
from jepa_play import recurrent


def _fake_goal_vec(goal: int) -> np.ndarray:
    vec = np.zeros((dual_memory.GOAL_DIM,), dtype=np.float32)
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


def _mock_dual_step(
    bundle: Mapping[str, Any],
    obs: Any,
    state: Any,
    *,
    arm: str = "dual",
) -> recurrent.StepOutput:
    obs_arr = jnp.asarray(obs, dtype=jnp.float32)
    st_arr = jnp.asarray(state, dtype=jnp.float32)
    raw_goal = obs_arr[32:64]
    has_raw = jnp.sum(raw_goal**2) > 0

    learned_start = dual_memory.COMPACT_STATE_SIZE
    learned_end = learned_start + dual_memory.LEARNED_STATE_SIZE
    prev_main = st_arr[:learned_start]
    prev_learned = st_arr[learned_start:learned_end]
    prev_reg = prev_learned[dual_memory.COMPACT_STATE_SIZE :]
    next_reg = jnp.where(has_raw, raw_goal, prev_reg)

    visible = jnp.array(1.0, dtype=jnp.float32)
    next_learned = jnp.concatenate(
        [prev_learned[: goal_register.PRIOR_SIZE], visible[None], next_reg],
        axis=0,
    )
    latch_val = 0.0 if arm == "hold" else 1.0
    latch = jnp.array([latch_val], dtype=jnp.float32)
    next_state = jnp.concatenate([prev_main, next_learned, latch], axis=0)

    logits = jnp.array([0.1, 2.0, 0.2, 0.3], dtype=jnp.float32)
    if arm == "hold":
        logits = jnp.array([2.0, 0.1, 0.2, 0.3], dtype=jnp.float32)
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


def _mock_dual_bundle() -> Dict[str, Any]:
    base = {"h0": np.zeros((dual_memory.COMPACT_STATE_SIZE,), dtype=np.float32)}
    gate = np.zeros(goal_register.GATE_SHAPE, dtype=np.float32)
    return dual_memory.augment(base, gate)


def test_dual_clip_grid_and_tile_coverage() -> None:
    bundle = _mock_dual_bundle()
    result = gc.run_correction_demo(
        bundle,
        dual=True,
        step_fn=_mock_dual_step,
        encode_fn=_mock_encode,
        make_world_fn=_make_mock_world,
        run_episode_fn=_mock_run_episode,
        stdout=io.StringIO(),
    )

    assert result["experiment_id"] == "J726-dual-replay"
    assert result["gate_id"] == dual_memory.EXPERIMENT_ID
    assert result["dual"] is True
    assert result["total_clips"] == 48
    assert result["controls"] == ["dual", "cold", "hold"]
    assert result["seed"] == 11
    assert result["order"] == 0
    assert result["delays"] == [1, 3]
    assert result["initial_goals"] == [0, 1]
    assert result["latent_dim"] == 175
    assert result["total_actions"] == 48 * 4
    assert result["total_tiles"] == 48 * 4

    seen_combos = set()
    for clip in result["clips"]:
        seen_combos.add(
            (clip["delay"], clip["initial_goal"], clip["condition"], clip["control"])
        )
        assert len(clip["steps"]) == len(clip["tiles"]) == 4
        expected_latch = 0.0 if clip["control"] == "hold" else 1.0
        for step_idx, (st, tile) in enumerate(zip(clip["steps"], clip["tiles"])):
            assert st["latch"] == expected_latch
            assert tile.query_id == clip["clip_index"]
            assert tile.segment_index == step_idx
            assert tile.rgb is not None
    assert len(seen_combos) == 48


def test_dual_html_limits_metadata_and_no_private_paths() -> None:
    bundle = _mock_dual_bundle()
    result = gc.run_correction_demo(
        bundle,
        dual=True,
        step_fn=_mock_dual_step,
        encode_fn=_mock_encode,
        make_world_fn=_make_mock_world,
        run_episode_fn=_mock_run_episode,
        stdout=io.StringIO(),
    )
    html_text = gc.render_html(result)

    assert "RECORDED REPLAY" in html_text
    assert "Dual Memory Goal Correction Replay" in html_text
    assert "Development examples only." in html_text
    assert "hidden (erased) goal changes are unsafe" in html_text
    assert "no promotion" in html_text
    assert "Frozen bundle SHA-256" in html_text
    assert "Latch (authored switch)" in html_text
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
    assert payload["dual"] is True
    assert payload["latent_dim"] == 175
    assert payload["total_clips"] == 48
    assert "gate" not in payload
    assert "h0" not in payload
    for clip in payload["clips"]:
        for step in clip["steps"]:
            assert "latch" in step
            assert "segment_latent" not in step
            assert "state" not in step
            assert step["tile_uri"].startswith("data:image/png;base64,")


def test_dual_hold_step_disables_latch_output(monkeypatch) -> None:
    main_logits = jnp.array([3.0, 0.1, 0.2, 0.3], dtype=jnp.float32)
    learned_logits = jnp.array([0.1, 5.0, 0.2, 0.3], dtype=jnp.float32)

    def fake_vb_step(bundle, obs, state, *, arm="zero"):
        logits_b = jnp.broadcast_to(main_logits[None, :], (state.shape[0], main_logits.shape[0]))
        return recurrent.StepOutput(
            state=state + 1.0,
            logits=logits_b,
            action=jnp.argmax(logits_b, axis=-1),
            margin=jnp.full((state.shape[0],), 2.7, dtype=jnp.float32),
            segment_latent=state + 1.0,
        )

    def fake_gr_step(bundle, obs, state, *, arm="learned"):
        logits_b = jnp.broadcast_to(learned_logits[None, :], (state.shape[0], learned_logits.shape[0]))
        return recurrent.StepOutput(
            state=state + 2.0,
            logits=logits_b,
            action=jnp.argmax(logits_b, axis=-1),
            margin=jnp.full((state.shape[0],), 4.7, dtype=jnp.float32),
            segment_latent=state + 2.0,
        )

    monkeypatch.setattr(gc, "_get_visible_bridge", lambda: SimpleNamespace(step=fake_vb_step))
    monkeypatch.setattr(goal_register, "step", fake_gr_step)

    bundle = _mock_dual_bundle()
    obs = jnp.zeros((64,), dtype=jnp.float32)
    state = jnp.zeros((dual_memory.TOTAL_STATE_SIZE,), dtype=jnp.float32)
    out = gc._dual_hold_step(bundle, obs, state)

    assert out.state.shape == (dual_memory.TOTAL_STATE_SIZE,)
    assert float(out.state[-1]) == 0.0
    assert int(out.action) == 0
    assert np.allclose(np.asarray(out.logits), np.asarray(main_logits))


def test_cli_dual_mocked(tmp_path, monkeypatch) -> None:
    gate_path = tmp_path / "gate.npz"
    out_path = tmp_path / "dual.html"
    np.savez(gate_path, gate=np.zeros(goal_register.GATE_SHAPE, dtype=np.float32))

    fake_vb = SimpleNamespace(
        load_bundle=lambda *a, **kw: {
            "h0": np.zeros((dual_memory.COMPACT_STATE_SIZE,), dtype=np.float32)
        }
    )
    fake_fe = SimpleNamespace(run_memory_episode=_mock_run_episode)
    fake_fb = SimpleNamespace(encode=_mock_encode)

    monkeypatch.setattr(gc, "_get_visible_bridge", lambda: fake_vb)
    monkeypatch.setattr(gc, "_get_feedback_eval", lambda: fake_fe)
    monkeypatch.setattr(gc, "_get_feedback_batch", lambda: fake_fb)
    monkeypatch.setattr(gc._get_memory_world(), "make_world", _make_mock_world)
    monkeypatch.setattr(dual_memory, "step", _mock_dual_step)
    monkeypatch.setattr(gc, "_dual_hold_step", lambda p, obs, st: _mock_dual_step(p, obs, st, arm="hold"))

    rc = gc.main(
        [
            "--base", str(tmp_path),
            "--predictive", str(tmp_path),
            "--fit", str(tmp_path),
            "--compact", str(tmp_path),
            "--trained", str(tmp_path),
            "--register", str(gate_path),
            "--out", str(out_path),
            "--dual",
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    content = out_path.read_text(encoding="utf-8")
    assert "Dual Memory Goal Correction Replay" in content
    assert "RECORDED REPLAY" in content


def test_action_text_continues_while_first_tile_waits():
    from threading import Event

    last_action = Event()

    class ActionLog(io.StringIO):
        def write(self, text):
            length = super().write(text)
            if "step=3 action=" in text:
                last_action.set()
            return length

    def render(_latent):
        assert last_action.wait(timeout=10), "rendering blocked the remaining action text"
        return np.zeros((16, 16, 3), dtype=np.uint8)

    log = ActionLog()
    result = gc.run_correction_demo(
        _mock_dual_bundle(), dual=True, mode="clean", delays=(1,), initial_goals=(0,),
        conditions=(("pulse_revise", "pulse", "revise"),), controls=("dual",),
        step_fn=_mock_dual_step, encode_fn=_mock_encode, make_world_fn=_make_mock_world,
        run_episode_fn=_mock_run_episode, render_fn=render, stdout=log,
    )
    assert result["total_tiles"] == result["total_actions"] == 4
    assert log.getvalue().count("action=") == 4
