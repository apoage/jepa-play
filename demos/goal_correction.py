"""J705-correction-demo: Interactive HTML replay for the J697 (#134) goal register gate.

Runs a deterministic 48-clip grid (seed 11, delays 1 & 3, initial goals 0 & 1,
order 0, four pulse/sustained/erased conditions, across learned/always/cut gate
controls) using ``visible_bridge.load_bundle``, ``goal_register.augment/step``,
``goal_pulse.make_episode_encoder``, ``feedback_eval.run_memory_episode``, and
``demos.flagship.action_label``.

Asynchronous latent tiles (103 floats) are rendered off the decision path via
``jepa_play.expression.ExpressionStream`` and ``LatentVisualRenderer``.

Attribution:
    The simulator supplies time and goals; the gate controls exposure of a
    hand-built memory register. Text labels are action templates and tiles
    render the recorded latent state. This HTML is a replay of a recorded run,
    not live fresh inference. No weights, private paths, or raw vectors are
    embedded.

CLI:
    python -m demos.goal_correction \\
        --base BASE --predictive PRED --fit FIT --compact COMPACT \\
        --trained TRAINED --register GATE.npz --out NEW.html
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

import jax
import numpy as np

from demos import flagship
from experiments import dual_memory, goal_pulse, goal_register
from experiments.checkpoint_panel import numeric_tree_digest
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, RenderedTile

POLICY_NAME: str = "rotated_2902"
ARM: str = "feedback"
MODE: str = "offline_complete"
SEED: int = 11
DELAYS: Tuple[int, ...] = (1, 3)
ORDER: int = 0
INITIAL_GOALS: Tuple[int, ...] = (0, 1)
CONTROLS: Tuple[str, ...] = ("learned", "always", "cut")
DUAL_CONTROLS: Tuple[str, ...] = ("dual", "cold", "hold")

CONDITIONS: Tuple[Tuple[str, str, str], ...] = (
    ("pulse_retain", "pulse", "retain"),
    ("pulse_revise", "pulse", "revise"),
    ("sustained_revise", "sustained", "revise"),
    ("erased_revise", "erased", "revise"),
)

CONDITION_LABELS: Dict[str, str] = {
    "pulse_retain": "Pulse confirmation",
    "pulse_revise": "Pulse replacement",
    "sustained_revise": "Sustained replacement",
    "erased_revise": "Erased replacement (stale goal)",
}

TOTAL_CLIPS: int = len(DELAYS) * len(INITIAL_GOALS) * len(CONDITIONS) * len(CONTROLS)

ATTRIBUTION_TEXT: str = (
    "The simulator supplies time and goals. The gate controls exposure of a hand-built "
    "memory register. Text shows action labels. Tiles render the recorded 103-float "
    "latent state. This artifact is a static replay of a recorded run (not fresh "
    "inference). No weights, raw vectors, or private paths are embedded."
)

DUAL_ATTRIBUTION_TEXT: str = (
    "The simulator supplies time, goals, graph, previews and access to evidence. An "
    "authored comparison switches to the learned register trajectory when two nonzero "
    "goal vectors differ by >1e-12 squared distance. Text shows action labels. Tiles "
    "render the recorded 175-float dual latent state. This artifact is a static replay "
    "of a recorded run (not fresh inference). No weights, raw vectors, or private paths "
    "are embedded."
)

DUAL_LIMITS_TEXT: str = (
    "Development examples only. The first test passed, but all three fits failed a fresh replication. In particular, hidden (erased) goal "
    "changes are unsafe (256 unsupported answers in 256 hidden replacements). Candidate "
    "for further testing only. There was no promotion."
)


def _dual_hold_step(
    bundle: Mapping[str, Any],
    obs: jax.Array,
    state: jax.Array,
) -> Any:
    """Advance dual state (width 175) with the authored latch output disabled."""
    import jax.numpy as jnp
    from jepa_play import recurrent

    obs_arr = jnp.asarray(obs, dtype=jnp.float32)
    st_arr = jnp.asarray(state, dtype=jnp.float32)
    is_scalar = obs_arr.ndim == 1
    obs_2d = obs_arr[None, :] if is_scalar else obs_arr
    st_2d = st_arr[None, :] if is_scalar else st_arr

    learned_end = dual_memory.COMPACT_STATE_SIZE + dual_memory.LEARNED_STATE_SIZE
    prev_main = st_2d[:, : dual_memory.COMPACT_STATE_SIZE]
    prev_learned = st_2d[:, dual_memory.COMPACT_STATE_SIZE : learned_end]
    prev_register = prev_learned[:, dual_memory.COMPACT_STATE_SIZE :]

    obs_prefix = obs_2d[:, : dual_memory.OBS_DIM]
    raw_goal = obs_2d[:, dual_memory.OBS_DIM : dual_memory.OBS_DIM + dual_memory.GOAL_DIM]
    obs_suffix = obs_2d[:, dual_memory.OBS_DIM + dual_memory.GOAL_DIM :]
    raw_present = jnp.sum(raw_goal**2, axis=-1, keepdims=True) > 0
    held_goal = jnp.where(raw_present, raw_goal, prev_register)
    main_obs = jnp.concatenate([obs_prefix, held_goal, obs_suffix], axis=-1)

    vb = _get_visible_bridge()
    main_out = vb.step(bundle, main_obs, prev_main, arm="zero")
    learned_out = goal_register.step(bundle, obs_2d, prev_learned, arm="learned")

    latch = jnp.zeros((st_2d.shape[0], dual_memory.LATCH_SIZE), dtype=jnp.float32)
    next_state_2d = jnp.concatenate([main_out.state, learned_out.state, latch], axis=-1)
    logits_2d = main_out.logits
    next_state = next_state_2d[0] if is_scalar else next_state_2d
    logits = logits_2d[0] if is_scalar else logits_2d
    action = jnp.argmax(logits, axis=-1)
    top2, _ = jax.lax.top_k(logits, 2)
    margin = top2[..., 0] - top2[..., 1]
    return recurrent.StepOutput(
        state=next_state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=jax.lax.stop_gradient(next_state),
    )


def _get_visible_bridge() -> Any:
    from experiments import visible_bridge

    return visible_bridge


def _get_feedback_eval() -> Any:
    from experiments import feedback_eval

    return feedback_eval


def _get_feedback_batch() -> Any:
    from experiments import feedback_batch

    return feedback_batch


def _get_memory_world() -> Any:
    from experiments import memory_world

    return memory_world


def load_gate(path: Path | str) -> np.ndarray:
    """Load the FP32 gate vector of shape (65,) from an ``.npz`` file."""
    gate_path = Path(path)
    with np.load(gate_path, allow_pickle=False) as data:
        if goal_register.GATE_KEY in data.files:
            arr = data[goal_register.GATE_KEY]
        elif len(data.files) == 1:
            arr = data[data.files[0]]
        else:
            raise ValueError(
                f"Expected key {goal_register.GATE_KEY!r} in {gate_path.name}, "
                f"found {data.files}"
            )
        gate = np.asarray(arr, dtype=np.float32)
    if gate.shape != goal_register.GATE_SHAPE:
        raise ValueError(
            f"Expected gate shape {goal_register.GATE_SHAPE}, got {gate.shape}"
        )
    return gate


def _classify_goal_vec(
    vec: np.ndarray,
    init_vec: np.ndarray,
    final_vec: np.ndarray,
    init_goal: int,
    final_goal: int,
) -> str:
    """Label a 32-dim goal vector as absent, initial, final, or other (no raw values)."""
    arr = np.asarray(vec, dtype=np.float32)
    if float(np.sum(arr * arr)) <= 0.0:
        return "none (zeroed)"
    if np.allclose(arr, final_vec, atol=1e-5):
        return f"goal {final_goal} (final)"
    if np.allclose(arr, init_vec, atol=1e-5):
        return f"goal {init_goal} (initial)"
    return "present (other)"


def run_correction_demo(
    bundle: Mapping[str, Any],
    *,
    policy_name: str = POLICY_NAME,
    arm: str = ARM,
    seed: int = SEED,
    delays: Sequence[int] = DELAYS,
    order: int = ORDER,
    initial_goals: Sequence[int] = INITIAL_GOALS,
    conditions: Sequence[Tuple[str, str, str]] = CONDITIONS,
    controls: Optional[Sequence[str]] = None,
    mode: str = MODE,
    dual: bool = False,
    step_fn: Optional[Callable[..., Any]] = None,
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    make_world_fn: Optional[Callable[..., Any]] = None,
    run_episode_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    render_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    stdout: Optional[TextIO] = None,
) -> Dict[str, Any]:
    """Run the deterministic 48-clip grid with asynchronous latent rendering."""
    latent_dim = dual_memory.TOTAL_STATE_SIZE if dual else goal_register.TOTAL_STATE_SIZE
    if controls is None:
        controls = DUAL_CONTROLS if dual else CONTROLS
    if step_fn is None:
        if dual:
            def _default_dual_step(p: Mapping[str, Any], obs: jax.Array, state: jax.Array, *, arm: str = "dual") -> Any:
                if arm == "hold":
                    return _dual_hold_step(p, obs, state)
                return dual_memory.step(p, obs, state, arm=arm)

            step_fn = _default_dual_step
        else:
            step_fn = goal_register.step
    if encode_fn is None:
        encode_fn = _get_feedback_batch().encode
    if make_world_fn is None:
        make_world_fn = _get_memory_world().make_world
    if run_episode_fn is None:
        run_episode_fn = _get_feedback_eval().run_memory_episode
    if render_fn is None:
        renderer = LatentVisualRenderer(
            latent_dim=latent_dim, size=16, seed=25
        )
        render_fn = renderer.render
    if stdout is None:
        stdout = sys.stdout

    clips: List[Dict[str, Any]] = []
    expected_keys: List[Tuple[int, int]] = []

    stream = ExpressionStream(render_fn, keep_tiles=True)
    try:
        with jax.default_matmul_precision("highest"):
            clip_idx = 0
            for delay in delays:
                delay_i = int(delay)
                for init_g in initial_goals:
                    init_g_i = int(init_g)
                    for cond_key, sched, rel in conditions:
                        final_g_i = init_g_i if rel == "retain" else (1 - init_g_i)
                        init_twin = make_world_fn(
                            seed=int(seed),
                            delay=delay_i,
                            order=int(order),
                            goal=init_g_i,
                            mode=str(mode),
                        )
                        final_twin = make_world_fn(
                            seed=int(seed),
                            delay=delay_i,
                            order=int(order),
                            goal=final_g_i,
                            mode=str(mode),
                        )
                        init_vec = np.array(
                            init_twin.goal_vec, dtype=np.float32, copy=True
                        )
                        final_vec = np.array(
                            final_twin.goal_vec, dtype=np.float32, copy=True
                        )

                        for control in controls:
                            base_pulse_enc = goal_pulse.make_episode_encoder(
                                sched, init_vec, base_encode=encode_fn
                            )
                            step_records: List[Dict[str, Any]] = []
                            pending_obs_label: List[str] = []

                            def _tracked_encode(
                                obs: np.ndarray,
                                previous_action: Optional[int],
                                ep_arm: str,
                                *,
                                _enc: Callable[..., np.ndarray] = base_pulse_enc,
                                _init_v: np.ndarray = init_vec,
                                _final_v: np.ndarray = final_vec,
                                _init_g: int = init_g_i,
                                _final_g: int = final_g_i,
                                _pending: List[str] = pending_obs_label,
                            ) -> np.ndarray:
                                encoded = np.array(
                                    _enc(obs, previous_action, ep_arm),
                                    dtype=np.float32,
                                    copy=True,
                                )
                                obs_goal = encoded[
                                    goal_pulse.GOAL_START : goal_pulse.GOAL_END
                                ]
                                _pending.append(
                                    _classify_goal_vec(
                                        obs_goal,
                                        _init_v,
                                        _final_v,
                                        _init_g,
                                        _final_g,
                                    )
                                )
                                return encoded

                            step_counter = [0]

                            def _wrapped_step(
                                p: Mapping[str, Any],
                                obs: jax.Array,
                                state: jax.Array,
                                *,
                                _clip_idx: int = clip_idx,
                                _control: str = control,
                                _counter: List[int] = step_counter,
                                _records: List[Dict[str, Any]] = step_records,
                                _pending: List[str] = pending_obs_label,
                                _init_v: np.ndarray = init_vec,
                                _final_v: np.ndarray = final_vec,
                                _init_g: int = init_g_i,
                                _final_g: int = final_g_i,
                            ) -> Any:
                                out = step_fn(p, obs, state, arm=_control)
                                step_idx = _counter[0]
                                _counter[0] += 1
                                latent = np.asarray(
                                    out.segment_latent, dtype=np.float32
                                )
                                if latent.shape != (latent_dim,):
                                    raise ValueError(
                                        f"Expected latent shape ({latent_dim},), "
                                        f"got {latent.shape}"
                                    )
                                act = int(np.asarray(out.action))
                                margin = float(np.asarray(out.margin))
                                stream.submit(_clip_idx, step_idx, latent)
                                expected_keys.append((_clip_idx, step_idx))

                                obs_goal_label = (
                                    _pending[-1] if _pending else "unknown"
                                )
                                if dual:
                                    learned_start = dual_memory.COMPACT_STATE_SIZE
                                    learned_end = learned_start + dual_memory.LEARNED_STATE_SIZE
                                    reg_vec = latent[
                                        learned_start + goal_register.COMPACT_STATE_SIZE : learned_end
                                    ]
                                    visible_val = float(
                                        latent[learned_start + goal_register.PRIOR_SIZE]
                                    )
                                    latch_val: Optional[float] = float(
                                        latent[dual_memory.TOTAL_STATE_SIZE - 1]
                                    )
                                else:
                                    reg_vec = latent[goal_register.COMPACT_STATE_SIZE :]
                                    visible_val = float(
                                        latent[goal_register.PRIOR_SIZE]
                                    )
                                    latch_val = None
                                retained_label = _classify_goal_vec(
                                    reg_vec,
                                    _init_v,
                                    _final_v,
                                    _init_g,
                                    _final_g,
                                )
                                step_rec: Dict[str, Any] = {
                                    "step": step_idx,
                                    "action": act,
                                    "action_label": flagship.action_label(act),
                                    "margin": round(margin, 4),
                                    "observed_goal": obs_goal_label,
                                    "retained_goal": retained_label,
                                    "visible": round(visible_val, 4),
                                }
                                if latch_val is not None:
                                    step_rec["latch"] = round(latch_val, 4)
                                _records.append(step_rec)
                                stdout.write(
                                    f"clip={_clip_idx} d={delay_i} g0={init_g_i} "
                                    f"cond={cond_key} ctrl={_control} "
                                    f"step={step_idx} action={flagship.action_label(act)}\n"
                                )
                                return out

                            row = run_episode_fn(
                                policy_name=policy_name,
                                arm=arm,
                                seed=int(seed),
                                delay=delay_i,
                                order=int(order),
                                goal=final_g_i,
                                mode=str(mode),
                                params=bundle,
                                step_fn=_wrapped_step,
                                encode_fn=_tracked_encode,
                            )

                            outcomes = [int(o) for o in row.get("outcomes", [])]
                            for i, rec in enumerate(step_records):
                                rec["outcome"] = outcomes[i] if i < len(outcomes) else None

                            clips.append(
                                {
                                    "clip_index": clip_idx,
                                    "delay": delay_i,
                                    "order": int(order),
                                    "initial_goal": init_g_i,
                                    "final_goal": final_g_i,
                                    "condition": cond_key,
                                    "condition_label": CONDITION_LABELS.get(
                                        cond_key, cond_key
                                    ),
                                    "schedule": sched,
                                    "relation": rel,
                                    "control": control,
                                    "success": bool(row.get("success", False)),
                                    "unsupported_answer": bool(
                                        row.get("unsupported_answer", False)
                                    ),
                                    "terminated_by": str(
                                        row.get("terminated_by", "UNKNOWN")
                                    ),
                                    "reads": int(row.get("reads", 0)),
                                    "scans": int(row.get("scans", 0)),
                                    "invalid": int(row.get("invalid", 0)),
                                    "steps": step_records,
                                    "tiles": [],
                                }
                            )
                            clip_idx += 1

        rendered: List[RenderedTile] = stream.drain()
    finally:
        stream.close()

    actual_keys = [(t.query_id, t.segment_index) for t in rendered]
    if actual_keys != expected_keys:
        raise RuntimeError(
            f"Tile order/coverage mismatch: expected {len(expected_keys)} keys, "
            f"got {len(actual_keys)} keys"
        )

    tiles_by_clip: Dict[int, List[RenderedTile]] = {
        c["clip_index"]: [] for c in clips
    }
    for tile in rendered:
        tiles_by_clip[tile.query_id].append(tile)
    for clip in clips:
        clip["tiles"] = tiles_by_clip[clip["clip_index"]]

    return {
        "experiment_id": "J726-dual-replay" if dual else "J705-correction-demo",
        "gate_id": dual_memory.EXPERIMENT_ID if dual else goal_register.EXPERIMENT_ID,
        "bundle_sha256": numeric_tree_digest(bundle),
        "policy_name": policy_name,
        "arm": arm,
        "mode": str(mode),
        "seed": int(seed),
        "order": int(order),
        "delays": [int(d) for d in delays],
        "initial_goals": [int(g) for g in initial_goals],
        "conditions": [k for k, _, _ in conditions],
        "controls": list(controls),
        "latent_dim": latent_dim,
        "dual": bool(dual),
        "replay": True,
        "clips": clips,
        "total_clips": len(clips),
        "total_actions": len(expected_keys),
        "total_tiles": len(rendered),
    }


def _serialize_for_html(result: Mapping[str, Any]) -> str:
    """Serialize replay data without raw vectors, weights, or private paths."""
    payload_clips: List[Dict[str, Any]] = []
    for clip in result["clips"]:
        tiles: List[RenderedTile] = clip["tiles"]
        serialized_steps: List[Dict[str, Any]] = []
        for step_rec, tile in zip(clip["steps"], tiles):
            src = flagship.rgb_to_data_uri(tile.rgb) if tile.rgb is not None else ""
            serialized_steps.append(
                {
                    **step_rec,
                    "tile_uri": src,
                    "tile_digest": tile.digest,
                }
            )
        payload_clips.append(
            {
                "clip_index": clip["clip_index"],
                "delay": clip["delay"],
                "order": clip["order"],
                "initial_goal": clip["initial_goal"],
                "final_goal": clip["final_goal"],
                "condition": clip["condition"],
                "condition_label": clip["condition_label"],
                "schedule": clip["schedule"],
                "relation": clip["relation"],
                "control": clip["control"],
                "success": clip["success"],
                "unsupported_answer": clip["unsupported_answer"],
                "terminated_by": clip["terminated_by"],
                "reads": clip["reads"],
                "scans": clip["scans"],
                "invalid": clip["invalid"],
                "steps": serialized_steps,
            }
        )

    payload = {
        "experiment_id": result["experiment_id"],
        "gate_id": result["gate_id"],
        "bundle_sha256": result["bundle_sha256"],
        "policy_name": result["policy_name"],
        "arm": result["arm"],
        "mode": result["mode"],
        "seed": result["seed"],
        "order": result["order"],
        "delays": result["delays"],
        "initial_goals": result["initial_goals"],
        "conditions": result["conditions"],
        "controls": result["controls"],
        "latent_dim": result["latent_dim"],
        "dual": bool(result.get("dual", False)),
        "replay": True,
        "total_clips": result["total_clips"],
        "total_actions": result["total_actions"],
        "total_tiles": result["total_tiles"],
        "clips": payload_clips,
    }
    return json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")


def render_html(result: Mapping[str, Any]) -> str:
    """Render a self-contained interactive HTML replay with no remote assets."""
    data_json = _serialize_for_html(result)
    is_dual = bool(result.get("dual", False))
    title = (
        "Dual Memory Goal Correction Replay (J726 / #140)"
        if is_dual
        else "Goal Correction Gate Replay (J705 / #134)"
    )
    limits_line = (
        DUAL_LIMITS_TEXT
        if is_dual
        else "Development examples only. This controller failed the combined retention and safety test in round 135."
    )
    if is_dual and result["mode"] != MODE:
        title = "Goal correction and memory replay · " + str(result["mode"])
        limits_line = ("Development replay. The controller missed the combined safety gate. "
                       "Hidden changes can produce unsupported answers. The simulator supplies the memory key.")
    attribution = DUAL_ATTRIBUTION_TEXT if is_dual else ATTRIBUTION_TEXT
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0f1419;
    --panel: #161b22;
    --panel-alt: #0d1117;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #9da7b3;
    --accent: #58a6ff;
    --ok-bg: #1f4d32;
    --ok-fg: #7ee787;
    --bad-bg: #5a2224;
    --bad-fg: #ff7b72;
    --warn-bg: #5a4214;
    --warn-fg: #f2cc60;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    margin: 0;
    line-height: 1.4;
  }}
  .sticky-controls {{
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(22, 27, 34, 0.96);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
  }}
  .ctrl-group {{ display: flex; align-items: center; gap: 6px; font-size: 0.85rem; }}
  .ctrl-group label {{ color: var(--muted); }}
  select, button {{
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 0.84rem;
    cursor: pointer;
  }}
  select:focus, button:focus, input[type="range"]:focus {{
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 20px; }}
  h1 {{ font-size: 1.35rem; margin: 0 0 6px 0; }}
  .sub {{ color: var(--muted); font-size: 0.88rem; margin: 0 0 12px 0; }}
  .banner {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 0.84rem;
    color: #c9d1d9;
    margin-bottom: 16px;
  }}
  .tag-replay {{
    display: inline-block;
    background: #1f3a5f;
    color: #79c0ff;
    font-weight: 700;
    font-size: 0.72rem;
    padding: 2px 7px;
    border-radius: 999px;
    margin-right: 6px;
    letter-spacing: 0.03em;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
  }}
  .head-row {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .badge {{
    font-size: 0.75rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .badge.ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
  .badge.no {{ background: var(--bad-bg); color: var(--bad-fg); }}
  .badge.warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
  .meta {{ color: var(--muted); font-size: 0.85rem; margin-bottom: 12px; }}
  .scrubber-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 14px;
  }}
  .scrubber-row input[type="range"] {{ flex: 1 1 220px; }}
  .inspector {{
    display: grid;
    grid-template-columns: 140px 1fr;
    gap: 16px;
    align-items: start;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    margin-bottom: 14px;
  }}
  .inspector img {{
    width: 128px;
    height: 128px;
    image-rendering: pixelated;
    border-radius: 6px;
    border: 1px solid var(--border);
    display: block;
  }}
  .kv-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 8px 14px;
    font-size: 0.86rem;
  }}
  .kv .k {{ color: var(--muted); font-size: 0.76rem; }}
  .kv .v {{ font-family: ui-monospace, monospace; font-weight: 600; }}
  .tile-strip {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .tile-card {{
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px;
    width: 86px;
    text-align: center;
    cursor: pointer;
  }}
  .tile-card.active {{ border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }}
  .tile-card img {{
    width: 56px;
    height: 56px;
    image-rendering: pixelated;
    border-radius: 3px;
    display: block;
    margin: 0 auto 3px auto;
  }}
  .tile-step {{ font-size: 0.68rem; color: var(--muted); }}
  .tile-act {{ font-size: 0.7rem; font-weight: 600; font-family: ui-monospace, monospace; }}
  .tile-dig {{ font-size: 0.6rem; color: #6e7681; font-family: ui-monospace, monospace; }}
  .kbd-hint {{ color: var(--muted); font-size: 0.78rem; margin-top: 8px; }}
</style>
</head>
<body>
<div class="sticky-controls" role="region" aria-label="Clip controls">
  <div class="ctrl-group">
    <label for="sel-delay">Delay</label>
    <select id="sel-delay"></select>
  </div>
  <div class="ctrl-group">
    <label for="sel-init">Initial goal</label>
    <select id="sel-init"></select>
  </div>
  <div class="ctrl-group">
    <label for="sel-cond">Condition</label>
    <select id="sel-cond"></select>
  </div>
  <div class="ctrl-group">
    <label for="sel-ctrl">Control</label>
    <select id="sel-ctrl"></select>
  </div>
  <div class="ctrl-group" style="margin-left:auto;">
    <button id="btn-prev-clip" type="button" title="Previous clip ([)">Prev clip</button>
    <span id="clip-counter" style="font-family:ui-monospace,monospace;">1 / {int(result["total_clips"])}</span>
    <button id="btn-next-clip" type="button" title="Next clip (])">Next clip</button>
  </div>
</div>

<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <p>{html.escape(limits_line)}</p>
  <details><summary>Frozen bundle SHA-256</summary><code>{html.escape(result["bundle_sha256"])}</code></details>
  <p class="sub">
    policy={html.escape(str(result["policy_name"]))} ·
    arm={html.escape(str(result["arm"]))} ·
    mode={html.escape(str(result["mode"]))} ·
    seed={int(result["seed"])} ·
    order={int(result["order"])} ·
    clips={int(result["total_clips"])} ·
    actions={int(result["total_actions"])} ·
    tiles={int(result["total_tiles"])} ·
    latent_dim={int(result["latent_dim"])}
  </p>
  <div class="banner">
    <span class="tag-replay">RECORDED REPLAY</span>
    {html.escape(attribution)}
  </div>

  <section class="card">
    <div class="head-row">
      <div id="clip-title" style="font-weight:700;font-size:1.05rem;"></div>
      <div id="clip-badges"></div>
    </div>
    <div id="clip-meta" class="meta"></div>

    <div class="scrubber-row">
      <button id="btn-prev-step" type="button" title="Previous step (Left Arrow)">&lt; Step</button>
      <button id="btn-play" type="button" title="Play / Pause (Space)">Play</button>
      <button id="btn-next-step" type="button" title="Next step (Right Arrow)">Step &gt;</button>
      <input id="step-scrubber" type="range" min="0" max="0" value="0" aria-label="Step timeline scrubber">
      <span id="step-counter" style="font-family:ui-monospace,monospace;font-size:0.84rem;">step 0 / 0</span>
    </div>

    <div class="inspector">
      <img id="insp-img" alt="Selected step latent tile" src="">
      <div class="kv-grid" id="insp-kv"></div>
    </div>

    <div class="tile-strip" id="tile-strip"></div>
    <div class="kbd-hint">Keyboard: Left/Right = step, Space = play/pause, [ / ] = previous/next clip.</div>
  </section>
</div>

<script id="replay-data" type="application/json">{data_json}</script>
<script>
(function() {{
  const DATA = JSON.parse(document.getElementById("replay-data").textContent);
  const selDelay = document.getElementById("sel-delay");
  const selInit = document.getElementById("sel-init");
  const selCond = document.getElementById("sel-cond");
  const selCtrl = document.getElementById("sel-ctrl");
  const clipCounter = document.getElementById("clip-counter");
  const clipTitle = document.getElementById("clip-title");
  const clipBadges = document.getElementById("clip-badges");
  const clipMeta = document.getElementById("clip-meta");
  const stepScrubber = document.getElementById("step-scrubber");
  const stepCounter = document.getElementById("step-counter");
  const inspImg = document.getElementById("insp-img");
  const inspKv = document.getElementById("insp-kv");
  const tileStrip = document.getElementById("tile-strip");
  const btnPlay = document.getElementById("btn-play");

  const condLabels = {{
    pulse_retain: "Pulse confirmation",
    pulse_revise: "Pulse replacement",
    sustained_revise: "Sustained replacement",
    erased_revise: "Erased replacement (stale goal)"
  }};

  DATA.delays.forEach(d => {{
    const opt = document.createElement("option");
    opt.value = String(d);
    opt.textContent = "delay " + d;
    selDelay.appendChild(opt);
  }});
  DATA.initial_goals.forEach(g => {{
    const opt = document.createElement("option");
    opt.value = String(g);
    opt.textContent = "initial " + g;
    selInit.appendChild(opt);
  }});
  DATA.conditions.forEach(c => {{
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = condLabels[c] || c;
    selCond.appendChild(opt);
  }});
  DATA.controls.forEach(c => {{
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    selCtrl.appendChild(opt);
  }});

  let clipIdx = 0;
  let stepIdx = 0;
  let timer = null;

  function stopPlay() {{
    if (timer !== null) {{
      clearInterval(timer);
      timer = null;
      btnPlay.textContent = "Play";
    }}
  }}

  function findClipIndex() {{
    const d = Number(selDelay.value);
    const g = Number(selInit.value);
    const c = selCond.value;
    const ctrl = selCtrl.value;
    const idx = DATA.clips.findIndex(
      x => x.delay === d && x.initial_goal === g && x.condition === c && x.control === ctrl
    );
    return idx >= 0 ? idx : 0;
  }}

  function renderStep() {{
    const clip = DATA.clips[clipIdx];
    const total = clip.steps.length;
    if (total === 0) {{
      stepCounter.textContent = "step 0 / 0";
      inspImg.src = "";
      inspKv.innerHTML = "";
      return;
    }}
    stepIdx = Math.max(0, Math.min(total - 1, stepIdx));
    const st = clip.steps[stepIdx];
    stepScrubber.max = String(total - 1);
    stepScrubber.value = String(stepIdx);
    stepCounter.textContent = "step " + stepIdx + " / " + (total - 1);
    inspImg.src = st.tile_uri || "";
    const fields = [
      ["Action", st.action_label + " (#" + st.action + ")"],
      ["Observed goal", st.observed_goal],
      ["Retained goal", st.retained_goal],
      ["Gate visible", String(st.visible)],
      ["Outcome", st.outcome === null ? "n/a" : String(st.outcome)],
      ["Margin", String(st.margin)],
      ["Tile digest", st.tile_digest]
    ];
    if (st.latch !== undefined) {{
      fields.push(["Latch (authored switch)", String(st.latch)]);
    }}
    inspKv.innerHTML = fields.map(
      ([k, v]) => '<div class="kv"><div class="k">' + k + '</div><div class="v">' + v + '</div></div>'
    ).join("");
    Array.from(tileStrip.children).forEach((el, i) => {{
      el.classList.toggle("active", i === stepIdx);
    }});
  }}

  function renderClip(resetStep) {{
    const clip = DATA.clips[clipIdx];
    selDelay.value = String(clip.delay);
    selInit.value = String(clip.initial_goal);
    selCond.value = clip.condition;
    selCtrl.value = clip.control;
    clipCounter.textContent = (clipIdx + 1) + " / " + DATA.total_clips;
    clipTitle.textContent = clip.condition_label + " · control=" + clip.control +
      " (delay=" + clip.delay + ", initial=" + clip.initial_goal + ", final=" + clip.final_goal + ")";

    let badges = '<span class="badge ' + (clip.success ? "ok" : "no") + '">' +
      (clip.success ? "SUCCESS" : "FAIL") + '</span>';
    if (clip.unsupported_answer) {{
      badges += ' <span class="badge warn">UNSUPPORTED ANSWER</span>';
    }}
    clipBadges.innerHTML = badges;
    clipMeta.textContent = "terminated=" + clip.terminated_by +
      " · reads=" + clip.reads + " · scans=" + clip.scans +
      " · invalid=" + clip.invalid + " · steps=" + clip.steps.length;

    tileStrip.innerHTML = "";
    clip.steps.forEach((st, i) => {{
      const card = document.createElement("div");
      card.className = "tile-card";
      card.innerHTML =
        (st.tile_uri ? '<img src="' + st.tile_uri + '" alt="step ' + i + '">' : "") +
        '<div class="tile-step">#' + i + '</div>' +
        '<div class="tile-act">' + st.action_label + '</div>' +
        '<div class="tile-dig">' + st.tile_digest + '</div>';
      card.addEventListener("click", () => {{
        stopPlay();
        stepIdx = i;
        renderStep();
      }});
      tileStrip.appendChild(card);
    }});
    if (resetStep) stepIdx = 0;
    renderStep();
  }}

  [selDelay, selInit, selCond, selCtrl].forEach(el => {{
    el.addEventListener("change", () => {{
      stopPlay();
      clipIdx = findClipIndex();
      renderClip(true);
    }});
  }});
  document.getElementById("btn-prev-clip").addEventListener("click", () => {{
    stopPlay();
    clipIdx = (clipIdx - 1 + DATA.total_clips) % DATA.total_clips;
    renderClip(true);
  }});
  document.getElementById("btn-next-clip").addEventListener("click", () => {{
    stopPlay();
    clipIdx = (clipIdx + 1) % DATA.total_clips;
    renderClip(true);
  }});
  document.getElementById("btn-prev-step").addEventListener("click", () => {{
    stopPlay();
    stepIdx -= 1;
    renderStep();
  }});
  document.getElementById("btn-next-step").addEventListener("click", () => {{
    stopPlay();
    stepIdx += 1;
    renderStep();
  }});
  stepScrubber.addEventListener("input", () => {{
    stopPlay();
    stepIdx = Number(stepScrubber.value);
    renderStep();
  }});
  btnPlay.addEventListener("click", () => {{
    if (timer !== null) {{
      stopPlay();
      return;
    }}
    btnPlay.textContent = "Pause";
    timer = setInterval(() => {{
      const total = DATA.clips[clipIdx].steps.length;
      if (stepIdx + 1 < total) {{
        stepIdx += 1;
        renderStep();
      }} else {{
        stopPlay();
      }}
    }}, 500);
  }});

  document.addEventListener("keydown", (ev) => {{
    if (ev.target && (ev.target.tagName === "SELECT" || ev.target.tagName === "INPUT")) return;
    if (ev.key === "ArrowLeft") {{ ev.preventDefault(); stopPlay(); stepIdx -= 1; renderStep(); }}
    else if (ev.key === "ArrowRight") {{ ev.preventDefault(); stopPlay(); stepIdx += 1; renderStep(); }}
    else if (ev.key === " ") {{ ev.preventDefault(); btnPlay.click(); }}
    else if (ev.key === "[") {{
      ev.preventDefault(); stopPlay();
      clipIdx = (clipIdx - 1 + DATA.total_clips) % DATA.total_clips;
      renderClip(true);
    }}
    else if (ev.key === "]") {{
      ev.preventDefault(); stopPlay();
      clipIdx = (clipIdx + 1) % DATA.total_clips;
      renderClip(true);
    }}
  }});

  renderClip(true);
}})();
</script>
</body>
</html>
"""


def write_html(out_path: Path | str, html_text: str) -> None:
    """Write ``html_text`` to a new file, refusing to overwrite existing files."""
    path = Path(out_path)
    if path.exists():
        raise FileExistsError(f"Output file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(html_text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m demos.goal_correction",
        description="J705 interactive HTML replay for the J697 (#134) goal register gate.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--register", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=_get_memory_world().MODES, default=MODE)
    parser.add_argument(
        "--dual",
        action="store_true",
        help="Replay J726 dual-memory controller (dual/cold/hold, 175-float state).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output file already exists: {args.out}")

    vb = _get_visible_bridge()
    base_bundle = vb.load_bundle(
        args.base, args.predictive, args.fit, args.compact, args.trained, POLICY_NAME
    )
    gate = load_gate(args.register)
    if args.dual:
        bundle = dual_memory.augment(base_bundle, gate)
        result = run_correction_demo(bundle, dual=True, mode=args.mode)
    else:
        bundle = goal_register.augment(base_bundle, gate)
        result = run_correction_demo(bundle, mode=args.mode)
    html_text = render_html(result)
    write_html(args.out, html_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
