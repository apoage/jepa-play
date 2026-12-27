"""J627-joint-stream: Async latent visual stream sample for frozen #116 joint policy.

Runs the seven memory_world.MODES sample grid at the first test seed
(seed=625000, delay=1, order=0, goal=0, rotated_2902, normal arm, late goal)
for either the ``live`` (J611) or ``visibility`` (J621) family using lazy
imports of ``experiments.joint_goal_memory.load_policy`` and
``experiments.joint_goal_memory.make_step``.

Each executed step submits a detached full state vector (144-d for ``live`` or
145-d for ``visibility``) to ``jepa_play.expression.ExpressionStream`` before
writing the action label to stdout. After all episodes complete, the stream is
drained and ``sample.json`` and a self-contained ``sample.html`` (with inline
PNG tiles via ``demos.flagship.rgb_to_data_uri``) are written to ``--out``.

Attribution:
    Supplied late goal schedule and memory lookup. No Python action gating,
    no teacher. Operation labels are templates and tiles are supplied
    visualizations. No model parameters are written to outputs. No language
    claim is made.

CLI:
    python -m demos.joint_goal_stream \\
        --base DIR --predictive DIR --fit DIR --family {live,visibility} --out NEW_DIR
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, TextIO, Tuple

import jax
import numpy as np

from demos.flagship import rgb_to_data_uri
from experiments import feedback_eval, late_live
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    RETURN,
    SAVE,
)
from experiments.memory_world import MODES
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, RenderedTile
from jepa_play.read_action import READ

EXPERIMENT_ID: str = "J627-joint-stream"
FAMILIES: Tuple[str, ...] = ("live", "visibility")
DEFAULT_FAMILY: str = "live"
DEFAULT_SEED: int = 625000
DEFAULT_DELAY: int = 1
DEFAULT_ORDER: int = 0
DEFAULT_GOAL: int = 0
DEFAULT_POLICY: str = "rotated_2902"
DEFAULT_ARM: str = "normal"
EVAL_ARM: str = "feedback"
DEFAULT_TILE_SIZE: int = 16

ACTION_LABELS: Dict[int, str] = {
    SAVE: "SAVE",
    INSPECT_0: "INSPECT_0",
    INSPECT_1: "INSPECT_1",
    RETURN: "RETURN",
    ANSWER: "ANSWER",
    ABSTAIN: "ABSTAIN",
    READ: "READ",
}

ATTRIBUTION_TEXT: str = (
    "Supplied late goal schedule and memory lookup. No Python action gating, "
    "no teacher. Action labels are templates and tiles are supplied latent "
    "state visualizations. No model parameters in outputs. No language claim."
)


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def _lazy_load_policy(
    base: Path,
    predictive: Path,
    fit: Path,
    family: str,
    name: str,
) -> Mapping[str, Any]:
    from experiments import joint_goal_memory

    return joint_goal_memory.load_policy(base, predictive, fit, family, name)


def _lazy_make_step(family: str, arm: str) -> Callable[..., Any]:
    from experiments import joint_goal_memory

    return joint_goal_memory.make_step(family, arm)


def render_html(
    payload: Mapping[str, Any],
    tiles: Sequence[RenderedTile],
) -> str:
    """Build a self-contained HTML summary with inline PNG tiles."""
    tile_map: Dict[Tuple[int, int], RenderedTile] = {
        (int(t.query_id), int(t.segment_index)): t for t in tiles
    }
    actions_by_query: Dict[int, list[Dict[str, Any]]] = {}
    for entry in payload["ordered_actions"]:
        actions_by_query.setdefault(int(entry["query_id"]), []).append(dict(entry))

    sections: list[str] = []
    for query_id, episode in enumerate(payload["episodes"]):
        mode = html.escape(str(episode["mode"]))
        success = "PASS" if episode["success"] else "FAIL"
        reason = html.escape(str(episode.get("error_reason") or ""))
        header = (
            f"<h2>{query_id}: {mode} "
            f"<span class='status'>{success}</span></h2>"
            f"<p class='meta'>reads={episode['reads']} scans={episode['scans']} "
            f"invalid={episode['invalid']} at_goal={episode['at_goal']} "
            f"terminated_by={html.escape(str(episode['terminated_by']))}"
            + (f" error={reason}" if reason else "")
            + "</p>"
        )
        strip_items: list[str] = []
        for entry in actions_by_query.get(query_id, []):
            seg_idx = int(entry["segment_index"])
            label = html.escape(str(entry["label"]))
            tile = tile_map.get((query_id, seg_idx))
            if tile is not None and tile.rgb is not None:
                uri = rgb_to_data_uri(tile.rgb)
                digest_short = html.escape(str(tile.digest)[:10])
                img_html = (
                    f"<img src='{uri}' alt='{mode}[{seg_idx}] {label}' "
                    f"title='digest={html.escape(str(tile.digest))}' />"
                    f"<span class='digest'>{digest_short}</span>"
                )
            else:
                img_html = "<span class='digest'>no-tile</span>"
            strip_items.append(
                f"<div class='step'>"
                f"{img_html}"
                f"<span class='label'>{seg_idx}: {label}</span>"
                f"</div>"
            )
        sections.append(f"<section>{header}<div class='strip'>{''.join(strip_items)}</div></section>")

    cov = payload["coverage"]
    title = html.escape(
        f"{EXPERIMENT_ID} ({payload['family']} / {payload['arm']}) - {payload['policy']}"
    )
    meta_line = html.escape(
        f"family={payload['family']} arm={payload['arm']} policy={payload['policy']} "
        f"seed={payload['seed']} delay={payload['delay']} order={payload['order']} "
        f"goal={payload['goal']} state_dim={payload['state_dim']} "
        f"coverage={cov['rendered']}/{cov['expected']} complete={cov['complete']}"
    )
    return (
        "<!doctype html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        "<meta charset='utf-8' />\n"
        f"<title>{title}</title>\n"
        "<style>\n"
        "body{font-family:monospace;background:#111;color:#eee;margin:20px;line-height:1.4;}\n"
        "h1{font-size:1.2rem;margin:0 0 6px 0;}\n"
        "h2{font-size:1rem;margin:18px 0 4px 0;}\n"
        ".attr,.meta{color:#aaa;font-size:0.85rem;margin:4px 0;}\n"
        ".strip{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;}\n"
        ".step{display:flex;flex-direction:column;align-items:center;border:1px solid #333;padding:4px;background:#1b1b1b;}\n"
        ".step img{width:48px;height:48px;image-rendering:pixelated;display:block;}\n"
        ".label{font-size:0.75rem;margin-top:3px;}\n"
        ".digest{font-size:0.65rem;color:#888;}\n"
        ".status{font-size:0.85rem;color:#9fd89f;margin-left:8px;}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        f"<h1>{title}</h1>\n"
        f"<p class='meta'>{meta_line}</p>\n"
        f"<p class='attr'>{html.escape(ATTRIBUTION_TEXT)}</p>\n"
        + "\n".join(sections)
        + "\n</body>\n</html>\n"
    )


def run_sample(
    bundle: Mapping[str, Any],
    *,
    out_dir: Path | str,
    family: str = DEFAULT_FAMILY,
    policy_name: str = DEFAULT_POLICY,
    arm: str = DEFAULT_ARM,
    seed: int = DEFAULT_SEED,
    delay: int = DEFAULT_DELAY,
    order: int = DEFAULT_ORDER,
    goal: int = DEFAULT_GOAL,
    modes: Sequence[str] = MODES,
    step_fn: Callable[[Mapping[str, Any], jax.Array, jax.Array], Any],
    base_encode: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    render_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    tile_size: int = DEFAULT_TILE_SIZE,
    write_html: bool = True,
    stdout: Optional[TextIO] = None,
) -> Dict[str, Any]:
    """Run the joint-goal memory sample grid with async ExpressionStream."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")

    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    if stdout is None:
        stdout = sys.stdout

    h0 = np.asarray(bundle["h0"], dtype=np.float32).reshape(-1)
    state_dim = int(h0.shape[0])
    if render_fn is None:
        renderer = LatentVisualRenderer(latent_dim=state_dim, size=tile_size, seed=627)
        render_fn = renderer.render

    episodes: list[Dict[str, Any]] = []
    ordered_actions: list[Dict[str, Any]] = []

    with jax.default_matmul_precision("highest"):
        with ExpressionStream(render_fn, keep_tiles=bool(write_html)) as stream:
            for query_id, mode in enumerate(modes):
                if base_encode is None:
                    encode_fn = late_live.make_episode_encoder("late", int(delay))
                else:
                    encode_fn = late_live.make_episode_encoder(
                        "late", int(delay), base_encode=base_encode
                    )
                segment_index = 0

                def wrapped_step(
                    params: Mapping[str, Any],
                    obs: jax.Array,
                    state: jax.Array,
                    *,
                    _qid: int = query_id,
                    _mode: str = str(mode),
                ) -> Any:
                    nonlocal segment_index
                    out = step_fn(params, obs, state)
                    action = int(np.asarray(out.action))
                    label = ACTION_LABELS.get(action, f"ACTION_{action}")
                    detached_state = np.array(
                        np.asarray(out.state, dtype=np.float32).reshape(-1),
                        dtype=np.float32,
                        copy=True,
                    )
                    stream.submit(_qid, segment_index, detached_state)
                    stdout.write(f"{_mode}[{segment_index}]: {label}\n")
                    stdout.flush()
                    ordered_actions.append(
                        {
                            "query_id": int(_qid),
                            "segment_index": int(segment_index),
                            "mode": _mode,
                            "action": int(action),
                            "label": label,
                        }
                    )
                    segment_index += 1
                    return out

                record = feedback_eval.run_memory_episode(
                    policy_name=str(policy_name),
                    arm=EVAL_ARM,
                    seed=int(seed),
                    delay=int(delay),
                    order=int(order),
                    goal=int(goal),
                    mode=str(mode),
                    params=bundle,
                    step_fn=wrapped_step,
                    encode_fn=encode_fn,
                )
                episodes.append(record)

            tiles = stream.drain()

    ordered_tiles = [
        {
            "query_id": int(tile.query_id),
            "segment_index": int(tile.segment_index),
            "digest": str(tile.digest),
        }
        for tile in tiles
    ]
    expected_keys = [
        (entry["query_id"], entry["segment_index"]) for entry in ordered_actions
    ]
    rendered_keys = [
        (tile["query_id"], tile["segment_index"]) for tile in ordered_tiles
    ]
    exact_order_match = expected_keys == rendered_keys

    coverage = {
        "expected": len(expected_keys),
        "rendered": len(rendered_keys),
        "exact_order_match": bool(exact_order_match),
        "complete": bool(len(expected_keys) == len(rendered_keys) and exact_order_match),
    }

    payload: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "family": str(family),
        "arm": str(arm),
        "policy": str(policy_name),
        "seed": int(seed),
        "delay": int(delay),
        "order": int(order),
        "goal": int(goal),
        "state_dim": state_dim,
        "modes": [str(m) for m in modes],
        "attribution": ATTRIBUTION_TEXT,
        "episodes": episodes,
        "ordered_actions": ordered_actions,
        "ordered_tiles": ordered_tiles,
        "all_actions_covered": set(range(7)).issubset(
            {entry["action"] for entry in ordered_actions}
        ),
        "coverage": coverage,
    }

    sample_path = out_path / "sample.json"
    with sample_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    if write_html:
        html_path = out_path / "sample.html"
        html_text = render_html(payload, tiles)
        with html_path.open("x", encoding="utf-8") as handle:
            handle.write(html_text)

    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m demos.joint_goal_stream",
        description=f"{EXPERIMENT_ID} sample stream runner.",
    )
    parser.add_argument("--base", type=Path, required=True, help="Base policy directory.")
    parser.add_argument(
        "--predictive", type=Path, required=True, help="Predictive model directory."
    )
    parser.add_argument("--fit", type=Path, required=True, help="Fit directory.")
    parser.add_argument(
        "--family",
        choices=FAMILIES,
        required=True,
        help="Policy family: live (J611) or visibility (J621).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for sample.json and sample.html.",
    )
    parser.add_argument("--policy", type=str, default=DEFAULT_POLICY)
    parser.add_argument("--arm", type=str, default=DEFAULT_ARM)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--delay", type=int, default=DEFAULT_DELAY)
    parser.add_argument("--order", type=int, default=DEFAULT_ORDER)
    parser.add_argument("--goal", type=int, default=DEFAULT_GOAL)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)

    bundle = _lazy_load_policy(args.base, args.predictive, args.fit, args.family, args.policy)
    step_fn = _lazy_make_step(args.family, args.arm)
    payload = run_sample(
        bundle,
        out_dir=args.out,
        family=args.family,
        policy_name=args.policy,
        arm=args.arm,
        seed=args.seed,
        delay=args.delay,
        order=args.order,
        goal=args.goal,
        step_fn=step_fn,
        tile_size=args.tile_size,
    )
    cov = payload["coverage"]
    print(
        f"wrote sample.json and sample.html ({len(payload['episodes'])} episodes, "
        f"{cov['rendered']}/{cov['expected']} tiles, complete={cov['complete']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
