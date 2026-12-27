"""J602-flagship-demo: Reference release example for Knot-GRC-16K.

Runs a single verified checkpoint (J464 seed 2902 supervised action policy)
across six evidence modes with asynchronous latent state tile rendering via
``jepa_play.expression.ExpressionStream``.

Attribution:
    Supervised J464 seed 2902 action policy. The environment supplies
    observations, bookmark, feedback, and external replies. Operation labels
    are templates and tiles are supplied visualizations. No language or JEPA
    claim is made.

CLI:
    python -m demos.flagship --checkpoint PATH --out NEW.html
"""

from __future__ import annotations

import argparse
import base64
from functools import partial
import hashlib
import html
import io
from pathlib import Path
import struct
import sys
from typing import Any, Callable, Dict, Mapping, Sequence, TextIO, Tuple
import zlib

import jax
import jax.numpy as jnp
import numpy as np

from experiments import answer_skip, feedback_batch, feedback_eval
from jepa_play import read_action, recurrent
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, RenderedTile

EXPECTED_SHA256: str = (
    "9b85e43778ab1a5cbd2dda1e1152f6d6009dc59917058f23e23ca55f751fba21"
)
POLICY_NAME: str = "rotated_2902"
ARM: str = "feedback"
SEED: int = 465000
DELAY: int = 1
ORDER: int = 0
GOAL: int = 0
MODES: Tuple[str, ...] = (
    "offline_complete",
    "online_complete",
    "offline_gap",
    "clean",
    "absent",
    "conflict",
)

ACTION_LABELS: Dict[int, str] = {
    0: "INSPECT_0",
    1: "INSPECT_1",
    2: "NEXT",
    3: "PREV",
    4: "ANSWER",
    5: "ABSTAIN",
    6: "READ",
}

ATTRIBUTION_TEXT: str = (
    "Supervised J464 seed 2902 action policy (Knot-GRC-16K checkpoint). "
    "Environment supplies observations, bookmark, feedback, and external replies. "
    "Operation labels are templates and tiles are supplied visualizations. "
    "No language or JEPA claim."
)


def action_label(action: int) -> str:
    """Return the template label for an integer action id."""
    return ACTION_LABELS.get(int(action), f"ACTION_{int(action)}")


def verify_sha256(path: Path, expected: str = EXPECTED_SHA256) -> str:
    """Compute SHA-256 of ``path`` and verify it matches ``expected``."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if digest != expected:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {path}: got {digest}, expected {expected}"
        )
    return digest


def load_checkpoint(
    path: Path,
    *,
    expected_sha256: str = EXPECTED_SHA256,
) -> Dict[str, jax.Array]:
    """Verify SHA-256 before loading with ``allow_pickle=False`` and validate params."""
    ckpt_path = Path(path)
    verify_sha256(ckpt_path, expected=expected_sha256)
    with np.load(ckpt_path, allow_pickle=False) as data:
        params: Dict[str, jax.Array] = {
            key: jnp.asarray(data[key], dtype=jnp.float32) for key in data.files
        }
    read_action.validate_params(params)
    answer_skip.validate_alignment(params)
    return params


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def rgb_to_data_uri(rgb: np.ndarray) -> str:
    """Encode an ``(H, W, 3)`` uint8 RGB array as an inline PNG data URI."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB shape (H, W, 3), got {arr.shape}")
    height, width, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=6))
        + _png_chunk(b"IEND", b"")
    )
    b64 = base64.b64encode(png).decode("ascii")
    return f"data:image/png;base64,{b64}"


def run_demo(
    params: Mapping[str, jax.Array],
    *,
    policy_name: str = POLICY_NAME,
    arm: str = ARM,
    seed: int = SEED,
    delay: int = DELAY,
    order: int = ORDER,
    goal: int = GOAL,
    modes: Sequence[str] = MODES,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any] | None = None,
    encode_fn: Callable[[np.ndarray, int | None, str], np.ndarray] | None = None,
    render_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    stdout: TextIO | None = None,
) -> Dict[str, Any]:
    """Run the six evidence modes with asynchronous latent tile rendering.

    Wraps ``step_fn`` to capture each step's ``segment_latent`` and submit it
    with unique ``(episode_index, step_index)`` identity to
    ``ExpressionStream``, streaming template text labels to ``stdout`` before
    draining the renderer.
    """
    if step_fn is None:
        step_fn = jax.jit(partial(answer_skip.step, variant="aligned"))
    if encode_fn is None:
        encode_fn = feedback_batch.encode
    if render_fn is None:
        renderer = LatentVisualRenderer(latent_dim=recurrent.STATE_DIM, size=16, seed=25)
        render_fn = renderer.render
    if stdout is None:
        stdout = sys.stdout

    episodes: list[Dict[str, Any]] = []
    expected_keys: list[Tuple[int, int]] = []

    stream = ExpressionStream(render_fn, keep_tiles=True)
    try:
        with jax.default_matmul_precision("highest"):
            for ep_idx, mode in enumerate(modes):
                step_counter = [0]

                def _wrapped_step(
                    p: Mapping[str, jax.Array],
                    obs: jax.Array,
                    state: jax.Array,
                    *,
                    _ep_idx: int = ep_idx,
                    _mode: str = mode,
                    _counter: list[int] = step_counter,
                ) -> Any:
                    out = step_fn(p, obs, state)
                    step_idx = _counter[0]
                    _counter[0] += 1
                    latent = np.asarray(out.segment_latent, dtype=np.float32)
                    act = int(np.asarray(out.action))
                    stream.submit(_ep_idx, step_idx, latent)
                    expected_keys.append((_ep_idx, step_idx))
                    stdout.write(
                        f"ep={_ep_idx} mode={_mode} step={step_idx} action={action_label(act)}\n"
                    )
                    stdout.flush()
                    return out

                row = feedback_eval.run_memory_episode(
                    policy_name=policy_name,
                    arm=arm,
                    seed=int(seed),
                    delay=int(delay),
                    order=int(order),
                    goal=int(goal),
                    mode=str(mode),
                    params=params,
                    step_fn=_wrapped_step,
                    encode_fn=encode_fn,
                )
                episodes.append(
                    {
                        "episode_index": ep_idx,
                        "mode": str(mode),
                        "row": row,
                        "tiles": [],
                    }
                )

        rendered: list[RenderedTile] = stream.drain()
    finally:
        stream.close()

    actual_keys = [(t.query_id, t.segment_index) for t in rendered]
    if actual_keys != expected_keys:
        raise RuntimeError(
            f"Tile order/coverage mismatch: expected {len(expected_keys)} keys, "
            f"got {len(actual_keys)} keys"
        )

    tiles_by_ep: Dict[int, list[RenderedTile]] = {ep["episode_index"]: [] for ep in episodes}
    for tile in rendered:
        tiles_by_ep[tile.query_id].append(tile)
    for ep in episodes:
        ep["tiles"] = tiles_by_ep[ep["episode_index"]]

    return {
        "policy_name": policy_name,
        "arm": arm,
        "seed": int(seed),
        "delay": int(delay),
        "order": int(order),
        "goal": int(goal),
        "modes": list(modes),
        "episodes": episodes,
        "total_actions": len(expected_keys),
        "total_tiles": len(rendered),
    }


def render_html(result: Mapping[str, Any]) -> str:
    """Render a small standalone HTML report with inline tiles and no external assets."""
    ep_sections: list[str] = []
    for ep in result["episodes"]:
        row = ep["row"]
        mode = html.escape(str(ep["mode"]))
        success = bool(row["success"])
        badge_cls = "ok" if success else "no"
        badge_txt = "PASS" if success else "FAIL"
        reads = int(row["reads"])
        scans = int(row["scans"])
        invalid = int(row["invalid"])
        terminated_by = html.escape(str(row["terminated_by"]))
        actions = [int(a) for a in row["actions"]]
        tiles: list[RenderedTile] = ep["tiles"]

        tile_cards: list[str] = []
        for step_idx, (act, tile) in enumerate(zip(actions, tiles)):
            if tile.rgb is not None:
                src = rgb_to_data_uri(tile.rgb)
                img_html = f'<img src="{src}" alt="ep {ep["episode_index"]} step {step_idx} tile" />'
            else:
                img_html = '<div class="tile-missing">no rgb</div>'
            tile_cards.append(
                f'<div class="tile-card">'
                f"{img_html}"
                f'<div class="tile-step">#{step_idx}</div>'
                f'<div class="tile-act">{html.escape(action_label(act))}</div>'
                f'<div class="tile-dig">{html.escape(tile.digest)}</div>'
                f"</div>"
            )

        ep_sections.append(
            f'<section class="mode-card">'
            f'<div class="mode-head">'
            f"<h2>{mode}</h2>"
            f'<span class="badge {badge_cls}">{badge_txt}</span>'
            f"</div>"
            f'<div class="meta">'
            f"reads: <strong>{reads}</strong> · "
            f"scans: <strong>{scans}</strong> · "
            f"invalid: <strong>{invalid}</strong> · "
            f"actions: <strong>{len(actions)}</strong> · "
            f"terminated: <strong>{terminated_by}</strong>"
            f"</div>"
            f'<div class="tile-row">{"".join(tile_cards)}</div>'
            f"</section>"
        )

    title = "Knot-GRC-16K Flagship Demo (J602)"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  body {{
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    background: #0f1419;
    color: #e6edf3;
    margin: 0;
    padding: 24px;
    line-height: 1.4;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 8px 0; }}
  .sub {{ color: #9da7b3; font-size: 0.9rem; margin: 0 0 16px 0; }}
  .banner {{
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 0.85rem;
    color: #c9d1d9;
    margin-bottom: 20px;
  }}
  .mode-card {{
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
  }}
  .mode-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
  }}
  .mode-head h2 {{ font-size: 1.1rem; margin: 0; font-family: ui-monospace, monospace; }}
  .badge {{
    font-size: 0.75rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .badge.ok {{ background: #1f4d32; color: #7ee787; }}
  .badge.no {{ background: #5a2224; color: #ff7b72; }}
  .meta {{ color: #9da7b3; font-size: 0.85rem; margin-bottom: 12px; }}
  .tile-row {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  .tile-card {{
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px;
    text-align: center;
    width: 88px;
  }}
  .tile-card img {{
    width: 64px;
    height: 64px;
    image-rendering: pixelated;
    border-radius: 4px;
    display: block;
    margin: 0 auto 4px auto;
  }}
  .tile-step {{ font-size: 0.7rem; color: #8b949e; }}
  .tile-act {{ font-size: 0.72rem; font-weight: 600; font-family: ui-monospace, monospace; }}
  .tile-dig {{ font-size: 0.62rem; color: #6e7681; font-family: ui-monospace, monospace; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <p class="sub">
    policy={html.escape(str(result["policy_name"]))} ·
    arm={html.escape(str(result["arm"]))} ·
    seed={int(result["seed"])} ·
    delay={int(result["delay"])} ·
    order={int(result["order"])} ·
    goal={int(result["goal"])} ·
    actions={int(result["total_actions"])} ·
    tiles={int(result["total_tiles"])}
  </p>
  <div class="banner">{html.escape(ATTRIBUTION_TEXT)}</div>
  {"".join(ep_sections)}
</div>
</body>
</html>
"""


def write_html(out_path: Path, html_text: str) -> None:
    """Write ``html_text`` to a new file, refusing to overwrite existing files."""
    if out_path.exists():
        raise FileExistsError(f"Output file already exists: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as fh:
        fh.write(html_text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m demos.flagship",
        description="J602 flagship reference demo for Knot-GRC-16K.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the Knot-GRC-16K .npz checkpoint.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to the new standalone HTML report (refuses overwrite).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output file already exists: {args.out}")
    params = load_checkpoint(args.checkpoint)
    result = run_demo(params)
    html_text = render_html(result)
    write_html(args.out, html_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
