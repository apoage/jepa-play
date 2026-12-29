"""Single-decision bookmark RETURN/ABSTAIN inspector (J761).

CLI:
    python -m demos.bookmark CORE.npz HEAD.npz output.html \\
        --seed 11 --order 0 --delay 1 --slot 0 --query 0 [--overwrite]

Inspects one frozen decision from a ``jepa`` core and 33-parameter linear head
without scoring a benchmark panel or fabricating reasoning. The text summary is
emitted immediately while the latent tile is rendered asynchronously through
``jepa_play.expression.ExpressionStream`` on the actual 32-D product vector.
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import return_actions, return_policy
from jepa_play.expression import (
    ExpressionStream,
    LatentVisualRenderer,
    RenderedTile,
    TextSegment,
)

ACTION_NAMES = {
    0: "SAVE",
    1: "INSPECT_0",
    2: "INSPECT_1",
    3: "RETURN",
    4: "ANSWER",
    5: "ABSTAIN",
}

QUERY_NAMES = {
    0: "preview_0",
    1: "preview_1",
    2: "lure",
}

LIMITATIONS = (
    "This example shows a single decision by frozen weights.",
    "The simulator supplies the entire history up to this decision.",
    "The text comes from a template. The color tile renders the query and forecast interaction.",
    "Linear 33-parameter head reads a frozen 32-D elementwise product vector (arm='jepa').",
    "Labels and world seed are never passed as model features.",
    "Overwrite mode retains only slot=1 (latest SAVE).",
)


def _select_row(
    data: dict[str, np.ndarray],
    *,
    seed: int,
    order: int,
    delay: int,
    slot: int,
) -> dict[str, np.ndarray]:
    """Filter a ``return_actions.build`` dict to exactly one row."""
    match = (
        (np.asarray(data["seed"]) == int(seed))
        & (np.asarray(data["order"]) == int(order))
        & (np.asarray(data["delay"]) == int(delay))
        & (np.asarray(data["slot"]) == int(slot))
    )
    indices = np.flatnonzero(match)
    if indices.size != 1:
        raise ValueError(
            f"Expected exactly 1 row for seed={seed}, order={order}, "
            f"delay={delay}, slot={slot}; found {indices.size}."
        )
    idx = int(indices[0])
    return {k: np.asarray(v[idx : idx + 1]) for k, v in data.items()}


def _history_steps(row: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Extract supplied masked action history for display."""
    mask = np.asarray(row["mask"][0], dtype=bool)
    actions = np.asarray(row["actions"][0], dtype=np.int32)
    steps: list[dict[str, Any]] = []
    for t in range(int(mask.shape[0])):
        if not mask[t]:
            break
        code = int(actions[t])
        steps.append(
            {
                "step": t,
                "action": code,
                "name": ACTION_NAMES.get(code, f"ACTION_{code}"),
            }
        )
    return steps


def _rgb_to_svg(rgb: np.ndarray, pixel_size: int = 12) -> str:
    """Render a uint8 (H, W, 3) RGB array as an inline SVG grid (no CDN/deps)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    width_px = w * pixel_size
    height_px = h * pixel_size
    rects: list[str] = []
    for y in range(h):
        for x in range(w):
            r, g, b = int(arr[y, x, 0]), int(arr[y, x, 1]), int(arr[y, x, 2])
            rects.append(
                f'<rect x="{x * pixel_size}" y="{y * pixel_size}" '
                f'width="{pixel_size}" height="{pixel_size}" '
                f'fill="rgb({r},{g},{b})"/>'
            )
    return (
        f'<svg width="{width_px}" '
        f'height="{height_px}" viewBox="0 0 {width_px} {height_px}" '
        f'role="img" aria-label="Latent expression tile">'
        + "".join(rects)
        + "</svg>"
    )


def _format_text(
    *,
    seed: int,
    order: int,
    delay: int,
    slot: int,
    query: int,
    overwrite: bool,
    action: int,
    logit: float,
    simulator_success: bool,
) -> str:
    action_name = ACTION_NAMES.get(action, f"ACTION_{action}")
    query_name = QUERY_NAMES.get(query, f"query_{query}")
    mode = "overwrite" if overwrite else "single"
    outcome = "PASS" if simulator_success else "FAIL"
    return (
        f"bookmark mode={mode} seed={seed} order={order} delay={delay} slot={slot} "
        f"query={query}({query_name}) -> {action_name}({action}) "
        f"logit={logit:.4f} sim={outcome}"
    )


def render_decision(
    data: dict[str, np.ndarray],
    params: dict[str, Any],
    target: dict[str, Any],
    weights: Any,
    *,
    seed: int = 11,
    order: int = 0,
    delay: int = 1,
    slot: int = 0,
    query: int = 0,
    overwrite: bool = False,
    render_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    on_text: Callable[[TextSegment], None] | None = None,
    keep_tiles: bool = True,
) -> dict[str, Any]:
    """Run one frozen ``jepa`` bookmark decision and emit text before rendering."""
    if query not in (0, 1, 2):
        raise ValueError(f"query must be 0, 1, or 2; got {query}")

    row = _select_row(data, seed=seed, order=order, delay=delay, slot=slot)
    query_vec = np.asarray(row["queries"][:, query], dtype=np.float32)

    # Strictly one query vector is presented; labels and seed are never model features.
    feat = np.asarray(
        return_policy.features(
            params,
            target,
            row["x"],
            row["actions"],
            row["mask"],
            row["current"],
            query_vec,
            "jepa",
        ),
        dtype=np.float32,
    )
    if feat.ndim != 2 or feat.shape[0] != 1:
        raise ValueError(f"Expected single-row features [1, D], got {feat.shape}")
    product = feat[0].copy()

    w_arr = np.asarray(weights, dtype=np.float32)
    logit = float(product @ w_arr[:-1] + w_arr[-1])
    action = int(np.asarray(return_policy.decide(w_arr, feat))[0])
    action_name = ACTION_NAMES.get(action, f"ACTION_{action}")

    # Verify executed action against the simulator separately from inference.
    commands = np.full((1, 3), return_policy.ABSTAIN_ACTION, dtype=np.int32)
    commands[0, query] = action
    exec_result = np.asarray(return_actions.execute(row, commands), dtype=bool)
    simulator_success = bool(exec_result[0, query])
    label = bool(row["labels"][0, query])

    text = _format_text(
        seed=seed,
        order=order,
        delay=delay,
        slot=slot,
        query=query,
        overwrite=overwrite,
        action=action,
        logit=logit,
        simulator_success=simulator_success,
    )
    segment = TextSegment(
        query_id=int(query),
        segment_index=0,
        text=text,
        action=action,
        key=f"bookmark:s{seed}:o{order}:d{delay}:l{slot}:q{query}",
        returned=action_name if action == return_policy.RETURN_ACTION else None,
        is_unknown=(action == return_policy.ABSTAIN_ACTION),
    )

    renderer = (
        render_fn
        if render_fn is not None
        else LatentVisualRenderer(latent_dim=int(product.shape[0]), size=16).render
    )
    stream = ExpressionStream(renderer, keep_tiles=keep_tiles)
    stream.submit(segment.query_id, segment.segment_index, product)
    if on_text is not None:
        on_text(segment)
    tiles = stream.close()
    if len(tiles) != 1:
        raise RuntimeError(f"Expected 1 rendered tile, got {len(tiles)}")
    tile: RenderedTile = tiles[0]
    if tile.query_id != segment.query_id or tile.segment_index != segment.segment_index:
        raise RuntimeError(
            "Tile identity mismatch: "
            f"tile=({tile.query_id}, {tile.segment_index}) "
            f"segment=({segment.query_id}, {segment.segment_index})"
        )

    return {
        "text": text,
        "segment": segment,
        "product": product,
        "action": action,
        "action_name": action_name,
        "logit": logit,
        "simulator_success": simulator_success,
        "label": label,
        "history_actions": _history_steps(row),
        "tile": tile,
        "metadata": {
            "seed": int(seed),
            "order": int(order),
            "delay": int(delay),
            "slot": int(slot),
            "query": int(query),
            "query_name": QUERY_NAMES.get(query, f"query_{query}"),
            "overwrite": bool(overwrite),
            "arm": "jepa",
        },
        "limitations": list(LIMITATIONS),
    }


def render_html(result: dict[str, Any]) -> str:
    """Render a self-contained offline HTML report (no CDN)."""
    meta = result["metadata"]
    seg: TextSegment = result["segment"]
    tile: RenderedTile = result["tile"]
    product = np.asarray(result["product"], dtype=np.float32)

    history_rows = "\n".join(
        f"<tr><td>{s['step']}</td><td>{s['action']}</td>"
        f"<td>{html.escape(s['name'])}</td></tr>"
        for s in result["history_actions"]
    )
    lim_items = "\n".join(f"<li>{html.escape(item)}</li>" for item in result["limitations"])
    tile_markup = (
        _rgb_to_svg(tile.rgb)
        if tile.rgb is not None
        else "<p>(tile pixels discarded; keep_tiles=False)</p>"
    )
    sim_text = "PASS" if result["simulator_success"] else "FAIL"
    label_text = "PRESENT (saved bookmark matches query)" if result["label"] else "ABSENT"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bookmark Decision Inspector (J761)</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 820px; margin: 24px auto; padding: 0 16px; color: #1f2937; background: #f9fafb; }}
  h1 {{ font-size: 1.4rem; margin-bottom: 4px; }}
  .subtitle {{ color: #4b5563; margin-top: 0; font-size: 0.9rem; }}
  section {{ background: #ffffff; border: 1px solid #d1d5db; border-radius: 6px; padding: 14px 18px; margin: 14px 0; }}
  h2 {{ font-size: 1.05rem; margin: 0 0 8px 0; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 4px 8px; text-align: left; }}
  th {{ background: #f3f4f6; }}
  code, pre {{ background: #f3f4f6; padding: 2px 5px; border-radius: 4px; font-size: 0.85rem; }}
  .meta {{ font-size: 0.88rem; color: #374151; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-weight: 600; background: #e0e7ff; color: #1e3a8a; }}
  .pass {{ background: #dcfce7; color: #14532d; }}
  .fail {{ background: #fee2e2; color: #7f1d1d; }}
  body {{overflow-wrap:anywhere; margin:3rem auto; background:#f6f5f0; color:#152e34}}
  header {{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:2rem;color:#fff;background:#12343b;border-radius:14px}}
  header svg {{max-width:36%;height:auto;border-radius:8px}}
  header small {{color:#8ce4cf;letter-spacing:.15em;font-weight:650}}
  header h1 {{font-size:clamp(1.7rem,5vw,3rem);letter-spacing:-.04em;margin-top:.5rem}}
  section {{border-color:#dbe1db;border-radius:12px;padding:1.3rem}}
  td,th {{padding:.4rem;border:0;border-bottom:1px solid #e8ebe6}}
  code {{font-size:.82rem}}
  li {{margin:.4rem 0}}
</style>
</head>
<body>
<header><div><small>KNOT / BOOKMARK</small>
<h1>{html.escape(result["action_name"])}</h1>
<p>{"Correct decision" if result["simulator_success"] else "Incorrect decision"} · {"The requested location was saved." if result["label"] else "The requested location was absent."}</p>
</div>{tile_markup}</header>
<p class="subtitle">One request per decision. The colors above come from the 32 values used to make this choice.</p>

<section>
  <h2>Immediate Text Segment</h2>
  <p><code>{html.escape(result["text"])}</code></p>
  <p class="meta">key=<code>{html.escape(seg.key)}</code> &middot; query_id={seg.query_id} &middot; segment_index={seg.segment_index}</p>
</section>

<section>
  <h2>1. Supplied Action History (Input)</h2>
  <p class="meta">mode={'overwrite' if meta['overwrite'] else 'single'} &middot; seed={meta['seed']} &middot; order={meta['order']} &middot; delay={meta['delay']} &middot; slot={meta['slot']}</p>
  <table>
    <thead><tr><th>Step</th><th>Action Code</th><th>Action Name</th></tr></thead>
    <tbody>
      {history_rows}
    </tbody>
  </table>
</section>

<section>
  <h2>2. Learned Decision (arm=<code>{html.escape(meta['arm'])}</code>)</h2>
  <p><span class="badge">{html.escape(result['action_name'])} ({result['action']})</span> &middot; logit=<code>{result['logit']:.6f}</code></p>
  <p class="meta">query={meta['query']} (<code>{html.escape(meta['query_name'])}</code>) &middot; product_norm=<code>{float(np.linalg.norm(product)):.6f}</code> &middot; product_sum=<code>{float(np.sum(product)):.6f}</code></p>
</section>

<section>
  <h2>3. Simulator Outcome (Post-Decision Check)</h2>
  <p><span class="badge {'pass' if result['simulator_success'] else 'fail'}">{sim_text}</span> &middot; ground-truth query match: <code>{label_text}</code></p>
</section>

<section>
  <h2>4. Asynchronous Latent Tile</h2>
  <p class="meta">query_id={tile.query_id} &middot; segment_index={tile.segment_index} &middot; digest=<code>{html.escape(tile.digest)}</code></p>
</section>

<section>
  <h2>Limitations</h2>
  <ul>
    {lim_items}
  </ul>
</section>
</body>
</html>
"""


def _load_core(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    with np.load(path) as f:
        params = {k[2:]: f[k] for k in f.files if k.startswith("p_")}
        target = {k[2:]: f[k] for k in f.files if k.startswith("t_")}
    return params, target


def _load_head(path: Path) -> np.ndarray:
    with np.load(path) as f:
        return np.asarray(f["weights"], dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path, help="Path to CORE.npz checkpoint")
    parser.add_argument("head", type=Path, help="Path to HEAD.npz weights")
    parser.add_argument("output", type=Path, help="Output HTML path")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--order", type=int, choices=(0, 1), default=0)
    parser.add_argument("--delay", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--slot", type=int, choices=(0, 1), default=None)
    parser.add_argument("--query", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.slot is None:
        args.slot = int(args.overwrite)
    if args.overwrite and args.slot != 1:
        parser.error("--overwrite requires the latest slot (1)")

    params, target = _load_core(args.core)
    weights = _load_head(args.head)
    data = return_actions.build([args.seed], [args.delay], overwrite=args.overwrite)
    result = render_decision(
        data,
        params,
        target,
        weights,
        seed=args.seed,
        order=args.order,
        delay=args.delay,
        slot=args.slot,
        query=args.query,
        overwrite=args.overwrite,
        on_text=lambda segment: print(segment.text, flush=True),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_html(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
