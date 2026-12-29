"""J883-exchange-demo: Inspect a self-directed exchange trajectory.

Loads an operator and decision head via ``experiments.exchange_fit.load_operator``,
encodes 3..16 unique nonempty labels deterministically to unit Gaussian vectors
from SHA-256, calls ``experiments.exchange_loop.plan`` exactly once on CPU FP32
with ``matmul_precision="highest"`` and ``mode="hard"``, and writes a
self-contained offline HTML report with interactive step replay and asynchronous
latent RGB tiles via ``jepa_play.expression.ExpressionStream``.

Note:
    Hash-encoded labels are arbitrary deterministic vectors, not language.
    Model execution timing is measured separately from HTML replay.
    No teacher or goal checks occur during action generation.

CLI:
    python -m demos.exchange_plan OPERATOR_FILE HEAD_FILE OUT \\
        --start lamp book bell --goal bell lamp book
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import struct
import time
from typing import Any, Callable, Mapping, Optional, Sequence
import zlib

import numpy as np

from jepa_play.expression import ExpressionStream, LatentVisualRenderer

EMBED_DIM = 32
MIN_LABELS = 3
MAX_LABELS = 16


def _get_load_operator() -> Callable[[Path], Any]:
    from experiments.exchange_fit import load_operator

    return load_operator


def _get_plan() -> Callable[..., Any]:
    from experiments.exchange_loop import plan

    return plan


def validate_labels(start: Sequence[str], goal: Sequence[str]) -> tuple[list[str], list[str]]:
    """Validate 3..16 unique nonempty labels with matching start/goal sets."""
    start_list = list(start)
    goal_list = list(goal)

    if not (MIN_LABELS <= len(start_list) <= MAX_LABELS):
        raise ValueError(
            f"--start must contain {MIN_LABELS} to {MAX_LABELS} labels, got {len(start_list)}"
        )
    if not (MIN_LABELS <= len(goal_list) <= MAX_LABELS):
        raise ValueError(
            f"--goal must contain {MIN_LABELS} to {MAX_LABELS} labels, got {len(goal_list)}"
        )

    for name, items in (("--start", start_list), ("--goal", goal_list)):
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"{name} contains an empty or whitespace-only label: {item!r}")
            if item in seen:
                raise ValueError(f"{name} contains duplicate label: {item!r}")
            seen.add(item)

    if set(start_list) != set(goal_list):
        missing = sorted(set(start_list) - set(goal_list))
        extra = sorted(set(goal_list) - set(start_list))
        raise ValueError(
            f"--start and --goal must contain the same set of labels "
            f"(missing from goal: {missing}, extra in goal: {extra})"
        )

    return start_list, goal_list


def encode_label(label: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Deterministically encode a label to a unit-norm Gaussian float32 vector from SHA-256."""
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        vec[0] = 1.0
        norm = 1.0
    return (vec / norm).astype(np.float32)


def encode_sequence(labels: Sequence[str], dim: int = EMBED_DIM) -> np.ndarray:
    """Encode a sequence of labels to a [1, N, dim] float32 array."""
    rows = np.stack([encode_label(label, dim=dim) for label in labels], axis=0)
    return rows[None, :, :].astype(np.float32)


def decode_command(command: int, n: int) -> tuple[str, int | None, int | None]:
    """Decode one integer command from exchange_loop.plan."""
    cmd = int(command)
    if cmd == -1:
        return ("after_stop", None, None)
    if cmd == 0:
        return ("stop", None, None)
    idx = cmd - 1
    left = idx // n
    right = idx % n
    if 0 <= left < right < n:
        return ("swap", left, right)
    return ("invalid", left, right)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def rgb_to_png_data_uri(rgb: np.ndarray) -> str:
    """Encode a uint8 (H, W, 3) array as an inline PNG data URI (stdlib only)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")
    height, width, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=6))
        + _png_chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def run_exchange_plan(
    operator: Any,
    head: Any,
    start_labels: Sequence[str],
    goal_labels: Sequence[str],
    *,
    plan_fn: Optional[Callable[..., Any]] = None,
    render_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    write_fn: Optional[Callable[[str], None]] = None,
    seed: int = 883,
) -> dict[str, Any]:
    """Run exchange_loop.plan once and collect ordered segments + async latent tiles."""
    start_list, goal_list = validate_labels(start_labels, goal_labels)
    n = len(start_list)

    start_arr = encode_sequence(start_list, dim=EMBED_DIM)
    desired_arr = encode_sequence(goal_list, dim=EMBED_DIM)

    planner = _get_plan() if plan_fn is None else plan_fn

    import jax
    import jax.numpy as jnp

    cpu_device = jax.devices("cpu")[0]
    t0 = time.perf_counter()
    with jax.default_device(cpu_device), jax.default_matmul_precision("highest"):
        actions_jax, states_jax = planner(
            operator,
            head,
            jnp.asarray(start_arr, dtype=jnp.float32),
            jnp.asarray(desired_arr, dtype=jnp.float32),
            mode="hard",
        )

    actions = np.asarray(actions_jax, dtype=np.int32).reshape(-1)
    states = np.asarray(states_jax, dtype=np.float32)
    model_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if actions.shape[0] != n:
        raise ValueError(f"Expected {n} actions from plan, got shape {actions.shape}")
    if states.shape != (1, n, n, EMBED_DIM):
        raise ValueError(
            f"Expected states shape (1, {n}, {n}, {EMBED_DIM}), got {states.shape}"
        )

    latent_dim = n * EMBED_DIM
    renderer = (
        LatentVisualRenderer(latent_dim, size=16, seed=seed).render
        if render_fn is None
        else render_fn
    )

    events: list[dict[str, Any]] = []
    current_order = list(start_list)
    stopped = False
    stop_step: int | None = None

    with ExpressionStream(renderer) as stream:
        for step_idx in range(n):
            cmd = int(actions[step_idx])
            kind, left, right = decode_command(cmd, n)
            if stopped:
                if kind != "after_stop":
                    raise ValueError("unexpected command after STOP")
                continue
            if kind in ("after_stop", "invalid"):
                raise ValueError("invalid action or misplaced padding")
            before = list(current_order)

            if kind == "stop":
                stopped = True
                stop_step = step_idx
                text = "STOP"
            elif kind == "swap" and left is not None and right is not None:
                if left != right:
                    current_order[left], current_order[right] = (
                        current_order[right],
                        current_order[left],
                    )
                text = f"Swap {before[left]} and {before[right]}"
            else:
                text = f"t{step_idx} INVALID (command={cmd})"

            after = list(current_order)
            event = {
                "index": step_idx,
                "step": step_idx,
                "command": cmd,
                "kind": kind,
                "left": left,
                "right": right,
                "before": before,
                "after": after,
                "text": text,
            }
            events.append(event)
            if write_fn is not None:
                write_fn(text)
            latent_vec = states[0, step_idx].reshape(-1)
            stream.submit(0, step_idx, latent_vec)

    tiles = stream.results()
    tile_by_index = {tile.segment_index: tile for tile in tiles}
    for event in events:
        tile = tile_by_index.get(event["index"])
        if tile is None:
            raise RuntimeError(f"Missing rendered tile for segment index {event['index']}")
        event["digest"] = tile.digest
        event["tile_uri"] = rgb_to_png_data_uri(tile.rgb) if tile.rgb is not None else ""

    final_order = list(current_order)
    goal_matched = final_order == goal_list
    timed_out = not stopped

    return {
        "n": n,
        "embed_dim": EMBED_DIM,
        "seed": int(seed),
        "start": start_list,
        "goal": goal_list,
        "final_order": final_order,
        "goal_matched": goal_matched,
        "stopped": stopped,
        "stop_step": stop_step,
        "timed_out": timed_out,
        "model_elapsed_ms": round(model_elapsed_ms, 3),
        "events": events,
    }


def render_html(result: Mapping[str, Any]) -> str:
    """Render a self-contained offline HTML report with interactive step replay."""
    esc = lambda s: html.escape(str(s), quote=True)

    status_label = "MATCH" if result["goal_matched"] else "MISMATCH"
    term_label = (
        f"STOP at step {result['stop_step'] + 1}"
        if result["stopped"]
        else f"TIMEOUT after {result['n']} steps (no STOP)"
    )

    payload_json = json.dumps(
        {
            "start": result["start"],
            "goal": result["goal"],
            "final_order": result["final_order"],
            "goal_matched": result["goal_matched"],
            "stopped": result["stopped"],
            "timed_out": result["timed_out"],
            "events": result["events"],
        },
        ensure_ascii=True,
    ).replace("</", "<\\/")

    start_badges = " ".join(f'<span class="chip">{esc(lbl)}</span>' for lbl in result["start"])
    goal_badges = " ".join(f'<span class="chip goal">{esc(lbl)}</span>' for lbl in result["goal"])

    rows_html: list[str] = []
    for ev in result["events"]:
        idx = int(ev["index"])
        uri = esc(ev.get("tile_uri", ""))
        digest = esc(ev.get("digest", ""))
        text = esc(ev["text"])
        before_str = esc(" | ".join(ev["before"]))
        after_str = esc(" | ".join(ev["after"]))
        kind_cls = esc(ev["kind"])
        rows_html.append(
            f'<li class="step-row {kind_cls}" data-step="{idx}">'
            f'<img class="tile" src="{uri}" width="48" height="48" '
            f'alt="Latent tile {idx} ({digest})">'
            f'<div class="step-body">'
            f'<div class="step-head"><span class="idx">#{idx + 1}</span> '
            f'<span class="cmd-text">{text}</span></div>'
            f'<div class="step-meta">before: <code>{before_str}</code> &rarr; '
            f'after: <code>{after_str}</code> &middot; tile <code>{digest}</code></div>'
            f"</div></li>"
        )
    steps_list_html = "\n".join(rows_html)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knot · Exchange replay</title>
<style>
:root {{
  color-scheme: light dark;
  --bg: #f6f7f9;
  --card: #ffffff;
  --fg: #1b222c;
  --muted: #5a6575;
  --border: #d5dbe3;
  --accent: #2563eb;
  --ok: #15803d;
  --warn: #b45309;
  --bad: #b91c1c;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0f141b;
    --card: #171e28;
    --fg: #e5ebf3;
    --muted: #93a1b5;
    --border: #2a3444;
    --accent: #60a5fa;
    --ok: #4ade80;
    --warn: #fbbf24;
    --bad: #f87171;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 20px;
  background: var(--bg);
  color: var(--fg);
  font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  line-height: 1.45;
}}
.wrap {{ max-width: 860px; margin: 0 auto; }}
header {{ margin-bottom: 16px; }}
h1 {{ font-size: 1.35rem; margin: 0 0 6px; }}
.subtitle {{ color: var(--muted); font-size: 0.9rem; }}
.card {{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  margin-bottom: 14px;
}}
.row-flex {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
.chip {{
  display: inline-block;
  padding: 2px 9px;
  border-radius: 999px;
  border: 1px solid var(--border);
  font-family: ui-monospace, monospace;
  font-size: 0.85rem;
  background: var(--bg);
}}
.chip.goal {{ border-color: var(--accent); }}
.chip.swap-active {{ border-color: var(--warn); font-weight: 700; }}
.badge {{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  border: 1px solid currentColor;
}}
.badge.ok {{ color: var(--ok); }}
.badge.bad {{ color: var(--bad); }}
.badge.warn {{ color: var(--warn); }}
.controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }}
button {{
  background: var(--card);
  color: var(--fg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 12px;
  font-size: 0.86rem;
  cursor: pointer;
}}
button:hover {{ border-color: var(--accent); }}
.stage {{
  display: flex;
  gap: 14px;
  align-items: center;
  padding: 10px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--bg);
}}
.stage img {{ image-rendering: pixelated; border-radius: 6px; width: 64px; height: 64px; flex: 0 0 64px; }}
ol.steps {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }}
li.step-row {{
  display: flex;
  gap: 10px;
  align-items: center;
  padding: 8px 10px;
  border: 1px solid var(--border);
  border-radius: 8px;
  cursor: pointer;
}}
li.step-row.active {{ border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }}
img.tile {{ image-rendering: pixelated; border-radius: 4px; flex: 0 0 48px; }}
.step-body {{ min-width: 0; flex: 1; }}
.cmd-text {{ font-family: ui-monospace, monospace; font-size: 0.88rem; word-break: break-word; }}
.step-meta {{ font-size: 0.8rem; color: var(--muted); margin-top: 2px; word-break: break-word; }}
.limits {{ font-size: 0.84rem; color: var(--muted); }}
code {{ font-family: ui-monospace, monospace; font-size: 0.85em; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Knot · Exchange replay</h1>
    <div class="subtitle">
      N = <code>{int(result["n"])}</code> &middot;
      mode: <code>hard</code> (CPU FP32 highest) &middot;
      First CPU call including compilation <code>{result["model_elapsed_ms"]:.3f} ms</code> &middot;
      post-hoc verification:
      <span class="badge {'ok' if result['goal_matched'] else 'bad'}">{status_label}</span>
      <span class="badge {'ok' if result['stopped'] else 'warn'}">{esc(term_label)}</span>
    </div>
  </header>

  <section class="card">
    <div class="row-flex" style="margin-bottom:6px"><strong>Start:</strong> {start_badges}</div>
    <div class="row-flex"><strong>Goal:</strong> {goal_badges}</div>
  </section>

  <section class="card">
    <div class="controls">
      <button type="button" id="btn-prev">Prev</button>
      <button type="button" id="btn-play">Play</button>
      <button type="button" id="btn-next">Next</button>
      <span id="step-indicator" class="subtitle">Step 0</span>
    </div>
    <div class="stage">
      <img id="stage-tile" src="" width="64" height="64" alt="Active latent tile">
      <div>
        <div id="stage-text" class="cmd-text"></div>
        <div class="step-meta">before: <span id="stage-before"></span></div>
        <div class="step-meta">after: <span id="stage-after"></span></div>
      </div>
    </div>
  </section>

  <section class="card">
    <ol class="steps" id="steps-list">
      {steps_list_html}
    </ol>
  </section>

  <section class="card limits">
    <strong>How this works</strong>
    Knot chose the swaps and when to stop. A separate check compared the final order with the goal.
    SHA-256 turns each name into a stable numeric label. The model sees positions and vectors and
    has no access to the meanings of the words. Each tile comes from the latent state after that action.
    This page replays a recorded run offline.
  </section>
</div>
<script>
(function() {{
  const data = {payload_json};
  const events = data.events || [];
  let current = 0;
  let timer = null;

  const btnPrev = document.getElementById("btn-prev");
  const btnPlay = document.getElementById("btn-play");
  const btnNext = document.getElementById("btn-next");
  const indicator = document.getElementById("step-indicator");
  const stageTile = document.getElementById("stage-tile");
  const stageText = document.getElementById("stage-text");
  const stageBefore = document.getElementById("stage-before");
  const stageAfter = document.getElementById("stage-after");
  const rows = Array.from(document.querySelectorAll("li.step-row"));

  function renderOrder(container, items, left, right) {{
    container.innerHTML = "";
    items.forEach((lbl, i) => {{
      const span = document.createElement("span");
      span.className = "chip" + ((i === left || i === right) ? " swap-active" : "");
      span.textContent = lbl;
      container.appendChild(span);
      if (i < items.length - 1) {{
        container.appendChild(document.createTextNode(" "));
      }}
    }});
  }}

  function show(idx) {{
    if (!events.length) return;
    current = Math.max(0, Math.min(events.length - 1, idx));
    const ev = events[current];
    indicator.textContent = "Step " + (current + 1) + " / " + events.length;
    stageTile.src = ev.tile_uri || "";
    stageTile.alt = "Latent tile " + ev.index + " (" + (ev.digest || "") + ")";
    stageText.textContent = ev.text || "";
    renderOrder(stageBefore, ev.before || [], ev.left, ev.right);
    renderOrder(stageAfter, ev.after || [], ev.left, ev.right);
    rows.forEach((row, i) => row.classList.toggle("active", i === current));
  }}

  function stopPlay() {{
    if (timer !== null) {{
      clearInterval(timer);
      timer = null;
      btnPlay.textContent = "Play";
    }}
  }}

  btnPrev.addEventListener("click", () => {{ stopPlay(); show(current - 1); }});
  btnNext.addEventListener("click", () => {{ stopPlay(); show(current + 1); }});
  btnPlay.addEventListener("click", () => {{
    if (timer !== null) {{
      stopPlay();
      return;
    }}
    btnPlay.textContent = "Pause";
    timer = setInterval(() => {{
      if (current >= events.length - 1) {{
        stopPlay();
      }} else {{
        show(current + 1);
      }}
    }}, 800);
  }});
  rows.forEach((row, i) => row.addEventListener("click", () => {{ stopPlay(); show(i); }}));

  show(0);
}})();
</script>
</body>
</html>
"""


def write_html(out_path: Path, content: str) -> None:
    """Atomically write HTML, failing closed if the target already exists."""
    target = Path(out_path)
    if target.exists():
        raise FileExistsError(f"Output file already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as fh:
        fh.write(content)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m demos.exchange_plan",
        description="Inspect a self-directed exchange trajectory and write an offline HTML replay.",
    )
    parser.add_argument("operator_file", type=Path, help="Operator .npz checkpoint")
    parser.add_argument("head_file", type=Path, help="Decision head .npz checkpoint")
    parser.add_argument("out", type=Path, help="Fresh output HTML file path")
    parser.add_argument("--start", nargs="+", required=True, help="3 to 16 unique nonempty start labels")
    parser.add_argument("--goal", nargs="+", required=True, help="Matching set of goal labels")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f"Output file already exists: {out_path}")

    start_list, goal_list = validate_labels(args.start, args.goal)
    load_operator = _get_load_operator()
    operator = load_operator(args.operator_file)
    head = load_operator(args.head_file)

    result = run_exchange_plan(
        operator,
        head,
        start_list,
        goal_list,
        write_fn=lambda line: print(line, flush=True),
    )
    write_html(out_path, render_html(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
