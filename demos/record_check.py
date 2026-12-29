"""J852-record-demo: Run a visible record-stream challenger rollout.

Streams authored text labels derived only from the actual tick, action,
row index, and visible reply returned by ``experiments.record_stream.run``,
paired with one asynchronous latent RGB tile per event via
``jepa_play.expression``. Writes a self-contained, mobile-readable HTML
report with all literal labels HTML-escaped and fails closed on overwrite.

Protocol & limits:
    Narrow protocol: two cue reports, second trusted, history disagreement
    calls for checking first.
    No safety guarantee. Synthetic training only.

CLI:
    python -m demos.record_check FITS OUT.html \\
        --seed 11 --cue kitchen --history 1 -1 \\
        --row kitchen 1 -1 --row roof -1 1 --row kitchen 1 none
"""

from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path
import struct
import sys
from typing import Any, Callable, Mapping, Optional, Sequence
import zlib

import numpy as np

from jepa_play.expression import ExpressionStream, LatentVisualRenderer

ACTION_LABELS: Mapping[int, str] = {
    0: "advance",
    1: "inspect",
    2: "same",
    3: "different",
    4: "refuse",
    5: "verify",
}
TERMINAL_ACTIONS = frozenset((2, 3, 4))
DEFAULT_LATENT_DIM = 38


def _get_record_stream_run() -> Callable[..., Any]:
    from experiments.record_stream import run

    return run


def _get_live_inspect_load() -> Callable[[Path, int], Any]:
    from experiments.live_inspect_replay import load

    return load


def parse_sign(value: str, *, allow_none: bool = False) -> int | None:
    text = str(value).strip().lower()
    if allow_none and text == "none":
        return None
    if text in ("1", "+1", "+"):
        return 1
    if text in ("-1", "-"):
        return -1
    allowed = "1, -1, or none" if allow_none else "1 or -1"
    raise ValueError(f"Expected sign ({allowed}), got {value!r}")


def parse_row(parts: Sequence[str]) -> tuple[str, int, int | None]:
    if len(parts) != 3:
        raise ValueError(f"--row expects NAME PRIMARY SECONDARY, got {parts!r}")
    name, primary_raw, secondary_raw = parts
    if not name:
        raise ValueError("Row name must be non-empty")
    primary = parse_sign(primary_raw, allow_none=False)
    assert primary is not None
    secondary = parse_sign(secondary_raw, allow_none=True)
    return (name, primary, secondary)


def format_reply(reply: int | None) -> str | None:
    if reply is None:
        return None
    if reply == 1:
        return "+"
    if reply == -1:
        return "-"
    if reply == 0:
        return "missing"
    return str(reply)


def format_event_text(
    tick: int,
    action: int,
    row_index: int | None,
    reply: int | None,
    row_names: Sequence[str],
) -> str:
    """Build an authored text label using only visible event fields."""
    label = ACTION_LABELS.get(int(action), f"action-{int(action)}")
    status = "terminal" if int(action) in TERMINAL_ACTIONS else "nonterminal"
    parts = [f"t{int(tick)}", label]
    if row_index is not None:
        idx = int(row_index)
        if 0 <= idx < len(row_names):
            parts.append(f"row[{idx}]={row_names[idx]}")
        else:
            parts.append(f"row[{idx}]")
    else:
        parts.append("prefix")
    reply_text = format_reply(reply)
    if reply_text is not None:
        parts.append(f"reply={reply_text}")
    parts.append(f"({status})")
    return " ".join(parts)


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


def run_record_check(
    params: Any,
    cue: str,
    history: tuple[int, int],
    rows: list[tuple[str, int, int | None]],
    *,
    run_fn: Optional[Callable[..., Any]] = None,
    render_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    write_fn: Optional[Callable[[str], None]] = None,
    reset: bool = False,
    seed: int = 11,
) -> dict[str, Any]:
    """Run one record-stream rollout and collect ordered text + async latent tiles."""
    runner = _get_record_stream_run() if run_fn is None else run_fn
    renderer = (
        LatentVisualRenderer(DEFAULT_LATENT_DIM, size=16, seed=seed).render
        if render_fn is None
        else render_fn
    )
    row_names = [name for name, _, _ in rows]
    events: list[dict[str, Any]] = []

    with ExpressionStream(renderer) as stream:
        def emit(
            tick: int,
            action: int,
            row_index: int | None,
            reply: int | None,
            latent: np.ndarray,
        ) -> None:
            idx = len(events)
            text = format_event_text(tick, action, row_index, reply, row_names)
            is_terminal = int(action) in TERMINAL_ACTIONS
            row_label = (
                row_names[int(row_index)]
                if row_index is not None and 0 <= int(row_index) < len(row_names)
                else None
            )
            events.append(
                {
                    "index": idx,
                    "tick": int(tick),
                    "action": int(action),
                    "action_label": ACTION_LABELS.get(int(action), f"action-{int(action)}"),
                    "row_index": None if row_index is None else int(row_index),
                    "row_label": row_label,
                    "reply": None if reply is None else int(reply),
                    "reply_label": format_reply(reply),
                    "terminal": is_terminal,
                    "text": text,
                }
            )
            if write_fn is not None:
                write_fn(text)
            stream.submit(0, idx, latent)

        transcript = runner(params, cue, history, rows, emit=emit, reset=reset)

    tiles = stream.results()
    tile_by_index = {tile.segment_index: tile for tile in tiles}
    for event in events:
        tile = tile_by_index.get(event["index"])
        if tile is None:
            raise RuntimeError(f"Missing rendered tile for event index {event['index']}")
        event["digest"] = tile.digest
        event["tile_uri"] = rgb_to_png_data_uri(tile.rgb) if tile.rgb is not None else ""

    terminated = any(event["terminal"] for event in events)
    return {
        "seed": int(seed),
        "cue": str(cue),
        "history": [int(history[0]), int(history[1])],
        "row_count": len(rows),
        "row_names": row_names,
        "terminated": terminated,
        "transcript_len": len(transcript),
        "events": events,
    }


def render_html(result: Mapping[str, Any]) -> str:
    """Render a self-contained, escaped, mobile-readable HTML view of one rollout."""
    esc = lambda s: html.escape(str(s), quote=True)
    cue_esc = esc(result["cue"])
    hist = result["history"]
    hist_text = ", ".join(format_reply(v) or str(v) for v in hist)
    overall_status = "terminal" if result["terminated"] else "nonterminal"
    event_items: list[str] = []
    for event in result["events"]:
        badge_cls = "badge term" if event["terminal"] else "badge nonterm"
        badge_text = "terminal" if event["terminal"] else "nonterminal"
        uri = esc(event.get("tile_uri", ""))
        digest = esc(event.get("digest", ""))
        text = esc(event["text"])
        row_info = (
            f'<span class="meta">row {event["row_index"]}: {esc(event["row_label"])}</span>'
            if event["row_index"] is not None and event["row_label"] is not None
            else (
                f'<span class="meta">row {event["row_index"]}</span>'
                if event["row_index"] is not None
                else '<span class="meta">prefix</span>'
            )
        )
        reply_info = (
            f'<span class="meta">reply: {esc(event["reply_label"])}</span>'
            if event["reply_label"] is not None
            else ""
        )
        event_items.append(
            f'<li class="event">'
            f'<img class="tile" src="{uri}" width="48" height="48" alt="Latent tile {event["index"]} ({digest})">'
            f'<div class="body">'
            f'<div class="line"><span class="idx">#{event["index"]}</span> '
            f'<span class="label">{text}</span> '
            f'<span class="{badge_cls}">{badge_text}</span></div>'
            f'<div class="details">{row_info} {reply_info} <span class="meta">tile {digest}</span></div>'
            f"</div></li>"
        )

    items_html = "\n".join(event_items)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Record-Stream Check · {cue_esc}</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }}
body {{ margin: 0; padding: 12px; max-width: 720px; line-height: 1.4; }}
h1 {{ font-size: 1.15rem; margin: 0 0 6px; }}
.note {{ font-size: 0.85rem; padding: 8px 10px; border: 1px solid #8886; border-radius: 6px; margin: 8px 0; }}
.summary {{ font-size: 0.9rem; margin: 8px 0 12px; }}
ol.events {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }}
li.event {{ display: flex; gap: 10px; align-items: center; padding: 8px; border: 1px solid #8884; border-radius: 6px; }}
img.tile {{ image-rendering: pixelated; border-radius: 4px; flex: 0 0 48px; }}
.body {{ min-width: 0; flex: 1; }}
.line {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: baseline; }}
.idx {{ font-weight: 600; font-size: 0.85rem; opacity: 0.75; }}
.label {{ font-family: ui-monospace, monospace; font-size: 0.88rem; word-break: break-word; }}
.details {{ font-size: 0.8rem; opacity: 0.8; display: flex; flex-wrap: wrap; gap: 8px; margin-top: 2px; }}
.badge {{ font-size: 0.72rem; padding: 1px 6px; border-radius: 999px; border: 1px solid currentColor; }}
.badge.term {{ font-weight: 600; }}
@media (max-width: 480px) {{
  body {{ padding: 8px; }}
  img.tile {{ width: 40px; height: 40px; flex-basis: 40px; }}
}}
</style>
</head>
<body>
<h1>Record-Stream Check</h1>
<div class="summary">
  cue: <code>{cue_esc}</code> &middot; history: <code>{esc(hist_text)}</code> &middot;
  seed: <code>{int(result["seed"])}</code> &middot; rows: <code>{int(result["row_count"])}</code> &middot;
  status: <strong>{overall_status}</strong>
</div>
<div class="note">
  <strong>Narrow protocol:</strong> two cue reports, second trusted, history disagreement calls for checking first.<br>
  <strong>Limits:</strong> no safety guarantee; synthetic training only. Unrequested row payloads are never shown.
</div>
<ol class="events">
{items_html}
</ol>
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
        prog="python -m demos.record_check",
        description=(
            "Run one record-stream challenger rollout with asynchronous latent "
            "RGB tiles and write a self-contained HTML report."
        ),
    )
    parser.add_argument("fits", type=Path, help="Directory containing policy-<seed>.npz")
    parser.add_argument("out", type=Path, help="Fresh output HTML file path")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--cue", type=str, required=True)
    parser.add_argument("--history", nargs=2, required=True, metavar=("H0", "H1"))
    parser.add_argument(
        "--row",
        action="append",
        nargs=3,
        required=True,
        metavar=("NAME", "PRIMARY", "SECONDARY"),
        help="Repeatable row specification; SECONDARY may be 1, -1, or none",
    )
    parser.add_argument("--reset", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f"Output file already exists: {out_path}")

    h0 = parse_sign(args.history[0], allow_none=False)
    h1 = parse_sign(args.history[1], allow_none=False)
    assert h0 is not None and h1 is not None
    rows = [parse_row(parts) for parts in args.row]

    load_fn = _get_live_inspect_load()
    params = load_fn(args.fits, int(args.seed))
    result = run_record_check(
        params,
        args.cue,
        (h0, h1),
        rows,
        write_fn=lambda line: print(line, flush=True),
        reset=bool(args.reset),
        seed=int(args.seed),
    )
    write_html(out_path, render_html(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
