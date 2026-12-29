"""J908-live-demo: Inspect a four-named-report selective-write stream rollout.

Streams authored text labels derived only from the actual tick, action,
row index, visible reply, and write/skip flag returned by
``experiments.record_stream.run_keyed``, paired with one asynchronous latent
RGB tile per emitted segment via ``jepa_play.expression``. Writes a
self-contained HTML replay with escaped text and fails closed on overwrite.

Protocol & limits:
    Narrow sign protocol: four named signed reports (+ / -) feed a learned
    write/skip gate before the record stream runs. This is a narrow sign
    protocol, distinct from general language understanding.
    No oracle or results calculation is performed. No safety guarantee.

CLI:
    python -m demos.selective_report FITS GATES OUT.html \\
        --seed 11 --cue kitchen \\
        --report NAME SIGN --report NAME SIGN \\
        --report NAME SIGN --report NAME SIGN \\
        --row NAME PRIMARY SECONDARY [--row ...]
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from demos.record_check import (
    ACTION_LABELS,
    DEFAULT_LATENT_DIM,
    TERMINAL_ACTIONS,
    format_event_text,
    format_reply,
    parse_row,
    parse_sign,
    rgb_to_png_data_uri,
    write_html,
)
from jepa_play.expression import ExpressionStream, LatentVisualRenderer

EXPECTED_REPORT_COUNT = 4


def _get_live_inspect_load() -> Callable[[Path, int], Any]:
    from experiments.live_inspect_replay import load

    return load


def _get_record_stream_run_keyed() -> Callable[..., Any]:
    from experiments.record_stream import run_keyed

    return run_keyed


def load_gate(gates_dir: Path, seed: int) -> dict[str, np.ndarray]:
    """Load gate arrays (keys ``w`` and ``b``) from ``GATES/endpoint-{seed}.npz``."""
    gate_path = Path(gates_dir) / f"endpoint-{int(seed)}.npz"
    with np.load(gate_path, allow_pickle=False) as data:
        if "w" not in data.files or "b" not in data.files:
            raise KeyError(
                f"Gate file {gate_path.name} must contain keys 'w' and 'b', got {data.files}"
            )
        return {
            "w": np.array(data["w"], copy=True),
            "b": np.array(data["b"], copy=True),
        }


def parse_report(parts: Sequence[str]) -> tuple[str, int]:
    """Parse ``--report NAME SIGN`` into ``(name, sign)``."""
    if len(parts) != 2:
        raise ValueError(f"--report expects NAME SIGN, got {parts!r}")
    name, sign_raw = parts
    if not name:
        raise ValueError("Report name must be non-empty")
    sign = parse_sign(sign_raw, allow_none=False)
    assert sign is not None
    return (name, sign)


def format_write_flag(written: bool | None) -> str:
    """Human-readable label for a prefix write/skip decision or body segment."""
    if written is True:
        return "write"
    if written is False:
        return "skip"
    return "body"


def format_selective_event_text(
    tick: int,
    action: int,
    row_index: int | None,
    reply: int | None,
    written: bool | None,
    row_names: Sequence[str],
    reports: Sequence[tuple[str, int]],
) -> str:
    """Build one single-line authored label using only visible event fields."""
    base = format_event_text(tick, action, row_index, reply, row_names)
    flag = format_write_flag(written)
    if written is not None and 0 <= int(tick) < len(reports):
        r_name, r_sign = reports[int(tick)]
        sign_text = format_reply(r_sign) or str(r_sign)
        return f"[{flag}] report={r_name}({sign_text}) {base}"
    return f"[{flag}] {base}"


def run_selective_report(
    params: Any,
    gate: Mapping[str, Any],
    cue: str,
    reports: Sequence[tuple[str, int]],
    rows: list[tuple[str, int, int | None]],
    *,
    run_fn: Optional[Callable[..., Any]] = None,
    render_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    write_fn: Optional[Callable[[str], None]] = None,
    seed: int = 11,
) -> dict[str, Any]:
    """Run one keyed four-report stream rollout with async latent tile rendering."""
    report_list = list(reports)
    if len(report_list) != EXPECTED_REPORT_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_REPORT_COUNT} reports, got {len(report_list)}"
        )

    runner = _get_record_stream_run_keyed() if run_fn is None else run_fn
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
            written: bool | None,
        ) -> None:
            idx = len(events)
            written_val = None if written is None else bool(written)
            text = format_selective_event_text(
                tick, action, row_index, reply, written_val, row_names, report_list
            )
            is_terminal = int(action) in TERMINAL_ACTIONS
            row_label = (
                row_names[int(row_index)]
                if row_index is not None and 0 <= int(row_index) < len(row_names)
                else None
            )
            report_name: str | None = None
            report_sign: int | None = None
            if written_val is not None and 0 <= int(tick) < len(report_list):
                report_name, report_sign = report_list[int(tick)]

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
                    "written": written_val,
                    "write_label": format_write_flag(written_val),
                    "report_name": report_name,
                    "report_sign": report_sign,
                    "report_sign_label": format_reply(report_sign),
                    "terminal": is_terminal,
                    "text": text,
                }
            )
            if write_fn is not None:
                write_fn(text)
            stream.submit(0, idx, latent)

        runner(params, gate, cue, report_list, rows, emit=emit)

    tiles = stream.results()
    tile_by_index = {tile.segment_index: tile for tile in tiles}
    for event in events:
        tile = tile_by_index.get(event["index"])
        if tile is None:
            raise RuntimeError(f"Missing rendered tile for event index {event['index']}")
        event["digest"] = tile.digest
        event["tile_uri"] = rgb_to_png_data_uri(tile.rgb) if tile.rgb is not None else ""

    return {
        "seed": int(seed),
        "cue": str(cue),
        "reports": [
            {"name": name, "sign": int(sign), "sign_label": format_reply(sign) or str(sign)}
            for name, sign in report_list
        ],
        "row_count": len(rows),
        "row_names": row_names,
        "events": events,
    }


def render_html(result: Mapping[str, Any]) -> str:
    """Render a self-contained, escaped HTML replay for a selective-report rollout."""
    esc = lambda s: html.escape(str(s), quote=True)
    cue_esc = esc(result["cue"])

    report_chips = " ".join(
        f'<span class="chip"><strong>{esc(r["name"])}</strong>: {esc(r["sign_label"])}</span>'
        for r in result["reports"]
    )

    event_items: list[str] = []
    for event in result["events"]:
        written = event["written"]
        if written is True:
            state_cls = "write"
            state_badge = '<span class="badge write">WRITE</span>'
        elif written is False:
            state_cls = "skip"
            state_badge = '<span class="badge skip">SKIP</span>'
        else:
            state_cls = "body"
            state_badge = '<span class="badge body">BODY</span>'

        uri = esc(event.get("tile_uri", ""))
        digest = esc(event.get("digest", ""))
        text = esc(event["text"])
        action_esc = esc(event["action_label"])
        reply_info = (
            f'<span class="meta">reply: <strong>{esc(event["reply_label"])}</strong></span>'
            if event["reply_label"] is not None
            else ""
        )
        report_info = (
            f'<span class="meta">report: <strong>{esc(event["report_name"])}</strong> '
            f'({esc(event["report_sign_label"])})</span>'
            if event.get("report_name") is not None
            else ""
        )
        row_info = (
            f'<span class="meta">row {event["row_index"]}: {esc(event["row_label"])}</span>'
            if event["row_index"] is not None and event["row_label"] is not None
            else (
                f'<span class="meta">row {event["row_index"]}</span>'
                if event["row_index"] is not None
                else '<span class="meta">prefix</span>'
            )
        )
        term_badge = (
            '<span class="badge term">terminal</span>' if event["terminal"] else ""
        )
        event_items.append(
            f'<li class="event {state_cls}">'
            f'<img class="tile" src="{uri}" width="48" height="48" '
            f'alt="Latent tile {event["index"]} ({digest})">'
            f'<div class="content">'
            f'<div class="line"><span class="idx">#{event["index"]}</span> '
            f"{state_badge} "
            f'<span class="label">{text}</span> {term_badge}</div>'
            f'<div class="details">'
            f'<span class="meta">action: <strong>{action_esc}</strong></span> '
            f"{report_info} {row_info} {reply_info} "
            f'<span class="meta">tile {digest}</span></div>'
            f"</div></li>"
        )

    items_html = "\n".join(event_items)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Selective Report Stream · {cue_esc}</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }}
body {{ margin: 0; padding: 12px; max-width: 760px; line-height: 1.4; }}
h1 {{ font-size: 1.15rem; margin: 0 0 6px; }}
.summary {{ font-size: 0.9rem; margin: 6px 0; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }}
.chip {{ font-size: 0.82rem; padding: 2px 8px; border: 1px solid #8886; border-radius: 999px; font-family: ui-monospace, monospace; }}
.note {{ font-size: 0.84rem; padding: 8px 10px; border: 1px solid #8886; border-radius: 6px; margin: 8px 0 12px; }}
ol.events {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }}
li.event {{ display: flex; gap: 10px; align-items: center; padding: 8px; border: 1px solid #8884; border-left: 5px solid #8888; border-radius: 6px; }}
li.event.write {{ border-left-color: #1f883d; background: rgba(31, 136, 61, 0.08); }}
li.event.skip {{ border-left-color: #9a6700; background: rgba(154, 103, 0, 0.07); }}
li.event.body {{ border-left-color: #0969da; background: rgba(9, 105, 218, 0.06); }}
img.tile {{ image-rendering: pixelated; border-radius: 4px; flex: 0 0 48px; }}
.content {{ min-width: 0; flex: 1; }}
.line {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: baseline; }}
.idx {{ font-weight: 600; font-size: 0.84rem; opacity: 0.75; }}
.label {{ font-family: ui-monospace, monospace; font-size: 0.86rem; word-break: break-word; }}
.details {{ font-size: 0.8rem; opacity: 0.85; display: flex; flex-wrap: wrap; gap: 8px; margin-top: 2px; }}
.badge {{ font-size: 0.72rem; font-weight: 700; padding: 1px 6px; border-radius: 999px; border: 1px solid currentColor; }}
.badge.write {{ color: #1f883d; }}
.badge.skip {{ color: #9a6700; }}
.badge.body {{ color: #0969da; }}
.badge.term {{ opacity: 0.9; }}
@media (max-width: 480px) {{
  body {{ padding: 8px; }}
  img.tile {{ width: 40px; height: 40px; flex-basis: 40px; }}
}}
</style>
</head>
<body>
<h1>Selective Report Stream</h1>
<div class="summary">
  cue: <code>{cue_esc}</code> &middot; seed: <code>{int(result["seed"])}</code> &middot;
  rows: <code>{int(result["row_count"])}</code>
</div>
<div class="chips">{report_chips}</div>
<div class="note">
  <strong>Narrow sign protocol:</strong> four named signed reports (+ / -) are gated as write or skip before the stream body.
  This is a narrow sign protocol, distinct from general language.<br>
  <strong>Limits:</strong> replay only; no oracle or results calculation.
</div>
<ol class="events">
{items_html}
</ol>
</body>
</html>
"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m demos.selective_report",
        description=(
            "Inspect a four-named-report selective-write stream rollout with "
            "asynchronous latent RGB tiles and write a self-contained HTML replay."
        ),
    )
    parser.add_argument("fits", type=Path, help="Directory containing policy-<seed>.npz")
    parser.add_argument("gates", type=Path, help="Directory containing endpoint-<seed>.npz")
    parser.add_argument("out", type=Path, help="Fresh output HTML file path")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--cue", type=str, required=True)
    parser.add_argument(
        "--report",
        action="append",
        nargs=2,
        required=True,
        metavar=("NAME", "SIGN"),
        help="Report specification (must be repeated exactly four times)",
    )
    parser.add_argument(
        "--row",
        action="append",
        nargs=3,
        required=True,
        metavar=("NAME", "PRIMARY", "SECONDARY"),
        help="Repeatable row specification; SECONDARY may be 1, -1, or none",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f"Output file already exists: {out_path}")

    if len(args.report) != EXPECTED_REPORT_COUNT:
        parser.error(
            f"--report must be repeated exactly {EXPECTED_REPORT_COUNT} times, "
            f"got {len(args.report)}"
        )

    reports = [parse_report(parts) for parts in args.report]
    rows = [parse_row(parts) for parts in args.row]

    load_fn = _get_live_inspect_load()
    params = load_fn(args.fits, int(args.seed))
    gate = load_gate(args.gates, int(args.seed))
    result = run_selective_report(
        params,
        gate,
        args.cue,
        reports,
        rows,
        write_fn=lambda line: print(line, flush=True),
        seed=int(args.seed),
    )
    write_html(out_path, render_html(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
