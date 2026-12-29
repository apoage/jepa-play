"""J855: Build one offline interactive HTML comparison of four frozen record traces.

Takes a mapping with keys ``clean``, ``confirmed``, ``conflict``, and
``unavailable`` whose values are precomputed result dicts from
``demos.record_check.run_record_check``. Returns self-contained, phone-friendly
HTML with native radio controls so switching needs no network and no script.

Only visible fields from each event are rendered. All strings are HTML-escaped
and no raw JSON is embedded.
"""

from __future__ import annotations

import html
from typing import Any, Mapping, Sequence

CASE_ORDER: tuple[str, ...] = ("clean", "confirmed", "conflict", "unavailable")

CASE_META: Mapping[str, tuple[str, str]] = {
    "clean": ("Clean", "The earlier reports agree. Watch whether Knot requests a second opinion."),
    "confirmed": ("Confirmed", "The earlier reports disagree. A second source confirms the first reading."),
    "conflict": ("Conflict", "The earlier reports disagree. The two sources give opposite readings."),
    "unavailable": ("Unavailable", "The earlier reports disagree. The second source is offline."),
}

_REPLY_SIGNS: Mapping[int, str] = {1: "+", -1: "-", 0: "missing"}


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _format_history(history: Sequence[Any]) -> str:
    parts: list[str] = []
    for item in history:
        if isinstance(item, int) and item in _REPLY_SIGNS:
            parts.append(_REPLY_SIGNS[item])
        else:
            parts.append(str(item))
    return " then ".join(parts) if parts else "none"


def _safe_tile_uri(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    if raw.startswith("data:image/png;base64,"):
        return _esc(raw)
    return ""


def _render_event(event: Mapping[str, Any]) -> str:
    index = int(event["index"])
    text = _esc(event.get("text", ""))
    is_terminal = bool(event.get("terminal", False))
    badge_cls = "badge term" if is_terminal else "badge nonterm"
    badge_text = "terminal" if is_terminal else "step"

    uri = _safe_tile_uri(event.get("tile_uri", ""))
    digest = _esc(event.get("digest", ""))
    if uri:
        alt = f"Latent tile {index} {digest}".strip()
        tile_html = (
            f'<img class="tile" src="{uri}" width="48" height="48" alt="{alt}">'
        )
    else:
        tile_html = '<div class="tile tile-empty" aria-hidden="true"></div>'

    meta_parts: list[str] = []
    row_index = event.get("row_index")
    row_label = event.get("row_label")
    if row_index is not None:
        idx_num = int(row_index)
        if row_label is not None and str(row_label):
            meta_parts.append(f"row {idx_num} {_esc(row_label)}")
        else:
            meta_parts.append(f"row {idx_num}")
    else:
        meta_parts.append("prefix")

    reply_label = event.get("reply_label")
    if reply_label is not None and str(reply_label):
        meta_parts.append(f"reply {_esc(reply_label)}")

    if digest:
        meta_parts.append(f"tile {digest}")

    meta_html = " ".join(f'<span class="meta">{part}</span>' for part in meta_parts)
    return (
        '<li class="event">'
        f"{tile_html}"
        '<div class="body">'
        '<div class="line">'
        f'<span class="idx">#{index}</span>'
        f'<span class="label">{text}</span>'
        f'<span class="{badge_cls}">{badge_text}</span>'
        "</div>"
        f'<div class="details">{meta_html}</div>'
        "</div>"
        "</li>"
    )


def _render_panel(key: str, result: Mapping[str, Any]) -> str:
    label, blurb = CASE_META[key]
    cue = _esc(result.get("cue", ""))
    history_raw = result.get("history", ())
    history_text = _esc(_format_history(history_raw))
    row_count = int(result.get("row_count", 0))
    terminated = bool(result.get("terminated", False))
    status_text = "terminal" if terminated else "open"

    events = result.get("events", ())
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        raise TypeError(f"Case {key!r} events must be a sequence")

    items_html = "\n".join(_render_event(ev) for ev in events)
    step_count = len(events)
    step_word = "step" if step_count == 1 else "steps"

    return (
        f'<section class="panel panel-{key}" aria-label="{_esc(label)} trace">'
        f'<div class="panel-head">'
        f"<h2>{_esc(label)}</h2>"
        f'<p class="blurb">{_esc(blurb)}</p>'
        '<div class="facts">'
        f'<span class="fact">cue <strong>{cue}</strong></span>'
        f'<span class="fact">history <strong>{history_text}</strong></span>'
        f'<span class="fact">{row_count} rows</span>'
        f'<span class="fact">{step_count} {step_word}</span>'
        f'<span class="fact">status <strong>{status_text}</strong></span>'
        "</div>"
        "</div>"
        f'<ol class="events">\n{items_html}\n</ol>'
        "</section>"
    )


def build(cases: Mapping[str, Mapping[str, Any]]) -> str:
    """Build a standalone offline HTML comparison for four precomputed traces."""
    missing = [key for key in CASE_ORDER if key not in cases]
    if missing:
        raise ValueError(f"Missing required case keys: {', '.join(missing)}")

    radios: list[str] = []
    tabs: list[str] = []
    panels: list[str] = []
    for idx, key in enumerate(CASE_ORDER):
        label, _ = CASE_META[key]
        checked = " checked" if idx == 0 else ""
        radios.append(
            f'<input class="tab-radio" type="radio" name="case-tab" '
            f'id="tab-{key}"{checked}>'
        )
        tabs.append(f'<label class="tab-btn" for="tab-{key}">{_esc(label)}</label>')
        panels.append(_render_panel(key, cases[key]))

    radios_html = "\n".join(radios)
    tabs_html = "\n".join(tabs)
    panels_html = "\n".join(panels)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knot - When does it check?</title>
<style>
:root {{
  color-scheme: light dark;
  --bg: #f6f7f9;
  --card: #ffffff;
  --ink: #16181d;
  --muted: #58606d;
  --line: #d8dde6;
  --accent: #1d4ed8;
  --accent-bg: #e8efff;
  --term-bg: #16181d;
  --term-ink: #ffffff;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #111318;
    --card: #1a1d24;
    --ink: #eef0f4;
    --muted: #9aa3b2;
    --line: #2d3340;
    --accent: #7aa2ff;
    --accent-bg: #1f2b47;
    --term-bg: #eef0f4;
    --term-ink: #111318;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 16px;
  font-family: system-ui, -apple-system, sans-serif;
  background: var(--bg);
  color: var(--ink);
  line-height: 1.45;
}}
main {{ max-width: 720px; margin: 0 auto; }}
.kicker {{
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--accent);
  margin: 0 0 2px;
}}
h1 {{ font-size: 1.5rem; margin: 0 0 6px; line-height: 1.2; }}
.lead {{ margin: 0 0 12px; color: var(--muted); font-size: 0.94rem; }}
.notice {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 10px 12px;
  font-size: 0.84rem;
  color: var(--muted);
  margin: 0 0 14px;
}}
.notice p {{ margin: 0 0 4px; }}
.notice p:last-child {{ margin-bottom: 0; }}
.tab-radio {{
  position: absolute;
  opacity: 0;
  pointer-events: none;
}}
.tabs {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 6px;
  margin: 0 0 12px;
}}
.tab-btn {{
  display: block;
  text-align: center;
  padding: 10px 6px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: var(--card);
  font-size: 0.86rem;
  font-weight: 600;
  cursor: pointer;
  user-select: none;
  -webkit-tap-highlight-color: transparent;
}}
#tab-clean:checked ~ .tabs label[for="tab-clean"],
#tab-confirmed:checked ~ .tabs label[for="tab-confirmed"],
#tab-conflict:checked ~ .tabs label[for="tab-conflict"],
#tab-unavailable:checked ~ .tabs label[for="tab-unavailable"] {{
  border-color: var(--accent);
  background: var(--accent-bg);
  color: var(--accent);
}}
.panel {{ display: none; }}
#tab-clean:checked ~ .panels .panel-clean,
#tab-confirmed:checked ~ .panels .panel-confirmed,
#tab-conflict:checked ~ .panels .panel-conflict,
#tab-unavailable:checked ~ .panels .panel-unavailable {{
  display: block;
}}
.panel-head {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 12px;
  margin: 0 0 10px;
}}
.panel-head h2 {{ font-size: 1.05rem; margin: 0 0 2px; }}
.blurb {{ font-size: 0.88rem; color: var(--muted); margin: 0 0 8px; }}
.facts {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.fact {{
  font-size: 0.78rem;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--line);
  color: var(--muted);
}}
.fact strong {{ color: var(--ink); font-weight: 600; }}
ol.events {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }}
li.event {{
  display: flex;
  gap: 10px;
  align-items: center;
  padding: 10px;
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 10px;
}}
.tile {{
  width: 48px;
  height: 48px;
  flex: 0 0 48px;
  border-radius: 6px;
  image-rendering: pixelated;
  border: 1px solid var(--line);
}}
.tile-empty {{ background: var(--bg); }}
.body {{ min-width: 0; flex: 1; }}
.line {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: baseline; }}
.idx {{ font-weight: 700; font-size: 0.8rem; color: var(--muted); }}
.label {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.86rem;
  word-break: break-word;
}}
.details {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 3px;
  font-size: 0.78rem;
  color: var(--muted);
}}
.badge {{
  font-size: 0.7rem;
  padding: 1px 7px;
  border-radius: 999px;
  border: 1px solid var(--line);
  color: var(--muted);
}}
.badge.term {{
  background: var(--term-bg);
  color: var(--term-ink);
  border-color: var(--term-bg);
  font-weight: 600;
}}
@media (max-width: 480px) {{
  body {{ padding: 10px; }}
  .tabs {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .tile {{ width: 40px; height: 40px; flex-basis: 40px; }}
}}
</style>
</head>
<body>
<main>
  <p class="kicker">Knot</p>
  <h1>When does it check?</h1>
  <p class="lead">Knot must compare two readings for the same name. Switch cases to see when it checks the first reading, continues or refuses to answer.</p>
  <div class="notice">
    <p>Four prerecorded traces from one frozen controller. Each color tile comes from its state at that step.</p>
    <p>The task uses a narrow rule. Earlier disagreement calls for verification. A wrong reading with no warning can still fool Knot. No safety guarantee.</p>
  </div>
  <div class="switcher">
    {radios_html}
    <nav class="tabs" aria-label="Case switcher">
      {tabs_html}
    </nav>
    <div class="panels">
      {panels_html}
    </div>
  </div>
</main>
</body>
</html>
"""


def main():
    import argparse
    from pathlib import Path
    from demos.record_check import run_record_check, write_html
    from experiments.live_inspect_replay import load

    parser = argparse.ArgumentParser(description="Build four private controller replays")
    parser.add_argument("fits", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    params = load(args.fits, args.seed)
    cases = {}
    for key, check in zip(CASE_ORDER, (1, 1, -1, None), strict=True):
        history = (1, 1 if key == "clean" else -1)
        rows = [("kitchen", 1, check), ("roof", -1, None), ("kitchen", 1, None)]
        result = run_record_check(params, "kitchen", history, rows, seed=args.seed)
        print(key, [e["action_label"] for e in result["events"]])
        cases[key] = result
    write_html(args.output, build(cases))


if __name__ == "__main__":
    main()
