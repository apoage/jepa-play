"""Self-contained interactive viewer for three frozen evidence traces (J789).

Accepts ``results`` mapping ``'complete'``, ``'first'``, and ``'second'`` to
outputs from ``inspect_trace.replay`` without importing uncommitted modules.
"""
from __future__ import annotations

import html
import json
import math
from typing import Any, Mapping

import numpy as np

from demos.bookmark import _rgb_to_svg

MODES: tuple[tuple[str, str], ...] = (
    ("complete", "Both available"),
    ("first", "First missing"),
    ("second", "Second missing"),
)
MODE_KEYS: tuple[str, ...] = tuple(k for k, _ in MODES)
_REQUIRED_RESULT_KEYS = ("records", "tiles", "actions", "outcome", "steps")
_REQUIRED_RECORD_KEYS = ("step", "action", "action_name", "cue_dot", "revealed_sign")


def _safe_json_for_script(data: Any) -> str:
    """Serialize JSON safely for embedding inside a HTML <script> tag."""
    return json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")


def _validate_rgb(rgb: Any, mode: str, index: int) -> np.ndarray:
    if rgb is None:
        raise ValueError(f"{mode}: tile[{index}].rgb is missing")
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(
            f"{mode}: tile[{index}].rgb must have shape (H, W, 3), got {arr.shape}"
        )
    return arr


def _validate_trace(mode: str, result: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        raise ValueError(f"{mode}: expected mapping, got {type(result).__name__}")
    for key in _REQUIRED_RESULT_KEYS:
        if key not in result:
            raise ValueError(f"{mode}: missing required key {key!r}")

    records = result["records"]
    tiles = result["tiles"]
    actions = result["actions"]
    n_records = len(records)
    if n_records == 0:
        raise ValueError(f"{mode}: records must not be empty")
    if len(tiles) != n_records:
        raise ValueError(
            f"{mode}: len(tiles)={len(tiles)} does not match len(records)={n_records}"
        )
    if len(actions) != n_records:
        raise ValueError(
            f"{mode}: len(actions)={len(actions)} does not match len(records)={n_records}"
        )
    steps_count = int(result["steps"])
    if steps_count != n_records:
        raise ValueError(
            f"{mode}: steps={steps_count} does not match len(records)={n_records}"
        )

    out_steps: list[dict[str, Any]] = []
    for i, (rec, tile) in enumerate(zip(records, tiles)):
        if not isinstance(rec, Mapping):
            raise ValueError(f"{mode}: records[{i}] must be a mapping")
        for rkey in _REQUIRED_RECORD_KEYS:
            if rkey not in rec:
                raise ValueError(f"{mode}: records[{i}] missing required key {rkey!r}")

        cue_dot = float(rec["cue_dot"])
        revealed_sign = float(rec["revealed_sign"])
        if not math.isfinite(cue_dot) or not math.isfinite(revealed_sign):
            raise ValueError(f"{mode}: records[{i}] contains non-finite numeric values")

        action_code = int(rec["action"])
        if int(actions[i]) != action_code:
            raise ValueError(
                f"{mode}: actions[{i}]={actions[i]} does not match "
                f"records[{i}]['action']={action_code}"
            )

        for attr in ("query_id", "segment_index", "rgb", "digest"):
            if not hasattr(tile, attr):
                raise ValueError(f"{mode}: tiles[{i}] missing attribute {attr!r}")

        query_id = int(tile.query_id)
        segment_index = int(tile.segment_index)
        if query_id != 0 or segment_index != i:
            raise ValueError(
                f"{mode}: tiles[{i}] identity mismatch "
                f"(expected query_id=0, segment_index={i}; "
                f"got query_id={query_id}, segment_index={segment_index})"
            )

        rgb_arr = _validate_rgb(tile.rgb, mode, i)
        svg = _rgb_to_svg(rgb_arr)
        sign_text = f"{revealed_sign:+.0f}" if revealed_sign != 0.0 else "none"

        out_steps.append(
            {
                "step": int(rec["step"]),
                "action": action_code,
                "action_name": str(rec["action_name"]),
                "cue_dot": cue_dot,
                "cue_dot_text": f"{cue_dot:+.4f}",
                "revealed_sign": revealed_sign,
                "sign_text": sign_text,
                "query_id": query_id,
                "segment_index": segment_index,
                "digest": str(tile.digest),
                "svg": svg,
            }
        )

    return {
        "mode": mode,
        "label": dict(MODES)[mode],
        "outcome": str(result["outcome"]),
        "steps": steps_count,
        "items": out_steps,
    }


def _render_initial_markup(traces: dict[str, dict[str, Any]]) -> tuple[str, str, str, str, str]:
    initial = traces["complete"]
    first_step = initial["items"][0]
    tabs_html = []
    for idx, (mode, label) in enumerate(MODES):
        selected = "true" if idx == 0 else "false"
        tabindex = "0" if idx == 0 else "-1"
        tabs_html.append(
            f'<button type="button" role="tab" class="tab" id="tab-{mode}" '
            f'data-mode="{mode}" aria-selected="{selected}" aria-controls="trace-panel" '
            f'tabindex="{tabindex}">{html.escape(label)}</button>'
        )
    max_idx = max(0, initial["steps"] - 1)
    is_terminal = initial["steps"] == 1
    outcome_html = (
        f'<div class="outcome" id="outcome-box" role="status">'
        f'<span class="kicker">Terminal outcome</span> '
        f'<strong id="outcome-text">{html.escape(initial["outcome"])}</strong></div>'
        if is_terminal
        else '<div class="outcome" id="outcome-box" role="status" hidden>'
        '<span class="kicker">Terminal outcome</span> '
        '<strong id="outcome-text"></strong></div>'
    )
    timeline_item = (
        f'<li class="tl-item current">'
        f'<span class="tl-idx">01</span> '
        f'<span class="tl-act">{html.escape(first_step["action_name"])}</span> '
        f'<span class="tl-meta">({first_step["action"]})</span>'
        f"</li>"
    )
    return (
        "".join(tabs_html),
        first_step["svg"],
        outcome_html,
        timeline_item,
        str(max_idx),
    )


def page(results: Mapping[str, Any]) -> str:
    """Build a self-contained offline HTML viewer for the 3 frozen evidence traces."""
    if not isinstance(results, Mapping):
        raise ValueError(f"results must be a mapping, got {type(results).__name__}")
    missing = [m for m in MODE_KEYS if m not in results]
    if missing:
        raise ValueError(f"results missing required mode(s): {', '.join(missing)}")

    traces = {mode: _validate_trace(mode, results[mode]) for mode in MODE_KEYS}
    payload_json = _safe_json_for_script({"modes": list(MODE_KEYS), "traces": traces})

    tabs_html, init_svg, outcome_html, init_timeline, init_max = _render_initial_markup(traces)
    init = traces["complete"]
    s0 = init["items"][0]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evidence Trace Viewer (J789)</title>
<style>
  :root {{
    --bg: #f6f5f0;
    --surface: #ffffff;
    --surface-muted: #efeee8;
    --ink: #172c33;
    --ink-soft: #486469;
    --accent: #28665e;
    --accent-soft: #e6f0ee;
    --border: #d9ddd4;
    --radius: 12px;
    --font-serif: Georgia, "Iowan Old Style", "Times New Roman", serif;
    --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 2rem 1.25rem 3.5rem;
    background: var(--bg);
    color: var(--ink);
    font: 16px/1.5 var(--font-sans);
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    max-width: 860px;
    margin: 0 auto;
  }}
  .kicker {{
    display: inline-block;
    font: 700 0.72rem/1 var(--font-sans);
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent);
  }}
  header {{
    margin-bottom: 1.5rem;
    padding-bottom: 1.1rem;
    border-bottom: 1px solid var(--border);
  }}
  h1 {{
    font: 600 clamp(1.65rem, 4vw, 2.35rem)/1.12 var(--font-serif);
    letter-spacing: -0.02em;
    margin: 0.35rem 0 0.45rem;
  }}
  .lead {{
    margin: 0;
    color: var(--ink-soft);
    font-size: 0.95rem;
    max-width: 68ch;
  }}
  .tablist {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 1.25rem 0 1rem;
  }}
  .tab {{
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    border-radius: 999px;
    padding: 0.5rem 1rem;
    font: 600 0.9rem/1 var(--font-sans);
    cursor: pointer;
    transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
  }}
  .tab:hover {{
    border-color: var(--accent);
  }}
  .tab[aria-selected="true"] {{
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }}
  .tab:focus-visible, .btn:focus-visible, input[type="range"]:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }}
  .panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem;
  }}
  .controls {{
    display: grid;
    grid-template-columns: auto 1fr auto;
    align-items: center;
    gap: 0.75rem;
    padding-bottom: 1rem;
    margin-bottom: 1.1rem;
    border-bottom: 1px solid var(--border);
  }}
  .btn {{
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface-muted);
    color: var(--ink);
    border-radius: 8px;
    padding: 0.45rem 0.9rem;
    font: 600 0.88rem/1 var(--font-sans);
    cursor: pointer;
  }}
  .btn:disabled {{
    opacity: 0.45;
    cursor: not-allowed;
  }}
  .slider-wrap {{
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
  }}
  .slider-meta {{
    display: flex;
    justify-content: space-between;
    font: 600 0.8rem/1 var(--font-mono);
    color: var(--ink-soft);
  }}
  input[type="range"] {{
    width: 100%;
    accent-color: var(--accent);
  }}
  .stage {{
    display: grid;
    grid-template-columns: minmax(140px, 210px) 1fr;
    gap: 1.25rem;
    align-items: start;
  }}
  .tile-box {{
    background: var(--surface-muted);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.65rem;
  }}
  .tile-box svg {{
    display: block;
    width: 100%;
    height: auto;
    border-radius: 6px;
  }}
  .tile-meta {{
    margin-top: 0.5rem;
    font: 0.74rem/1.35 var(--font-mono);
    color: var(--ink-soft);
    overflow-wrap: anywhere;
  }}
  .decision h2 {{
    font: 600 1.45rem/1.2 var(--font-serif);
    margin: 0.25rem 0 0.65rem;
  }}
  .metrics {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 0.65rem;
    margin: 0 0 0.9rem;
  }}
  .metric {{
    background: var(--surface-muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.55rem 0.7rem;
  }}
  .metric dt {{
    font: 700 0.68rem/1 var(--font-sans);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-soft);
    margin-bottom: 0.25rem;
  }}
  .metric dd {{
    margin: 0;
    font: 600 0.98rem/1.2 var(--font-mono);
    color: var(--ink);
  }}
  .outcome {{
    margin-top: 0.85rem;
    padding: 0.7rem 0.9rem;
    border-radius: 8px;
    background: var(--accent-soft);
    border: 1px solid #bcd4cf;
    font-size: 0.95rem;
  }}
  .timeline-wrap {{
    margin-top: 1.25rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
  }}
  .timeline {{
    list-style: none;
    margin: 0.55rem 0 0;
    padding: 0;
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
  }}
  .tl-item {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.3rem 0.6rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface-muted);
    font: 0.8rem/1 var(--font-mono);
    color: var(--ink);
  }}
  .tl-item.current {{
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }}
  .tl-meta {{ opacity: 0.8; }}
  footer {{
    margin-top: 1.25rem;
    padding: 0.95rem 1.1rem;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: var(--surface);
    font-size: 0.86rem;
    color: var(--ink-soft);
  }}
  footer p {{ margin: 0.3rem 0; }}
  @media (max-width: 640px) {{
    .stage {{ grid-template-columns: 1fr; }}
    .controls {{ grid-template-columns: 1fr 1fr; }}
    .slider-wrap {{ grid-column: 1 / -1; order: -1; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <span class="kicker">KNOT / RECURRENT CONTROL · 156</span>
    <h1>When should Knot answer?</h1>
    <p class="lead">Knot can inspect twice. It needs two signs to decide whether they match. Switch scenarios to see what the same controller does when an inspection yields nothing.</p>
  </header>

  <div class="tablist" role="tablist" aria-label="Observation scenario">{tabs_html}</div>

  <main class="panel" id="trace-panel" role="tabpanel" aria-labelledby="tab-complete">
    <div class="controls">
      <button type="button" class="btn" id="btn-back" disabled>Back</button>
      <div class="slider-wrap">
        <div class="slider-meta">
          <span id="step-label">Step 1 of {init["steps"]}</span>
          <span id="mode-label">{html.escape(init["label"])}</span>
        </div>
        <label for="step-slider" class="sr-only" style="position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)">Decision step</label>
        <input type="range" id="step-slider" min="0" max="{init_max}" value="0" step="1">
      </div>
      <button type="button" class="btn" id="btn-next" {"disabled" if init["steps"] <= 1 else ""}>Next</button>
    </div>

    <div class="stage">
      <div class="tile-box">
        <div id="tile-svg">{init_svg}</div>
        <div class="tile-meta" id="tile-meta">query_id={s0["query_id"]} &middot; seg={s0["segment_index"]}<br>digest={html.escape(s0["digest"])}</div>
      </div>

      <section class="decision" aria-live="polite">
        <span class="kicker" id="decision-kicker">Decision {s0["segment_index"] + 1:02d} &middot; tick {s0["step"]}</span>
        <h2 id="action-title">{html.escape(s0["action_name"])} <span style="font-size:0.9rem;color:var(--ink-soft);font-family:var(--font-mono)">({s0["action"]})</span></h2>
        <dl class="metrics">
          <div class="metric">
            <dt>Public cue dot</dt>
            <dd id="cue-dot">{html.escape(s0["cue_dot_text"])}</dd>
          </div>
          <div class="metric">
            <dt>Revealed sign</dt>
            <dd id="revealed-sign">{html.escape(s0["sign_text"])}</dd>
          </div>
          <div class="metric">
            <dt>Action code</dt>
            <dd id="action-code">{s0["action"]}</dd>
          </div>
        </dl>
        {outcome_html}
      </section>
    </div>

    <div class="timeline-wrap">
      <span class="kicker">Decisions so far</span>
      <ol class="timeline" id="timeline">{init_timeline}</ol>
    </div>
  </main>

  <footer>
    <p>This replay uses one frozen checkpoint and template text. No live training occurs. The outcome appears at the final step.</p>
    <p>The color tile shows the recurrent state after each decision. The cue score measures how closely the current observation matches the search key.</p>
  </footer>
</div>

<script type="application/json" id="evidence-data">{payload_json}</script>
<script>
(function () {{
  const raw = document.getElementById("evidence-data").textContent;
  const data = JSON.parse(raw);
  const modes = data.modes;
  const traces = data.traces;

  let currentMode = "complete";
  let currentStep = 0;

  const panel = document.getElementById("trace-panel");
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const slider = document.getElementById("step-slider");
  const btnBack = document.getElementById("btn-back");
  const btnNext = document.getElementById("btn-next");
  const stepLabel = document.getElementById("step-label");
  const modeLabel = document.getElementById("mode-label");
  const tileSvg = document.getElementById("tile-svg");
  const tileMeta = document.getElementById("tile-meta");
  const decisionKicker = document.getElementById("decision-kicker");
  const actionTitle = document.getElementById("action-title");
  const cueDot = document.getElementById("cue-dot");
  const revealedSign = document.getElementById("revealed-sign");
  const actionCode = document.getElementById("action-code");
  const outcomeBox = document.getElementById("outcome-box");
  const outcomeText = document.getElementById("outcome-text");
  const timeline = document.getElementById("timeline");

  function render() {{
    const trace = traces[currentMode];
    const maxIdx = trace.items.length - 1;
    if (currentStep > maxIdx) currentStep = maxIdx;
    if (currentStep < 0) currentStep = 0;

    const item = trace.items[currentStep];
    tabs.forEach((tab) => {{
      const active = tab.dataset.mode === currentMode;
      tab.setAttribute("aria-selected", active ? "true" : "false");
      tab.tabIndex = active ? 0 : -1;
    }});
    panel.setAttribute("aria-labelledby", "tab-" + currentMode);

    slider.max = String(maxIdx);
    slider.value = String(currentStep);
    btnBack.disabled = currentStep <= 0;
    btnNext.disabled = currentStep >= maxIdx;

    stepLabel.textContent = "Step " + (currentStep + 1) + " of " + trace.items.length;
    modeLabel.textContent = trace.label;

    tileSvg.innerHTML = item.svg;
    tileMeta.textContent = "";
    tileMeta.appendChild(document.createTextNode("query_id=" + item.query_id + " \u00b7 seg=" + item.segment_index));
    tileMeta.appendChild(document.createElement("br"));
    tileMeta.appendChild(document.createTextNode("digest=" + item.digest));

    decisionKicker.textContent = "Decision " + String(item.segment_index + 1).padStart(2, "0") + " \u00b7 tick " + item.step;
    actionTitle.textContent = "";
    actionTitle.appendChild(document.createTextNode(item.action_name + " "));
    const codeSpan = document.createElement("span");
    codeSpan.style.fontSize = "0.9rem";
    codeSpan.style.color = "var(--ink-soft)";
    codeSpan.style.fontFamily = "var(--font-mono)";
    codeSpan.textContent = "(" + item.action + ")";
    actionTitle.appendChild(codeSpan);

    cueDot.textContent = item.cue_dot_text;
    revealedSign.textContent = item.sign_text;
    actionCode.textContent = String(item.action);

    if (currentStep === maxIdx) {{
      outcomeText.textContent = trace.outcome;
      outcomeBox.hidden = false;
    }} else {{
      outcomeText.textContent = "";
      outcomeBox.hidden = true;
    }}

    timeline.textContent = "";
    for (let i = 0; i <= currentStep; i++) {{
      const entry = trace.items[i];
      const li = document.createElement("li");
      li.className = "tl-item" + (i === currentStep ? " current" : "");
      const idxSpan = document.createElement("span");
      idxSpan.className = "tl-idx";
      idxSpan.textContent = String(i + 1).padStart(2, "0");
      const actSpan = document.createElement("span");
      actSpan.className = "tl-act";
      actSpan.textContent = entry.action_name;
      const metaSpan = document.createElement("span");
      metaSpan.className = "tl-meta";
      metaSpan.textContent = "(" + entry.action + ")";
      li.appendChild(idxSpan);
      li.appendChild(document.createTextNode(" "));
      li.appendChild(actSpan);
      li.appendChild(document.createTextNode(" "));
      li.appendChild(metaSpan);
      timeline.appendChild(li);
    }}
  }}

  tabs.forEach((tab, idx) => {{
    tab.addEventListener("click", () => {{
      currentMode = tab.dataset.mode;
      render();
    }});
    tab.addEventListener("keydown", (ev) => {{
      let nextIdx = null;
      if (ev.key === "ArrowRight") nextIdx = (idx + 1) % modes.length;
      else if (ev.key === "ArrowLeft") nextIdx = (idx - 1 + modes.length) % modes.length;
      else if (ev.key === "Home") nextIdx = 0;
      else if (ev.key === "End") nextIdx = modes.length - 1;
      if (nextIdx !== null) {{
        ev.preventDefault();
        currentMode = modes[nextIdx];
        render();
        tabs[nextIdx].focus();
      }}
    }});
  }});

  slider.addEventListener("input", () => {{
    currentStep = Number(slider.value);
    render();
  }});
  btnBack.addEventListener("click", () => {{
    if (currentStep > 0) {{
      currentStep -= 1;
      render();
    }}
  }});
  btnNext.addEventListener("click", () => {{
    const maxIdx = traces[currentMode].items.length - 1;
    if (currentStep < maxIdx) {{
      currentStep += 1;
      render();
    }}
  }});

  render();
}})();
</script>
</body>
</html>
"""


def main():
    """Build three paired traces from the same five-action checkpoint."""
    import argparse
    from pathlib import Path
    from demos import inspect_trace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=785500)
    args = parser.parse_args()
    params = inspect_trace.load_policy_params(args.checkpoint)
    episode = inspect_trace.select_episode(args.seed, 4, 2, 1, -1)
    results = {}
    for mode in MODE_KEYS:
        print(mode, flush=True)
        results[mode] = inspect_trace.replay(
            params, episode, lambda line: print(line, flush=True), mode=mode
        )
    args.output.write_text(page(results), encoding="utf-8")


if __name__ == "__main__":
    main()
