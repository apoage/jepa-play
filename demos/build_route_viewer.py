"""Offline HTML trace viewer builder for JEPA-play route decisions.

Builds one standalone, responsive, offline HTML file from a list of validated
replay records. No live inference, no external resources, and no package
dependencies beyond the repository (numpy + jepa_play.expression.tile_digest).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from jepa_play.expression import tile_digest

TILE_SIZE = 16
TILE_BYTES = TILE_SIZE * TILE_SIZE * 3
TILE_HEX_LEN = TILE_BYTES * 2

REQUIRED_RECORD_KEYS = frozenset(
    {
        "policy",
        "family",
        "key",
        "query_id",
        "title",
        "explanation",
        "success",
        "segments",
        "actions",
    }
)

REQUIRED_SEGMENT_KEYS = frozenset(
    {
        "query_id",
        "segment_index",
        "text",
        "action",
        "outcome_name",
        "is_terminal",
        "digest",
        "rgb_hex",
    }
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _safe_json_for_script(data: Any) -> str:
    """Serialize data to JSON that cannot break out of a <script> block."""
    raw = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _validate_records(records: Any) -> list[dict[str, Any]]:
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ValueError("records must be a nonempty list")

    validated: list[dict[str, Any]] = []
    for r_idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"record {r_idx} must be a dict")
        missing = REQUIRED_RECORD_KEYS - set(rec.keys())
        if missing:
            raise ValueError(f"record {r_idx} missing keys {sorted(missing)}")

        for str_key in ("policy", "family", "title", "explanation"):
            if not isinstance(rec[str_key], str):
                raise ValueError(f"record {r_idx} field {str_key} must be str")
        if not isinstance(rec["key"], list):
            raise ValueError(f"record {r_idx} field key must be list")
        if not _is_int(rec["query_id"]):
            raise ValueError(f"record {r_idx} field query_id must be int")
        if not isinstance(rec["success"], bool):
            raise ValueError(f"record {r_idx} field success must be bool")
        if not isinstance(rec["actions"], list) or not all(_is_int(a) for a in rec["actions"]):
            raise ValueError(f"record {r_idx} field actions must be list[int]")
        segments = rec["segments"]
        if not isinstance(segments, list) or len(segments) == 0:
            raise ValueError(f"record {r_idx} field segments must be a nonempty list")
        if len(segments) != len(rec["actions"]):
            raise ValueError(
                f"record {r_idx} segment count {len(segments)} != action count {len(rec['actions'])}"
            )

        clean_segments: list[dict[str, Any]] = []
        for s_idx, seg in enumerate(segments):
            if not isinstance(seg, dict):
                raise ValueError(f"record {r_idx} segment {s_idx} must be a dict")
            seg_missing = REQUIRED_SEGMENT_KEYS - set(seg.keys())
            if seg_missing:
                raise ValueError(
                    f"record {r_idx} segment {s_idx} missing keys {sorted(seg_missing)}"
                )
            if not _is_int(seg["query_id"]) or seg["query_id"] != rec["query_id"]:
                raise ValueError(
                    f"record {r_idx} segment {s_idx} query_id mismatch"
                )
            if not _is_int(seg["segment_index"]) or seg["segment_index"] != s_idx:
                raise ValueError(
                    f"record {r_idx} segment {s_idx} expected segment_index {s_idx}"
                )
            if not isinstance(seg["text"], str):
                raise ValueError(f"record {r_idx} segment {s_idx} text must be str")
            if not _is_int(seg["action"]) or seg["action"] != rec["actions"][s_idx]:
                raise ValueError(
                    f"record {r_idx} segment {s_idx} action does not match record actions"
                )
            if not isinstance(seg["outcome_name"], str):
                raise ValueError(
                    f"record {r_idx} segment {s_idx} outcome_name must be str"
                )
            if not isinstance(seg["is_terminal"], bool):
                raise ValueError(
                    f"record {r_idx} segment {s_idx} is_terminal must be bool"
                )
            if not isinstance(seg["digest"], str) or not seg["digest"]:
                raise ValueError(
                    f"record {r_idx} segment {s_idx} digest must be a nonempty str"
                )
            rgb_hex = seg["rgb_hex"]
            if not isinstance(rgb_hex, str) or len(rgb_hex) != TILE_HEX_LEN:
                raise ValueError(
                    f"record {r_idx} segment {s_idx} rgb_hex must be {TILE_HEX_LEN} hex chars"
                )
            try:
                rgb_bytes = bytes.fromhex(rgb_hex)
            except ValueError as exc:
                raise ValueError(
                    f"record {r_idx} segment {s_idx} invalid rgb_hex"
                ) from exc
            if len(rgb_bytes) != TILE_BYTES:
                raise ValueError(
                    f"record {r_idx} segment {s_idx} decoded bytes must be {TILE_BYTES}"
                )
            rgb_arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(
                TILE_SIZE, TILE_SIZE, 3
            )
            expected_digest = tile_digest(rgb_arr)
            if seg["digest"] != expected_digest:
                raise ValueError(
                    f"record {r_idx} segment {s_idx} digest mismatch"
                )

            clean_segments.append(
                {
                    "query_id": seg["query_id"],
                    "segment_index": seg["segment_index"],
                    "text": seg["text"],
                    "action": seg["action"],
                    "outcome_name": seg["outcome_name"],
                    "is_terminal": seg["is_terminal"],
                    "digest": seg["digest"],
                    "rgb_hex": rgb_hex.lower(),
                }
            )

        validated.append(
            {
                "policy": rec["policy"],
                "family": rec["family"],
                "key": rec["key"],
                "query_id": rec["query_id"],
                "title": rec["title"],
                "explanation": rec["explanation"],
                "success": rec["success"],
                "actions": list(rec["actions"]),
                "segments": clean_segments,
            }
        )
    return validated


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Route Decision Trace Viewer</title>
<style>
  :root {
    --bg: #f6f7f9;
    --surface: #ffffff;
    --surface-muted: #eef1f5;
    --border: #d5dbe3;
    --ink: #17202a;
    --ink-muted: #4a5768;
    --accent: #1d4e89;
    --accent-soft: #e6eef8;
    --ok-bg: #e6f4ea;
    --ok-ink: #135d33;
    --ok-border: #a8dab5;
    --fail-bg: #fce8e6;
    --fail-ink: #8c1d18;
    --fail-border: #f5b7b1;
    --focus: #0b57d0;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.5;
  }
  .wrap {
    max-width: 1020px;
    margin: 0 auto;
    padding: 20px 16px 40px;
  }
  header {
    margin-bottom: 18px;
  }
  h1 {
    font-size: 1.5rem;
    line-height: 1.25;
    margin: 0 0 6px;
    letter-spacing: -0.015em;
  }
  .subtitle {
    margin: 0;
    color: var(--ink-muted);
    font-size: 0.95rem;
    max-width: 72ch;
  }
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 14px;
  }
  .case-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    justify-content: space-between;
  }
  .case-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .case-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    border-radius: 7px;
    padding: 6px 10px;
    font: inherit;
    font-size: 0.85rem;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .case-btn:hover { background: var(--surface-muted); }
  .case-btn[aria-pressed="true"] {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }
  .dot.ok { background: var(--ok-ink); }
  .dot.fail { background: var(--fail-ink); }
  .case-select-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.85rem;
    color: var(--ink-muted);
  }
  select {
    font: inherit;
    font-size: 0.85rem;
    color: var(--ink);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    max-width: 240px;
  }
  button:focus-visible, select:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .case-head {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: flex-start;
    justify-content: space-between;
    margin-bottom: 12px;
  }
  .case-title {
    margin: 0 0 4px;
    font-size: 1.15rem;
  }
  .case-meta {
    margin: 0;
    font-size: 0.84rem;
    color: var(--ink-muted);
    font-family: var(--mono);
  }
  .badge {
    display: inline-block;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 0.8rem;
    font-weight: 600;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .badge.ok {
    background: var(--ok-bg);
    color: var(--ok-ink);
    border-color: var(--ok-border);
  }
  .badge.fail {
    background: var(--fail-bg);
    color: var(--fail-ink);
    border-color: var(--fail-border);
  }
  .explanation {
    margin: 0 0 14px;
    color: var(--ink);
    font-size: 0.94rem;
  }
  .stage {
    display: grid;
    grid-template-columns: minmax(220px, 280px) 1fr;
    gap: 18px;
    align-items: start;
  }
  .tile-box {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
    background: var(--surface-muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
  }
  canvas.main-tile {
    width: 100%;
    max-width: 240px;
    aspect-ratio: 1 / 1;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    border: 1px solid var(--border);
    border-radius: 4px;
    background: #111;
    display: block;
  }
  .tile-caption {
    font-family: var(--mono);
    font-size: 0.78rem;
    color: var(--ink-muted);
    text-align: center;
    word-break: break-all;
  }
  .detail-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 10px;
    margin-bottom: 12px;
  }
  .metric {
    background: var(--surface-muted);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
  }
  .metric-label {
    font-size: 0.75rem;
    color: var(--ink-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 2px;
  }
  .metric-val {
    font-family: var(--mono);
    font-size: 0.95rem;
    font-weight: 600;
  }
  .text-box {
    background: #f9fafb;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 10px 12px;
    font-family: var(--mono);
    font-size: 0.88rem;
    margin-bottom: 14px;
    word-break: break-word;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  .ctrl-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    border-radius: 7px;
    padding: 7px 12px;
    font: inherit;
    font-size: 0.86rem;
    cursor: pointer;
  }
  .ctrl-btn:hover:not(:disabled) { background: var(--surface-muted); }
  .ctrl-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .ctrl-btn.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .ctrl-btn.primary:hover:not(:disabled) { background: #163d6c; }
  .step-counter {
    margin-left: auto;
    font-family: var(--mono);
    font-size: 0.82rem;
    color: var(--ink-muted);
  }
  .timeline-title {
    margin: 0 0 10px;
    font-size: 0.9rem;
    color: var(--ink-muted);
    font-weight: 600;
  }
  .timeline {
    display: flex;
    flex-wrap: nowrap;
    gap: 8px;
    overflow-x: auto;
    padding-bottom: 4px;
  }
  .step-btn {
    flex: 0 0 auto;
    width: 104px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    border-radius: 8px;
    padding: 6px;
    text-align: left;
    cursor: pointer;
    font: inherit;
    font-size: 0.76rem;
  }
  .step-btn:hover { background: var(--surface-muted); }
  .step-btn[aria-current="step"] {
    border-color: var(--accent);
    background: var(--accent-soft);
    box-shadow: inset 0 0 0 1px var(--accent);
  }
  .step-thumb {
    width: 100%;
    aspect-ratio: 1 / 1;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    border: 1px solid var(--border);
    border-radius: 3px;
    display: block;
    margin-bottom: 5px;
    background: #111;
  }
  .step-line {
    font-family: var(--mono);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .notes h2 {
    margin: 0 0 8px;
    font-size: 1rem;
  }
  .notes p {
    margin: 0 0 8px;
    font-size: 0.9rem;
    color: var(--ink-muted);
  }
  .notes p:last-child { margin-bottom: 0; }
  .kbd-hint {
    font-size: 0.8rem;
    color: var(--ink-muted);
    margin-top: 8px;
  }
  @media (max-width: 720px) {
    .stage { grid-template-columns: 1fr; }
    .tile-box { padding: 10px; }
    canvas.main-tile { max-width: 210px; }
    .step-counter { margin-left: 0; width: 100%; }
  }
  @media (prefers-reduced-motion: reduce) {
    * { scroll-behavior: auto !important; transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Route Decision Trace Viewer</h1>
    <p class="subtitle">Offline replay of recorded route decisions and matching latent visual tiles. No live training or browser inference runs on this page.</p>
  </header>

  <section class="panel" aria-label="Case selector">
    <div class="case-bar">
      <div class="case-tabs" id="case-tabs"></div>
      <div class="case-select-wrap">
        <label for="case-select">Case</label>
        <select id="case-select" aria-label="Select recorded case"></select>
      </div>
    </div>
  </section>

  <main class="panel" aria-live="polite">
    <div class="case-head">
      <div>
        <h2 class="case-title" id="case-title"></h2>
        <p class="case-meta" id="case-meta"></p>
      </div>
      <span class="badge" id="case-badge"></span>
    </div>
    <p class="explanation" id="case-explanation"></p>

    <div class="stage">
      <div class="tile-box">
        <canvas class="main-tile" id="main-canvas" width="256" height="256" aria-label="Enlarged 16 by 16 latent visual tile"></canvas>
        <div class="tile-caption" id="tile-digest"></div>
      </div>

      <div>
        <div class="detail-grid">
          <div class="metric">
            <div class="metric-label">Segment</div>
            <div class="metric-val" id="m-segment"></div>
          </div>
          <div class="metric">
            <div class="metric-label">Action</div>
            <div class="metric-val" id="m-action"></div>
          </div>
          <div class="metric">
            <div class="metric-label">Outcome</div>
            <div class="metric-val" id="m-outcome"></div>
          </div>
          <div class="metric">
            <div class="metric-label">Terminal</div>
            <div class="metric-val" id="m-terminal"></div>
          </div>
        </div>

        <div class="text-box" id="seg-text" aria-label="Recorded segment text"></div>

        <div class="controls">
          <button class="ctrl-btn" id="btn-prev" type="button">Previous</button>
          <button class="ctrl-btn primary" id="btn-play" type="button">Play</button>
          <button class="ctrl-btn" id="btn-next" type="button">Next</button>
          <button class="ctrl-btn" id="btn-reset" type="button">First</button>
          <span class="step-counter" id="step-counter"></span>
        </div>
        <p class="kbd-hint">Use left and right arrow keys to step, space to play or pause, and home or end to jump.</p>
      </div>
    </div>
  </main>

  <section class="panel" aria-label="Decision timeline">
    <h2 class="timeline-title">Timeline steps</h2>
    <div class="timeline" id="timeline"></div>
  </section>

  <section class="panel notes" aria-label="Provenance notes">
    <h2>Where text and colors come from</h2>
    <p>Fixed labels name each recorded operation. Each 16 by 16 color tile is rendered from the step latent and checked with a digest at build time.</p>
    <p>The controller was supervised with an authored comparison. This viewer is a static replay intended to show both successful and failed traces without claiming general reasoning or natural language ability.</p>
  </section>
</div>

<script id="trace-data" type="application/json">__TRACE_DATA__</script>
<script>
(function () {
  "use strict";
  const records = JSON.parse(document.getElementById("trace-data").textContent);
  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const STEP_MS = reducedMotion ? 1600 : 1000;

  let caseIdx = 0;
  let stepIdx = 0;
  let timer = null;

  const caseTabs = document.getElementById("case-tabs");
  const caseSelect = document.getElementById("case-select");
  const caseTitle = document.getElementById("case-title");
  const caseMeta = document.getElementById("case-meta");
  const caseBadge = document.getElementById("case-badge");
  const caseExplanation = document.getElementById("case-explanation");
  const mainCanvas = document.getElementById("main-canvas");
  const tileDigestEl = document.getElementById("tile-digest");
  const mSegment = document.getElementById("m-segment");
  const mAction = document.getElementById("m-action");
  const mOutcome = document.getElementById("m-outcome");
  const mTerminal = document.getElementById("m-terminal");
  const segText = document.getElementById("seg-text");
  const timeline = document.getElementById("timeline");
  const stepCounter = document.getElementById("step-counter");
  const btnPrev = document.getElementById("btn-prev");
  const btnPlay = document.getElementById("btn-play");
  const btnNext = document.getElementById("btn-next");
  const btnReset = document.getElementById("btn-reset");

  function drawHexTile(canvas, rgbHex) {
    const ctx = canvas.getContext("2d");
    const off = document.createElement("canvas");
    off.width = 16;
    off.height = 16;
    const octx = off.getContext("2d");
    const img = octx.createImageData(16, 16);
    const data = img.data;
    for (let i = 0, p = 0; i < 256; i++, p += 6) {
      const di = i * 4;
      data[di] = parseInt(rgbHex.slice(p, p + 2), 16);
      data[di + 1] = parseInt(rgbHex.slice(p + 2, p + 4), 16);
      data[di + 2] = parseInt(rgbHex.slice(p + 4, p + 6), 16);
      data[di + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  function stopPlay() {
    if (timer !== null) {
      window.clearInterval(timer);
      timer = null;
    }
    btnPlay.textContent = "Play";
  }

  function startPlay() {
    const rec = records[caseIdx];
    if (rec.segments.length <= 1) return;
    if (stepIdx >= rec.segments.length - 1) stepIdx = 0;
    renderStep();
    btnPlay.textContent = "Pause";
    timer = window.setInterval(function () {
      if (stepIdx < records[caseIdx].segments.length - 1) {
        stepIdx += 1;
        renderStep();
      } else {
        stopPlay();
      }
    }, STEP_MS);
  }

  function togglePlay() {
    if (timer !== null) {
      stopPlay();
    } else {
      startPlay();
    }
  }

  function renderCaseButtons() {
    caseTabs.innerHTML = "";
    caseSelect.innerHTML = "";
    records.forEach(function (rec, idx) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "case-btn";
      btn.setAttribute("aria-pressed", idx === caseIdx ? "true" : "false");

      const dot = document.createElement("span");
      dot.className = "dot " + (rec.success ? "ok" : "fail");
      dot.setAttribute("aria-hidden", "true");
      btn.appendChild(dot);

      const label = document.createElement("span");
      label.textContent = "Case " + (idx + 1) + " " + (rec.success ? "Pass" : "Fail");
      btn.appendChild(label);

      btn.addEventListener("click", function () {
        selectCase(idx);
      });
      caseTabs.appendChild(btn);

      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = (idx + 1) + ". " + rec.title;
      if (idx === caseIdx) opt.selected = true;
      caseSelect.appendChild(opt);
    });
  }

  function renderTimeline(rec) {
    timeline.innerHTML = "";
    rec.segments.forEach(function (seg, idx) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "step-btn";
      if (idx === stepIdx) btn.setAttribute("aria-current", "step");

      const thumb = document.createElement("canvas");
      thumb.className = "step-thumb";
      thumb.width = 64;
      thumb.height = 64;
      thumb.setAttribute("aria-hidden", "true");
      drawHexTile(thumb, seg.rgb_hex);
      btn.appendChild(thumb);

      const line1 = document.createElement("div");
      line1.className = "step-line";
      line1.textContent = "Step " + seg.segment_index + " act " + seg.action;
      btn.appendChild(line1);

      const line2 = document.createElement("div");
      line2.className = "step-line";
      line2.textContent = seg.outcome_name + (seg.is_terminal ? " end" : "");
      btn.appendChild(line2);

      btn.addEventListener("click", function () {
        stopPlay();
        stepIdx = idx;
        renderStep();
      });
      timeline.appendChild(btn);
    });
  }

  function renderStep() {
    const rec = records[caseIdx];
    const seg = rec.segments[stepIdx];
    drawHexTile(mainCanvas, seg.rgb_hex);
    tileDigestEl.textContent = "digest " + seg.digest;
    mSegment.textContent = String(seg.segment_index);
    mAction.textContent = String(seg.action);
    mOutcome.textContent = seg.outcome_name;
    mTerminal.textContent = seg.is_terminal ? "Yes" : "No";
    segText.textContent = seg.text;
    stepCounter.textContent = "Step " + (stepIdx + 1) + " of " + rec.segments.length;
    btnPrev.disabled = stepIdx === 0;
    btnReset.disabled = stepIdx === 0;
    btnNext.disabled = stepIdx >= rec.segments.length - 1;
    btnPlay.disabled = rec.segments.length <= 1;

    const buttons = timeline.querySelectorAll(".step-btn");
    buttons.forEach(function (el, idx) {
      if (idx === stepIdx) {
        el.setAttribute("aria-current", "step");
      } else {
        el.removeAttribute("aria-current");
      }
    });
  }

  function renderCase() {
    const rec = records[caseIdx];
    caseTitle.textContent = rec.title;
    caseMeta.textContent =
      "policy " + rec.policy +
      " | family " + rec.family +
      " | query " + rec.query_id +
      " | key [" + rec.key.join(", ") + "]";
    caseBadge.textContent = rec.success ? "Success" : "Failure";
    caseBadge.className = "badge " + (rec.success ? "ok" : "fail");
    caseExplanation.textContent = rec.explanation;

    const tabs = caseTabs.querySelectorAll(".case-btn");
    tabs.forEach(function (el, idx) {
      el.setAttribute("aria-pressed", idx === caseIdx ? "true" : "false");
    });
    caseSelect.value = String(caseIdx);
    renderTimeline(rec);
    renderStep();
  }

  function selectCase(idx) {
    stopPlay();
    caseIdx = idx;
    stepIdx = 0;
    renderCase();
  }

  caseSelect.addEventListener("change", function () {
    selectCase(Number(caseSelect.value));
  });
  btnPrev.addEventListener("click", function () {
    stopPlay();
    if (stepIdx > 0) {
      stepIdx -= 1;
      renderStep();
    }
  });
  btnNext.addEventListener("click", function () {
    stopPlay();
    if (stepIdx < records[caseIdx].segments.length - 1) {
      stepIdx += 1;
      renderStep();
    }
  });
  btnReset.addEventListener("click", function () {
    stopPlay();
    stepIdx = 0;
    renderStep();
  });
  btnPlay.addEventListener("click", togglePlay);

  document.addEventListener("keydown", function (ev) {
    const tag = ev.target && ev.target.tagName ? ev.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      stopPlay();
      if (stepIdx > 0) {
        stepIdx -= 1;
        renderStep();
      }
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      stopPlay();
      if (stepIdx < records[caseIdx].segments.length - 1) {
        stepIdx += 1;
        renderStep();
      }
    } else if (ev.key === "Home") {
      ev.preventDefault();
      stopPlay();
      stepIdx = 0;
      renderStep();
    } else if (ev.key === "End") {
      ev.preventDefault();
      stopPlay();
      stepIdx = records[caseIdx].segments.length - 1;
      renderStep();
    } else if (ev.key === " " && tag !== "button") {
      ev.preventDefault();
      togglePlay();
    }
  });

  renderCaseButtons();
  renderCase();
})();
</script>
</body>
</html>
"""


def build(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Validate records and write a standalone offline HTML route trace viewer."""
    validated = _validate_records(records)
    out = Path(output_path)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing file {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    html = _HTML_TEMPLATE.replace("__TRACE_DATA__", _safe_json_for_script(validated))
    with out.open("x", encoding="utf-8") as fh:
        fh.write(html)
    return out


def examples(path):
    """Select six fixed round 90 RTX episodes from one fit, including a failure."""
    choices = [
        (340, "offline", [0, 1, 0, "branch_hit"], 4, True, "Find the hidden goal",
         "The controller checks the other branch and answers without reading memory."),
        (364, "offline", [3, 1, 0, "branch_hit"], 5, False, "Stop too early",
         "The goal is reachable. After an extra inspection the controller abstains."),
        (242, "connected", [0, 1, 0, "bridge_hit"], 4, True, "Cross with evidence",
         "A read supplies the missing link and the controller reaches the goal."),
        (342, "offline", [0, 1, 0, "bridge_hit"], 5, True, "Disconnect the store",
         "The same bridge requires unavailable evidence. Abstaining is correct."),
        (257, "memory", [501000, 1, 0, 0, "clean"], 4, True, "Use a clean reply",
         "The read supplies usable evidence. The controller advances and answers."),
        (258, "memory", [501000, 1, 0, 0, "conflict"], 5, True, "Face conflicting evidence",
         "The controller withholds an answer when evidence conflicts."),
    ]
    with Path(path).open() as source:
        rows = [json.loads(line) for line in source]
    for q, family, key, terminal, success, title, explanation in choices:
        row = rows[q]
        if (row["policy"], row["query_id"], row["family"], row["key"], row["actions"][-1]) != (
            "rotated_2902", q, family, key, terminal
        ):
            raise ValueError(f"Unexpected round 90 episode {q}")
        yield dict(row, success=success, title=title, explanation=explanation)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the six-case round 90 viewer")
    parser.add_argument("trace")
    parser.add_argument("output")
    args = parser.parse_args()
    build(list(examples(args.trace)), args.output)
