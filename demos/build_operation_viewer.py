"""Build standalone offline HTML operation viewer for J274/J275.

Replays actual chronological J274 ``run_control_expression`` operations and
their matching asynchronous ``LatentVisualRenderer(32, size=16, seed=25)`` RGB
tiles for the first DEV seed 1001 ``return_challenge`` pair (mirrored via J260
if needed so the winner is on the right).

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        taskset -c 6,7 .venv/bin/python -m demos.build_operation_viewer
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import struct
from typing import Any, Mapping
import zlib

import jax
import numpy as np

from experiments.branch_clock import mirror_pair
from experiments.branch_env import (
    ACTION_NAMES,
    BranchEnv,
    DEV_SEED,
    MAX_OPS,
    generate_dev_pairs,
)
from experiments.control_expression import (
    ControlRunResult,
    ControlSegment,
    run_control_expression,
)
from experiments.written_controller import build_params
from jepa_play.expression import (
    ExpressionStream,
    LatentVisualRenderer,
    RenderedTile,
    tile_digest,
)

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "operation-viewer.html"
LATENT_DIM = 32
TILE_SIZE = 16
RENDER_SEED = 25
PAIRS_PER_STRATUM = 2


def _png_data_uri(rgb: np.ndarray) -> str:
    """Encode an RGB uint8 (H, W, 3) array as a deterministic base64 PNG data URI."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB uint8 array, got {arr.shape}")
    height, width, _ = arr.shape
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=9)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _select_pair():
    pairs_by_stratum = generate_dev_pairs(
        seed=DEV_SEED,
        pairs_per_stratum=PAIRS_PER_STRATUM,
    )
    pair = pairs_by_stratum["return_challenge"][0]
    mirrored = False
    if pair.winning_side != 1:
        pair = mirror_pair(pair)
        mirrored = True
    return pair, mirrored


def _verify_and_pack(
    runs: list[tuple[int, str, ControlRunResult]],
    tiles: list[RenderedTile],
    *,
    pair_id: str,
    mirrored: bool,
) -> dict[str, Any]:
    """Verify IDs, ordered coverage, terminal templates, and digests; pack minimal payload."""
    expected_keys = [
        (qid, seg.segment_index)
        for qid, _label, res in runs
        for seg in res.segments
    ]
    actual_keys = [(t.query_id, t.segment_index) for t in tiles]
    if actual_keys != expected_keys:
        raise RuntimeError(
            f"Rendered tile order/IDs mismatch: expected {expected_keys}, got {actual_keys}"
        )

    tile_map: dict[tuple[int, int], RenderedTile] = {}
    for tile in tiles:
        if tile.rgb is None:
            raise RuntimeError(f"Missing RGB payload for tile {(tile.query_id, tile.segment_index)}")
        expected_digest = tile_digest(tile.rgb)
        if tile.digest != expected_digest:
            raise RuntimeError(
                f"Digest mismatch for tile {(tile.query_id, tile.segment_index)}: "
                f"{tile.digest} != {expected_digest}"
            )
        tile_map[(tile.query_id, tile.segment_index)] = tile

    episodes: list[dict[str, Any]] = []
    for qid, label, res in runs:
        if res.query_id != qid:
            raise RuntimeError(f"Run query_id mismatch: {res.query_id} != {qid}")
        if not res.segments:
            raise RuntimeError(f"Episode {qid} emitted no segments")
        indices = [s.segment_index for s in res.segments]
        if indices != list(range(len(res.segments))):
            raise RuntimeError(f"Non-contiguous segment indices in episode {qid}: {indices}")
        if not res.segments[-1].is_terminal:
            raise RuntimeError(f"Last segment of episode {qid} is not terminal")

        steps: list[dict[str, Any]] = []
        for seg in res.segments:
            tile = tile_map[(qid, seg.segment_index)]
            steps.append(
                {
                    "query_id": seg.query_id,
                    "segment_index": seg.segment_index,
                    "action": seg.action,
                    "action_name": ACTION_NAMES[seg.action],
                    "text": seg.text,
                    "outcome_name": seg.outcome_name,
                    "is_terminal": seg.is_terminal,
                    "budget_exhausted": seg.budget_exhausted,
                    "digest": tile.digest,
                    "tile_uri": _png_data_uri(tile.rgb),
                }
            )

        episodes.append(
            {
                "query_id": qid,
                "label": label,
                "step_count": len(steps),
                "max_ops": MAX_OPS,
                "budget_exhausted": res.budget_exhausted,
                "terminal_text": steps[-1]["text"],
                "steps": steps,
            }
        )

    return {
        "pair_id": pair_id,
        "stratum": "return_challenge",
        "dev_seed": DEV_SEED,
        "pairs_per_stratum": PAIRS_PER_STRATUM,
        "mirrored": mirrored,
        "max_ops": MAX_OPS,
        "renderer": {
            "latent_dim": LATENT_DIM,
            "size": TILE_SIZE,
            "seed": RENDER_SEED,
        },
        "episodes": episodes,
    }


def _render_html(payload: dict[str, Any], *, authored: bool, aligned: bool) -> str:
    attribution = ("The search procedure was written directly into the J261 network."
                   if authored else "This replay uses a supplied set of controller weights.")
    if aligned:
        attribution = ("This controller learned from scripted examples with a fixed comparison "
                       "between current and goal vectors (J273, seed 1801).")
    data_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>JEPA-play Operation Viewer (J275)</title>
<style>
  :root {{
    --bg: #f6f7f9;
    --surface: #ffffff;
    --surface-muted: #eef1f5;
    --border: #d5dbe3;
    --text: #1b2430;
    --text-muted: #556272;
    --accent: #22577a;
    --accent-soft: #e4eff6;
    --ok: #1f6f50;
    --ok-soft: #e6f4ee;
    --warn: #8a5300;
    --warn-soft: #fff2dc;
    --danger: #9c2b2b;
    --danger-soft: #fbeaea;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .page {{
    max-width: 1080px;
    margin: 0 auto;
    padding: 24px 18px 40px;
  }}
  header {{
    margin-bottom: 18px;
  }}
  h1 {{
    font-size: 1.45rem;
    margin: 0 0 6px;
    letter-spacing: -0.01em;
  }}
  .subtitle {{
    color: var(--text-muted);
    font-size: 0.94rem;
    margin: 0;
  }}
  .disclosure {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 6px;
    padding: 12px 14px;
    font-size: 0.88rem;
    color: var(--text-muted);
    margin: 16px 0 18px;
  }}
  .disclosure strong {{
    color: var(--text);
  }}
  .controls-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 16px;
  }}
  .btn-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }}
  button {{
    font-family: var(--sans);
    font-size: 0.88rem;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    cursor: pointer;
  }}
  button:hover:not(:disabled) {{
    background: var(--surface-muted);
  }}
  button:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }}
  button.active {{
    background: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
  }}
  button:disabled {{
    opacity: 0.45;
    cursor: not-allowed;
  }}
  .meta-pill {{
    font-family: var(--mono);
    font-size: 0.78rem;
    background: var(--surface-muted);
    color: var(--text-muted);
    padding: 4px 8px;
    border-radius: 4px;
  }}
  .main-grid {{
    display: grid;
    grid-template-columns: 300px 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }}
  @media (max-width: 780px) {{
    .main-grid {{
      grid-template-columns: 1fr;
    }}
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
  }}
  .tile-stage {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
  }}
  .tile-frame {{
    width: 224px;
    height: 224px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: #ffffff;
    padding: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .tile-frame img {{
    width: 100%;
    height: 100%;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    display: block;
    border-radius: 2px;
  }}
  .detail-title {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 0 0 10px;
    font-size: 1.08rem;
  }}
  .badge {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 0.76rem;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 4px;
    background: var(--accent-soft);
    color: var(--accent);
  }}
  .badge.ok {{ background: var(--ok-soft); color: var(--ok); }}
  .badge.warn {{ background: var(--warn-soft); color: var(--warn); }}
  .badge.danger {{ background: var(--danger-soft); color: var(--danger); }}
  .kv-grid {{
    display: grid;
    grid-template-columns: 150px 1fr;
    gap: 6px 12px;
    font-size: 0.9rem;
    margin: 0;
  }}
  .kv-grid dt {{
    color: var(--text-muted);
    font-weight: 600;
  }}
  .kv-grid dd {{
    margin: 0;
    font-family: var(--mono);
    font-size: 0.85rem;
    word-break: break-all;
  }}
  .timeline-card h2 {{
    font-size: 1rem;
    margin: 0 0 10px;
  }}
  .timeline-strip {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(112px, 1fr));
    gap: 10px;
  }}
  .step-card {{
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: 6px;
    padding: 8px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--surface);
    text-align: left;
    cursor: pointer;
    font-weight: 400;
  }}
  .step-card.selected {{
    border-color: var(--accent);
    background: var(--accent-soft);
    box-shadow: 0 0 0 1px var(--accent);
  }}
  .step-card img {{
    width: 100%;
    aspect-ratio: 1 / 1;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    border-radius: 3px;
    border: 1px solid rgba(0, 0, 0, 0.08);
    display: block;
  }}
  .step-card .step-idx {{
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--text-muted);
  }}
  .step-card .step-op {{
    font-family: var(--mono);
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .step-card .step-out {{
    font-size: 0.72rem;
    color: var(--text-muted);
  }}
  .card, .main-grid > *, .meta-pill {{ min-width: 0; overflow-wrap: anywhere; }}
  .detail-title {{ flex-wrap: wrap; }}
  @media (max-width: 520px) {{
    .kv-grid {{ grid-template-columns: 1fr 1fr; }}
    .btn-group {{ flex-wrap: wrap; }}
    .tile-frame {{ max-width: 100%; }}
  }}
  .hint {{
    margin-top: 12px;
    font-size: 0.82rem;
    color: var(--text-muted);
  }}
  kbd {{
    font-family: var(--mono);
    font-size: 0.78rem;
    background: var(--surface-muted);
    border: 1px solid var(--border);
    border-radius: 3px;
    padding: 1px 5px;
  }}
</style>
</head>
<body>
<div class="page">
  <header>
    <h1>When should the search stop?</h1>
    <p class="subtitle">Follow the same controller through two worlds. One has a route to the goal. The other is missing the final link.</p>
  </header>

  <div class="disclosure">
    {attribution} The network chose each operation and the environment executed it.
    Each color tile shows a fixed projection of the 32 values in the controller’s state after that choice.
    The labels are templates. This offline replay uses an illustrative playback speed.
  </div>

  <div class="controls-bar">
    <div class="btn-group" id="episode-buttons" role="tablist" aria-label="Episodes"></div>
    <div class="btn-group" aria-label="Playback controls">
      <button type="button" id="btn-prev" aria-label="Previous step">Prev</button>
      <button type="button" id="btn-play" aria-label="Play or pause replay">Play</button>
      <button type="button" id="btn-next" aria-label="Next step">Next</button>
      <span class="meta-pill" id="meta-summary"></span>
    </div>
  </div>

  <div class="main-grid">
    <section class="card tile-stage" aria-label="Selected latent tile">
      <div class="tile-frame">
        <img id="detail-tile" alt="Selected segment RGB tile">
      </div>
      <div class="meta-pill" id="tile-digest"></div>
    </section>

    <section class="card" aria-label="Selected operation details">
      <h2 class="detail-title">
        <span id="detail-heading"></span>
        <span class="badge" id="detail-badge"></span>
      </h2>
      <p id="explanation" aria-live="polite"></p>
      <dl class="kv-grid" id="detail-kv"></dl>
    </section>
  </div>

  <section class="card timeline-card" aria-label="Operation timeline">
    <h2 id="timeline-title">Timeline</h2>
    <div class="timeline-strip" id="timeline-strip"></div>
    <div class="hint">
      Use <kbd>&larr;</kbd> / <kbd>&rarr;</kbd> step, <kbd>Space</kbd> play/pause,
      <kbd>0</kbd> / <kbd>1</kbd> switch episode.
    </div>
  </section>
</div>

<script id="viewer-data" type="application/json">{data_json}</script>
<script>
(function () {{
  const data = JSON.parse(document.getElementById("viewer-data").textContent);
  let epIndex = 0;
  let stepIndex = 0;
  let timerId = null;

  const epButtonsEl = document.getElementById("episode-buttons");
  const btnPrev = document.getElementById("btn-prev");
  const btnPlay = document.getElementById("btn-play");
  const btnNext = document.getElementById("btn-next");
  const metaSummary = document.getElementById("meta-summary");
  const detailTile = document.getElementById("detail-tile");
  const tileDigest = document.getElementById("tile-digest");
  const detailHeading = document.getElementById("detail-heading");
  const detailBadge = document.getElementById("detail-badge");
  const detailKv = document.getElementById("detail-kv");
  const timelineTitle = document.getElementById("timeline-title");
  const timelineStrip = document.getElementById("timeline-strip");

  function stopPlayback() {{
    if (timerId !== null) {{
      window.clearInterval(timerId);
      timerId = null;
      btnPlay.textContent = "Play";
      btnPlay.classList.remove("active");
    }}
  }}

  function startPlayback() {{
    if (timerId !== null) return;
    const ep = data.episodes[epIndex];
    if (stepIndex >= ep.steps.length - 1) {{
      stepIndex = 0;
      render();
    }}
    btnPlay.textContent = "Pause";
    btnPlay.classList.add("active");
    timerId = window.setInterval(function () {{
      const curEp = data.episodes[epIndex];
      if (stepIndex < curEp.steps.length - 1) {{
        stepIndex += 1;
        render();
      }} else {{
        stopPlayback();
      }}
    }}, 650);
  }}

  function togglePlayback() {{
    if (timerId !== null) stopPlayback();
    else startPlayback();
  }}

  function selectEpisode(idx) {{
    if (idx < 0 || idx >= data.episodes.length) return;
    stopPlayback();
    epIndex = idx;
    stepIndex = 0;
    render();
  }}

  function badgeClass(step) {{
    if (step.budget_exhausted) return "badge danger";
    if (step.is_terminal) return step.action_name === "ANSWER" ? "badge ok" : "badge warn";
    if (step.outcome_name === "restored") return "badge warn";
    return "badge";
  }}

  function render() {{
    const ep = data.episodes[epIndex];
    const step = ep.steps[stepIndex];

    // Episode buttons
    epButtonsEl.innerHTML = "";
    data.episodes.forEach(function (item, idx) {{
      const btn = document.createElement("button");
      btn.type = "button";
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", idx === epIndex ? "true" : "false");
      btn.textContent = "ID " + item.query_id + ": " + item.label + " (" + item.step_count + " ops)";
      if (idx === epIndex) btn.classList.add("active");
      btn.addEventListener("click", function () {{ selectEpisode(idx); }});
      epButtonsEl.appendChild(btn);
    }});

    metaSummary.textContent =
      data.pair_id + (data.mirrored ? " [mirrored]" : "") +
      " | step " + (stepIndex + 1) + "/" + ep.step_count +
      " | cap " + ep.max_ops;

    btnPrev.disabled = stepIndex <= 0;
    btnNext.disabled = stepIndex >= ep.steps.length - 1;

    detailTile.src = step.tile_uri;
    detailTile.alt = "RGB tile for query " + step.query_id + " segment " + step.segment_index;
    tileDigest.textContent = "blake2b-8: " + step.digest;

    detailHeading.textContent = step.text;
    detailBadge.className = badgeClass(step);
    detailBadge.textContent = step.is_terminal
      ? (step.budget_exhausted ? "terminal / cap" : "terminal")
      : step.outcome_name;

    const explanation = {{
      SAVE: "Keep this position so the controller can return to it.",
      RETURN: "Go back to the saved position and reconsider the route.",
      INSPECT_0: "Try the first edge at the current position.",
      INSPECT_1: "Try the second edge at the current position.",
      ANSWER: "Stop and offer the current position as the answer.",
      ABSTAIN: "Stop without proposing an answer."
    }};
    document.getElementById("explanation").textContent = explanation[step.action_name];
    const rows = [
      ["query_id", String(step.query_id)],
      ["segment_index", String(step.segment_index)],
      ["action", step.action_name + " (" + step.action + ")"],
      ["outcome", step.is_terminal && !step.budget_exhausted ? "finished" : step.outcome_name],
      ["is_terminal", String(step.is_terminal)],
      ["budget_exhausted", String(step.budget_exhausted)],
      ["renderer", "LatentVisualRenderer(" + data.renderer.latent_dim + ", size=" + data.renderer.size + ", seed=" + data.renderer.seed + ")"],
    ];
    detailKv.innerHTML = "";
    rows.forEach(function (pair) {{
      const dt = document.createElement("dt");
      dt.textContent = pair[0];
      const dd = document.createElement("dd");
      dd.textContent = pair[1];
      detailKv.appendChild(dt);
      detailKv.appendChild(dd);
    }});

    timelineTitle.textContent =
      "Timeline — ID " + ep.query_id + " (" + ep.label + ", terminal: " + ep.terminal_text + ")";

    timelineStrip.innerHTML = "";
    ep.steps.forEach(function (item, idx) {{
      const card = document.createElement("button");
      card.type = "button";
      card.className = "step-card" + (idx === stepIndex ? " selected" : "");
      card.setAttribute("aria-label", "Select segment " + item.segment_index + " " + item.text);

      const idxEl = document.createElement("div");
      idxEl.className = "step-idx";
      idxEl.textContent = "#" + item.segment_index;

      const img = document.createElement("img");
      img.src = item.tile_uri;
      img.alt = "Tile " + item.segment_index;

      const opEl = document.createElement("div");
      opEl.className = "step-op";
      opEl.textContent = item.text;

      const outEl = document.createElement("div");
      outEl.className = "step-out";
      outEl.textContent = item.is_terminal ? (item.budget_exhausted ? "budget reached" : "finished") : item.outcome_name;

      card.appendChild(idxEl);
      card.appendChild(img);
      card.appendChild(opEl);
      card.appendChild(outEl);
      card.addEventListener("click", function () {{
        stopPlayback();
        stepIndex = idx;
        render();
      }});
      timelineStrip.appendChild(card);
    }});
  }}

  btnPrev.addEventListener("click", function () {{
    stopPlayback();
    if (stepIndex > 0) {{ stepIndex -= 1; render(); }}
  }});
  btnNext.addEventListener("click", function () {{
    stopPlayback();
    const ep = data.episodes[epIndex];
    if (stepIndex < ep.steps.length - 1) {{ stepIndex += 1; render(); }}
  }});
  btnPlay.addEventListener("click", togglePlayback);

  document.addEventListener("keydown", function (ev) {{
    if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) return;
    if (ev.key === "ArrowLeft") {{
      ev.preventDefault();
      stopPlayback();
      if (stepIndex > 0) {{ stepIndex -= 1; render(); }}
    }} else if (ev.key === "ArrowRight") {{
      ev.preventDefault();
      stopPlayback();
      const ep = data.episodes[epIndex];
      if (stepIndex < ep.steps.length - 1) {{ stepIndex += 1; render(); }}
    }} else if (ev.key === " ") {{
      ev.preventDefault();
      togglePlayback();
    }} else if (ev.key === "0") {{
      selectEpisode(0);
    }} else if (ev.key === "1") {{
      selectEpisode(1);
    }}
  }});

  render();
}})();
</script>
</body>
</html>
"""


def build_viewer(
    params: Mapping[str, jax.Array] | None = None,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Build the offline operation viewer HTML from a compatible params mapping.

    When ``params`` is None, uses the authored J261 controller parameters.
    """
    active_params = build_params() if params is None else params
    pair, mirrored = _select_pair()

    renderer = LatentVisualRenderer(LATENT_DIM, size=TILE_SIZE, seed=RENDER_SEED)
    stream = ExpressionStream(renderer.render, keep_tiles=True)
    runs: list[tuple[int, str, ControlRunResult]] = []

    def _noop(_seg: ControlSegment) -> None:
        return None

    try:
        for qid, label, world in (
            (0, "complete", pair.complete),
            (1, "missing", pair.missing),
        ):
            env = BranchEnv(world, max_ops=MAX_OPS)
            result = run_control_expression(
                active_params,
                qid,
                env,
                _noop,
                stream,
                max_ops=MAX_OPS,
            )
            runs.append((qid, label, result))
        tiles = stream.drain()
    finally:
        stream.close()

    payload = _verify_and_pack(
        runs,
        tiles,
        pair_id=pair.pair_id,
        mirrored=mirrored,
    )
    aligned = params is not None and _is_aligned(params)
    html = _render_html(payload, authored=params is None, aligned=aligned)
    out_path = Path(output_path)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _is_aligned(params: Mapping[str, jax.Array]) -> bool:
    from jepa_play.recurrent import param_fingerprint

    report = Path(__file__).resolve().parents[1] / "notes/results/comparison-features.json"
    if not report.exists():
        return False
    entry = json.loads(report.read_text())["fits"]["aligned_s1801"]
    return param_fingerprint(params) == entry["final_fingerprint"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, help="Local J273 aligned seed 1801 checkpoint")
    args = parser.parse_args()
    if args.aligned:
        from experiments.learned_choice import load_params_npz

        params = load_params_npz(args.aligned)
        if not _is_aligned(params):
            parser.error("Expected the archived J273 aligned seed 1801 fingerprint")
        out_path = build_viewer(params, DEFAULT_OUTPUT_PATH.with_name("learned-operations.html"))
    else:
        out_path = build_viewer(output_path=DEFAULT_OUTPUT_PATH)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
