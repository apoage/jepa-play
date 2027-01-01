"""Express actual offline and connected J42 plans as text and latent tiles (J43).

Pairs one readable text segment per accepted predicted step (or one explicit
uncertainty segment on refusal) with a copy of the actual predicted 12D state
submitted asynchronously to ExpressionStream without waiting on rendering.

This is a bounded integration test on J42 seed 62, first 12 shuffled queries
in order (offline first, then connected with the same frozen EM maps).
"""
from __future__ import annotations

import argparse
import base64
from functools import partial
import html
import json
from pathlib import Path
import struct
import time
from typing import Any, Callable
import zlib

import jax
import jax.numpy as jnp
import numpy as np

from experiments.anonymous_suffix import (
    MIN_CLUSTER_SIZE,
    N_EM_ROUNDS,
    N_RESTARTS,
    align_clusters_by_demo_overlap,
    fit_em_mixture,
    make_initial_assignments,
    make_solve_keys,
    mix_local_demos,
)
from experiments.hidden_suffix import (
    SUFFIXES,
    TIE_ATOL,
    JaxActionStore,
    build_local_operator,
    make_query_combinations,
)
from experiments.missing_action import build_external_system
from experiments.offline_routing import (
    ANGLE_THRESHOLD_RAD,
    generate_paired_routing_queries,
    select_local_plan_with_veto,
    select_retrieved_plan_with_veto,
)
from experiments.reverse_key import (
    ANISO_SCALES,
    DIM,
    N_EXT_PER_MAP,
    N_INDEXED,
    NOISE_STD,
    RIDGE,
    _unit_vec_jax,
    draw_paired_data,
)
from jepa_play.expression import (
    ExpressionStream,
    LatentVisualRenderer,
    RenderedTile,
    TextSegment,
    tile_digest,
)
from jepa_play.response import emit_response_segment, render_state

SEED = 62
N_DEMO_QUERIES = 12
RENDERER_SIZE = 48
RENDERER_SEED = 25
LOCAL_LABELS: tuple[str, str] = ("A", "B")
J42_REFERENCE_PATH = Path("notes/results/offline-routing.json")
RESULTS_DIR = Path("notes/results")
JSON_PATH = RESULTS_DIR / "plan-stream.json"
MD_PATH = RESULTS_DIR / "plan-stream.md"


class _QueryRecordingStore:
    """Per-query store wrapper remembering only maps actually returned by lookup."""

    def __init__(self, inner: JaxActionStore):
        self._inner = inner
        self._seen: dict[str, np.ndarray] = {}

    @property
    def lookup_calls(self) -> int:
        return int(self._inner.lookup_calls)

    def seen_maps(self) -> dict[str, np.ndarray]:
        return dict(self._seen)

    def lookup(self, start: np.ndarray, desired_out: np.ndarray) -> tuple[str, np.ndarray] | None:
        hit = self._inner.lookup(start, desired_out)
        if hit is not None:
            oid, w_e = hit
            if oid not in self._seen:
                self._seen[oid] = np.array(w_e, dtype=np.float64, copy=True)
        return hit


def _predict_local_states(
    start: np.ndarray,
    pick: list[int],
    w_fwd_pair: tuple[np.ndarray, np.ndarray],
) -> list[np.ndarray]:
    """Compute intermediate/final 12D states: start @ W_c, @ W_a, @ W_b (JAX x64)."""
    s = jnp.asarray(start, dtype=jnp.float64)
    w_fwd = (
        jnp.asarray(w_fwd_pair[0], dtype=jnp.float64),
        jnp.asarray(w_fwd_pair[1], dtype=jnp.float64),
    )
    states: list[np.ndarray] = []
    cur = s
    for idx in pick:
        cur = cur @ w_fwd[int(idx)]
        states.append(np.asarray(cur, dtype=np.float64).copy())
    return states


def _predict_retrieved_states(
    start: np.ndarray,
    oid: str,
    suffix: tuple[int, int],
    returned_maps: dict[str, np.ndarray],
    w_fwd_pair: tuple[np.ndarray, np.ndarray],
) -> list[np.ndarray]:
    """Compute intermediate/final 12D states: start @ W_e, @ W_a, @ W_b (JAX x64)."""
    s = jnp.asarray(start, dtype=jnp.float64)
    w_e = jnp.asarray(returned_maps[oid], dtype=jnp.float64)
    w_fwd = (
        jnp.asarray(w_fwd_pair[0], dtype=jnp.float64),
        jnp.asarray(w_fwd_pair[1], dtype=jnp.float64),
    )
    s1 = s @ w_e
    s2 = s1 @ w_fwd[int(suffix[0])]
    s3 = s2 @ w_fwd[int(suffix[1])]
    return [
        np.asarray(s1, dtype=np.float64).copy(),
        np.asarray(s2, dtype=np.float64).copy(),
        np.asarray(s3, dtype=np.float64).copy(),
    ]


def _local_step_text(step_idx: int, cluster_idx: int) -> str:
    return f"Step {step_idx + 1} · Apply local {LOCAL_LABELS[int(cluster_idx)]}."


def _external_step_text(step_idx: int, op_id: str) -> str:
    return f"Step {step_idx + 1} · Apply external {op_id}."


def _refusal_text(mode: str, reason: str) -> str:
    if reason == "tie":
        return "I can’t choose between equally good plans."
    if mode == "offline":
        return "I couldn’t find a close enough local plan."
    return "I’m still uncertain after checking the store."


def _emit_segment(
    segments: list[TextSegment],
    states: list[np.ndarray],
    stream: ExpressionStream | None,
    *,
    query_id: int,
    segment_index: int,
    text: str,
    action: int | None,
    key: str,
    returned: str | None,
    is_unknown: bool,
    latent: np.ndarray,
    on_text: Callable[[TextSegment], None] | None,
) -> None:
    seg = TextSegment(
        query_id=query_id,
        segment_index=segment_index,
        text=text,
        action=action,
        key=key,
        returned=returned,
        is_unknown=is_unknown,
    )
    state_copy = np.array(latent, dtype=np.float64, copy=True)

    def deliver(_):
        segments.append(seg)
        states.append(state_copy)
        if on_text is not None:
            on_text(seg)

    emit_response_segment(stream, response_id=query_id, segment_index=segment_index,
                          text=text, latent=state_copy, source="J42 plan state",
                          authorship="host template", deliver=deliver)


def run_batch(
    starts: np.ndarray,
    goals: np.ndarray,
    w_fwd_pair: tuple[np.ndarray, np.ndarray],
    key_pair: tuple[np.ndarray, np.ndarray],
    store: JaxActionStore | None,
    *,
    render_fn: Callable[[np.ndarray], np.ndarray] | None = render_state,
    keep_tiles: bool = True,
    on_text: Callable[[TextSegment], None] | None = None,
    tie_atol: float = TIE_ATOL,
    angle_threshold: float = ANGLE_THRESHOLD_RAD,
) -> dict[str, Any]:
    """Run offline then connected routing over a batch of queries.

    When render_fn is None, runs the exact same computation without visual submission
    (text-only control). Otherwise submits each emitted segment's predicted 12D state
    to ExpressionStream without waiting, and drains only after all responses finish.
    """
    n_queries = int(starts.shape[0])
    key_j = (
        jnp.asarray(key_pair[0], dtype=jnp.float64),
        jnp.asarray(key_pair[1], dtype=jnp.float64),
    )

    segments: list[TextSegment] = []
    states: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    offline_decisions: list[dict[str, Any]] = []

    stream = ExpressionStream(render_fn, keep_tiles=keep_tiles) if render_fn is not None else None
    t0 = time.perf_counter()

    emit = partial(_emit_segment, on_text=on_text)
    if store is None:
        raise ValueError("store is required for connected mode")
    store.reset_counter()
    # Phase 1: Offline mode (no store access).
    for q_idx in range(n_queries):
        query_id = q_idx
        dec = select_local_plan_with_veto(
            starts[q_idx],
            goals[q_idx],
            w_fwd_pair,
            tie_atol=tie_atol,
            angle_threshold=angle_threshold,
        )
        offline_decisions.append(dec)

        seg_texts: list[str] = []
        if dec["accepted"]:
            pick = [int(x) for x in dec["pick"]]
            step_states = _predict_local_states(starts[q_idx], pick, w_fwd_pair)
            for s_idx, (c_idx, st) in enumerate(zip(pick, step_states, strict=True)):
                txt = _local_step_text(s_idx, c_idx)
                seg_texts.append(txt)
                emit(
                    segments,
                    states,
                    stream,
                    query_id=query_id,
                    segment_index=s_idx,
                    text=txt,
                    action=c_idx,
                    key="offline_local",
                    returned=f"local_{LOCAL_LABELS[c_idx]}",
                    is_unknown=False,
                    latent=st,
                )
        else:
            txt = _refusal_text("offline", str(dec["reason"]))
            seg_texts.append(txt)
            emit(
                segments,
                states,
                stream,
                query_id=query_id,
                segment_index=0,
                text=txt,
                action=None,
                key="offline_refusal",
                returned=None,
                is_unknown=True,
                latent=starts[q_idx],
            )

        records.append(
            {
                "query_id": query_id,
                "mode": "offline",
                "query_index": q_idx,
                "route": "local_accept" if dec["accepted"] else "offline_abstain",
                "accepted": bool(dec["accepted"]),
                "reason": str(dec["reason"]),
                "pick": [int(x) for x in dec["pick"]] if dec["pick"] is not None else None,
                "angle_rad": float(dec["angle_rad"]) if dec["angle_rad"] is not None else None,
                "calls": 0,
                "returned_ids": [],
                "n_segments": len(seg_texts),
                "texts": seg_texts,
            }
        )

    # Phase 2: Connected mode (same frozen maps, store wrapped per query only on abstention).
    offline_calls = int(store.lookup_calls)
    store.reset_counter()
    for q_idx in range(n_queries):
        query_id = n_queries + q_idx
        off = offline_decisions[q_idx]
        seg_texts = []

        if off["accepted"]:
            pick = [int(x) for x in off["pick"]]
            step_states = _predict_local_states(starts[q_idx], pick, w_fwd_pair)
            for s_idx, (c_idx, st) in enumerate(zip(pick, step_states, strict=True)):
                txt = _local_step_text(s_idx, c_idx)
                seg_texts.append(txt)
                emit(
                    segments,
                    states,
                    stream,
                    query_id=query_id,
                    segment_index=s_idx,
                    text=txt,
                    action=c_idx,
                    key="local_preserved",
                    returned=f"local_{LOCAL_LABELS[c_idx]}",
                    is_unknown=False,
                    latent=st,
                )
            records.append(
                {
                    "query_id": query_id,
                    "mode": "connected",
                    "query_index": q_idx,
                    "route": "local_preserved",
                    "accepted": True,
                    "reason": "local_preserved",
                    "pick": ["local", pick[0], pick[1], pick[2]],
                    "angle_rad": float(off["angle_rad"]) if off["angle_rad"] is not None else None,
                    "calls": 0,
                    "returned_ids": [],
                    "n_segments": len(seg_texts),
                    "texts": seg_texts,
                }
            )
            continue

        # Offline abstained: wrap store for this query only.
        q_store = _QueryRecordingStore(store)
        s_i = starts[q_idx]
        g_i = jnp.asarray(goals[q_idx], dtype=jnp.float64)
        returned_ids: list[str | None] = []
        calls_before = q_store.lookup_calls

        for a, b in SUFFIXES:
            desired_out = _unit_vec_jax(g_i @ key_j[b] @ key_j[a])
            hit = q_store.lookup(s_i, np.asarray(desired_out))
            returned_ids.append(None if hit is None else str(hit[0]))

        calls_used = q_store.lookup_calls - calls_before
        seen_maps = q_store.seen_maps()
        dec = select_retrieved_plan_with_veto(
            s_i,
            goals[q_idx],
            seen_maps,
            w_fwd_pair,
            tie_atol=tie_atol,
            angle_threshold=angle_threshold,
        )
        route = "retrieved_accept" if dec["accepted"] else "retrieved_abstain"

        if dec["accepted"]:
            oid, a_idx, b_idx = str(dec["pick"][0]), int(dec["pick"][1]), int(dec["pick"][2])
            step_states = _predict_retrieved_states(s_i, oid, (a_idx, b_idx), seen_maps, w_fwd_pair)
            step_meta = [
                (0, _external_step_text(0, oid), None, oid),
                (1, _local_step_text(1, a_idx), a_idx, f"local_{LOCAL_LABELS[a_idx]}"),
                (2, _local_step_text(2, b_idx), b_idx, f"local_{LOCAL_LABELS[b_idx]}"),
            ]
            for (s_idx, txt, act, ret), st in zip(step_meta, step_states, strict=True):
                seg_texts.append(txt)
                emit(
                    segments,
                    states,
                    stream,
                    query_id=query_id,
                    segment_index=s_idx,
                    text=txt,
                    action=act,
                    key="retrieved_step",
                    returned=ret,
                    is_unknown=False,
                    latent=st,
                )
        else:
            txt = _refusal_text("connected", str(dec["reason"]))
            seg_texts.append(txt)
            emit(
                segments,
                states,
                stream,
                query_id=query_id,
                segment_index=0,
                text=txt,
                action=None,
                key="connected_refusal",
                returned=None,
                is_unknown=True,
                latent=s_i,
            )

        records.append(
            {
                "query_id": query_id,
                "mode": "connected",
                "query_index": q_idx,
                "route": route,
                "accepted": bool(dec["accepted"]),
                "reason": str(dec["reason"]),
                "pick": list(dec["pick"]) if dec["pick"] is not None else None,
                "angle_rad": float(dec["angle_rad"]) if dec["angle_rad"] is not None else None,
                "calls": int(calls_used),
                "returned_ids": returned_ids,
                "n_segments": len(seg_texts),
                "texts": seg_texts,
            }
        )

    text_done_s = time.perf_counter() - t0
    tiles: list[RenderedTile] = []
    drain_s = 0.0
    if stream is not None:
        t_drain = time.perf_counter()
        tiles = stream.close()
        drain_s = time.perf_counter() - t_drain

    return {
        "records": records,
        "segments": segments,
        "states": states,
        "tiles": tiles,
        "offline_lookup_calls": offline_calls,
        "connected_lookup_calls": int(store.lookup_calls),
        "text_ms": text_done_s * 1000.0,
        "drain_ms": drain_s * 1000.0,
        "total_ms": (text_done_s + drain_s) * 1000.0,
    }


def _encode_png_data_uri(rgb: np.ndarray) -> str:
    """Minimal stdlib PNG encoder returning a data URI for offline static HTML."""
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f"expected RGB array, got shape {arr.shape}")
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    b64 = base64.b64encode(png).decode("ascii")
    return f"data:image/png;base64,{b64}"


def write_demo_gallery(
    demo_dir: Path,
    records: list[dict[str, Any]],
    segments: list[TextSegment],
    tiles: list[RenderedTile],
) -> None:
    """Write paired text and static HTML gallery of rendered tiles (no network/deps)."""
    demo_dir.mkdir(parents=True, exist_ok=True)
    tile_map = {(t.query_id, t.segment_index): t for t in tiles}
    seg_by_q: dict[int, list[TextSegment]] = {}
    for seg in segments:
        seg_by_q.setdefault(seg.query_id, []).append(seg)

    text_lines = ["# J43 Plan Stream Demo", ""]
    cards: list[str] = []
    for rec in records:
        qid = rec["query_id"]
        header = f"Q{qid:02d} [{rec['mode']}] route={rec['route']} calls={rec['calls']}"
        text_lines.append(header)
        tile_html: list[str] = []
        for seg in seg_by_q.get(qid, []):
            t = tile_map[(seg.query_id, seg.segment_index)]
            text_lines.append(f"  [{seg.segment_index}] {seg.text} (digest={t.digest})")
            uri = _encode_png_data_uri(t.rgb) if t.rgb is not None else ""
            tile_html.append(
                "<div class='step'>"
                f"<img src='{uri}' width='{RENDERER_SIZE}' height='{RENDERER_SIZE}' alt='tile {t.digest}'/>"
                f"<div class='caption'><b>#{seg.segment_index}</b> {html.escape(seg.text)} "
                f"</div></div>"
            )
        text_lines.append("")
        route = {"local_accept": "Local plan", "local_preserved": "Local plan",
                 "retrieved_accept": "Retrieved plan", "retrieved_abstain": "Uncertain",
                 "offline_abstain": "Uncertain"}[rec["route"]]
        cards.append(
            f"<section><h3>{rec['mode']} · {route} · {rec['calls']} lookups</h3>"
            f"<div class='steps'>{''.join(tile_html)}</div></section>"
        )

    (demo_dir / "plan-stream.txt").write_text("\n".join(text_lines), encoding="utf-8")
    half = len(cards) // 2
    pairs = "".join(
        f"<article><h2>Goal {i+1:02d}</h2><div class='pair'>{cards[i]}{cards[i+half]}</div></article>"
        for i in range(half)
    )
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>JEPA · Plan stream</title><style>
    body{font:16px/1.5 system-ui;color:#eef3f6;background:#10171e;margin:5vw auto;padding:0 4vw;max-width:1040px}
    h1{font-size:clamp(28px,5vw,48px);letter-spacing:-.04em;margin:0}p{color:#bed0da;max-width:65ch}
    h2{color:#84dec8;font-size:16px;margin:32px 0 8px}h3{font-size:14px;text-transform:capitalize;margin:0 0 14px}
    .pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
    section{background:#1b2731;border-radius:12px;padding:18px}
    .steps{display:flex;gap:12px}.step{flex:1;max-width:144px}
    img{display:block;width:100%;height:auto;border-radius:8px}.caption{font-size:13px;margin-top:8px}b{display:none}
    @media(max-width:720px){.pair{grid-template-columns:1fr}}
    </style><body><h1>One goal, two ways to plan</h1>
    <p>Each tile shows the model’s predicted state after an action. When the planner
    abstains, the tile shows its starting state. Both runs use the same local actions
    A and B. Only the connected run can look up an external action.</p>""" + pairs + "</body></html>"
    (demo_dir / "index.html").write_text(page, encoding="utf-8")


def _compare_with_j42_reference(
    records: list[dict[str, Any]],
    j42_path: Path,
    cluster_map: list[int],
    n_queries: int,
) -> dict[str, Any]:
    """Compare live predictions against frozen J42 JSON strictly after predictions."""
    ref = json.loads(j42_path.read_text(encoding="utf-8"))
    seed_entry = next(s for s in ref["seeds"] if int(s["seed"]) == SEED)
    ref_queries = seed_entry["queries"][:n_queries]
    ref_cluster_map = seed_entry["em"]["cluster_alignment"]

    def canon_local(idx: int, cmap: list[int]) -> int:
        return int(cmap[int(idx)])

    mismatches: list[str] = []
    for rec in records:
        q = ref_queries[rec["query_index"]]
        if rec["mode"] == "offline":
            rq = q["offline"]
            if rec["accepted"] != rq["accepted"] or rec["reason"] != rq["reason"]:
                mismatches.append(f"offline q{rec['query_index']} status mismatch")
                continue
            if rec["accepted"]:
                got = [canon_local(x, cluster_map) for x in rec["pick"]]
                exp = [canon_local(x, ref_cluster_map) for x in rq["pick"]]
                if got != exp:
                    mismatches.append(f"offline q{rec['query_index']} pick {got} != {exp}")
        else:
            rq = q["connected"]
            if (
                rec["route"] != rq["route"]
                or rec["accepted"] != rq["accepted"]
                or rec["calls"] != rq["calls"]
            ):
                mismatches.append(f"connected q{rec['query_index']} route/calls mismatch")
                continue
            if rec["accepted"]:
                if rec["pick"][0] == "local":
                    got = ["local"] + [canon_local(x, cluster_map) for x in rec["pick"][1:]]
                    exp = ["local"] + [canon_local(x, ref_cluster_map) for x in rq["pick"][1:]]
                else:
                    got = [rec["pick"][0]] + [canon_local(x, cluster_map) for x in rec["pick"][1:]]
                    exp = [rq["pick"][0]] + [canon_local(x, ref_cluster_map) for x in rq["pick"][1:]]
                if got != exp:
                    mismatches.append(f"connected q{rec['query_index']} pick {got} != {exp}")
    return {
        "matches_all_24": len(mismatches) == 0 and len(records) == 2 * n_queries,
        "mismatches": mismatches,
    }


def render_markdown(report: dict[str, Any]) -> str:
    v = report["verdict"]
    t = report["timing_ms"]
    lines = [
        "# J43 Plan Stream (Offline & Connected J42 as Text + Latent Tiles)",
        "",
        "Bounded integration test pairing text segments for actual predicted steps (or abstention) with immutable 12D latent states rendered asynchronously via `ExpressionStream`.",
        "",
        "## Config",
        "",
        f"- J42 seed: `{report['config']['seed']}`, first `{report['config']['n_queries']}` shuffled queries (offline then connected, `{report['config']['n_queries'] * 2}` total responses)",
        f"- Renderer: `LatentVisualRenderer(latent_dim={report['config']['dim']}, size={report['config']['renderer_size']}, seed={report['config']['renderer_seed']})`",
        f"- Anonymous EM fit: `k=2`, `{report['config']['n_restarts']}` restarts, `{report['config']['n_em_rounds']}` rounds, min cluster `{report['config']['min_cluster_size']}` (fit once, no teacher)",
        f"- Verdict: **{'PASS' if v['pass'] else 'FAIL'}**",
        "",
        "## Summary",
        "",
        f"- Decisions/calls match J42 reference (24/24): `{v['matches_j42_all_24']}`",
        f"- Decisions/calls match text-only control (24/24): `{v['matches_control_all_24']}`",
        f"- Offline lookup calls: `{report['calls']['offline']}` (expected 0)",
        f"- Connected lookup calls: `{report['calls']['connected']}`",
        f"- Total emitted segments: `{report['segments_count']}` (tiles rendered: `{report['tiles_count']}`)",
        f"- FIFO order & contiguous indices: `{v['fifo_and_contiguous']}`",
        f"- All digests match independent sync rerender: `{v['digests_match_sync_rerender']}`",
        f"- Routes represented: `{report['routes_represented']}`",
        "",
        "## Descriptive Timing (Warmed, No Speed Gate)",
        "Both modes warm up on all 12 queries. The single measured pair runs text-only first and cannot establish a speed advantage.",
        "",
        f"- Stream text completion: `{t['stream_text_ms']:.3f}` ms",
        f"- Stream drain (after all responses): `{t['stream_drain_ms']:.3f}` ms",
        f"- Stream total: `{t['stream_total_ms']:.3f}` ms",
        f"- Text-only control total: `{t['control_text_ms']:.3f}` ms",
        "",
        "## Reproduction",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.plan_stream --demo-dir .data/plan-stream",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_plan_stream.py",
        "```",
        "",
        "Open `.data/plan-stream/index.html` to compare each pair. Add `--show-text` to print live segments. Terminal output adds I/O time to the stream run.",
        "",
        "## Limitations",
        "",
        "- Synthetic J42 linear-operator task with fixed length-3 grammar and known `k=2` local maps.",
        "- Template text segments (no natural-language decoder or TTS playback sync yet).",
        "- Unbounded FIFO queue in `ExpressionStream`; this demo retains states and is intended for short batches.",
        "- Static HTML gallery is written only under ignored `.data/` when `--demo-dir` is passed.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J43 plan stream demo and verification.")
    parser.add_argument("--demo-dir", type=Path, default=None, help="Optional directory for static HTML gallery (e.g. .data/plan-stream).")
    parser.add_argument("--show-text", action="store_true", help="Print segments as they are emitted.")
    args = parser.parse_args()
    if args.demo_dir and not args.demo_dir.resolve().is_relative_to(Path(".data").resolve()):
        parser.error("--demo-dir must be under .data/")

    def show(seg):
        mode = "offline" if seg.query_id < N_DEMO_QUERIES else "connected"
        print(f"{mode} · {seg.query_id % N_DEMO_QUERIES + 1:02d} · {seg.text}", flush=True)


    jax.config.update("jax_enable_x64", True)

    # Build J42 seed 62 environment and fit anonymous EM maps once.
    true_ext, true_absent, store, _opaque_to_true, _ext_x, _ext_y = build_external_system(
        SEED,
        dim=DIM,
        n_indexed=N_INDEXED,
        n_per_map=N_EXT_PER_MAP,
        noise_std=NOISE_STD,
        ridge=RIDGE,
    )
    store = JaxActionStore.from_store(store)
    paired_0 = draw_paired_data(SEED)
    paired_1 = draw_paired_data(SEED + 100)
    loc_0 = build_local_operator(paired_0, ANISO_SCALES)
    loc_1 = build_local_operator(paired_1, ANISO_SCALES)
    combos = make_query_combinations(SEED)
    queries = generate_paired_routing_queries(
        starts=paired_0["starts"],
        goal_noise=paired_0["goal_noise"],
        true_ext_maps=true_ext,
        true_absent_map=true_absent,
        w_true_pair=(loc_0["w_true"], loc_1["w_true"]),
        combos=combos,
        seed=SEED,
    )

    starts = queries["starts"][:N_DEMO_QUERIES]
    goals = queries["goals"][:N_DEMO_QUERIES]

    x_mixed, y_mixed, mixed_true_labels, _mix_perm = mix_local_demos(
        paired_0["x_local"],
        loc_0["y_local"],
        paired_1["x_local"],
        loc_1["y_local"],
        seed=SEED,
    )
    init_assignments = make_initial_assignments(SEED, n_restarts=N_RESTARTS)
    em_result = fit_em_mixture(
        x_mixed,
        y_mixed,
        init_assignments,
        ridge=RIDGE,
        n_rounds=N_EM_ROUNDS,
        min_cluster_size=MIN_CLUSTER_SIZE,
    )
    if em_result["all_invalid"]:
        raise RuntimeError(f"All {N_RESTARTS} EM restarts were degenerate for seed={SEED}")

    w_fwd_pair = em_result["w_fwd_pair"]
    key_pair = make_solve_keys(w_fwd_pair)
    renderer = LatentVisualRenderer(latent_dim=DIM, size=RENDERER_SIZE, seed=RENDERER_SEED)

    # Warmup (all routes) so timing is warmed.
    _ = run_batch(starts, goals, w_fwd_pair, key_pair, store, render_fn=None)
    _ = run_batch(starts, goals, w_fwd_pair, key_pair, store, render_fn=renderer.render, keep_tiles=False)

    # Measured control (text-only) and stream runs.
    ctrl = run_batch(starts, goals, w_fwd_pair, key_pair, store, render_fn=None)
    live = run_batch(
        starts,
        goals,
        w_fwd_pair,
        key_pair,
        store,
        render_fn=renderer.render,
        keep_tiles=args.demo_dir is not None,
        on_text=show if args.show_text else None,
    )

    # Verify FIFO order, contiguous indices, and exact digest match vs independent sync rerender.
    expected_keys = [(s.query_id, s.segment_index) for s in live["segments"]]
    actual_keys = [(t.query_id, t.segment_index) for t in live["tiles"]]
    fifo_ok = expected_keys == actual_keys

    per_q_segs: dict[int, list[int]] = {}
    for s in live["segments"]:
        per_q_segs.setdefault(s.query_id, []).append(s.segment_index)
    contiguous_ok = all(idxs == list(range(len(idxs))) for idxs in per_q_segs.values())

    sync_digests = [tile_digest(renderer.render(st)) for st in live["states"]]
    got_digests = [t.digest for t in live["tiles"]]
    digests_ok = sync_digests == got_digests

    # Compare against control (decisions, routes, calls, texts).
    ctrl_cmp = [
        (r["query_id"], r["mode"], r["route"], r["accepted"], r["pick"], r["calls"], r["texts"])
        for r in ctrl["records"]
    ]
    live_cmp = [
        (r["query_id"], r["mode"], r["route"], r["accepted"], r["pick"], r["calls"], r["texts"])
        for r in live["records"]
    ]
    matches_control = (
        ctrl_cmp == live_cmp and ctrl["offline_lookup_calls"] == live["offline_lookup_calls"]
        and ctrl["connected_lookup_calls"] == live["connected_lookup_calls"]
        == sum(r["calls"] for r in live["records"])
    )

    # Post-prediction comparison against frozen J42 JSON.
    cluster_map, _demo_aligned = align_clusters_by_demo_overlap(
        em_result["labels"], mixed_true_labels
    )
    j42_cmp = _compare_with_j42_reference(live["records"], J42_REFERENCE_PATH, cluster_map, N_DEMO_QUERIES)

    routes = sorted({r["route"] for r in live["records"]})
    has_local = any(r["route"] in ("local_accept", "local_preserved") for r in live["records"])
    has_retrieved = any(r["route"] == "retrieved_accept" for r in live["records"])
    has_refusal = any(not r["accepted"] for r in live["records"])

    verdict = {
        "matches_j42_all_24": j42_cmp["matches_all_24"],
        "matches_control_all_24": matches_control,
        "offline_calls_zero": live["offline_lookup_calls"] == 0,
        "local_retrieved_refusal_represented": has_local and has_retrieved and has_refusal,
        "fifo_and_contiguous": fifo_ok and contiguous_ok,
        "digests_match_sync_rerender": digests_ok,
        "tile_count_matches_segments": len(live["tiles"]) == len(live["segments"]),
    }
    verdict["pass"] = all(verdict.values())

    report = {
        "experiment": "J43-plan-stream",
        "config": {
            "seed": SEED,
            "n_queries": N_DEMO_QUERIES,
            "dim": DIM,
            "renderer_size": RENDERER_SIZE,
            "renderer_seed": RENDERER_SEED,
            "n_restarts": N_RESTARTS,
            "n_em_rounds": N_EM_ROUNDS,
            "min_cluster_size": MIN_CLUSTER_SIZE,
            "tie_atol": TIE_ATOL,
            "angle_threshold_rad": ANGLE_THRESHOLD_RAD,
        },
        "cluster_alignment": cluster_map,
        "calls": {
            "offline": live["offline_lookup_calls"],
            "connected": live["connected_lookup_calls"],
        },
        "segments_count": len(live["segments"]),
        "tiles_count": len(live["tiles"]),
        "routes_represented": routes,
        "timing_ms": {
            "stream_text_ms": live["text_ms"],
            "stream_drain_ms": live["drain_ms"],
            "stream_total_ms": live["total_ms"],
            "control_text_ms": ctrl["text_ms"],
        },
        "j42_comparison": j42_cmp,
        "verdict": verdict,
        "records": [
            {
                **r,
                "digests": [
                    t.digest for t in live["tiles"] if t.query_id == r["query_id"]
                ],
            }
            for r in live["records"]
        ],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    MD_PATH.write_text(render_markdown(report), encoding="utf-8")

    if args.demo_dir is not None:
        write_demo_gallery(args.demo_dir, live["records"], live["segments"], live["tiles"])

    print(
        f"pass={verdict['pass']} j42={verdict['matches_j42_all_24']} "
        f"ctrl={verdict['matches_control_all_24']} segs={len(live['segments'])} "
        f"tiles={len(live['tiles'])} calls_off={live['offline_lookup_calls']} "
        f"calls_conn={live['connected_lookup_calls']} "
        f"text_ms={live['text_ms']:.2f} drain_ms={live['drain_ms']:.2f}"
    )
    if not verdict["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
