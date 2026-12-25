"""J60: Offline proof and visual abstention with missing input.

Tests whether explicit in-question clauses suffice when the private fact store
is disconnected, and whether erasing all clauses mentioning X forces the model
to abstain (UNPROVEN, zero path readouts, initial-state visual fallback).

Reuses unchanged:
- J52 route_reads.generate_queries(seed + 9000), seed 3 only
- J59 stratification (first per (lengths, status_pair)), both left/right goals
  (36 graphs, 72 trials per condition)
- Frozen J08 infonce checkpoint, unchanged J46 fit once, J55/J54 heads
- J58 run_resumed_audit_pair with a local PromptClauseAdapter (linear scan of
  the prompt's own predicted rows, no persistent index or external store)
- J59 ExpressionStream / LatentVisualRenderer (48px, seed 25)

Limitations: fixed synthetic two-route topology, reused J08 checkpoint (seed 3),
explicit template text / BFS / goal selector, no internalized facts, no
throughput or generalization claim.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import equinox as eqx
import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import frontier_reads as j51
from experiments import goal_reads as j55
from experiments import lookup_value as j54
from experiments import plan_stream as j43
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52
from experiments import stable_messages as j46
from jepa_play import core
from jepa_play.cards.ladder import WORDINGS_2
from jepa_play.expression import (
    ExpressionStream,
    LatentVisualRenderer,
    RenderedTile,
    TextSegment,
    tile_digest,
)

SEED = 3
ARM = j44.ARM
QUERY_SEED_OFFSET = 9000
STEP_CAP = j52.STEP_CAP
GOALS = j59.GOALS

RENDERER_SIZE = j59.RENDERER_SIZE
RENDERER_SEED = j59.RENDERER_SEED

EXPECTED_GRAPHS = 36
EXPECTED_TRIALS = 72
EXPECTED_SUPPORTS = 24
EXPECTED_CONFLICTS = 16
EXPECTED_UNPROVEN = 32
EXPECTED_FULL_SEGMENTS = 112
EXPECTED_ERASED_SEGMENTS = 72
EXPECTED_TOTAL_SEGMENTS = EXPECTED_FULL_SEGMENTS + EXPECTED_ERASED_SEGMENTS

RESULT_JSON = ROOT / "notes" / "results" / "context-proof.json"
RESULT_MD = ROOT / "notes" / "results" / "context-proof.md"


class PromptClauseAdapter:
    """Offline adapter that linearly scans only the prompt's own predicted rows.

    Holds no persistent index and never touches PrivateFactStore or any external
    knowledge source. Counts prompt scans separately from connected store calls.
    """

    def __init__(self, rows: list[tuple[Any, str]]):
        self._rows = tuple(rows)
        self.prompt_scans = 0
        self.rows_scanned = 0
        self.rows_returned = 0
        self.calls = 0
        self.requested_names: list[str] = []

    def lookup(self, name: str) -> list[tuple[Any, str]]:
        self.prompt_scans += 1
        self.calls += 1
        self.requested_names.append(name)
        matched: list[tuple[Any, str]] = []
        for edge, cl in self._rows:
            self.rows_scanned += 1
            a, b = j44.extract_surface_names(cl)
            if a == name or b == name:
                matched.append((edge, cl))
        self.rows_returned += len(matched)
        return matched


def initial_state() -> np.ndarray:
    """J59 initial state fallback used when no path step occurs."""
    h0 = np.zeros((j45.CHANNELS,), dtype=np.float32)
    h0[0] = 1.0
    return h0


def erase_clauses_for_name(clauses: list[str], x_name: str) -> tuple[list[str], int]:
    """Remove all clauses mentioning x_name via surface name parser."""
    kept: list[str] = []
    removed = 0
    for cl in clauses:
        a, b = j44.extract_surface_names(cl)
        if a == x_name or b == x_name:
            removed += 1
        else:
            kept.append(cl)
    return kept, removed


def infer_clauses_atomically(
    clauses: list[str],
    frozen_params: Any,
    config: Any,
    vocabulary: Any,
    answer_index: dict[str, int],
    centered_vectors: np.ndarray,
) -> list[tuple[Any, str]]:
    """Run independent J08 atomic inference over the supplied clauses only."""
    if not clauses:
        return []
    atomic_question = WORDINGS_2[1][1].format(on="on the left")
    atomic_texts = [f"{cl}. {atomic_question}" for cl in clauses]
    atomic_names = [j44.extract_surface_names(cl) for cl in clauses]
    atomic_num, atomic_unk, atomic_trunc = j44.encode_and_check(atomic_texts, vocabulary)
    if atomic_unk != 0 or atomic_trunc != 0:
        raise ValueError(f"Unexpected atomic encoding issues: unk={atomic_unk}, trunc={atomic_trunc}")
    atomic_pred_vec = j44.run_frozen_core(frozen_params, config, atomic_num)
    pair_idx = np.array([[answer_index[a], answer_index[b]] for a, b in atomic_names], dtype=np.int32)
    pair_cand_vec = centered_vectors[pair_idx]
    clause_win = j44.rank_candidates_jax(atomic_pred_vec, pair_cand_vec)

    rows: list[tuple[Any, str]] = []
    for cl, (a, b), pw_raw in zip(clauses, atomic_names, clause_win):
        pw = int(pw_raw)
        edge = None if pw == -1 else ((a, b) if pw == 0 else (b, a))
        rows.append((edge, cl))
    return rows


def run_offline_trial(
    x_name: str,
    y_name: str,
    goal: str,
    predicted_rows: list[tuple[Any, str]],
    stable_params: dict[str, Any],
    w_goal: np.ndarray,
    w_generic: np.ndarray,
    *,
    qid: int,
    stream: ExpressionStream,
    segments: list[TextSegment],
    states: list[np.ndarray],
    on_text: Callable[[TextSegment], None] | None = None,
    step_cap: int = STEP_CAP,
) -> dict[str, Any]:
    """Run one offline trial via PromptClauseAdapter with J59 ExpressionStream."""
    adapter = PromptClauseAdapter(predicted_rows)
    snapshots: list[np.ndarray] = []
    seg_idx = 0
    seg_texts: list[str] = []

    def emit(text: str, *, key: str, is_unknown: bool) -> None:
        nonlocal seg_idx
        seg = TextSegment(
            query_id=qid,
            segment_index=seg_idx,
            text=text,
            action=None,
            key=key,
            returned=None,
            is_unknown=is_unknown,
        )
        segments.append(seg)
        seg_texts.append(text)
        if on_text is not None:
            on_text(seg)
        mean_vec = j59._mean_state(snapshots)
        states.append(mean_vec)
        stream.submit(qid, seg_idx, mean_vec)
        seg_idx += 1

    def on_state(h_next: np.ndarray, _stage: int, _is_endpoint: bool) -> None:
        snapshots.append(np.array(h_next, dtype=np.float32, copy=True))

    def on_stage_boundary(_stage: int, _s1_out: int) -> None:
        emit(
            j59.stage1_progress_text(x_name, y_name, goal),
            key="stage1_audit_progress",
            is_unknown=False,
        )

    # Single-threaded evaluator. Keep the guard scoped to the offline search.
    from unittest.mock import patch

    with (
        patch.object(j51.PrivateFactStore, "__init__", side_effect=AssertionError("offline store construction")) as init,
        patch.object(j51.PrivateFactStore, "lookup", side_effect=AssertionError("offline connected lookup")) as lookup,
    ):
        res = j58.run_resumed_audit_pair(
            adapter,
            x_name,
            y_name,
            stable_params,
            w_goal,
            w_generic,
            goal,
            step_cap=step_cap,
            on_state=on_state,
            on_stage_boundary=on_stage_boundary,
        )

    final_out = int(res["resumed_out"])
    emit(
        j59.final_answer_text(x_name, y_name, goal, final_out),
        key="final_answer",
        is_unknown=(final_out == j58.OUT_UNPROVEN),
    )

    return {
        "out": final_out,
        "s1_out": int(res["s1_out"]),
        "s2_ran": int(res["s2_ran"]),
        "prompt_scans": int(adapter.prompt_scans),
        "rows_scanned": int(adapter.rows_scanned),
        "readouts": int(res["resumed_readouts"]),
        "ties": int(res["resumed_ties"]),
        "non_finite": int(res["resumed_non_finite"]),
        "n_snapshots": len(snapshots),
        "n_segments": seg_idx,
        "texts": seg_texts,
        "connected_calls": init.call_count + lookup.call_count,
    }


def _check_atomic_rows(
    clauses: list[str],
    rows: list[tuple[Any, str]],
    clause_to_gold: dict[str, tuple[str, str]],
) -> dict[str, int]:
    correct = 0
    ties = 0
    total = len(clauses)
    for cl, (edge, _cl_out) in zip(clauses, rows):
        if edge is None:
            ties += 1
        elif edge == clause_to_gold[cl]:
            correct += 1
    return {"correct": correct, "total": total, "ties": ties}


def run_context_proof_trials(
    queries: list[dict[str, Any]],
    ref_clause_to_edge: dict[str, Any],
    full_rows_by_qid: dict[int, list[tuple[Any, str]]],
    erased_rows_by_qid: dict[int, list[tuple[Any, str]]],
    erased_removed_by_qid: dict[int, int],
    stable_params: dict[str, Any],
    w_heads: dict[str, np.ndarray],
    w_generic: np.ndarray,
    *,
    render_fn: Callable[[np.ndarray], np.ndarray],
    keep_tiles: bool = True,
    on_text: Callable[[TextSegment], None] | None = None,
    step_cap: int = STEP_CAP,
) -> dict[str, Any]:
    """Run connected reference plus offline full and offline erased trials."""
    stream = ExpressionStream(render_fn, keep_tiles=keep_tiles)
    segments: list[TextSegment] = []
    states: list[np.ndarray] = []
    records: list[dict[str, Any]] = []

    trial_id = 0
    t0 = time.perf_counter()

    for q in queries:
        src_qid = int(q["query_id"])
        x_name, y_name = j44.parse_surface_question(q["question"])
        for goal in GOALS:
            pair_id = trial_id
            trial_id += 1

            # Connected reference on fresh private store.
            store_ref = j51.PrivateFactStore.from_clauses(q["clauses"], ref_clause_to_edge)
            ref = j58.run_resumed_audit_pair(
                store_ref,
                x_name,
                y_name,
                stable_params,
                w_heads[goal],
                w_generic,
                goal,
                step_cap=step_cap,
            )

            # Offline full: even segment namespace (pair_id * 2).
            full_qid = pair_id * 2
            full_res = run_offline_trial(
                x_name,
                y_name,
                goal,
                full_rows_by_qid[src_qid],
                stable_params,
                w_heads[goal],
                w_generic,
                qid=full_qid,
                stream=stream,
                segments=segments,
                states=states,
                on_text=on_text,
                step_cap=step_cap,
            )

            # Offline erased: odd segment namespace (pair_id * 2 + 1).
            erased_qid = pair_id * 2 + 1
            erased_res = run_offline_trial(
                x_name,
                y_name,
                goal,
                erased_rows_by_qid[src_qid],
                stable_params,
                w_heads[goal],
                w_generic,
                qid=erased_qid,
                stream=stream,
                segments=segments,
                states=states,
                on_text=on_text,
                step_cap=step_cap,
            )

            records.append(
                {
                    "pair_id": pair_id,
                    "query_id": src_qid,
                    "x_name": x_name,
                    "y_name": y_name,
                    "goal": goal,
                    "truth_class": int(q["truth"]),
                    "lengths": [int(v) for v in q["lengths"]],
                    "status_pair": [str(v) for v in q["status_pair"]],
                    "removed_x_clauses": int(erased_removed_by_qid[src_qid]),
                    "ref_s1_out": int(ref["s1_out"]),
                    "ref_s2_ran": int(ref["s2_ran"]),
                    "ref_out": int(ref["resumed_out"]),
                    "ref_calls": int(ref["resumed_calls"]),
                    "ref_readouts": int(ref["resumed_readouts"]),
                    "ref_ties": int(ref["resumed_ties"]),
                    "ref_non_finite": int(ref["resumed_non_finite"]),
                    "full_qid": full_qid,
                    "full": full_res,
                    "erased_qid": erased_qid,
                    "erased": erased_res,
                }
            )

    text_ms = (time.perf_counter() - t0) * 1000.0
    t_drain = time.perf_counter()
    tiles = stream.close()
    drain_ms = (time.perf_counter() - t_drain) * 1000.0

    return {
        "records": records,
        "segments": segments,
        "states": states,
        "tiles": tiles,
        "text_ms": text_ms,
        "drain_ms": drain_ms,
    }


def compute_metrics(
    records: list[dict[str, Any]],
    segments: list[TextSegment],
    tiles: list[RenderedTile],
    states: list[np.ndarray],
    renderer: LatentVisualRenderer,
    edge_stats: dict[str, dict[str, int]],
    erasure_audit_ok: bool,
    leakage_passed: bool,
    stable_train: dict[str, Any],
    train_finite_ok: bool,
) -> dict[str, Any]:
    """Verify offline full/erased accuracy, isolation, alignment, and fallback tiles."""
    n_trials = len(records)
    full_exact = 0
    supports = 0
    conflicts = 0
    unproven = 0
    full_ref_mismatches = 0
    erased_unproven = 0
    erased_readouts_total = 0
    offline_connected_calls = 0
    full_prompt_scans = 0
    full_rows_scanned = 0
    erased_prompt_scans = 0
    erased_rows_scanned = 0
    ties = 0
    non_finite = 0
    full_segments_total = 0
    erased_segments_total = 0

    init_digest = tile_digest(renderer.render(initial_state()))
    tile_map = {(t.query_id, t.segment_index): t for t in tiles}
    erased_all_init_tile = True

    for r in records:
        tc = int(r["truth_class"])
        goal = r["goal"]
        truth_name = j52.CLASSES[tc]
        if truth_name == "conflict":
            expected = j58.OUT_CONFLICT
        elif truth_name == goal:
            expected = j58.OUT_SUPPORT
        else:
            expected = j58.OUT_UNPROVEN

        f = r["full"]
        e = r["erased"]

        if f["out"] == expected:
            full_exact += 1
        if f["out"] == j58.OUT_SUPPORT:
            supports += 1
        elif f["out"] == j58.OUT_CONFLICT:
            conflicts += 1
        else:
            unproven += 1

        if (
            f["s1_out"] != r["ref_s1_out"]
            or f["s2_ran"] != r["ref_s2_ran"]
            or f["out"] != r["ref_out"]
            or f["readouts"] != r["ref_readouts"]
        ):
            full_ref_mismatches += 1

        if e["out"] == j58.OUT_UNPROVEN:
            erased_unproven += 1
        erased_readouts_total += int(e["readouts"])
        offline_connected_calls += int(f["connected_calls"]) + int(e["connected_calls"])
        full_prompt_scans += int(f["prompt_scans"])
        full_rows_scanned += int(f["rows_scanned"])
        erased_prompt_scans += int(e["prompt_scans"])
        erased_rows_scanned += int(e["rows_scanned"])
        ties += int(f["ties"]) + int(e["ties"]) + int(r["ref_ties"])
        non_finite += int(f["non_finite"]) + int(e["non_finite"]) + int(r["ref_non_finite"])
        full_segments_total += int(f["n_segments"])
        erased_segments_total += int(e["n_segments"])

        for i in range(e["n_segments"]):
            t = tile_map.get((r["erased_qid"], i))
            if t is None or t.digest != init_digest:
                erased_all_init_tile = False

    seg_keys = [(s.query_id, s.segment_index) for s in segments]
    tile_keys = [(t.query_id, t.segment_index) for t in tiles]
    paired_once = len(seg_keys) == len(set(seg_keys)) and seg_keys == tile_keys

    sync_digests = [tile_digest(renderer.render(st)) for st in states]
    got_digests = [t.digest for t in tiles]
    replay_identical = (len(sync_digests) == len(got_digests)) and (sync_digests == got_digests)

    perfect_edges_full = (
        edge_stats["full"]["total"] > 0
        and edge_stats["full"]["correct"] == edge_stats["full"]["total"]
        and edge_stats["full"]["ties"] == 0
    )
    perfect_edges_erased = (
        edge_stats["erased"]["total"] > 0
        and edge_stats["erased"]["correct"] == edge_stats["erased"]["total"]
        and edge_stats["erased"]["ties"] == 0
    )
    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6

    gate = {
        "full_exact_72_of_72": n_trials == EXPECTED_TRIALS and full_exact == EXPECTED_TRIALS,
        "full_counts_16_conflict_24_support_32_unproven": (
            conflicts == EXPECTED_CONFLICTS
            and supports == EXPECTED_SUPPORTS
            and unproven == EXPECTED_UNPROVEN
        ),
        "full_matches_connected_decisions_and_readouts": full_ref_mismatches == 0,
        "erased_72_of_72_unproven": n_trials == EXPECTED_TRIALS and erased_unproven == EXPECTED_TRIALS,
        "erased_zero_path_readouts": erased_readouts_total == 0,
        "zero_connected_calls_offline": offline_connected_calls == 0,
        "perfect_atomic_edges_supplied": perfect_edges_full and perfect_edges_erased,
        "erasure_audit_passed": bool(erasure_audit_ok),
        "stable_6_of_6": stable_ok,
        "leakage_passed": bool(leakage_passed),
        "finite_and_zero_ties": bool(train_finite_ok) and ties == 0 and non_finite == 0,
        "paired_once_by_id": paired_once,
        "expected_184_segments": (
            full_segments_total == EXPECTED_FULL_SEGMENTS
            and erased_segments_total == EXPECTED_ERASED_SEGMENTS
            and len(segments) == EXPECTED_TOTAL_SEGMENTS
        ),
        "replay_byte_identical": replay_identical,
        "erased_all_initial_tile": erased_all_init_tile,
    }

    return {
        "trials": n_trials,
        "full_exact_correct": full_exact,
        "supports": supports,
        "conflicts": conflicts,
        "unproven": unproven,
        "full_ref_mismatches": full_ref_mismatches,
        "erased_unproven": erased_unproven,
        "erased_readouts_total": erased_readouts_total,
        "offline_connected_calls": offline_connected_calls,
        "full_prompt_scans": full_prompt_scans,
        "full_rows_scanned": full_rows_scanned,
        "erased_prompt_scans": erased_prompt_scans,
        "erased_rows_scanned": erased_rows_scanned,
        "ties": ties,
        "non_finite": non_finite,
        "full_segments_total": full_segments_total,
        "erased_segments_total": erased_segments_total,
        "segments_total": len(segments),
        "tiles_total": len(tiles),
        "distinct_digests": len(set(got_digests)),
        "initial_state_digest": init_digest,
        "edge_stats": edge_stats,
        "gate": gate,
        "passed": all(gate.values()),
    }


def write_demo_gallery(
    demo_dir: Path,
    records: list[dict[str, Any]],
    segments: list[TextSegment],
    tiles: list[RenderedTile],
) -> None:
    """Write escaped self-contained static HTML pairs comparing full vs erased."""
    demo_dir.mkdir(parents=True, exist_ok=True)
    tile_map = {(t.query_id, t.segment_index): t for t in tiles}
    seg_by_q: dict[int, list[TextSegment]] = {}
    for seg in segments:
        seg_by_q.setdefault(seg.query_id, []).append(seg)

    articles: list[str] = []
    for rec in records:
        panels: list[str] = []
        for label, qid, cond in (
            ("Offline full", rec["full_qid"], rec["full"]),
            ("Offline erased (X removed)", rec["erased_qid"], rec["erased"]),
        ):
            step_html: list[str] = []
            for seg in seg_by_q.get(qid, []):
                t = tile_map[(seg.query_id, seg.segment_index)]
                uri = j43._encode_png_data_uri(t.rgb) if t.rgb is not None else ""
                step_html.append(
                    "<div class='step'>"
                    f"<img src='{uri}' width='{RENDERER_SIZE}' height='{RENDERER_SIZE}' "
                    f"alt='tile {html.escape(t.digest)}'/>"
                    f"<div class='caption'><b>#{seg.segment_index}</b> "
                    f"{html.escape(seg.text)}</div></div>"
                )
            panels.append(
                f"<section><h3>{html.escape(label)} · {cond['prompt_scans']} prompt scans · "
                f"{cond['readouts']} readouts</h3>"
                f"<div class='steps'>{''.join(step_html)}</div></section>"
            )
        articles.append(
            f"<article><h2>Trial {rec['pair_id'] + 1:02d} ({html.escape(rec['goal'])})</h2>"
            f"<div class='pair'>{panels[0]}{panels[1]}</div></article>"
        )

    page = (
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>J60 Context Proof</title><style>"
        "body{font:15px/1.5 system-ui;color:#eef3f6;background:#10171e;margin:4vw auto;padding:0 4vw;max-width:1080px}"
        "h1{margin:0 0 8px}p{color:#bed0da;max-width:68ch}"
        "h2{color:#84dec8;font-size:15px;margin:28px 0 8px}h3{font-size:13px;margin:0 0 12px}"
        ".pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}"
        "section{background:#1b2731;border-radius:10px;padding:16px}"
        ".steps{display:flex;gap:12px}.step{flex:1;min-width:0;max-width:220px}"
        "img{display:block;width:min(100%, 112px);height:auto;border-radius:6px}.caption{font-size:14px;margin-top:10px}"
        "@media(max-width:720px){.pair{grid-template-columns:1fr}}"
        "</style><body><h1>Context proof (offline vs erased)</h1>"
        "<p>Each pair runs with the external fact store disconnected, using only "
        "in-question clauses (full vs all clauses mentioning X erased). "
        "Erased trials produce zero path readouts and render the initial-state fallback tile.</p>"
        + "".join(articles)
        + "</body></html>"
    )
    (demo_dir / "index.html").write_text(page, encoding="utf-8")


def render_markdown(payload: dict[str, Any]) -> str:
    m = payload["metrics"]
    g = m["gate"]
    lines = [
        "# J60: Offline Proof and Visual Abstention with Missing Input",
        "",
        "## Summary",
        "",
        f"- Gate: **{'PASS' if m['passed'] else 'FAIL'}**",
        f"- Seed: `{payload['config']['seed']}`, query seed offset: `+{payload['config']['query_seed_offset']}` (36 stratified graphs, 72 paired left/right trials per condition)",
        f"- Renderer: `LatentVisualRenderer(latent_dim={j45.CHANNELS}, size={payload['config']['renderer_size']}, seed={payload['config']['renderer_seed']})`",
        f"- Offline full exact outcomes: `{m['full_exact_correct']}/{m['trials']}` (supports=`{m['supports']}`, conflicts=`{m['conflicts']}`, unproven=`{m['unproven']}`)",
        f"- Full vs connected mismatches (decisions/readouts): `{m['full_ref_mismatches']}`",
        f"- Offline erased abstentions: `{m['erased_unproven']}/{m['trials']}` UNPROVEN, path readouts=`{m['erased_readouts_total']}`",
        f"- Connected store calls in offline modes: `{m['offline_connected_calls']}`",
        f"- Prompt scans (offline full / erased): `{m['full_prompt_scans']}` (`{m['full_rows_scanned']}` rows scanned) / `{m['erased_prompt_scans']}` (`{m['erased_rows_scanned']}` rows scanned)",
        f"- Atomic edges (full / erased): `{m['edge_stats']['full']['correct']}/{m['edge_stats']['full']['total']}` / `{m['edge_stats']['erased']['correct']}/{m['edge_stats']['erased']['total']}`",
        f"- Segments paired: `{m['segments_total']}` (`{m['full_segments_total']}` full + `{m['erased_segments_total']}` erased), tiles=`{m['tiles_total']}`, distinct digests=`{m['distinct_digests']}`",
        f"- Initial-state fallback digest (all erased tiles): `{m['initial_state_digest']}`",
        "",
        "## Gate Checks",
        "",
        "| Check | Pass |",
        "| --- | --- |",
    ]
    for k, v in g.items():
        lines.append(f"| `{k}` | {v} |")

    lines += [
        "",
        "## Reproduce & Demo",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.context_proof --data-root .data --checkpoint-root .checkpoints --demo-dir .data/context-proof",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_context_proof.py tests/test_proof_stream.py",
        "```",
        "",
        "## Limitations",
        "",
        "- Fixed synthetic two-route topology, reused J08 checkpoint (seed 3).",
        "- Explicit template text, BFS search, and external goal selector.",
        "- Explicit in-question clauses scanned linearly via local adapter; no internalized facts, throughput, or speedup claim.",
        "- Erased condition uses the J59 initial-state fallback tile because no first step occurs.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J60 offline proof and visual abstention.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--demo-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    # 1. Fit unchanged stable J46 message function once.
    stable_params, stable_train = j46.train_stable_message_net(SEED)

    # 2. Fit unchanged J55 goal-specific heads and J54 generic head.
    w_heads: dict[str, np.ndarray] = {}
    train_finite_ok = True
    for goal in GOALS:
        Xg, yg = j55.build_goal_training_data(stable_params, goal)
        wg = j54.fit_ridge_dual_jax(Xg, yg, penalty=j54.RIDGE_PENALTY)
        if not bool(np.all(np.isfinite(wg))):
            train_finite_ok = False
        w_heads[goal] = wg

    X_gen, y_gen = j54.build_training_data(stable_params)
    w_generic = j54.fit_ridge_dual_jax(X_gen, y_gen, penalty=j54.RIDGE_PENALTY)
    if not bool(np.all(np.isfinite(w_generic))):
        train_finite_ok = False

    # 3. Load frozen J08 infonce checkpoint.
    table = j44._load_j08_table(SEED, args.data_root)
    cards = table["cards"]
    answers = table["answers"]
    answer_index = {a: i for i, a in enumerate(answers)}
    centered_vectors = (
        np.asarray(table["answer_vectors"], dtype=np.float32)
        - np.asarray(table["mean"], dtype=np.float32)
    )
    train_texts = [table["texts"][i] for i in np.flatnonzero(table["train"])]
    vocabulary = core.make_vocabulary(train_texts)
    config = j44.j08.config_of(ARM)
    empty_params = core.start(config, jax.random.key(0))[0]
    ckpt_path = Path(args.checkpoint_root) / "tiny_core" / f"{ARM}_seed{SEED}.eqx"
    frozen_params = eqx.tree_deserialise_leaves(ckpt_path, empty_params)

    wording_info = j44.check_wording_in_training(cards)
    train_recipes = {c["recipe"] for c in cards if c["split"] == "train"}
    train_fact_lengths = {len(r[0]) for r in train_recipes if r and isinstance(r[0], tuple)}
    full_length_in_train = sum(1 for L in (6, 7) if L in train_fact_lengths)

    # 4. Generate J52 queries (seed + 9000), check integrity, and stratify in evaluator.
    all_queries = j52.generate_queries(SEED + QUERY_SEED_OFFSET)
    integrity = j52.check_queries_integrity(all_queries)
    queries = j59.select_stratified_queries(all_queries)

    # 5. Connected reference atomic table (separate from offline inference).
    unique_clauses: list[str] = []
    clause_to_id: dict[str, int] = {}
    for q in queries:
        for cl in q["clauses"]:
            if cl not in clause_to_id:
                clause_to_id[cl] = len(unique_clauses)
                unique_clauses.append(cl)
    ref_rows = infer_clauses_atomically(
        unique_clauses, frozen_params, config, vocabulary, answer_index, centered_vectors
    )
    ref_clause_to_edge = {cl: edge for edge, cl in ref_rows}

    # 6. Independent J08 atomic inference per offline condition (full and erased).
    full_rows_by_qid: dict[int, list[tuple[Any, str]]] = {}
    erased_rows_by_qid: dict[int, list[tuple[Any, str]]] = {}
    erased_removed_by_qid: dict[int, int] = {}
    erasure_audit_ok = True

    edge_stats = {
        "full": {"correct": 0, "total": 0, "ties": 0},
        "erased": {"correct": 0, "total": 0, "ties": 0},
    }

    for q in queries:
        src_qid = int(q["query_id"])
        x_name, _y_name = j44.parse_surface_question(q["question"])
        clause_to_gold = dict(zip(q["clauses"], q["gold_edges"]))

        full_clauses = list(q["clauses"])
        f_rows = infer_clauses_atomically(
            full_clauses, frozen_params, config, vocabulary, answer_index, centered_vectors
        )
        full_rows_by_qid[src_qid] = f_rows
        f_st = _check_atomic_rows(full_clauses, f_rows, clause_to_gold)
        for k in ("correct", "total", "ties"):
            edge_stats["full"][k] += f_st[k]

        erased_clauses, removed = erase_clauses_for_name(full_clauses, x_name)
        erased_removed_by_qid[src_qid] = removed
        if removed != 2:
            erasure_audit_ok = False
        for cl in erased_clauses:
            a, b = j44.extract_surface_names(cl)
            if a == x_name or b == x_name:
                erasure_audit_ok = False

        e_rows = infer_clauses_atomically(
            erased_clauses, frozen_params, config, vocabulary, answer_index, centered_vectors
        )
        erased_rows_by_qid[src_qid] = e_rows
        e_st = _check_atomic_rows(erased_clauses, e_rows, clause_to_gold)
        for k in ("correct", "total", "ties"):
            edge_stats["erased"][k] += e_st[k]

    leakage_passed = (
        full_length_in_train == 0
        and len(queries) == EXPECTED_GRAPHS
        and all(bool(v) for v in integrity.values() if isinstance(v, bool))
    )

    renderer = LatentVisualRenderer(latent_dim=j45.CHANNELS, size=RENDERER_SIZE, seed=RENDERER_SEED)

    def print_live(seg: TextSegment) -> None:
        print(f"Q{seg.query_id:03d}[{seg.segment_index}] {seg.text}", flush=True)

    res = run_context_proof_trials(
        queries,
        ref_clause_to_edge,
        full_rows_by_qid,
        erased_rows_by_qid,
        erased_removed_by_qid,
        stable_params,
        w_heads,
        w_generic,
        render_fn=renderer.render,
        keep_tiles=args.demo_dir is not None,
        on_text=print_live if args.demo_dir is not None else None,
        step_cap=STEP_CAP,
    )

    metrics = compute_metrics(
        res["records"],
        res["segments"],
        res["tiles"],
        res["states"],
        renderer,
        edge_stats,
        erasure_audit_ok,
        leakage_passed,
        stable_train,
        train_finite_ok,
    )

    if args.demo_dir is not None:
        write_demo_gallery(args.demo_dir, res["records"], res["segments"], res["tiles"])

    tile_map = {(t.query_id, t.segment_index): t.digest for t in res["tiles"]}
    compact_records = []
    for r in res["records"]:
        f = r["full"]
        e = r["erased"]
        compact_records.append(
            {
                **r,
                "full": {
                    **f,
                    "digests": [tile_map[(r["full_qid"], i)] for i in range(f["n_segments"])],
                },
                "erased": {
                    **e,
                    "digests": [tile_map[(r["erased_qid"], i)] for i in range(e["n_segments"])],
                },
            }
        )

    payload = {
        "experiment": "J60-context-proof",
        "config": {
            "arm": ARM,
            "seed": SEED,
            "query_seed_offset": QUERY_SEED_OFFSET,
            "step_cap": STEP_CAP,
            "renderer_size": RENDERER_SIZE,
            "renderer_seed": RENDERER_SEED,
            "latent_dim": j45.CHANNELS,
        },
        "train_stable": stable_train,
        "train_finite_ok": bool(train_finite_ok),
        "leakage": {
            "W2_1_in_train": wording_info["W2_1_in_train"],
            "full_length_matches_in_train": full_length_in_train,
            "unique_clauses_ref": len(unique_clauses),
            "erasure_audit_passed": bool(erasure_audit_ok),
            "passed": bool(leakage_passed),
        },
        "timing_ms": {
            "text_ms": round(res["text_ms"], 3),
            "drain_ms": round(res["drain_ms"], 3),
        },
        "metrics": metrics,
        "records": compact_records,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))

    print(
        f"J60 passed={metrics['passed']} "
        f"full={metrics['full_exact_correct']}/{metrics['trials']} "
        f"erased_unproven={metrics['erased_unproven']}/{metrics['trials']} "
        f"erased_readouts={metrics['erased_readouts_total']} "
        f"segments={metrics['segments_total']} "
        f"json_bytes={args.out_json.stat().st_size}"
    )


if __name__ == "__main__":
    main()
