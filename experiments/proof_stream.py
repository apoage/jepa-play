"""J59: Stream visual expression from proof states.

Pairs concise text segments from J58 resumed-audit proof search with latent
tiles rendered asynchronously via ExpressionStream from the running mean of
actual learned path states (h_next snapshots). Never blocks text emission on
tile rendering.

Reuses unchanged:
- J52 route_reads.generate_queries(seed + 8000), seed 3 only
- Stratified in evaluator: first question per (length_pair, status_pair),
  both left/right goals (36 graphs, 72 trials)
- Frozen J08 infonce checkpoint, unchanged J46 fit once, J55/J54 heads
- J58 run_resumed_audit_pair with optional keyword-only callbacks vs
  callback-free reference on fresh private stores
- J43 ExpressionStream / LatentVisualRenderer (48px, seed 25)

Limitations: fixed synthetic two-route topology, reused J08 checkpoint (seed 3),
explicit template text / BFS / goal selector, private store connected, no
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
from experiments import proof_audit as j56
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
QUERY_SEED_OFFSET = 8000
STEP_CAP = j52.STEP_CAP
GOALS = j56.GOALS

RENDERER_SIZE = 48
RENDERER_SEED = 25

EXPECTED_GRAPHS = 36
EXPECTED_TRIALS = 72
EXPECTED_SUPPORTS = 24
EXPECTED_CONFLICTS = 16
EXPECTED_UNPROVEN = 32
EXPECTED_SEGMENTS = 112
MIN_DISTINCT_DIGESTS = 3

RESULT_JSON = ROOT / "notes" / "results" / "proof-stream.json"
RESULT_MD = ROOT / "notes" / "results" / "proof-stream.md"


def select_stratified_queries(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the first question in generated order per (lengths, status_pair)."""
    seen: set[tuple[tuple[int, ...], tuple[str, ...]]] = set()
    selected: list[dict[str, Any]] = []
    for q in queries:
        key = (
            tuple(int(v) for v in q["lengths"]),
            tuple(str(v) for v in q["status_pair"]),
        )
        if key not in seen:
            seen.add(key)
            selected.append(q)
    return selected


def stage1_progress_text(x_name: str, y_name: str, goal: str) -> str:
    """Progress text emitted before stage 2 audit; never asserts provisional support."""
    return f"Is the {x_name} to the {goal} of the {y_name}? Checking for contrary evidence."


def final_answer_text(x_name: str, y_name: str, goal: str, out: int) -> str:
    """Template final text explicitly naming claim, goal, and qualified answer."""
    if out == j58.OUT_CONFLICT:
        answer = "The evidence conflicts, so I can’t confirm this claim"
    elif out == j58.OUT_SUPPORT:
        answer = "The claim is supported by the available evidence"
    else:
        answer = "The claim remains unproven from the available evidence"
    return f"Is the {x_name} to the {goal} of the {y_name}? {answer}."


def _mean_state(snapshots: list[np.ndarray]) -> np.ndarray:
    """Running mean of actual h_next snapshots (float32)."""
    if not snapshots:
        h0 = np.zeros((j45.CHANNELS,), dtype=np.float32)
        h0[0] = 1.0
        return h0
    return np.mean(np.stack(snapshots, axis=0), axis=0).astype(np.float32)


def run_streaming_trials(
    queries: list[dict[str, Any]],
    clause_to_edge: dict[str, Any],
    stable_params: dict[str, Any],
    w_heads: dict[str, np.ndarray],
    w_generic: np.ndarray,
    *,
    render_fn: Callable[[np.ndarray], np.ndarray],
    keep_tiles: bool = True,
    on_text: Callable[[TextSegment], None] | None = None,
    step_cap: int = STEP_CAP,
) -> dict[str, Any]:
    """Run enabled (streaming) and callback-free reference trials on fresh private stores."""
    stream = ExpressionStream(render_fn, keep_tiles=keep_tiles)
    segments: list[TextSegment] = []
    states: list[np.ndarray] = []
    records: list[dict[str, Any]] = []

    trial_id = 0
    t0 = time.perf_counter()

    for q in queries:
        x_name, y_name = j44.parse_surface_question(q["question"])
        for goal in GOALS:
            qid = trial_id
            trial_id += 1
            seg_idx = 0
            snapshots: list[np.ndarray] = []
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
                mean_vec = _mean_state(snapshots)
                states.append(mean_vec)
                stream.submit(qid, seg_idx, mean_vec)
                seg_idx += 1

            def on_state(h_next: np.ndarray, _stage: int, _is_endpoint: bool) -> None:
                snapshots.append(np.array(h_next, dtype=np.float32, copy=True))

            def on_stage_boundary(_stage: int, _s1_out: int) -> None:
                emit(
                    stage1_progress_text(x_name, y_name, goal),
                    key="stage1_audit_progress",
                    is_unknown=False,
                )

            store_en = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
            en = j58.run_resumed_audit_pair(
                store_en,
                x_name,
                y_name,
                stable_params,
                w_heads[goal],
                w_generic,
                goal,
                step_cap=step_cap,
                on_state=on_state,
                on_stage_boundary=on_stage_boundary,
            )

            final_out = int(en["resumed_out"])
            emit(
                final_answer_text(x_name, y_name, goal, final_out),
                key="final_answer",
                is_unknown=(final_out == j58.OUT_UNPROVEN),
            )

            store_ref = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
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

            records.append(
                {
                    "trial_id": qid,
                    "query_id": int(q["query_id"]),
                    "x_name": x_name,
                    "y_name": y_name,
                    "goal": goal,
                    "truth_class": int(q["truth"]),
                    "lengths": [int(v) for v in q["lengths"]],
                    "status_pair": [str(v) for v in q["status_pair"]],
                    "enabled_s1_out": int(en["s1_out"]),
                    "enabled_s2_ran": int(en["s2_ran"]),
                    "enabled_out": final_out,
                    "enabled_calls": int(en["resumed_calls"]),
                    "enabled_readouts": int(en["resumed_readouts"]),
                    "enabled_ties": int(en["resumed_ties"]),
                    "enabled_non_finite": int(en["resumed_non_finite"]),
                    "ref_s1_out": int(ref["s1_out"]),
                    "ref_s2_ran": int(ref["s2_ran"]),
                    "ref_out": int(ref["resumed_out"]),
                    "ref_calls": int(ref["resumed_calls"]),
                    "ref_readouts": int(ref["resumed_readouts"]),
                    "ref_ties": int(ref["resumed_ties"]),
                    "ref_non_finite": int(ref["resumed_non_finite"]),
                    "n_snapshots": len(snapshots),
                    "n_segments": seg_idx,
                    "texts": seg_texts,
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
    edge_stats: dict[str, Any],
    leakage_passed: bool,
    stable_train: dict[str, Any],
    train_finite_ok: bool,
) -> dict[str, Any]:
    """Verify correctness, reference parity, segment/tile alignment, and replay identity."""
    n_trials = len(records)
    exact_ok = 0
    supports = 0
    conflicts = 0
    unproven = 0
    ref_mismatches = 0
    ties = 0
    non_finite = 0

    for r in records:
        tc = int(r["truth_class"])
        goal = r["goal"]
        truth_name = j52.CLASSES[tc]
        out = int(r["enabled_out"])
        if truth_name == "conflict":
            expected = j58.OUT_CONFLICT
        elif truth_name == goal:
            expected = j58.OUT_SUPPORT
        else:
            expected = j58.OUT_UNPROVEN

        if out == expected:
            exact_ok += 1
        if out == j58.OUT_SUPPORT:
            supports += 1
        elif out == j58.OUT_CONFLICT:
            conflicts += 1
        else:
            unproven += 1

        if (
            r["enabled_s1_out"] != r["ref_s1_out"]
            or r["enabled_s2_ran"] != r["ref_s2_ran"]
            or r["enabled_out"] != r["ref_out"]
            or r["enabled_calls"] != r["ref_calls"]
            or r["enabled_readouts"] != r["ref_readouts"]
        ):
            ref_mismatches += 1

        ties += int(r["enabled_ties"]) + int(r["ref_ties"])
        non_finite += int(r["enabled_non_finite"]) + int(r["ref_non_finite"])

    seg_keys = [(s.query_id, s.segment_index) for s in segments]
    tile_keys = [(t.query_id, t.segment_index) for t in tiles]
    paired_once = (
        len(seg_keys) == len(set(seg_keys))
        and seg_keys == tile_keys
    )

    sync_digests = [tile_digest(renderer.render(st)) for st in states]
    got_digests = [t.digest for t in tiles]
    replay_identical = (len(sync_digests) == len(got_digests)) and (sync_digests == got_digests)
    distinct_digests = len(set(got_digests))

    perfect_edges = (
        edge_stats["total"] > 0
        and edge_stats["correct"] == edge_stats["total"]
        and edge_stats["ties"] == 0
    )
    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6

    gate = {
        "exact_72_of_72": n_trials == EXPECTED_TRIALS and exact_ok == EXPECTED_TRIALS,
        "counts_16_conflict_24_support_32_unproven": (
            conflicts == EXPECTED_CONFLICTS
            and supports == EXPECTED_SUPPORTS
            and unproven == EXPECTED_UNPROVEN
        ),
        "identical_to_reference": ref_mismatches == 0,
        "perfect_atomic_edges": perfect_edges,
        "stable_6_of_6": stable_ok,
        "leakage_passed": bool(leakage_passed),
        "finite_and_zero_ties": bool(train_finite_ok) and ties == 0 and non_finite == 0,
        "paired_once_by_id": paired_once,
        "expected_112_segments": len(segments) == EXPECTED_SEGMENTS,
        "replay_byte_identical": replay_identical,
        "distinct_digests_ge_3": distinct_digests >= MIN_DISTINCT_DIGESTS,
    }

    return {
        "trials": n_trials,
        "exact_correct": exact_ok,
        "supports": supports,
        "conflicts": conflicts,
        "unproven": unproven,
        "ref_mismatches": ref_mismatches,
        "ties": ties,
        "non_finite": non_finite,
        "segments_total": len(segments),
        "tiles_total": len(tiles),
        "distinct_digests": distinct_digests,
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
    """Write portable escaped self-contained static HTML pairs under demo_dir."""
    demo_dir.mkdir(parents=True, exist_ok=True)
    tile_map = {(t.query_id, t.segment_index): t for t in tiles}
    seg_by_q: dict[int, list[TextSegment]] = {}
    for seg in segments:
        seg_by_q.setdefault(seg.query_id, []).append(seg)

    cards: list[str] = []
    for rec in records:
        qid = rec["trial_id"]
        tile_html: list[str] = []
        for seg in seg_by_q.get(qid, []):
            t = tile_map[(seg.query_id, seg.segment_index)]
            uri = j43._encode_png_data_uri(t.rgb) if t.rgb is not None else ""
            tile_html.append(
                "<div class='step'>"
                f"<img src='{uri}' width='{RENDERER_SIZE}' height='{RENDERER_SIZE}' "
                f"alt='tile {html.escape(t.digest)}'/>"
                f"<div class='caption'><b>#{seg.segment_index}</b> "
                f"{html.escape(seg.text)}</div></div>"
            )
        cards.append(
            f"<section><h3>{html.escape(rec['goal'].capitalize())} · "
            f"{rec['enabled_calls']} store requests</h3>"
            f"<div class='steps'>{''.join(tile_html)}</div></section>"
        )

    pairs = "".join(
        f"<article><h2>Graph {i // 2 + 1:02d}</h2><div class='pair'>{cards[i]}{cards[i + 1]}</div></article>"
        for i in range(0, len(cards), 2)
    )
    page = (
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>J59 Proof Stream</title><style>"
        "body{font:15px/1.5 system-ui;color:#eef3f6;background:#10171e;margin:4vw auto;padding:0 4vw;max-width:1080px}"
        "h1{margin:0 0 8px}p{color:#bed0da;max-width:68ch}"
        "h2{color:#84dec8;font-size:15px;margin:28px 0 8px}h3{font-size:13px;margin:0 0 12px}"
        ".pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}"
        "section{background:#1b2731;border-radius:10px;padding:16px}"
        ".steps{display:flex;gap:12px}.step{flex:1;min-width:0;max-width:220px}"
        "img{display:block;width:min(100%, 112px);height:auto;border-radius:6px}.caption{font-size:14px;margin-top:10px}"
        "@media(max-width:720px){.pair{grid-template-columns:1fr}}"
        "</style><body><h1>Proof stream</h1>"
        "<p>Each pair asks about the same objects in opposite directions. The colors reflect "
        "the average model state as it follows each path. The model checks for conflicting "
        "evidence before confirming a claim.</p>"
        + pairs
        + "</body></html>"
    )
    (demo_dir / "index.html").write_text(page, encoding="utf-8")


def render_markdown(payload: dict[str, Any]) -> str:
    m = payload["metrics"]
    g = m["gate"]
    lines = [
        "# J59: Proof Stream (Visual Expression from Proof States)",
        "",
        "## Summary",
        "",
        f"- Gate: **{'PASS' if m['passed'] else 'FAIL'}**",
        f"- Seed: `{payload['config']['seed']}`, query seed offset: `+{payload['config']['query_seed_offset']}` (36 stratified graphs, 72 paired left/right trials)",
        f"- Renderer: `LatentVisualRenderer(latent_dim={j45.CHANNELS}, size={payload['config']['renderer_size']}, seed={payload['config']['renderer_seed']})`",
        f"- Exact outcomes: `{m['exact_correct']}/{m['trials']}` (supports=`{m['supports']}`, conflicts=`{m['conflicts']}`, unproven=`{m['unproven']}`)",
        f"- Reference mismatches (decisions/calls/readouts): `{m['ref_mismatches']}`",
        f"- Atomic edges: `{m['edge_stats']['correct']}/{m['edge_stats']['total']}` (ties=`{m['edge_stats']['ties']}`)",
        f"- Segments paired: `{m['segments_total']}` text / `{m['tiles_total']}` tiles (`{m['distinct_digests']}` distinct digests)",
        f"- Byte-identical sync replay: `{g['replay_byte_identical']}`",
        "",
        "Replay compares the same latent snapshots within one run. Separate GPU fits can produce different tile digests. The first two runs differed on 3 of 112 tiles and agreed on every answer.",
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
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.proof_stream --data-root .data --checkpoint-root .checkpoints --demo-dir .data/proof-stream",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_proof_stream.py tests/test_resume_audit.py",
        "```",
        "",
        "## Limitations",
        "",
        "- Fixed synthetic two-route topology, reused J08 checkpoint (seed 3).",
        "- Explicit template text, BFS search, and external goal selector.",
        "- Private store connected; no throughput or generalization claim.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J59 proof stream evaluation and demo.")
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

    # 3. Load frozen J08 infonce checkpoint and build offline atomic index.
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

    # 4. Generate J52 queries (seed + 8000), check integrity, and stratify in evaluator.
    all_queries = j52.generate_queries(SEED + QUERY_SEED_OFFSET)
    integrity = j52.check_queries_integrity(all_queries)
    queries = select_stratified_queries(all_queries)

    unique_clauses: list[str] = []
    clause_to_id: dict[str, int] = {}
    for q in queries:
        for cl in q["clauses"]:
            if cl not in clause_to_id:
                clause_to_id[cl] = len(unique_clauses)
                unique_clauses.append(cl)

    atomic_question = WORDINGS_2[1][1].format(on="on the left")
    atomic_texts = [f"{cl}. {atomic_question}" for cl in unique_clauses]
    atomic_names = [j44.extract_surface_names(cl) for cl in unique_clauses]
    atomic_num, atomic_unk, atomic_trunc = j44.encode_and_check(atomic_texts, vocabulary)
    atomic_pred_vec = j44.run_frozen_core(frozen_params, config, atomic_num)
    pair_idx = np.array([[answer_index[a], answer_index[b]] for a, b in atomic_names], dtype=np.int32)
    pair_cand_vec = centered_vectors[pair_idx]
    clause_win = j44.rank_candidates_jax(atomic_pred_vec, pair_cand_vec)

    clause_to_edge: dict[str, Any] = {}
    for cl, cid in clause_to_id.items():
        a, b = atomic_names[cid]
        pw = int(clause_win[cid])
        clause_to_edge[cl] = None if pw == -1 else ((a, b) if pw == 0 else (b, a))

    edge_correct = 0
    edge_total = 0
    edge_ties = 0
    for q in queries:
        for cl, g_edge in zip(q["clauses"], q["gold_edges"]):
            edge_total += 1
            pred_edge = clause_to_edge[cl]
            if pred_edge is None:
                edge_ties += 1
            elif pred_edge == g_edge:
                edge_correct += 1

    edge_stats = {
        "correct": edge_correct,
        "total": edge_total,
        "acc": float(edge_correct / edge_total) if edge_total else 0.0,
        "ties": edge_ties,
    }
    leakage_passed = (
        full_length_in_train == 0
        and atomic_unk == 0
        and atomic_trunc == 0
        and len(queries) == EXPECTED_GRAPHS
        and all(bool(v) for v in integrity.values() if isinstance(v, bool))
    )

    renderer = LatentVisualRenderer(latent_dim=j45.CHANNELS, size=RENDERER_SIZE, seed=RENDERER_SEED)

    def print_live(seg: TextSegment) -> None:
        print(f"T{seg.query_id:02d}[{seg.segment_index}] {seg.text}", flush=True)

    res = run_streaming_trials(
        queries,
        clause_to_edge,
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
        leakage_passed,
        stable_train,
        train_finite_ok,
    )

    if args.demo_dir is not None:
        write_demo_gallery(args.demo_dir, res["records"], res["segments"], res["tiles"])

    tile_map = {(t.query_id, t.segment_index): t.digest for t in res["tiles"]}
    compact_records = [
        {
            **r,
            "digests": [
                tile_map[(r["trial_id"], i)] for i in range(r["n_segments"])
            ],
        }
        for r in res["records"]
    ]

    payload = {
        "experiment": "J59-proof-stream",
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
            "unknown_tokens_atomic": atomic_unk,
            "truncated_atomic": atomic_trunc,
            "unique_clauses_evaluated": len(unique_clauses),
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
        f"J59 passed={metrics['passed']} "
        f"exact={metrics['exact_correct']}/{metrics['trials']} "
        f"ref_mismatch={metrics['ref_mismatches']} "
        f"segments={metrics['segments_total']} "
        f"distinct_digests={metrics['distinct_digests']} "
        f"json_bytes={args.out_json.stat().st_size}"
    )


if __name__ == "__main__":
    main()
