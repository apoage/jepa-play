"""Live text and asynchronous latent visual expression for J24 queries (J25).

Reuses the J23 anonymous navigator (seed=23, width=16, ridge=1e-4, threshold=0.1,
depth<=2) and J24 local associative recall (width=256, ridge=1e-4, threshold=0.75)
fitted once on the 40 training triples.

Usage:
  Standalone disconnected demo:
    python -m experiments.live_expression --demo France German --output-dir /tmp/tiles
  Connected demo:
    python -m experiments.live_expression --demo Reykjavik German --connected --data-root .data
  Register-v0 live adapter:
    python -m experiments.live_expression --register revise FIT
  Full paired measurement (1230 queries x 3 passes):
    python -m experiments.live_expression --data-root .data
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Callable

import jax
import numpy as np

from experiments import edge_check, multitoken, offline_core, own_reads
from jepa_play import expression as expr
from jepa_play.expression_live import ExpressionStream
from jepa_play.response import AUTO, DecisionStream, emit_step, next_response_id
from jepa_play import navigator as nav
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
SEED = offline_core.SEED
VISUAL_SEED = 25
TILE_SIZE = 16
WARMUP_PER_MODE = 10
MEASURED_PASSES = 3
OVERHEAD_RATIO = 1.25
OVERHEAD_ADD_SECONDS = 0.050


@dataclass(frozen=True)
class LiveSystem:
    navigator: nav.Navigator
    missing_state: int
    local_familiar: nav.Familiar
    local_vocab: set[str]
    estimate_local: Callable[[str], int | None]
    perm: np.ndarray
    renderer: expr.LatentVisualRenderer


def fit_system(
    *,
    seed: int = SEED,
    visual_seed: int = VISUAL_SEED,
    tile_size: int = TILE_SIZE,
) -> LiveSystem:
    """Fit J23 navigator and J24 local associative recall once."""
    training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    perm = np.random.default_rng(seed).permutation(4)
    observations = own_reads.build_training_observations(training, perm, seed=seed)
    navigator, _, unique_sigs, _actions, missing_state = (
        own_reads.fit_anonymous_navigator(
            observations, seed=seed, width=own_reads.WIDTH, ridge=own_reads.RIDGE
        )
    )
    local_familiar = offline_core.fit_local_familiar(
        training,
        perm,
        width=offline_core.LOCAL_WIDTH,
        ridge=offline_core.LOCAL_RIDGE,
        threshold=offline_core.LOCAL_THRESHOLD,
    )
    estimate_local, local_vocab, _sig_probes = offline_core.make_local_state_estimator(
        local_familiar, unique_sigs, n_actions=len(perm)
    )
    renderer = expr.LatentVisualRenderer(
        latent_dim=navigator.codes.shape[1], size=tile_size, seed=visual_seed
    )
    return LiveSystem(
        navigator=navigator,
        missing_state=missing_state,
        local_familiar=local_familiar,
        local_vocab=local_vocab,
        estimate_local=estimate_local,
        perm=perm,
        renderer=renderer,
    )


def _predict_next_latent(navigator: nav.Navigator, latent: np.ndarray, action: int) -> np.ndarray:
    """Single-step J23 latent prediction using numpy (no JAX dispatch inside hot loop)."""
    return np.asarray(latent @ navigator.maps[int(action)], dtype=np.float32)


def query_live(
    system: LiveSystem,
    source_name: str,
    exemplar_name: str,
    *,
    query_id: int | None = None,
    external_lookup=None,
    centered_vectors=None,
    centroids=None,
    depth: int = 2,
    stream: expr.ExpressionStream | None = AUTO,
    emit_text: Callable[[expr.TextSegment], None] | None = None,
) -> tuple[str | None, list[expr.TextSegment]]:
    """Run one live query from untyped source/exemplar names.

    No expected labels or traces are passed to inference.
    """
    if query_id is None:
        query_id = next_response_id(stream)
    nav_model = system.navigator
    codes_np = np.asarray(nav_model.codes, dtype=np.float32)
    missing_code = codes_np[system.missing_state]

    s_hat = system.estimate_local(source_name)
    if (
        source_name not in system.local_vocab
        and external_lookup is not None
        and centered_vectors is not None
        and centroids is not None
    ):
        s_hat = own_reads.estimate_state(source_name, centered_vectors, centroids)

    g_hat = system.estimate_local(exemplar_name)
    if (
        exemplar_name not in system.local_vocab
        and external_lookup is not None
        and centered_vectors is not None
        and centroids is not None
    ):
        g_hat = own_reads.estimate_state(exemplar_name, centered_vectors, centroids)

    plan = own_reads.plan_sequence(nav_model, s_hat, g_hat, system.missing_state, depth=depth)
    segments: list[expr.TextSegment] = []

    if not plan:
        seg = expr.TextSegment(
            query_id=query_id,
            segment_index=0,
            text=f"unknown: no plan for {source_name} toward {exemplar_name}",
            action=None,
            key=source_name,
            returned=None,
            is_unknown=True,
        )
        segments.append(seg)
        emit_step(stream, seg, missing_code, emit_text)
        return None, segments

    latent = codes_np[s_hat] if s_hat is not None else missing_code
    current = source_name
    for seg_idx, action in enumerate(plan[:2]):
        act = int(action)
        pred_latent = _predict_next_latent(nav_model, latent, act)
        if current in system.local_vocab:
            returned = system.local_familiar.lookup(act, current)
        elif external_lookup is not None:
            returned = external_lookup(act, current)
        else:
            returned = None

        if returned is None:
            seg = expr.TextSegment(
                query_id=query_id,
                segment_index=seg_idx,
                text=f"unknown: op {act} on {current} -> missing",
                action=act,
                key=current,
                returned=None,
                is_unknown=True,
            )
            segments.append(seg)
            emit_step(stream, seg, missing_code, emit_text)
            return None, segments

        seg = expr.TextSegment(
            query_id=query_id,
            segment_index=seg_idx,
            text=f"step {seg_idx}: op {act} on {current} -> {returned}",
            action=act,
            key=current,
            returned=returned,
            is_unknown=False,
        )
        segments.append(seg)
        emit_step(stream, seg, pred_latent, emit_text)
        current = returned
        latent = pred_latent

    return current, segments


def save_ppm(rgb: np.ndarray, path: Path) -> None:
    """Save an (H, W, 3) uint8 RGB array as a binary PPM (P6) file using stdlib only."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f"expected 3 channels, got {c}")
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + arr.tobytes())


def load_connected_adapters(system: LiveSystem, data_root: Path):
    """Load external adapters used only in connected modes."""
    facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    context_raw = own_reads.load_context_vectors(data_root / "name-context" / "names.npz")
    centered_vectors = own_reads.center_on_names(context_raw, sorted(system.local_vocab))
    centroids = own_reads.build_state_centroids(
        centered_vectors, {w: system.estimate_local(w) for w in sorted(system.local_vocab)}, system.missing_state
    )
    pieces, vectors, *_ = multitoken.data(data_root)
    glimmer_table = multitoken.pool(pieces, vectors, multi=False)
    conditions = edge_check.make_conditions(facts, seed=edge_check.SEED)
    clean_facts, _ = conditions["clean"]
    rotated_facts, _ = conditions["rotated"]

    clean_checked_lookup = own_reads.make_opaque_env(
        edge_check.CheckedMemory(clean_facts, glimmer_table), system.perm
    )
    rotated_checked_lookup = own_reads.make_opaque_env(
        edge_check.CheckedMemory(rotated_facts, glimmer_table), system.perm
    )
    return centered_vectors, centroids, clean_checked_lookup, rotated_checked_lookup


def run_demo(
    source_name: str,
    exemplar_name: str,
    *,
    connected: bool = False,
    data_root: Path = Path(".data"),
    output_dir: Path | None = None,
) -> int:
    """Run one live query demo; print flushed text before waiting for visuals."""
    system = fit_system()
    external_lookup = centered_vectors = centroids = None
    if connected:
        centered_vectors, centroids, clean_checked_lookup, _ = load_connected_adapters(
            system, data_root
        )
        external_lookup = clean_checked_lookup

    stream = DecisionStream(system.renderer.render, keep_tiles=output_dir is not None)
    try:
        answer, segments = query_live(
            system,
            source_name,
            exemplar_name,
            query_id=stream.query_id,
            external_lookup=external_lookup,
            centered_vectors=centered_vectors,
            centroids=centroids,
            stream=stream,
            emit_text=lambda seg: print(f"[{seg.query_id}:{seg.segment_index}] {seg.text}", flush=True),
        )
        stream.say(f"answer={answer}", lambda line: print(line, flush=True))
    finally:
        tiles = stream.close()

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for tile in tiles:
            if tile.rgb is not None:
                save_ppm(tile.rgb, output_dir / f"q{tile.query_id}_s{tile.segment_index}_{tile.digest}.ppm")
    print(f"visuals={len(tiles)} segments={len(segments) + 1}", flush=True)
    return 0


def _build_queries(training, rows: list[list[str]], mode: str) -> list[tuple[str, str, str]]:
    queries = []
    for triple in rows:
        for src, dst in offline_core.PAIRS_6:
            source_name = triple[src]
            exemplar_name = offline_core.choose_exemplar(source_name, dst, training)
            queries.append((mode, source_name, exemplar_name))
    return queries


def _run_arm(
    system: LiveSystem,
    query_list: list[tuple[str, str, str]],
    mode_adapters: dict[str, tuple],
    *,
    with_visuals: bool,
):
    stream = ExpressionStream(system.renderer.render, keep_tiles=False) if with_visuals else None
    answers: list[str | None] = []
    text_ids: list[tuple[int, int]] = []
    texts: list[str] = []
    per_query_s: list[float] = []

    t_start = time.perf_counter()
    for qid, (mode, source_name, exemplar_name) in enumerate(query_list):
        ext_lookup, c_vecs, cents = mode_adapters[mode]
        q0 = time.perf_counter()
        ans, segs = query_live(
            system,
            source_name,
            exemplar_name,
            query_id=qid,
            external_lookup=ext_lookup,
            centered_vectors=c_vecs,
            centroids=cents,
            stream=stream,
        )
        per_query_s.append(time.perf_counter() - q0)
        answers.append(ans)
        for seg in segs:
            text_ids.append((seg.query_id, seg.segment_index))
            texts.append(seg.text)
    producer_seconds = time.perf_counter() - t_start

    drain_seconds = 0.0
    visual_ids: list[tuple[int, int]] = []
    digests: list[str] = []
    if stream is not None:
        d0 = time.perf_counter()
        tiles = stream.close()
        drain_seconds = time.perf_counter() - d0
        visual_ids = [(t.query_id, t.segment_index) for t in tiles]
        digests = [t.digest for t in tiles]

    arr_ms = np.asarray(per_query_s, dtype=np.float64) * 1000.0
    timing = dict(
        producer_seconds=float(producer_seconds),
        queries_per_second=float(len(query_list) / max(producer_seconds, 1e-12)),
        p50_ms=float(np.percentile(arr_ms, 50)),
        p95_ms=float(np.percentile(arr_ms, 95)),
        drain_seconds=float(drain_seconds),
    )
    return timing, answers, text_ids, texts, visual_ids, digests


def _median_timing(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = ["producer_seconds", "queries_per_second", "p50_ms", "p95_ms", "drain_seconds"]
    return {k: float(np.median([r[k] for r in rows])) for k in keys}


def check_gates(
    answers_match_j24: bool,
    text_identical_on_off: bool,
    visual_ids_match_text_ids: bool,
    distinct_tile_digests: int,
    text_only_median_s: float,
    with_visuals_median_s: float,
) -> dict[str, bool]:
    limit = OVERHEAD_RATIO * text_only_median_s + OVERHEAD_ADD_SECONDS
    gates = dict(
        answers_match_j24=bool(answers_match_j24),
        text_identical_on_off=bool(text_identical_on_off),
        visual_ids_match_text_ids=bool(visual_ids_match_text_ids),
        distinct_tile_digests_ge_3=int(distinct_tile_digests) >= 3,
        producer_overhead_ok=bool(with_visuals_median_s <= limit),
    )
    gates["passed"] = all(gates.values())
    return gates


def write_markdown(report: dict, path: Path) -> None:
    g = report["gates"]
    mt = report["medians"]["text_only"]
    mv = report["medians"]["with_visuals"]
    lines = [
        "# Live expression: text and asynchronous latent visuals (J25)",
        "",
        "Same J23 anonymous navigator (`seed=23`, `width=16`, `ridge=1e-4`,",
        "`threshold=0.1`, `depth<=2`) and J24 local associative recall (`width=256`,",
        "`ridge=1e-4`, `threshold=0.75`) with a seeded numpy RGB tile renderer",
        f"(`visual_seed={report['visual_seed']}`, `tile_size={report['tile_size']}`).",
        "",
        f"- **Device:** {report['device']}",
        f"- **Queries per pass:** {report['queries_per_pass']} "
        f"({', '.join(f'{k}={v}' for k, v in report['mode_counts'].items())})",
        f"- **Warmup per mode:** {report['warmup_per_mode']}",
        f"- **Measured passes:** {report['measured_passes']} (alternating arm order)",
        f"- **Distinct tile digests:** {report['distinct_tile_digests']}",
        f"- **Overall pass:** `{g['passed']}`",
        "",
        "## Median timings",
        "",
        "| Arm | Producer (s) | Queries/s | p50 (ms) | p95 (ms) | Drain (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| text_only | {mt['producer_seconds']:.6f} | {mt['queries_per_second']:.2f} | "
        f"{mt['p50_ms']:.4f} | {mt['p95_ms']:.4f} | {mt['drain_seconds']:.6f} |",
        f"| with_visuals | {mv['producer_seconds']:.6f} | {mv['queries_per_second']:.2f} | "
        f"{mv['p50_ms']:.4f} | {mv['p95_ms']:.4f} | {mv['drain_seconds']:.6f} |",
        "",
        "## Per-pass raw timings",
        "",
        "| Pass | Order | Arm | Producer (s) | Queries/s | p50 (ms) | p95 (ms) | Drain (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in report["passes"]:
        for arm in p["order"]:
            r = p[arm]
            lines.append(
                f"| {p['pass_index']} | {' -> '.join(p['order'])} | {arm} | "
                f"{r['producer_seconds']:.6f} | {r['queries_per_second']:.2f} | "
                f"{r['p50_ms']:.4f} | {r['p95_ms']:.4f} | {r['drain_seconds']:.6f} |"
            )
    lines.extend(["", "## Gates", ""])
    for k, v in g.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Coverage",
        "",
        *[f"- Pass {p['pass_index'] + 1} covered {p['covered_queries']} responses with "
          f"{p['segments']} text segments and {p['tiles']} tiles." for p in report["passes"]],
        "",
        "Both arms in every pass are checked against the saved J24 answers after timing. "
        "The tiles reflect predicted anonymous states and the missing state. "
        "Different names can share a tile. The producer measurement excludes terminal and file I/O.",
        "",
        "## Notes & Limitations",
        "",
        "- Producer overhead gate: `with_visuals <= 1.25 * text_only + 0.050` s per full pass.",
        "- Drain time is measured separately after the producer loop completes.",
        "- Unbounded FIFO queue preserves non-blocking text production; use `keep_tiles=False`",
        "  for long sessions to retain metadata digests instead of full RGB buffers.",
        "- No absolute paths, saved benchmark JSON, or expected labels are used during live inference.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.live_expression --data-root .data",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_live_expression.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def run_benchmark(data_root: Path) -> dict:
    from tools.ro02_probe.fresh import FRESH

    system = fit_system()
    training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    fresh_rows = [row.split()[:3] for row in FRESH]
    centered_vectors, centroids, clean_checked_lookup, rotated_checked_lookup = (
        load_connected_adapters(system, data_root)
    )

    mode_adapters = {
        "local_familiar": (None, None, None),
        "local_fresh": (None, None, None),
        "connected_clean_fresh": (clean_checked_lookup, centered_vectors, centroids),
        "connected_rotated_checked_fresh": (rotated_checked_lookup, centered_vectors, centroids),
    }

    mode_queries = {
        "local_familiar": _build_queries(training, training, "local_familiar"),
        "local_fresh": _build_queries(training, fresh_rows, "local_fresh"),
        "connected_clean_fresh": _build_queries(training, fresh_rows, "connected_clean_fresh"),
        "connected_rotated_checked_fresh": _build_queries(
            training, fresh_rows, "connected_rotated_checked_fresh"
        ),
    }
    mode_counts = {k: len(v) for k, v in mode_queries.items()}
    all_queries = (
        mode_queries["local_familiar"]
        + mode_queries["local_fresh"]
        + mode_queries["connected_clean_fresh"]
        + mode_queries["connected_rotated_checked_fresh"]
    )
    warmup_queries = []
    for queries in mode_queries.values():
        warmup_queries.extend(queries[:WARMUP_PER_MODE])

    # Warm up both arms before timed passes.
    _run_arm(system, warmup_queries, mode_adapters, with_visuals=False)
    _run_arm(system, warmup_queries, mode_adapters, with_visuals=True)

    passes = []
    text_only_rows = []
    with_visuals_rows = []
    all_digests: set[str] = set()
    visual_ids_match = True
    text_identical = True
    measured_answers = []

    for pass_idx in range(MEASURED_PASSES):
        order = ["text_only", "with_visuals"] if pass_idx % 2 == 0 else ["with_visuals", "text_only"]
        pass_rec = {"pass_index": pass_idx, "order": order}
        arm_outputs = {}
        for arm in order:
            with_vis = arm == "with_visuals"
            timing, answers, text_ids, texts, visual_ids, digests = _run_arm(
                system, all_queries, mode_adapters, with_visuals=with_vis
            )
            pass_rec[arm] = timing
            arm_outputs[arm] = (answers, text_ids, texts, visual_ids, digests)
            if with_vis:
                with_visuals_rows.append(timing)
                all_digests.update(digests)
                if visual_ids != text_ids:
                    visual_ids_match = False
            else:
                text_only_rows.append(timing)

        if arm_outputs["text_only"][2] != arm_outputs["with_visuals"][2]:
            text_identical = False
        if arm_outputs["text_only"][1] != arm_outputs["with_visuals"][1]:
            visual_ids_match = False
        ids = arm_outputs["with_visuals"][1]
        pass_rec["segments"] = len(ids)
        pass_rec["tiles"] = len(arm_outputs["with_visuals"][3])
        pass_rec["covered_queries"] = len({qid for qid, _ in ids})
        if len(set(ids)) != len(ids) or {qid for qid, _ in ids} != set(range(len(all_queries))):
            visual_ids_match = False
        measured_answers.extend(arm_outputs[arm][0] for arm in order)
        passes.append(pass_rec)

    # Compare live final answers against J24 AFTER all timed passes.
    reference = json.loads((ROOT / "notes/results/offline-core.json").read_text())["traces"]
    j24_answers = [r[10] for mode in mode_queries for r in reference[mode]]
    answers_match_j24 = all(answers == j24_answers for answers in measured_answers)

    medians = {
        "text_only": _median_timing(text_only_rows),
        "with_visuals": _median_timing(with_visuals_rows),
    }
    gates = check_gates(
        answers_match_j24=answers_match_j24,
        text_identical_on_off=text_identical,
        visual_ids_match_text_ids=visual_ids_match,
        distinct_tile_digests=len(all_digests),
        text_only_median_s=medians["text_only"]["producer_seconds"],
        with_visuals_median_s=medians["with_visuals"]["producer_seconds"],
    )

    return dict(
        seed=SEED,
        visual_seed=VISUAL_SEED,
        tile_size=TILE_SIZE,
        device=jax.devices()[0].device_kind,
        teacher="off",
        queries_per_pass=len(all_queries),
        mode_counts=mode_counts,
        warmup_per_mode=WARMUP_PER_MODE,
        measured_passes=MEASURED_PASSES,
        overhead_ratio=OVERHEAD_RATIO,
        overhead_add_seconds=OVERHEAD_ADD_SECONDS,
        distinct_tile_digests=len(all_digests),
        passes=passes,
        medians=medians,
        gates=gates,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    demos = parser.add_mutually_exclusive_group()
    demos.add_argument("--demo", nargs=2, metavar=("SOURCE", "EXEMPLAR"))
    demos.add_argument("--register", nargs=argparse.REMAINDER, help="forward revise or replay to Register-v0")
    parser.add_argument("--connected", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.register is not None:
        from demos import register_v0_live
        return register_v0_live.main(args.register)

    if args.demo is not None:
        return run_demo(
            args.demo[0],
            args.demo[1],
            connected=args.connected,
            data_root=args.data_root,
            output_dir=args.output_dir,
        )

    report = run_benchmark(args.data_root)
    out_json = ROOT / "notes/results/live-expression.json"
    out_md = ROOT / "notes/results/live-expression.md"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    write_markdown(report, out_md)
    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"distinct_digests={report['distinct_tile_digests']}"
    )
    print("gates:", report["gates"])
    print("medians:", report["medians"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
