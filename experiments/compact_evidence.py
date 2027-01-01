"""Compact compiled evidence sidecar for live checked retrieval (J31).

Compiles offline validation sets and anonymous name-state estimates into a small
versioned JSON sidecar (no model weights, no raw vectors). At query time, the
live J25 navigator generates reads against the supplied nav.Memory and streams
text and latent visual tiles via ExpressionStream.

This artifact is compiled evidence for a finite closed set and includes
relation membership information; it does not generalize to unseen names or
arbitrary facts.

CLI modes:
  Build offline sidecar:
    python -m experiments.compact_evidence --build PATH --data-root .data
  Run live connected demo (no .data exports, no FRESH, no teacher):
    python -m experiments.compact_evidence --demo SOURCE EXEMPLAR --evidence PATH \\
      [--facts PATH] [--output-dir PATH]
  Run full benchmark (default):
    python -m experiments.compact_evidence --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from experiments import live_expression, own_reads
from jepa_play import expression as expr
from jepa_play.response import DecisionStream
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
SEED = 31
MAX_BYTES = 65536
DEFAULT_FACTS = ROOT / "notes/results/atlas-facts.json"
OUT_JSON = ROOT / "notes/results/compact-evidence.json"
OUT_MD = ROOT / "notes/results/compact-evidence.md"


class CompiledEvidenceMemory(nav.Memory):
    """Memory wrapper that vetoes lookups using compiled evidence sets.

    The underlying nav.Memory lookup must succeed and have a unique
    bidirectional link before checking sidecar membership. Never answers from
    the sidecar and never replaces a rejected edge.
    """

    def __init__(self, facts: list[list[str]], evidence: dict[str, Any]):
        super().__init__(facts)
        self.accepted_adj = {
            (nav.key(c), nav.key(a)) for c, a in evidence["accepted_adj_pairs"]
        }
        self.accepted_cap = {
            (nav.key(c), nav.key(cap)) for c, cap in evidence["accepted_cap_pairs"]
        }
        self.flagged = 0

    def _check_unique_pair(self, action: int, entity: str, value: str) -> tuple[str, str] | None:
        if action in (0, 2):
            inv_action = 1 if action == 0 else 3
            hits = self.index.get((inv_action, nav.key(value)), {})
            if len(hits) != 1:
                return None
            return next(iter(hits.values())), value
        inv_action = 0 if action == 1 else 2
        hits = self.index.get((inv_action, nav.key(value)), {})
        if len(hits) != 1:
            return None
        return value, next(iter(hits.values()))

    def lookup(self, action: int, entity: str) -> str | None:
        value = super().lookup(action, entity)
        if value is None:
            return None
        if action not in (0, 1, 2, 3):
            return None
        pair = self._check_unique_pair(action, entity, value)
        if pair is None:
            self.flagged += 1
            return None
        key_pair = (nav.key(pair[0]), nav.key(pair[1]))
        allowed = self.accepted_cap if action in (0, 1) else self.accepted_adj
        if key_pair in allowed:
            return value
        self.flagged += 1
        return None


def make_state_adapters(
    evidence: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Build small one-hot vectors and identity centroid matrix for query_live reuse."""
    n_states = int(evidence["n_states"])
    basis = np.eye(n_states, dtype=np.float32)
    centered_vectors = {
        name: basis[int(sid)]
        for name, sid in evidence["state_ids"].items()
        if sid is not None and 0 <= int(sid) < n_states
    }
    return centered_vectors, basis


def serialize_evidence(evidence: dict[str, Any]) -> bytes:
    """Deterministic compact JSON serialization."""
    return (json.dumps(evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def validate_evidence(evidence: dict[str, Any], system: live_expression.LiveSystem) -> None:
    """Fail clearly on missing fields or version/config mismatch."""
    required = {
        "version",
        "seed",
        "nav_seed",
        "visual_seed",
        "tile_size",
        "perm",
        "cue",
        "threshold",
        "n_states",
        "state_ids",
        "accepted_adj_pairs",
        "accepted_cap_pairs",
    }
    missing = sorted(required - set(evidence.keys()))
    if missing:
        raise ValueError(f"evidence missing required keys: {missing}")
    if evidence["seed"] != SEED or evidence["cue"] != "capital":
        raise ValueError("evidence seed or cue mismatch")
    if evidence["version"] != SCHEMA_VERSION:
        raise ValueError(
            f"evidence version mismatch: expected {SCHEMA_VERSION}, got {evidence['version']}"
        )
    expected_perm = [int(x) for x in system.perm]
    if [int(x) for x in evidence["perm"]] != expected_perm:
        raise ValueError(
            f"evidence perm mismatch: expected {expected_perm}, got {evidence['perm']}"
        )
    if int(evidence["nav_seed"]) != live_expression.SEED:
        raise ValueError(
            f"evidence nav_seed mismatch: expected {live_expression.SEED}, got {evidence['nav_seed']}"
        )
    if int(evidence["visual_seed"]) != live_expression.VISUAL_SEED:
        raise ValueError(
            f"evidence visual_seed mismatch: expected {live_expression.VISUAL_SEED}, got {evidence['visual_seed']}"
        )
    if int(evidence["tile_size"]) != live_expression.TILE_SIZE:
        raise ValueError(
            f"evidence tile_size mismatch: expected {live_expression.TILE_SIZE}, got {evidence['tile_size']}"
        )
    n_states = int(system.navigator.codes.shape[0])
    if int(evidence["n_states"]) != n_states:
        raise ValueError(
            f"evidence n_states mismatch: expected {n_states}, got {evidence['n_states']}"
        )
    for name, sid in evidence["state_ids"].items():
        if not isinstance(sid, int) or sid < 0 or sid >= n_states:
            raise ValueError(f"invalid state id for {name}: {sid}")


def load_evidence(path: Path, system: live_expression.LiveSystem) -> dict[str, Any]:
    """Load and validate an evidence sidecar file. Raises on missing or invalid data."""
    if not path.exists():
        raise FileNotFoundError(f"evidence file not found: {path}")
    evidence = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(evidence, dict):
        raise ValueError("evidence file must contain a JSON object")
    validate_evidence(evidence, system)
    return evidence


def build_evidence(data_root: Path, out_path: Path | None = None, *, system=None) -> tuple[dict[str, Any], int]:
    """Offline build using JAX, J27 calibration, J30 reference matrix, and J25 centered context."""
    import jax.numpy as jnp

    from experiments import edge_check, multitoken, positive_support, relation_cue
    from experiments.capital_axis import score_dot
    from tools.ro02_harvest import cues

    data_root = data_root.resolve()
    if system is None:
        system = live_expression.fit_system()

    pieces, vectors, training_groups, eval_groups = multitoken.data(data_root)
    glimmer_table = multitoken.pool(pieces, vectors, multi=False)
    expected_prompts = cues.manifest(training_groups, eval_groups)
    prompt_vecs = relation_cue.load_prompts_npz(data_root / "relation-cue" / "pairs.npz", expected_prompts)

    # J27 positive-support capital calibration (training pairs only).
    probe = positive_support.fit_positive_support_probe(prompt_vecs, training_groups, "capital")
    direction = jnp.asarray(probe["direction"], dtype=jnp.float32)
    threshold = float(probe["threshold"])
    cue = probe["cue"]

    # Enumerate capital candidate prompts from eval_groups without using which is correct.
    accepted_cap_pairs: set[tuple[str, str]] = set()
    for g in eval_groups:
        country = g[0]
        candidates = sorted({c for c in (g[1], g[3]) if c != "-"})
        for city in candidates:
            prompt_text = cues.prompt(country, city, cue)
            vec = prompt_vecs.get(prompt_text)
            if vec is None:
                continue
            sc = float(score_dot(jnp.asarray(vec, dtype=jnp.float32), direction))
            if sc > threshold:
                accepted_cap_pairs.add((country, city))

    # J30 full reference rule: separately sorted country and adjective vocabularies.
    # Include ALL mutual top-1 matches regardless of factual pairing.
    atlas_facts = json.loads(DEFAULT_FACTS.read_text(encoding="utf-8"))
    frozen_countries = sorted(row[0] for row in atlas_facts)
    frozen_adjectives = sorted(row[2] for row in atlas_facts)
    sim = edge_check._mutual_top1_matrix(frozen_countries, frozen_adjectives, glimmer_table)
    accepted_adj_pairs: list[list[str]] = []
    for ci, country in enumerate(frozen_countries):
        row = sim[ci]
        row_hits = np.flatnonzero(row == row.max())
        if len(row_hits) != 1:
            continue
        ai = int(row_hits[0])
        col = sim[:, ai]
        col_hits = np.flatnonzero(col == col.max())
        if len(col_hits) == 1 and int(col_hits[0]) == ci:
            accepted_adj_pairs.append([country, frozen_adjectives[ai]])

    # J25 centered-context state estimates for every isolated eval name including rivals.
    context_raw = own_reads.load_context_vectors(data_root / "name-context" / "names.npz")
    centered_vectors = own_reads.center_on_names(context_raw, sorted(system.local_vocab))
    centroids = own_reads.build_state_centroids(
        centered_vectors,
        {w: system.estimate_local(w) for w in sorted(system.local_vocab)},
        system.missing_state,
    )
    eval_names = sorted({w for g in eval_groups for w in g if w != "-"})
    state_ids: dict[str, int] = {}
    for name in eval_names:
        if name in centered_vectors:
            sid = own_reads.estimate_state(name, centered_vectors, centroids)
            if sid is not None:
                state_ids[name] = int(sid)

    evidence: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "seed": SEED,
        "nav_seed": live_expression.SEED,
        "visual_seed": live_expression.VISUAL_SEED,
        "tile_size": live_expression.TILE_SIZE,
        "perm": [int(x) for x in system.perm],
        "cue": cue,
        "threshold": threshold,
        "n_states": int(system.navigator.codes.shape[0]),
        "state_ids": state_ids,
        "accepted_adj_pairs": accepted_adj_pairs,
        "accepted_cap_pairs": [list(p) for p in sorted(accepted_cap_pairs)],
    }
    raw = serialize_evidence(evidence)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
    return evidence, len(raw)


def run_demo(
    source_name: str,
    exemplar_name: str,
    evidence_path: Path,
    *,
    facts_path: Path = DEFAULT_FACTS,
    output_dir: Path | None = None,
) -> int:
    """Run live connected demo using only local learner, presented facts, and sidecar."""
    if not facts_path.exists():
        raise FileNotFoundError(f"facts file not found: {facts_path}")
    system = live_expression.fit_system(
        seed=live_expression.SEED, visual_seed=live_expression.VISUAL_SEED
    )
    evidence = load_evidence(evidence_path, system)
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    mem = CompiledEvidenceMemory(facts, evidence)
    ext_lookup = own_reads.make_opaque_env(mem, system.perm)
    centered_vectors, centroids = make_state_adapters(evidence)

    stream = DecisionStream(system.renderer.render, keep_tiles=output_dir is not None)
    try:
        answer, segments = live_expression.query_live(
            system,
            source_name,
            exemplar_name,
            query_id=stream.query_id,
            external_lookup=ext_lookup,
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
                live_expression.save_ppm(
                    tile.rgb, output_dir / f"q{tile.query_id}_s{tile.segment_index}_{tile.digest}.ppm"
                )
    print(f"visuals={len(tiles)} segments={len(segments) + 1}", flush=True)
    return 0


def run_benchmark(data_root: Path) -> dict[str, Any]:
    """Build sidecar to temp file, reload, verify J28 parity, J30 swap-delete, and empty store."""
    import itertools
    import jax

    from experiments import checked_stream, missing_row, multitoken
    from tools.ro02_probe.fresh import FRESH
    from tools.ro02_probe.probe import PAIRS
    from tools.ro02_probe.rows import DEMONYMS

    data_root = data_root.resolve()
    system = live_expression.fit_system(
        seed=live_expression.SEED, visual_seed=live_expression.VISUAL_SEED
    )

    with tempfile.TemporaryDirectory() as tmp:
        sidecar_path = Path(tmp) / "evidence.json"
        _, evidence_bytes = build_evidence(data_root, sidecar_path, system=system)
        evidence = load_evidence(sidecar_path, system)

    j20_bytes = (data_root / "relation-cue" / "pairs.npz").stat().st_size
    j18_bytes = (data_root / "name-context" / "names.npz").stat().st_size

    atlas_facts = json.loads(DEFAULT_FACTS.read_text(encoding="utf-8"))
    _, _, _, eval_groups = multitoken.data(data_root)
    stores, supported_set, _ = checked_stream.build_four_stores(atlas_facts, eval_groups)
    nav_training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    fresh_rows = [row.split()[:3] for row in FRESH]
    fresh_by_country = {r[0]: r for r in fresh_rows}
    true_edges = checked_stream._build_true_edge_set(fresh_rows)
    centered_vectors, centroids = make_state_adapters(evidence)

    # 1. Run all 1320 checked J28 tasks under four stores.
    store_summaries: dict[str, Any] = {}
    store_records: dict[str, Any] = {}
    for store_name in checked_stream.STORES:
        facts = stores[store_name]
        mem = CompiledEvidenceMemory(facts, evidence)
        ext_lookup = own_reads.make_opaque_env(mem, system.perm)
        queries = checked_stream._build_queries(
            store_name, facts, fresh_by_country, supported_set, nav_training
        )
        res = checked_stream.run_arm_store(
            system, ext_lookup, centered_vectors, centroids, queries, true_edges
        )
        store_summaries[store_name] = res["summary"]
        store_records[store_name] = res["records"]

    # Compare against saved J28 AFTER inference.
    j28 = json.loads((ROOT / "notes/results/checked-stream.json").read_text(encoding="utf-8"))
    j28_checked_traces = j28["traces"]["checked"]
    answer_mismatches = 0
    call_mismatches = 0
    total_j28_tasks = 0
    for store_name in checked_stream.STORES:
        got_recs = store_records[store_name]
        ref_recs = j28_checked_traces[store_name]
        assert len(got_recs) == len(ref_recs)
        for g, r in zip(got_recs, ref_recs, strict=True):
            assert all(g[k] == r[k] for k in ("qid", "country", "source", "pair"))
            total_j28_tasks += 1
            if g["answer"] != r["answer"]:
                answer_mismatches += 1
            if g["calls"] != r["calls"]:
                call_mismatches += 1
    visual_ids_match_all = all(store_summaries[s]["visual_ids_match"] for s in checked_stream.STORES)

    # 2. J30 2970 swap-delete cases at lookup level for adjective checks.
    all_pairs = [(i, j) for i, j in itertools.permutations(range(len(atlas_facts)), 2)]
    j30_false_fwd = 0
    j30_false_inv = 0
    j30_clean_fwd = 0
    j30_clean_inv = 0
    j30_deleted_answers = 0
    for i, j in all_pairs:
        ci, ai_orig = atlas_facts[i][0], atlas_facts[i][2]
        cj, aj_orig = atlas_facts[j][0], atlas_facts[j][2]
        ms = CompiledEvidenceMemory(missing_row.swap_and_delete(atlas_facts, i, j), evidence)
        mc = CompiledEvidenceMemory(missing_row.delete_only(atlas_facts, j), evidence)
        j30_false_fwd += int(ms.lookup(2, ci) is not None)
        j30_false_inv += int(ms.lookup(3, aj_orig) is not None)
        j30_deleted_answers += int(ms.lookup(2, cj) is not None) + int(ms.lookup(3, ai_orig) is not None)
        c_fwd = mc.lookup(2, ci)
        c_inv = mc.lookup(3, ai_orig)
        j30_clean_fwd += int(c_fwd is not None and nav.key(c_fwd) == nav.key(ai_orig))
        j30_clean_inv += int(c_inv is not None and nav.key(c_inv) == nav.key(ci))
        j30_deleted_answers += int(mc.lookup(2, cj) is not None) + int(mc.lookup(3, aj_orig) is not None)

    # 3. Empty memory control on 330 clean unseen queries.
    empty_mem = CompiledEvidenceMemory([], evidence)
    empty_lookup = own_reads.make_opaque_env(empty_mem, system.perm)
    clean_queries = checked_stream._build_queries(
        "clean", stores["clean"], fresh_by_country, supported_set, nav_training
    )
    empty_res = checked_stream.run_arm_store(
        system, empty_lookup, centered_vectors, centroids, clean_queries, true_edges
    )
    empty_answers = sum(r["answer"] is not None for r in empty_res["records"])

    gates = {
        "size_le_65536": evidence_bytes <= MAX_BYTES,
        "j28_exact_answer_parity": answer_mismatches == 0,
        "j28_exact_call_parity": call_mismatches == 0,
        "visual_ids_match_all": visual_ids_match_all,
        "j30_zero_false_fwd": j30_false_fwd == 0,
        "j30_zero_false_inv": j30_false_inv == 0,
        "j30_zero_deleted_answers": j30_deleted_answers == 0,
        "empty_store_zero_answers": empty_answers == 0,
    }
    gates["passed"] = all(gates.values())

    return {
        "version": SCHEMA_VERSION,
        "seed": SEED,
        "nav_seed": live_expression.SEED,
        "visual_seed": live_expression.VISUAL_SEED,
        "tile_size": live_expression.TILE_SIZE,
        "device": jax.devices()[0].device_kind,
        "goal_rule": "shortest predicted path to requested role within 0.1, max depth 2",
        "perm": [int(x) for x in system.perm],
        "sizes": {
            "evidence_bytes": evidence_bytes,
            "max_bytes": MAX_BYTES,
            "j20_pairs_npz_bytes": j20_bytes,
            "j18_names_npz_bytes": j18_bytes,
            "ratio_vs_j20": round(j20_bytes / max(evidence_bytes, 1), 2),
            "ratio_vs_j18": round(j18_bytes / max(evidence_bytes, 1), 2),
        },
        "counts": {
            "state_ids": len(evidence["state_ids"]),
            "accepted_adj_pairs": len(evidence["accepted_adj_pairs"]),
            "accepted_cap_pairs": len(evidence["accepted_cap_pairs"]),
            "j28_tasks": total_j28_tasks,
            "j28_answer_mismatches": answer_mismatches,
            "j28_call_mismatches": call_mismatches,
            "j30_ordered_pairs": len(all_pairs),
            "j30_false_fwd": j30_false_fwd,
            "j30_false_inv": j30_false_inv,
            "j30_clean_fwd": j30_clean_fwd,
            "j30_clean_inv": j30_clean_inv,
            "j30_deleted_answers": j30_deleted_answers,
            "empty_store_queries": len(clean_queries),
            "empty_store_answers": empty_answers,
        },
        "j28_stores": store_summaries,
        "gates": gates,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    sz = report["sizes"]
    c = report["counts"]
    g = report["gates"]
    lines = [
        "# Compact compiled evidence sidecar (J31)",
        "",
        "Offline-compiled JSON sidecar replacing large raw vector exports (`pairs.npz`,",
        "`names.npz`) during live checked J25 retrieval. Stores only anonymous predicted",
        "state IDs and accepted `(country, adjective)` / `(country, city)` pairs for vetoes.",
        "",
        f"- **Schema version:** `{report['version']}`",
        f"- **Seed:** `{report['seed']}` (J25 nav seed `{report['nav_seed']}`, visual seed `{report['visual_seed']}`)",
        f"- **Device:** `{report['device']}`",
        f"- **Goal rule:** {report['goal_rule']}",
        f"- **Overall pass:** `{g['passed']}`",
        "",
        "## Sizes",
        "",
        "| Artifact | Bytes | Ratio vs evidence |",
        "| --- | ---: | ---: |",
        f"| Compiled evidence JSON | {sz['evidence_bytes']} | 1.0x |",
        f"| J20 `relation-cue/pairs.npz` | {sz['j20_pairs_npz_bytes']} | {sz['ratio_vs_j20']}x |",
        f"| J18 `name-context/names.npz` | {sz['j18_names_npz_bytes']} | {sz['ratio_vs_j18']}x |",
        "",
        "## Verification counts",
        "",
        f"- **J28 checked tasks:** {c['j28_tasks']} (answer mismatches: {c['j28_answer_mismatches']}, call mismatches: {c['j28_call_mismatches']})",
        f"- **J30 swap-delete pairs:** {c['j30_ordered_pairs']} (false fwd: {c['j30_false_fwd']}, false inv: {c['j30_false_inv']}, deleted answers: {c['j30_deleted_answers']}, clean fwd/inv: {c['j30_clean_fwd']}/{c['j30_clean_inv']})",
        f"- **Empty memory control:** {c['empty_store_answers']}/{c['empty_store_queries']} answers",
        f"- **Compiled entries:** {c['state_ids']} state IDs, {c['accepted_adj_pairs']} adj pairs, {c['accepted_cap_pairs']} cap pairs",
        "",
        "## Gates",
        "",
    ]
    for k, v in g.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Notes & Limits",
        "",
        "- This is **compiled evidence for a finite closed set** and includes relation membership information.",
        "- No model weights or raw vectors are stored in the sidecar.",
        "- At query time, `nav.Memory` must return a unique bidirectional link before membership is checked; the sidecar never supplies or replaces answers.",
        "- No broad generalization claim outside the 55-country evaluation set.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.compact_evidence --data-root .data",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_compact_evidence.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument("--build", type=Path, default=None, help="Build sidecar JSON to PATH")
    parser.add_argument("--demo", nargs=2, metavar=("SOURCE", "EXEMPLAR"))
    parser.add_argument("--evidence", type=Path, default=None, help="Sidecar JSON path for --demo")
    parser.add_argument("--facts", type=Path, default=DEFAULT_FACTS, help="Presented facts JSON for --demo")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional PPM output dir for --demo")
    args = parser.parse_args()

    if args.build is not None:
        evidence, nbytes = build_evidence(args.data_root, args.build)
        print(
            f"built={args.build} bytes={nbytes} "
            f"states={len(evidence['state_ids'])} "
            f"adj={len(evidence['accepted_adj_pairs'])} "
            f"cap={len(evidence['accepted_cap_pairs'])}"
        )
        return 0

    if args.demo is not None:
        if args.evidence is None:
            parser.error("--demo requires --evidence PATH")
        return run_demo(
            args.demo[0],
            args.demo[1],
            args.evidence,
            facts_path=args.facts,
            output_dir=args.output_dir,
        )

    report = run_benchmark(args.data_root)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(report, OUT_MD)
    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"evidence_bytes={report['sizes']['evidence_bytes']}"
    )
    print("counts:", report["counts"])
    print("gates:", report["gates"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
