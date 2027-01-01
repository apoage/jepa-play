"""Reconnect compact J31 evidence to a saved J91 navigator without refitting (J92).

Infers role states from J31 accepted country-capital and country-adjective pairs
and state_ids, derives the orig->opaque action permutation purely from unique
nonmissing learned latent transitions within Euclidean 0.1, then validates the
inferred permutation against evidence["perm"] via J31 validate_evidence before
attaching CompiledEvidenceMemory and state adapters to a copy of the loaded
J91 system (dataclasses.replace).

CLI modes:
  Offline demo (never opens evidence or atlas):
    python -m experiments.bundle_modes --load PATH --demo NAME EXEMPLAR --output-dir DIR
  Connected demo:
    python -m experiments.bundle_modes --load PATH --demo NAME EXEMPLAR --output-dir DIR \\
      --evidence PATH [--facts PATH]
  Default benchmark (single J91 load, 240 local + 330 external in both modes):
    orch-res run gpu -- .venv/bin/python -m experiments.bundle_modes --data-root .data
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import compact_evidence as ce
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import own_reads
from jepa_play import expression as expr
from jepa_play.response import DecisionStream
from jepa_play import navigator as nav
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
TRANSITION_TOL = 0.1
PAIRS_6 = ob.PAIRS_6
TWO_HOP = {(1, 2), (2, 1)}
DEPTH = ob.DEPTH
OUT_JSON_PATH = ROOT / "notes/results/bundle-modes.json"
OUT_MD_PATH = ROOT / "notes/results/bundle-modes.md"


class _CountingLookup:
    """Wraps an external lookup callable and records every call."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[list[Any]] = []

    def __call__(self, action: int, entity: str) -> str | None:
        res = self._fn(action, entity)
        self.calls.append([int(action), str(entity), res])
        return res


def infer_role_states(evidence: dict[str, Any]) -> tuple[int, int, int]:
    """Infer unique distinct modal state IDs for (country, capital, adjective).

    Uses only accepted_cap_pairs, accepted_adj_pairs, and state_ids.
    Never reads perm, seed, gold answers, queries, constants, or fact rows.
    """
    state_ids = evidence["state_ids"]
    cap_pairs = evidence["accepted_cap_pairs"]
    adj_pairs = evidence["accepted_adj_pairs"]

    role_counts: list[Counter[int]] = [Counter(), Counter(), Counter()]
    for country, capital in cap_pairs:
        c_sid = state_ids.get(country)
        cap_sid = state_ids.get(capital)
        if isinstance(c_sid, int):
            role_counts[0][c_sid] += 1
        if isinstance(cap_sid, int):
            role_counts[1][cap_sid] += 1

    for country, adj in adj_pairs:
        c_sid = state_ids.get(country)
        adj_sid = state_ids.get(adj)
        if isinstance(c_sid, int):
            role_counts[0][c_sid] += 1
        if isinstance(adj_sid, int):
            role_counts[2][adj_sid] += 1

    winners: list[int] = []
    role_names = ("country", "capital", "adjective")
    for role_name, counter in zip(role_names, role_counts, strict=True):
        if not counter:
            raise ValueError(f"No state_ids observations for role {role_name}")
        best_count = max(counter.values())
        top = [sid for sid, cnt in counter.items() if cnt == best_count]
        if len(top) != 1:
            raise ValueError(f"Ambiguous modal state tie for role {role_name}: {top} (count={best_count})")
        winners.append(int(top[0]))

    if len(set(winners)) != 3:
        raise ValueError(f"Role state winners are not distinct: {winners}")
    return winners[0], winners[1], winners[2]


def derive_action_perm(
    nav_codes: np.ndarray,
    nav_maps: np.ndarray,
    missing_state: int,
    role_states: tuple[int, int, int],
    *,
    tol: float = TRANSITION_TOL,
) -> tuple[int, int, int, int]:
    """Derive orig->opaque action mapping via unique nonmissing latent transitions."""
    codes = np.asarray(nav_codes, dtype=np.float32)
    maps = np.asarray(nav_maps, dtype=np.float32)
    n_actions = int(maps.shape[0])
    country_s, capital_s, adj_s = role_states
    for s in role_states:
        if s == missing_state or not (0 <= s < codes.shape[0]):
            raise ValueError(f"Invalid or missing role state {s} (missing_state={missing_state})")

    desired = [
        (country_s, capital_s),  # orig 0: country -> capital
        (capital_s, country_s),  # orig 1: capital -> country
        (country_s, adj_s),      # orig 2: country -> adjective
        (adj_s, country_s),      # orig 3: adjective -> country
    ]

    inferred: list[int] = []
    for orig_action, (src_s, dst_s) in enumerate(desired):
        matches: list[int] = []
        target = codes[dst_s]
        for opaque_a in range(n_actions):
            pred = codes[src_s] @ maps[opaque_a]
            if float(np.linalg.norm(pred - target)) < tol:
                matches.append(opaque_a)
        if len(matches) != 1:
            raise ValueError(
                f"Expected unique opaque action for orig {orig_action} ({src_s}->{dst_s}) "
                f"within tol={tol}, got {matches}"
            )
        inferred.append(matches[0])

    if len(set(inferred)) != len(desired):
        raise ValueError(f"Derived action mapping is not bijective: {inferred}")
    return (inferred[0], inferred[1], inferred[2], inferred[3])


def connect_evidence(
    system: le.LiveSystem,
    evidence: dict[str, Any],
    *,
    tol: float = TRANSITION_TOL,
) -> tuple[le.LiveSystem, tuple[int, int, int, int], tuple[int, int, int]]:
    """Infer role states and action perm, replace perm on copy, validate against J31."""
    role_states = infer_role_states(evidence)
    inferred_perm = derive_action_perm(
        system.navigator.codes,
        system.navigator.maps,
        system.missing_state,
        role_states,
        tol=tol,
    )
    connected = replace(system, perm=np.asarray(inferred_perm, dtype=np.int32))
    ce.validate_evidence(evidence, connected)
    return connected, inferred_perm, role_states


def run_demo(
    load_path: Path,
    source: str,
    exemplar: str,
    *,
    output_dir: Path | None = None,
    evidence_path: Path | None = None,
    facts_path: Path = ce.DEFAULT_FACTS,
) -> int:
    """Run offline (no evidence/atlas opened) or connected demo from a saved J91 bundle."""
    bundle = ob.load_bundle(load_path)
    system = bundle.system
    external_lookup = None
    centered_vectors = None
    centroids = None

    if evidence_path is not None:
        if not evidence_path.exists():
            raise FileNotFoundError(f"evidence file not found: {evidence_path}")
        if not facts_path.exists():
            raise FileNotFoundError(f"facts file not found: {facts_path}")
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        if not isinstance(evidence, dict):
            raise ValueError("evidence file must contain a JSON object")
        system, _inferred_perm, _role_states = connect_evidence(system, evidence)
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
        mem = ce.CompiledEvidenceMemory(facts, evidence)
        external_lookup = own_reads.make_opaque_env(mem, system.perm)
        centered_vectors, centroids = ce.make_state_adapters(evidence)

    stream = DecisionStream(system.renderer.render, keep_tiles=output_dir is not None)
    try:
        answer, segments = le.query_live(
            system,
            source,
            exemplar,
            query_id=stream.query_id,
            external_lookup=external_lookup,
            centered_vectors=centered_vectors,
            centroids=centroids,
            depth=bundle.depth,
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
                le.save_ppm(
                    tile.rgb,
                    output_dir / f"q{tile.query_id}_s{tile.segment_index}_{tile.digest}.ppm",
                )
    print(f"visuals={len(tiles)} segments={len(segments) + 1}", flush=True)
    return 0


def _build_true_edges(atlas_facts: list[list[str]]) -> set[tuple[int, str, str]]:
    """Build exact (orig_action, folded_entity, folded_value) set for scoring."""
    edges: set[tuple[int, str, str]] = set()
    for country, capital, adj in atlas_facts:
        c, cap, a = nav.key(country), nav.key(capital), nav.key(adj)
        edges.add((0, c, cap))
        edges.add((1, cap, c))
        edges.add((2, c, a))
        edges.add((3, a, c))
    return edges


def _audit_segments(segments, perm_inv, true_edges):
    facts = [[int(seg.action), seg.key, seg.returned] for seg in segments
             if seg.returned is not None]
    bad = any((perm_inv.get(a), nav.key(k), nav.key(v)) not in true_edges
              for a, k, v in facts)
    return facts, bad


def _run_mode_queries(
    system: le.LiveSystem,
    queries: list[dict[str, Any]],
    *,
    external_base: Any | None,
    centered_vectors: dict[str, np.ndarray] | None,
    centroids: np.ndarray | None,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    for q in queries:
        counter = _CountingLookup(external_base) if external_base is not None else None
        ans, segs = le.query_live(
            system,
            q["source"],
            q["exemplar"],
            query_id=q["qid"],
            external_lookup=counter,
            centered_vectors=centered_vectors,
            centroids=centroids,
            depth=depth,
            stream=stream,
        )
        calls = counter.calls if counter is not None else []
        # Scoring only. Neither truth nor action decoding enters query_live.
        facts, bad_intermediate = _audit_segments(segs, perm_inv, true_edges)
        records.append({
            "source": q["source"], "exemplar": q["exemplar"], "facts": facts,
            "qid": q["qid"],
            "suite": q["suite"],
            "pair": q["pair"],
            "expected": q["expected"],
            "answer": ans,
            "calls": len(calls),
            "bad_intermediate": bad_intermediate,
            "n_segments": len(segs),
            "seg_ids": [(s.query_id, s.segment_index) for s in segs],
        })
    tiles = stream.close()
    ids = [pair for rec in records for pair in rec["seg_ids"]]
    ordered = len(set(ids)) == len(ids) and ids == [(t.query_id, t.segment_index) for t in tiles]
    tiles_by_q: dict[int, list[tuple[int, int, str]]] = {}
    for t in tiles:
        tiles_by_q.setdefault(t.query_id, []).append((t.query_id, t.segment_index, t.digest))
    for rec in records:
        q_tiles = tiles_by_q.get(rec["qid"], [])
        rec["n_tiles"] = len(q_tiles)
        rec["visuals_ok"] = (
            len(q_tiles) == rec["n_segments"]
            and len(q_tiles) > 0
            and [(a, b) for a, b, _ in q_tiles] == rec["seg_ids"]
            and ordered
        )
        del rec["seg_ids"]
    return records


def _summarize_mode(records: list[dict[str, Any]]) -> dict[str, Any]:
    local_recs = [r for r in records if r["suite"] == "local"]
    ext_recs = [r for r in records if r["suite"] == "external"]
    two_hop_recs = [r for r in ext_recs if tuple(r["pair"]) in TWO_HOP]

    local_correct = sum(
        1 for r in local_recs if r["answer"] is not None and nav.key(r["answer"]) == nav.key(r["expected"])
    )
    local_ext_calls = sum(r["calls"] for r in local_recs)

    ext_correct = sum(
        1 for r in ext_recs if r["answer"] is not None and nav.key(r["answer"]) == nav.key(r["expected"])
    )
    ext_abstain = sum(1 for r in ext_recs if r["answer"] is None)
    ext_wrong = sum(
        1 for r in ext_recs if r["answer"] is not None and nav.key(r["answer"]) != nav.key(r["expected"])
    )
    ext_two_hop_correct = sum(
        1 for r in two_hop_recs if r["answer"] is not None and nav.key(r["answer"]) == nav.key(r["expected"])
    )
    ext_calls = sum(r["calls"] for r in ext_recs)
    bad_intermediate = sum(1 for r in records if r["bad_intermediate"])
    visuals_all_ok = all(r["visuals_ok"] for r in records)

    return {
        "local_total": len(local_recs),
        "local_correct": local_correct,
        "local_external_calls": local_ext_calls,
        "external_total": len(ext_recs),
        "external_correct": ext_correct,
        "external_abstain": ext_abstain,
        "external_wrong": ext_wrong,
        "external_two_hop_total": len(two_hop_recs),
        "external_two_hop_correct": ext_two_hop_correct,
        "external_calls": ext_calls,
        "facts_checked": sum(len(r["facts"]) for r in records),
        "bad_intermediate": bad_intermediate,
        "visuals_all_ok": visuals_all_ok,
    }


def _compact_case_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for r in records:
        if r["answer"] is None:
            outcome = "abstain"
        elif nav.key(r["answer"]) == nav.key(r["expected"]):
            outcome = "correct"
        else:
            outcome = "wrong"
        rows.append([
            r["qid"],
            r["suite"],
            r["pair"],
            outcome,
            r["calls"],
            int(r["bad_intermediate"]),
            r["n_segments"],
            r["n_tiles"],
            int(r["visuals_ok"]), r["source"], r["exemplar"], r["expected"], r["answer"], r["facts"],
        ])
    return rows


def run_benchmark(data_root: Path, facts_path: Path = ce.DEFAULT_FACTS) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    bundle = ob.load_bundle(bundle_path)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    true_edges = _build_true_edges(atlas_facts)

    connected_system, inferred_perm, role_states = connect_evidence(bundle.system, evidence)
    perm_inv = {int(p): orig for orig, p in enumerate(inferred_perm)}
    mem = ce.CompiledEvidenceMemory(atlas_facts, evidence)
    ext_lookup = own_reads.make_opaque_env(mem, connected_system.perm)
    centered_vectors, centroids = ce.make_state_adapters(evidence)

    # Identical query suite: 240 local (J91) + 330 external (55 atlas x 6 pairs, J28 exemplar).
    training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    true_edges.update(_build_true_edges(training))
    queries: list[dict[str, Any]] = []
    qid = 0
    for t_idx in range(len(training)):
        ex_idx = (t_idx + 1) % len(training)
        for src, dst in PAIRS_6:
            queries.append({
                "qid": qid,
                "suite": "local",
                "pair": [src, dst],
                "source": training[t_idx][src],
                "exemplar": training[ex_idx][dst],
                "expected": training[t_idx][dst],
            })
            qid += 1
    for triple in atlas_facts:
        for src, dst in PAIRS_6:
            queries.append({
                "qid": qid,
                "suite": "external",
                "pair": [src, dst],
                "source": triple[src],
                "exemplar": training[0][dst],
                "expected": triple[dst],
            })
            qid += 1

    offline_records = _run_mode_queries(
        bundle.system,
        queries,
        external_base=None,
        centered_vectors=None,
        centroids=None,
        perm_inv=perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )
    connected_records = _run_mode_queries(
        connected_system,
        queries,
        external_base=ext_lookup,
        centered_vectors=centered_vectors,
        centroids=centroids,
        perm_inv=perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )

    off_sum = _summarize_mode(offline_records)
    con_sum = _summarize_mode(connected_records)
    inferred_matches_perm = list(inferred_perm) == [int(x) for x in evidence["perm"]]

    gates = {
        "inferred_perm_matches": inferred_matches_perm,
        "local_240_both_zero_ext": (
            off_sum["local_correct"] == 240
            and off_sum["local_external_calls"] == 0
            and con_sum["local_correct"] == 240
            and con_sum["local_external_calls"] == 0
        ),
        "offline_330_abstain_zero_ext": (
            off_sum["external_abstain"] == 330 and off_sum["external_calls"] == 0
        ),
        "connected_ext_ge_245": con_sum["external_correct"] >= 245,
        "connected_two_hop_ge_74": con_sum["external_two_hop_correct"] >= 74,
        "zero_wrong_or_bad_intermediate": (
            off_sum["external_wrong"] == 0
            and off_sum["bad_intermediate"] == 0
            and con_sum["external_wrong"] == 0
            and con_sum["bad_intermediate"] == 0
        ),
        "unique_ordered_visuals_both": off_sum["visuals_all_ok"] and con_sum["visuals_all_ok"],
    }
    gates["passed"] = all(gates.values())

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "depth": DEPTH,
            "transition_tol": TRANSITION_TOL,
            "n_local": 240,
            "n_external": 330,
        },
        "alignment": {
            "inferred_role_states": list(role_states),
            "inferred_perm": list(inferred_perm),
            "evidence_perm": [int(x) for x in evidence["perm"]],
        },
        "summary": {
            "offline": off_sum,
            "connected": con_sum,
        },
        "gates": gates,
        "cli_examples": {
            "offline_demo": (
                "python -m experiments.bundle_modes --load .data/j91/navigator.npz "
                "--demo Paris German --output-dir .data/j92/offline_tiles"
            ),
            "connected_demo": (
                "python -m experiments.bundle_modes --load .data/j91/navigator.npz "
                "--demo Reykjavik German --output-dir .data/j92/connected_tiles "
                "--evidence .data/checked-evidence.json"
            ),
            "benchmark": (
                "python -m experiments.bundle_modes --data-root .data"
            ),
        },
        "disclosure": (
            "Trusted J31 evidence sidecar supplies accepted pair roles and state_ids "
            "for the checked closed vocabulary; no unseen generalization claim."
        ),
        "case_schema": ["qid", "suite", "pair", "outcome", "calls", "bad_intermediate", "segments", "tiles", "visuals_ok", "source", "exemplar", "expected", "answer", "facts"],
        "cases": {
            "offline": _compact_case_rows(offline_records),
            "connected": _compact_case_rows(connected_records),
        },
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    off = report["summary"]["offline"]
    con = report["summary"]["connected"]
    al = report["alignment"]
    g = report["gates"]
    lines = [
        "# J92 Bundle Modes (Offline vs Connected J31 Retrieval)",
        "",
        "Reconnected the J31 compact evidence sidecar to a saved J91 navigator bundle without refitting.",
        "",
        "## Alignment",
        f"- Inferred role states `(country, capital, adjective)`: `{al['inferred_role_states']}`",
        f"- Inferred `orig -> opaque` perm: `{al['inferred_perm']}` (matches evidence: `{g['inferred_perm_matches']}`)",
        f"- Transition Euclidean tolerance: `{report['config']['transition_tol']}`",
        "",
        "## Results (single J91 load, identical queries, depth=2)",
        "| Mode | Local correct | Local ext calls | Ext correct | Ext abstain | Ext wrong | Two-hop | Ext calls | Bad intermediate | Visuals OK |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        (
            f"| offline | {off['local_correct']}/{off['local_total']} | {off['local_external_calls']} "
            f"| {off['external_correct']}/{off['external_total']} | {off['external_abstain']} "
            f"| {off['external_wrong']} | {off['external_two_hop_correct']}/{off['external_two_hop_total']} "
            f"| {off['external_calls']} | {off['bad_intermediate']} | {off['visuals_all_ok']} |"
        ),
        (
            f"| connected | {con['local_correct']}/{con['local_total']} | {con['local_external_calls']} "
            f"| {con['external_correct']}/{con['external_total']} | {con['external_abstain']} "
            f"| {con['external_wrong']} | {con['external_two_hop_correct']}/{con['external_two_hop_total']} "
            f"| {con['external_calls']} | {con['bad_intermediate']} | {con['visuals_all_ok']} |"
        ),
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        f"Checked {off['facts_checked']} offline and {con['facts_checked']} connected facts across all emitted steps, including partial answers.",
        "",
        "## Try the saved core",
        "",
        "```bash",
        *[cmd.replace("python -m", "JAX_PLATFORMS=cpu .venv/bin/python -m") for cmd in report["cli_examples"].values()],
        "```",
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--demo", nargs=2, metavar=("NAME", "EXEMPLAR"), default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--evidence", type=Path, default=None)
    parser.add_argument("--facts", type=Path, default=ce.DEFAULT_FACTS)
    args = parser.parse_args()

    if args.demo is not None:
        if args.load is None:
            raise ValueError("--load is required with --demo")
        return run_demo(
            args.load,
            args.demo[0],
            args.demo[1],
            output_dir=args.output_dir,
            evidence_path=args.evidence,
            facts_path=args.facts,
        )

    report = run_benchmark(args.data_root, facts_path=args.facts)
    write_outputs(report)
    print(json.dumps({"gates": report["gates"], "summary": report["summary"]}, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
