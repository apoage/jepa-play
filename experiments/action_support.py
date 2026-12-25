"""Avoid unsupported retrieval calls using a value-free action-support bit mask (J93).

Compiles a per-normalized-name bit mask of supported opaque actions purely from
J31 accepted_cap_pairs / accepted_adj_pairs and the J92 inferred permutation,
without accessing destination values or fact tables. A lookup wrapper checks the
mask before forwarding to the unmodified J31 checked store.

CLI:
  orch-res run gpu -- .venv/bin/python -m experiments.action_support --data-root .data
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import own_reads
from jepa_play import expression as expr
from jepa_play import navigator as nav
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/action-support.json"
OUT_MD_PATH = ROOT / "notes/results/action-support.md"
J92_JSON_PATH = ROOT / "notes/results/bundle-modes.json"
DEPTH = bm.DEPTH
PAIRS_6 = bm.PAIRS_6
TWO_HOP = bm.TWO_HOP
FILTERED_CALL_LIMIT = 340
REQUIRED_EXT_CORRECT = 245
REQUIRED_TWO_HOP_CORRECT = 74
REQUIRED_LOCAL_CORRECT = 240
REQUIRED_EMPTY_ABSTAIN = 330


def compile_support_mask(
    evidence: dict[str, Any],
    inferred_perm: tuple[int, int, int, int] | list[int],
) -> dict[str, int]:
    """Compile normalized_name -> bitmask of supported opaque actions.

    Uses only accepted_cap_pairs, accepted_adj_pairs, and inferred_perm.
    Covers both directions for each pair; never reads fact tables or stores
    destination values.
    """
    p0, p1, p2, p3 = (int(x) for x in inferred_perm)
    b0, b1, b2, b3 = 1 << p0, 1 << p1, 1 << p2, 1 << p3
    mask: dict[str, int] = {}

    for country, capital in evidence["accepted_cap_pairs"]:
        ck = nav.key(country)
        capk = nav.key(capital)
        mask[ck] = mask.get(ck, 0) | b0
        mask[capk] = mask.get(capk, 0) | b1

    for country, adj in evidence["accepted_adj_pairs"]:
        ck = nav.key(country)
        ak = nav.key(adj)
        mask[ck] = mask.get(ck, 0) | b2
        mask[ak] = mask.get(ak, 0) | b3

    return mask


def measure_mask_bytes(mask: dict[str, int]) -> dict[str, int]:
    """Measure serialized JSON bytes and theoretical packed bit-mask bytes."""
    raw = json.dumps(mask, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    n_entries = len(mask)
    set_bits = sum(int(v).bit_count() for v in mask.values())
    max_bit = max((int(v).bit_length() for v in mask.values()), default=0)
    # 4 opaque actions fit in 1 byte (or 4 bits) per indexed entry when names are integer-indexed.
    bytes_per_entry = max(1, (max_bit + 7) // 8)
    return {
        "entry_count": n_entries,
        "set_bits": set_bits,
        "max_bit_width": max_bit,
        "serialized_bytes": len(raw),
        "theoretical_indexed_bytes": n_entries * bytes_per_entry,
    }


class SupportFilteredLookup:
    """Checks the value-free support mask before calling the underlying store.

    Absent bit returns None immediately without calling the store.
    Present bit always forwards to the unmodified store and never answers from
    the mask.
    """

    def __init__(self, base_fn: Any, support_mask: dict[str, int] | None) -> None:
        self._fn = base_fn
        self._mask = support_mask
        self.mask_checks = 0
        self.bypasses = 0
        self.store_calls = 0
        self.store_hits = 0
        self.store_misses = 0

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        if self._mask is not None:
            self.mask_checks += 1
            bits = self._mask.get(nav.key(entity), 0)
            if not (bits & (1 << act)):
                self.bypasses += 1
                return None
        res = self._fn(act, entity)
        self.store_calls += 1
        if res is not None:
            self.store_hits += 1
        else:
            self.store_misses += 1
        return res


def _digest_list(items: list[str]) -> str:
    payload = json.dumps(items, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _build_queries(atlas_facts: list[list[str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[list[str]]]:
    training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    local_queries: list[dict[str, Any]] = []
    ext_queries: list[dict[str, Any]] = []
    qid = 0
    for t_idx in range(len(training)):
        ex_idx = (t_idx + 1) % len(training)
        for src, dst in PAIRS_6:
            local_queries.append({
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
            ext_queries.append({
                "qid": qid,
                "suite": "external",
                "pair": [src, dst],
                "source": triple[src],
                "exemplar": training[0][dst],
                "expected": triple[dst],
            })
            qid += 1
    return local_queries + ext_queries, ext_queries, training


def _run_arm(
    system: le.LiveSystem,
    queries: list[dict[str, Any]],
    *,
    external_base: Any,
    support_mask: dict[str, int] | None,
    centered_vectors: dict[str, Any],
    centroids: Any,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    depth: int = DEPTH,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, str]]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for q in queries:
            wrapper = SupportFilteredLookup(external_base, support_mask)
            ans, segs = le.query_live(
                system,
                q["source"],
                q["exemplar"],
                query_id=q["qid"],
                external_lookup=wrapper,
                centered_vectors=centered_vectors,
                centroids=centroids,
                depth=depth,
                stream=stream,
            )
            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
            records.append({
                "qid": q["qid"],
                "suite": q["suite"],
                "pair": q["pair"],
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
                "answer": ans,
                "mask_checks": wrapper.mask_checks,
                "bypasses": wrapper.bypasses,
                "calls": wrapper.store_calls,
                "store_hits": wrapper.store_hits,
                "store_misses": wrapper.store_misses,
                "returned_facts": len(facts),
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": _digest_list(seg_texts),
                "_texts": seg_texts,
            })
    finally:
        tiles = stream.close()

    tile_sig = [(t.query_id, t.segment_index, t.digest) for t in tiles]
    ids = [pair for rec in records for pair in rec["seg_ids"]]
    ordered = len(set(ids)) == len(ids) and ids == [(t.query_id, t.segment_index) for t in tiles]
    tiles_by_q: dict[int, list[tuple[int, int, str]]] = {}
    for t in tiles:
        tiles_by_q.setdefault(t.query_id, []).append((t.query_id, t.segment_index, t.digest))
    for rec in records:
        q_tiles = tiles_by_q.get(rec["qid"], [])
        rec["n_tiles"] = len(q_tiles)
        rec["tile_digest"] = _digest_list([d for _, _, d in q_tiles])
        rec["visuals_ok"] = (
            len(q_tiles) == rec["n_segments"]
            and len(q_tiles) > 0
            and [(a, b) for a, b, _ in q_tiles] == rec["seg_ids"]
            and ordered
        )
        del rec["seg_ids"]
    return records, tile_sig


def _summarize_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    local_recs = [r for r in records if r["suite"] == "local"]
    ext_recs = [r for r in records if r["suite"] == "external"]
    two_hop_recs = [r for r in ext_recs if tuple(r["pair"]) in TWO_HOP]

    return {
        "total": len(records),
        "local_total": len(local_recs),
        "local_correct": sum(
            1 for r in local_recs if r["answer"] is not None and nav.key(r["answer"]) == nav.key(r["expected"])
        ),
        "local_external_calls": sum(r["calls"] for r in local_recs),
        "external_total": len(ext_recs),
        "external_correct": sum(
            1 for r in ext_recs if r["answer"] is not None and nav.key(r["answer"]) == nav.key(r["expected"])
        ),
        "external_abstain": sum(1 for r in ext_recs if r["answer"] is None),
        "external_wrong": sum(
            1 for r in ext_recs if r["answer"] is not None and nav.key(r["answer"]) != nav.key(r["expected"])
        ),
        "external_two_hop_total": len(two_hop_recs),
        "external_two_hop_correct": sum(
            1 for r in two_hop_recs if r["answer"] is not None and nav.key(r["answer"]) == nav.key(r["expected"])
        ),
        "mask_checks": sum(r["mask_checks"] for r in records),
        "bypasses": sum(r["bypasses"] for r in records),
        "store_calls": sum(r["calls"] for r in records),
        "store_hits": sum(r["store_hits"] for r in records),
        "store_misses": sum(r["store_misses"] for r in records),
        "returned_facts": sum(r["returned_facts"] for r in records),
        "bad_intermediate": sum(1 for r in records if r["bad_intermediate"]),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def _compare_paired(
    base_records: list[dict[str, Any]],
    filt_records: list[dict[str, Any]],
    base_tiles: list[tuple[int, int, str]],
    filt_tiles: list[tuple[int, int, str]],
) -> dict[str, Any]:
    same_len = len(base_records) == len(filt_records)
    answer_mismatches = 0
    text_mismatches = 0
    tile_digest_mismatches = 0
    if same_len:
        for b, f in zip(base_records, filt_records, strict=True):
            if b["qid"] != f["qid"] or b["answer"] != f["answer"]:
                answer_mismatches += 1
            if b["_texts"] != f["_texts"]:
                text_mismatches += 1
            if b["tile_digest"] != f["tile_digest"]:
                tile_digest_mismatches += 1
    tile_stream_match = base_tiles == filt_tiles
    return {
        "same_count": same_len,
        "answer_mismatches": answer_mismatches,
        "text_mismatches": text_mismatches,
        "tile_digest_mismatches": tile_digest_mismatches,
        "tile_stream_exact_match": tile_stream_match,
        "identical": (
            same_len
            and answer_mismatches == 0
            and text_mismatches == 0
            and tile_digest_mismatches == 0
            and tile_stream_match
        ),
    }


def _check_j92_reproduction(base_records: list[dict[str, Any]], j92_path: Path = J92_JSON_PATH) -> dict[str, Any]:
    j92 = json.loads(j92_path.read_text(encoding="utf-8"))
    j92_rows = j92["cases"]["connected"]
    if len(base_records) != len(j92_rows):
        return {"reproduced": False, "identity_mismatches": len(j92_rows), "outcome_mismatches": 0, "call_mismatches": 0}
    id_mis = 0
    out_mis = 0
    call_mis = 0
    for rec, row in zip(base_records, j92_rows, strict=True):
        qid, suite, pair, outcome, calls, _bi, _nseg, _ntile, _ok, src, ex, expected, ans, _facts = row
        if (rec["qid"], rec["suite"], rec["pair"], rec["source"], rec["exemplar"], rec["expected"]) != (
            qid, suite, pair, src, ex, expected
        ):
            id_mis += 1
        rec_outcome = "abstain" if rec["answer"] is None else ("correct" if nav.key(rec["answer"]) == nav.key(rec["expected"]) else "wrong")
        if rec_outcome != outcome or rec["answer"] != ans:
            out_mis += 1
        if rec["calls"] != calls:
            call_mis += 1
    total_calls = sum(r["calls"] for r in base_records)
    return {
        "reproduced": id_mis == 0 and out_mis == 0 and call_mis == 0 and total_calls == 409,
        "identity_mismatches": id_mis,
        "outcome_mismatches": out_mis,
        "call_mismatches": call_mis,
        "total_calls": total_calls,
    }


def _compact_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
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
            r["mask_checks"],
            r["bypasses"],
            r["calls"],
            r["store_hits"],
            r["store_misses"],
            r["returned_facts"],
            int(r["bad_intermediate"]),
            r["n_segments"],
            r["n_tiles"],
            int(r["visuals_ok"]),
            r["text_digest"],
            r["tile_digest"],
            r["source"],
            r["exemplar"],
            r["expected"],
            r["answer"],
        ])
    return rows


def run_benchmark(data_root: Path, facts_path: Path = ce.DEFAULT_FACTS) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    bundle = ob.load_bundle(bundle_path)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))

    connected_system, inferred_perm, role_states = bm.connect_evidence(bundle.system, evidence)
    perm_inv = {int(p): orig for orig, p in enumerate(inferred_perm)}

    support_mask = compile_support_mask(evidence, inferred_perm)
    mask_stats = measure_mask_bytes(support_mask)

    clean_mem = ce.CompiledEvidenceMemory(atlas_facts, evidence)
    clean_lookup = own_reads.make_opaque_env(clean_mem, connected_system.perm)
    empty_mem = ce.CompiledEvidenceMemory([], evidence)
    empty_lookup = own_reads.make_opaque_env(empty_mem, connected_system.perm)
    centered_vectors, centroids = ce.make_state_adapters(evidence)

    all_queries, ext_queries, training = _build_queries(atlas_facts)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    base_rec, base_tiles = _run_arm(
        connected_system,
        all_queries,
        external_base=clean_lookup,
        support_mask=None,
        centered_vectors=centered_vectors,
        centroids=centroids,
        perm_inv=perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )
    filt_rec, filt_tiles = _run_arm(
        connected_system,
        all_queries,
        external_base=clean_lookup,
        support_mask=support_mask,
        centered_vectors=centered_vectors,
        centroids=centroids,
        perm_inv=perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )
    empty_base_rec, empty_base_tiles = _run_arm(
        connected_system,
        ext_queries,
        external_base=empty_lookup,
        support_mask=None,
        centered_vectors=centered_vectors,
        centroids=centroids,
        perm_inv=perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )
    empty_filt_rec, empty_filt_tiles = _run_arm(
        connected_system,
        ext_queries,
        external_base=empty_lookup,
        support_mask=support_mask,
        centered_vectors=centered_vectors,
        centroids=centroids,
        perm_inv=perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )

    sums = {
        "clean_baseline": _summarize_arm(base_rec),
        "clean_filtered": _summarize_arm(filt_rec),
        "empty_baseline": _summarize_arm(empty_base_rec),
        "empty_filtered": _summarize_arm(empty_filt_rec),
    }
    j92_check = _check_j92_reproduction(base_rec)
    parity = {
        "clean": _compare_paired(base_rec, filt_rec, base_tiles, filt_tiles),
        "empty": _compare_paired(empty_base_rec, empty_filt_rec, empty_base_tiles, empty_filt_tiles),
    }

    gates = {
        "baseline_reproduces_j92": j92_check["reproduced"],
        "filtered_clean_calls_le_340": sums["clean_filtered"]["store_calls"] <= FILTERED_CALL_LIMIT,
        "filtered_retains_required_correct": (
            sums["clean_filtered"]["external_correct"] >= REQUIRED_EXT_CORRECT
            and sums["clean_filtered"]["external_two_hop_correct"] >= REQUIRED_TWO_HOP_CORRECT
            and sums["clean_filtered"]["local_correct"] == REQUIRED_LOCAL_CORRECT
            and sums["clean_filtered"]["local_external_calls"] == 0
        ),
        "empty_both_330_abstain_zero_facts": (
            sums["empty_baseline"]["external_abstain"] == REQUIRED_EMPTY_ABSTAIN
            and sums["empty_baseline"]["returned_facts"] == 0
            and sums["empty_filtered"]["external_abstain"] == REQUIRED_EMPTY_ABSTAIN
            and sums["empty_filtered"]["returned_facts"] == 0
        ),
        "zero_wrong_or_bad_intermediate": all(
            s["external_wrong"] == 0 and s["bad_intermediate"] == 0 for s in sums.values()
        ),
        "paired_outputs_identical": parity["clean"]["identical"] and parity["empty"]["identical"],
        "complete_visuals": all(s["visuals_all_ok"] for s in sums.values()),
    }
    gates["passed"] = all(gates.values())

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "depth": DEPTH,
            "transition_tol": bm.TRANSITION_TOL,
            "n_local": 240,
            "n_external": 330,
            "filtered_call_limit": FILTERED_CALL_LIMIT,
        },
        "alignment": {
            "inferred_role_states": list(role_states),
            "inferred_perm": list(inferred_perm),
        },
        "mask_stats": mask_stats,
        "j92_reproduction": j92_check,
        "summary": sums,
        "parity": parity,
        "gates": gates,
        "disclosure": (
            "Value-free per-normalized-name opaque action bit mask compiled from trusted J31 "
            "accepted pairs and J92 inferred permutation only; closed vocabulary, no unseen "
            "generalization claim, no guarantee if sidecar is stale. Residual cost: mask checks "
            "and trusted evidence validation. No wall-time claim."
        ),
        "case_schema": [
            "qid", "suite", "pair", "outcome", "mask_checks", "bypasses",
            "calls", "store_hits", "store_misses", "returned_facts",
            "bad_intermediate", "segments", "tiles", "visuals_ok",
            "text_digest", "tile_digest", "source", "exemplar", "expected", "answer",
        ],
        "cases": {
            "clean_baseline": _compact_rows(base_rec),
            "clean_filtered": _compact_rows(filt_rec),
            "empty_baseline": _compact_rows(empty_base_rec),
            "empty_filtered": _compact_rows(empty_filt_rec),
        },
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]
    m = report["mask_stats"]
    g = report["gates"]
    lines = [
        "# J93 Action-Support Bit Mask",
        "",
        "Value-free per-normalized-name opaque action bit mask compiled from J31 accepted pairs and J92 inferred permutation.",
        "",
        "## Mask size",
        f"- Entries: `{m['entry_count']}` (set bits: `{m['set_bits']}`, max bit width: `{m['max_bit_width']}`)",
        f"- Serialized JSON bytes: `{m['serialized_bytes']}`",
        f"- Theoretical indexed bytes (1 byte/entry): `{m['theoretical_indexed_bytes']}`",
        "",
        "## Results (single J91 load, depth=2, identical queries)",
        "| Arm | Local correct | Ext correct | Ext abstain | Ext wrong | Two-hop | Mask checks | Bypasses | Store calls | Hits | Misses | Returned facts | Bad inter | Visuals OK |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *[
            (
                f"| {name} | {v['local_correct']}/{v['local_total']} | {v['external_correct']}/{v['external_total']} "
                f"| {v['external_abstain']} | {v['external_wrong']} | {v['external_two_hop_correct']}/{v['external_two_hop_total']} "
                f"| {v['mask_checks']} | {v['bypasses']} | {v['store_calls']} | {v['store_hits']} | {v['store_misses']} "
                f"| {v['returned_facts']} | {v['bad_intermediate']} | {v['visuals_all_ok']} |"
            )
            for name, v in s.items()
        ],
        "",
        "## Paired parity",
        f"- Clean exact match (answers, text, tile IDs & digests): `{report['parity']['clean']['identical']}`",
        f"- Empty exact match (answers, text, tile IDs & digests): `{report['parity']['empty']['identical']}`",
        f"- Baseline reproduces J92 (409 calls): `{report['j92_reproduction']['reproduced']}`",
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Limits & disclosure",
        report["disclosure"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument("--facts", type=Path, default=ce.DEFAULT_FACTS)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts)
    write_outputs(report)
    print(json.dumps({
        "gates": report["gates"],
        "mask_stats": report["mask_stats"],
        "parity": report["parity"],
        "summary": report["summary"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
