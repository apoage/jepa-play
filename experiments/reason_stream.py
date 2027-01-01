"""Explain unanswered requests live without additional store reads (J131).

Compiles one factual table containing:
- accepted entries from the J102 mutual strict top-1 filtered store
- tombstones (value=None, withheld=True) for every rejected key in both
  forward and inverse directions.

Each actual factual lookup fetches once from this single table, records the
withheld bit locally, and never returns rejected values or performs extra
membership reads. Goal role visibility remains strictly separate (J129).

Streaming holds back all partial outputs until the request decision:
- Answered requests replay the exact J129 segments and latent tiles in order.
- Unanswered requests discard any partial outputs and stream exactly one
  reason-specific abstention (``unknown_goal``, ``ordinary_missing``, or
  ``evidence_withheld``) with the missing latent tile via the same ordered
  async worker, without partial facts or metadata leaks.

Buffering disclosure: holding back partial outputs until decision adds
decision-time buffering; no time-to-first-text or latency improvement is claimed.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.reason_stream \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import anonymous_store as a100
from experiments import answer_stream as a126
from experiments import answer_swap as a127
from experiments import blind_goals as bg
from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import checked_reads as cr
from experiments import compact_evidence as ce
from experiments import dual_stream as ds
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import middle_stream as ms
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import role_only as r129
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import veto_status as v130
from jepa_play import expression as expr
from jepa_play.response import emit_step
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/reason-stream.json"
OUT_MD_PATH = ROOT / "notes/results/reason-stream.md"
J129_JSON_PATH = r129.OUT_JSON_PATH
J130_JSON_PATH = v130.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

ABSTENTION_TEXTS: dict[str, str] = {
    "unknown_goal": "Could you give me another example of what you’re looking for?",
    "ordinary_missing": "I do not have enough knowledge to answer this request.",
    "evidence_withheld": "I could not verify the evidence needed to answer this request.",
    "conflict": "I could not verify the evidence needed to answer this request.",
}


def build_tombstone_table(
    raw_store: dict[tuple[int, str], str],
    filtered_store: dict[tuple[int, str], str],
) -> tuple[dict[tuple[int, str], tuple[str | None, bool]], dict[str, int]]:
    """Compile one factual table with accepted entries and rejected tombstones.

    Rejected keys are mapped to ``(None, True)`` so raw rejected values are
    never returned. Normalized names remain visible as reverse keys.
    """
    table: dict[tuple[int, str], tuple[str | None, bool]] = {}
    accepted = 0
    tombstones = 0
    for act, ent in raw_store.keys():
        k = (int(act), nav.key(ent))
        if k in filtered_store:
            table[k] = (filtered_store[k], False)
            accepted += 1
        else:
            table[k] = (None, True)
            tombstones += 1
    return table, {
        "accepted_entries": accepted,
        "tombstone_entries": tombstones,
        "total_entries": len(table),
    }


class TombstoneLookup:
    """Single-read factual lookup that records a withheld bit per fetched key."""

    def __init__(self, table: dict[tuple[int, str], tuple[str | None, bool]]) -> None:
        self._table = table
        self.withheld_bits: dict[tuple[int, str], bool] = {}
        self.spy_calls = 0

    def __call__(self, action: int, entity: str) -> str | None:
        self.spy_calls += 1
        k = (int(action), nav.key(entity))
        entry = self._table.get(k)
        if entry is None:
            self.withheld_bits[k] = False
            return None
        val, withheld = entry
        self.withheld_bits[k] = bool(withheld)
        return val

    def was_withheld(self, action: int, entity: str) -> bool:
        """Read-only lookup of a previously fetched key's withheld bit."""
        return bool(self.withheld_bits.get((int(action), nav.key(entity)), False))


class _SpyLookup:
    """Independent physical call counter wrapper for the goal lookup."""

    def __init__(self, fn: Callable[[int, str], str | None]) -> None:
        self._fn = fn
        self.spy_calls = 0

    def __call__(self, action: int, entity: str) -> str | None:
        self.spy_calls += 1
        return self._fn(action, entity)


class _BufferingStream:
    """Buffers submitted latent tiles until the request decision is known."""

    def __init__(self) -> None:
        self.items: list[tuple[int, int, np.ndarray]] = []

    def submit(self, query_id: int, segment_index: int, latent: np.ndarray) -> None:
        self.items.append(
            (int(query_id), int(segment_index), np.array(latent, dtype=np.float32, copy=True))
        )


def emit_decision(
    stream_id: int, reason: str, segments: list[expr.TextSegment], buf: _BufferingStream,
    missing_code: np.ndarray, stream: expr.ExpressionStream,
    emit_text: Callable[[expr.TextSegment], None],
) -> None:
    """Release only the final decision, pairing each text event with its latent."""
    if reason != "answered":
        seg = expr.TextSegment(stream_id, 0, ABSTENTION_TEXTS[reason], None, "", None, True)
        emit_step(stream, seg, missing_code, emit_text)
        return
    ids = [(seg.query_id, seg.segment_index) for seg in segments]
    if not ids or ids != [(q, i) for q, i, _ in buf.items]:
        raise ValueError("Text and visual events must align before release")
    for seg, (_, _, latent) in zip(segments, buf.items, strict=True):
        emit_step(stream, seg, latent, emit_text)


def _run_reason_stream_suite(
    system: le.LiveSystem,
    requests: list[
        tuple[
            int,
            dict[str, Any],
            dict[tuple[int, str], tuple[str | None, bool]],
            Callable[[int, str], str | None],
            int | None,
            str | None,
        ]
    ],
    *,
    inverse_map: dict[int, int],
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    suffix_index: dict[int, dict[str, Any]],
    basis: np.ndarray,
    n_actions: int,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    depth: int = DEPTH,
) -> tuple[list[dict[str, Any]], bool]:
    """Run J129 role-only with single-read tombstone table and buffered reason streaming."""
    mid_guard = ms.make_middle_guard(
        base_plans_by_goal, inverse_map, action_candidates, n_actions
    )
    ans_guard = a126.make_answer_guard(
        base_plans_by_goal, inverse_map, action_candidates, n_actions
    )
    missing_code = np.asarray(system.navigator.codes[system.missing_state], dtype=np.float32)
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for (
            stream_id,
            q,
            tombstone_table,
            goal_lookup_raw,
            fault_action,
            fault_partner,
        ) in requests:
            fact_lookup = TombstoneLookup(tombstone_table)
            goal_lookup = _SpyLookup(goal_lookup_raw)
            buf = _BufferingStream()

            ans, segs, _cache, checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
                system,
                q["source"],
                q["exemplar"],
                query_id=stream_id,
                base_lookup=fact_lookup,
                goal_base_lookup=goal_lookup,
                inverse_map=inverse_map,
                base_plans_by_goal=base_plans_by_goal,
                action_candidates=action_candidates,
                suffix_index=suffix_index,
                basis=basis,
                n_actions=n_actions,
                depth=depth,
                stream=buf,
                middle_guard=mid_guard,
                answer_guard=ans_guard,
            )

            source_trace = list(info.get("source_trace") or [])
            followup_trace = list(checker.trace[len(source_trace):])
            diag = v130.diagnose_missing_evidence(
                source_name=q["source"],
                answer=ans,
                conflict_stage=info["conflict_stage"],
                inferred_goal=inf_goal,
                inferred_source=inf_src,
                source_trace=source_trace,
                followup_trace=followup_trace,
                base_plans_by_goal=base_plans_by_goal,
                presence_fn=fact_lookup.was_withheld,
            )
            reason = str(diag["reason"])
            evidence_trace = diag["presence_trace"]

            emitted_segs: list[expr.TextSegment] = []
            emit_decision(stream_id, reason, segs, buf, missing_code, stream, emitted_segs.append)
            buffered_count = len(buf.items)

            facts, bad_intermediate = bm._audit_segments(emitted_segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in emitted_segs]
            seg_texts = [s.text for s in emitted_segs]

            mid = info.get("middle_info")
            mid_calls = int(mid["calls"]) if mid is not None else 0
            ai = info.get("answer_info")
            ans_calls = int(ai["calls"]) if ai is not None else 0
            goal_base = int(info["goal_base_calls"])
            goal_verify = int(info["goal_verify_calls"])
            src_base = int(info["source_base_calls"])
            src_verify = int(info["source_verify_calls"])
            f_base = int(checker.base_calls) - src_base
            f_verify = int(checker.verify_calls) - src_verify
            goal_calls = goal_base + goal_verify
            factual_calls = src_base + src_verify + mid_calls + f_base + f_verify + ans_calls

            records.append({
                "stream_id": stream_id,
                "qid": int(q["qid"]),
                "req_idx": int(q["req_idx"]),
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
                "fault_action": fault_action,
                "fault_partner": fault_partner,
                "conflict_stage": info["conflict_stage"],
                "goal_status": info["goal_status"],
                "source_status": info["source_status"],
                "inferred_source": inf_src,
                "inferred_goal": inf_goal,
                "answer": ans,
                "facts": facts,
                "bad_intermediate": bad_intermediate,
                "segment_count": len(emitted_segs),
                "seg_ids": seg_ids,
                "seg_texts": seg_texts,
                "text_digest": cr._digest_list(seg_texts),
                "goal_calls": goal_calls,
                "factual_calls": factual_calls,
                "total_calls": goal_calls + factual_calls,
                "spy_goal_calls": int(goal_lookup.spy_calls),
                "spy_factual_calls": int(fact_lookup.spy_calls),
                "spy_total_calls": int(goal_lookup.spy_calls) + int(fact_lookup.spy_calls),
                "reason": reason,
                "evidence_trace": evidence_trace,
                "buffered_segments": buffered_count,
            })
        tiles = stream.close()
        tile_digests = {(t.query_id, t.segment_index): t.digest for t in tiles}
        expected_ids = [k for rec in records for k in rec["seg_ids"]]
        got_ids = [(t.query_id, t.segment_index) for t in tiles]
        ordered = got_ids == expected_ids
    except Exception:
        stream.close()
        raise

    for rec in records:
        ids = rec.pop("seg_ids")
        rec["tile_digests"] = [tile_digests.get(k) for k in ids]
        rec["visual_complete"] = (
            len(rec["tile_digests"]) == rec["segment_count"]
            and all(d is not None for d in rec["tile_digests"])
        )
        rec["tile_digest"] = cr._digest_list([d for d in rec["tile_digests"] if d is not None])
    return records, ordered


def _compact_record(
    rec: dict[str, Any],
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
) -> list[Any]:
    c = a127.classify_record(rec, perm_inv, true_edges)
    return [
        rec["qid"],
        rec["req_idx"],
        rec["answer"],
        rec["conflict_stage"],
        rec["facts"],
        c["answer_correct"],
        c["answer_wrong"],
        c["wrong_facts"],
        c["silent_wrong"],
        rec["visual_complete"],
        rec["text_digest"],
        rec["tile_digest"],
        rec["goal_calls"],
        rec["factual_calls"],
        rec["total_calls"],
        rec["inferred_goal"],
        rec["reason"],
        rec["evidence_trace"],
        rec["segment_count"],
        rec["spy_goal_calls"],
        rec["spy_factual_calls"],
        rec["spy_total_calls"],
    ]


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j129_path: Path = J129_JSON_PATH,
    j130_path: Path = J130_JSON_PATH,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    bundle = ob.load_bundle(bundle_path)
    system = bundle.system
    full_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))

    codes = system.navigator.codes
    maps = system.navigator.maps
    missing_state = system.missing_state
    n_states = int(codes.shape[0])
    n_actions = int(maps.shape[0])
    perm = np.asarray(full_evidence["perm"], dtype=np.int32)  # scorer only
    perm_inv = {int(perm[i]): int(i) for i in range(len(perm))}

    action_candidates, _cand_rec = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _inv_rec = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
    forward_actions = sorted([int(h2l_a), int(h2l_b)])
    local_bags, startup_lookups = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)

    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }

    by_key, collisions = s97.load_static_name_vectors(data_root)
    centroids_static, _local_cov = s97.build_local_centroids(
        local_bags_by_action, by_key, collisions
    )

    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    perm_idx = np.random.default_rng(SHUFFLE_SEED).permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )
    clean_store, _active_spellings, _compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )

    suffix_index, _local_estimate_calls = so.build_local_suffix_index(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)

    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, requests, training = bg.build_unfamiliar_goal_queries(atlas_facts)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))
    for _ri, _q in enumerate(requests):
        _q["req_idx"] = _ri

    suite_kwargs = dict(
        inverse_map=inverse_map,
        base_plans_by_goal=base_plans_by_goal,
        action_candidates=action_candidates,
        suffix_index=suffix_index,
        basis=basis,
        n_actions=n_actions,
        perm_inv=perm_inv,
        true_edges=true_edges,
    )

    # 1. Reconstruct J127 clean unfiltered to select the same 190 completed paths.
    clean_unfiltered_reqs = [
        (i, q, a127._make_lookup(clean_store), None, None) for i, q in enumerate(requests)
    ]
    clean_unfiltered_records, _clean_unf_ordered = a126._run_suite(
        system, clean_unfiltered_reqs, **suite_kwargs
    )
    selected: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (rec, q) for rec, q in zip(clean_unfiltered_records, requests) if rec["answer"] is not None
    ]

    # 2. Clean J131: single tombstone table + buffered reason stream.
    clean_filtered_store, clean_accepted_ids, clean_filter_stats = a127.filter_store_j102(
        clean_store, inverse_map, forward_actions, by_key, collisions
    )
    clean_table, clean_tombstone_stats = build_tombstone_table(clean_store, clean_filtered_store)
    clean_reqs = [
        (
            1000 + i,
            q,
            clean_table,
            a127._make_lookup(clean_store),
            None,
            None,
        )
        for i, q in enumerate(requests)
    ]
    clean_records, clean_ordered = _run_reason_stream_suite(system, clean_reqs, **suite_kwargs)

    # 3. Same 190 lex-first last-step swaps.
    swap_reqs = []
    swap_tombstones_total = 0
    swap_filter_pairs_scored = 0
    for s_idx, (rec, q) in enumerate(selected):
        last_fact = rec["facts"][-1]
        act = int(last_fact[0])
        x_raw = str(last_fact[1])
        y_raw = str(last_fact[2])
        at = rec["answer_trace"]
        inter = at["intermediate"] if at is not None else None

        forbidden = {nav.key(q["source"]), nav.key(q["exemplar"]), nav.key(rec["answer"])}
        if inter is not None:
            forbidden.add(nav.key(inter))

        partner = a127.select_swap_partner(clean_store, inverse_map, act, x_raw, y_raw, forbidden)
        if partner is None:
            raise RuntimeError(f"No swap partner found for req_idx={q['req_idx']}")
        u_raw, v_raw = partner
        swapped_store = a127.apply_reciprocal_swap(
            clean_store, inverse_map, act, x_raw, y_raw, u_raw, v_raw
        )
        swapped_filtered_store, _swapped_acc_ids, sw_stats = a127.filter_store_j102(
            swapped_store, inverse_map, forward_actions, by_key, collisions
        )
        sw_table, sw_tomb_stats = build_tombstone_table(swapped_store, swapped_filtered_store)
        swap_tombstones_total += sw_tomb_stats["tombstone_entries"]
        swap_filter_pairs_scored += sw_stats["embedding_pairs_scored"]
        swap_reqs.append(
            (
                3000 + s_idx,
                q,
                sw_table,
                a127._make_lookup(swapped_store),
                act,
                u_raw,
            )
        )

    swap_records, swap_ordered = _run_reason_stream_suite(system, swap_reqs, **suite_kwargs)

    # 4. Compact rows & post-hoc comparisons against saved J129 and J130.
    clean_compact = [_compact_record(r, perm_inv, true_edges) for r in clean_records]
    swap_compact = [_compact_record(r, perm_inv, true_edges) for r in swap_records]

    j129 = json.loads(j129_path.read_text(encoding="utf-8"))
    j130 = json.loads(j130_path.read_text(encoding="utf-8"))

    j129_clean = j129["clean_role_only_cases"]
    j129_swap = j129["swap_role_only_cases"]
    j130_clean = j130["clean_cases"]
    j130_swap = j130["swap_cases"]

    def _compare(rows: list[list[Any]], r129s: list[list[Any]], r130s: list[list[Any]]) -> dict[str, int]:
        reason_mismatches = 0
        trace_mismatches = 0
        answered_mismatches = 0
        extra_read_cases = 0
        for row, r129, r130 in zip(rows, r129s, r130s, strict=True):
            # row[16]=reason, row[17]=evidence_trace; r130[16]=reason, r130[18]=presence_trace
            if row[16] != r130[16]:
                reason_mismatches += 1
            if row[17] != r130[18]:
                trace_mismatches += 1
            if r129[2] is not None and row[:16] != r129[:16]:
                answered_mismatches += 1
            # No extra physical reads vs J129 (check spy total calls row[21] <= r129[14])
            if row[21] > r129[14]:
                extra_read_cases += 1
        return {
            "reason_mismatches": reason_mismatches,
            "trace_mismatches": trace_mismatches,
            "answered_mismatches": answered_mismatches,
            "extra_read_cases": extra_read_cases,
        }

    clean_cmp = _compare(clean_compact, j129_clean, j130_clean)
    swap_cmp = _compare(swap_compact, j129_swap, j130_swap)

    all_recs = clean_records + swap_records
    unanswered_recs = [r for r in all_recs if r["answer"] is None]
    unanswered_bad_stream = sum(
        1
        for r in unanswered_recs
        if r["segment_count"] != 1
        or r["seg_texts"] != [ABSTENTION_TEXTS[r["reason"]]]
        or len(r["facts"]) != 0
        or not r["visual_complete"]
    )
    wrong_answers = sum(1 for r in clean_compact + swap_compact if r[6])
    wrong_facts = sum(int(r[7]) for r in clean_compact + swap_compact)
    clean_answered_count = sum(1 for r in clean_records if r["answer"] is not None)
    clean_reasons = v130._count_reasons(clean_records)
    swap_reasons = v130._count_reasons(swap_records)

    missing_code = np.asarray(system.navigator.codes[system.missing_state], dtype=np.float32)
    missing_tile_digest = expr.tile_digest(system.renderer.render(missing_code))

    gates = {
        "exact_j130_reason_parity": (
            clean_cmp["reason_mismatches"] == 0
            and swap_cmp["reason_mismatches"] == 0
            and clean_cmp["trace_mismatches"] == 0
            and swap_cmp["trace_mismatches"] == 0
            and clean_reasons["unknown_goal"] == 72
        ),
        "all_144_clean_successful_unchanged": (
            clean_answered_count == 144
            and clean_cmp["answered_mismatches"] == 0
        ),
        "zero_wrong_answers_or_facts": (wrong_answers == 0 and wrong_facts == 0),
        "abstention_single_text_tile_no_partial": (
            unanswered_bad_stream == 0 and clean_ordered and swap_ordered
        ),
        "no_extra_physical_reads_vs_j129": (
            clean_cmp["extra_read_cases"] == 0 and swap_cmp["extra_read_cases"] == 0
        ),
    }
    passed = all(gates.values())

    rec_schema = [
        "qid", "req_idx", "answer", "conflict_stage", "facts",
        "answer_correct", "answer_wrong", "wrong_facts", "silent_wrong",
        "visual_complete", "text_digest", "tile_digest",
        "goal_calls", "factual_calls", "total_calls", "inferred_goal",
        "reason", "evidence_trace", "segment_count",
        "spy_goal_calls", "spy_factual_calls", "spy_total_calls",
    ]
    return {
        "experiment": "J131-reason-stream",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "probes": startup_lookups,
            "requests": len(requests),
            "selected_completed": len(selected),
            "depth": DEPTH,
        },
        "abstention_texts": ABSTENTION_TEXTS,
        "missing_tile_digest": cr._digest_list([missing_tile_digest]),
        "metrics": {
            "clean_vs_j129_j130": clean_cmp,
            "swap_vs_j129_j130": swap_cmp,
            "clean_reasons": clean_reasons,
            "swap_reasons": swap_reasons,
            "clean_answered_count": clean_answered_count,
            "unanswered_bad_stream": unanswered_bad_stream,
            "wrong_answers": wrong_answers,
            "wrong_facts": wrong_facts,
            "ordered_visuals": {"clean": clean_ordered, "swap": swap_ordered},
            "physical_costs": {
                "clean_spy_goal_calls": sum(r["spy_goal_calls"] for r in clean_records),
                "clean_spy_factual_calls": sum(r["spy_factual_calls"] for r in clean_records),
                "clean_spy_total_calls": sum(r["spy_total_calls"] for r in clean_records),
                "swap_spy_goal_calls": sum(r["spy_goal_calls"] for r in swap_records),
                "swap_spy_factual_calls": sum(r["spy_factual_calls"] for r in swap_records),
                "swap_spy_total_calls": sum(r["spy_total_calls"] for r in swap_records),
            },
            "compilation_and_tombstone_cost": {
                "clean_filter": clean_filter_stats,
                "clean_tombstones": clean_tombstone_stats,
                "swap_filter_total_embedding_pairs_scored": swap_filter_pairs_scored,
                "swap_tombstones_total": swap_tombstones_total,
            },
        },
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Fixed topology; prefiltered evidence; single partner per live request.",
            "No unseen-entity or shrinking-pool claims.",
            "Buffering holds back partial outputs until decision; no latency or time-to-first-text claim.",
            "evidence_withheld indicates uncertainty (clean links can also fail), never proof of corruption.",
        ],
        "record_schema": rec_schema,
        "clean_cases": clean_compact,
        "swap_cases": swap_compact,
    }


def write_outputs(
    summary: dict[str, Any], json_path: Path = OUT_JSON_PATH, md_path: Path = OUT_MD_PATH
) -> None:
    payload = json.dumps(summary, separators=(",", ":"))
    size = len(payload.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON size {size} exceeds {MAX_JSON_BYTES} bytes")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(payload + "\n", encoding="utf-8")

    m = summary["metrics"]
    pc = m["physical_costs"]
    cc = m["compilation_and_tombstone_cost"]
    lines = [
        "# J131 reason-stream",
        "",
        f"Status: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Metrics",
        f"- Clean reasons: {m['clean_reasons']}",
        f"- Swap reasons: {m['swap_reasons']}",
        f"- Clean vs J129/J130: {m['clean_vs_j129_j130']}",
        f"- Swap vs J129/J130: {m['swap_vs_j129_j130']}",
        f"- Clean answered unchanged: {m['clean_answered_count']}/144 (mismatches {m['clean_vs_j129_j130']['answered_mismatches']})",
        f"- Unanswered bad stream: {m['unanswered_bad_stream']}",
        f"- Wrong answers / wrong facts: {m['wrong_answers']} / {m['wrong_facts']}",
        f"- Physical spy calls (clean): total {pc['clean_spy_total_calls']} (goal {pc['clean_spy_goal_calls']}, factual {pc['clean_spy_factual_calls']})",
        f"- Physical spy calls (swap): total {pc['swap_spy_total_calls']} (goal {pc['swap_spy_goal_calls']}, factual {pc['swap_spy_factual_calls']})",
        f"- Compilation/tombstone cost (separate from physical calls): clean {cc['clean_tombstones']} ({cc['clean_filter']['embedding_pairs_scored']} pairs scored); swap {cc['swap_tombstones_total']} tombstones total ({cc['swap_filter_total_embedding_pairs_scored']} pairs scored)",
        f"- JSON size: {size} bytes",
        "",
        "## Gates",
    ]
    for k, v in summary["gates"].items():
        lines.append(f"- `{k}`: {'PASS' if v else 'FAIL'}")
    lines.extend(["", "## Limitations"])
    for item in summary["limitations"]:
        lines.append(f"- {item}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="J131 reason-stream benchmark")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--facts-path", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j129-json", type=Path, default=J129_JSON_PATH)
    parser.add_argument("--j130-json", type=Path, default=J130_JSON_PATH)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_PATH)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_PATH)
    args = parser.parse_args()

    summary = run_benchmark(
        args.data_root,
        facts_path=args.facts_path,
        j129_path=args.j129_json,
        j130_path=args.j130_json,
    )
    write_outputs(summary, json_path=args.out_json, md_path=args.out_md)
    print(json.dumps({"passed": summary["passed"], "metrics": summary["metrics"], "gates": summary["gates"]}, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
