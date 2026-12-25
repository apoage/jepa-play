"""Suppress pointless clarification when no source is reachable (J109).

Loads J91 once (seeds 23/25/31), probes the 240 local vocabulary words, and
recomputes J100's 83 clean anonymous bidirectional links unchanged as an opaque
callable lookup only. No external membership table, support mask, adapter, role,
perm, gold, query ID, prior query cache, spelling heuristic, or enumeration
enters the reader.

For each external request, the reader sees only
``(source_spelling, exemplar1, lookup, clarify)`` where ``clarify`` is a
zero-argument callback returning a second exemplar string or ``None``:
- Run the unchanged J107 ``primary`` request with ``exemplar1`` through a
  request-scoped memoizing lookup wrapper (caches both hits and ``None`` misses
  across all stages of the request, no cross-request state).
- Only if inferred goal is ``None`` after four goal misses:
  - Probe source actions in ascending opaque ID until the first hit or
    exhaustion, with NO emission of probe results.
  - Only on a witness hit, call ``clarify()`` once.
  - If ``clarify()`` returns a non-``None`` second exemplar, retry the
    unchanged J107 ``primary`` request once with that exemplar (reusing the
    same request-scoped memoizing wrapper).
- Never loop. Retain all attempts with distinct stream IDs and ordered async
  visuals for every emitted segment including unknowns.

Arms:
- ``primary_clean``: clean lookup + simulated +2 cyclic same-column responder.
- ``empty_responding``: empty lookup + simulated +2 cyclic responder.

Trusted J31 ``perm`` is used ONLY in the independent segment audit.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.source_witness \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import anonymous_store as a100
from experiments import blind_goals as bg
from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import goal_clarification as gc
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/source-witness.json"
OUT_MD_PATH = ROOT / "notes/results/source-witness.md"
J108_JSON_PATH = gc.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

RETRY_STREAM_OFFSET = gc.RETRY_STREAM_OFFSET
J108_CLEAN_CALLBACKS = 72
REQUIRED_MAX_CLEAN_CALLS = 1850
REQUIRED_MAX_EMPTY_CALLS = 2640


class RequestMemoLookup:
    """Request-scoped memoizing wrapper tracking underlying store calls.

    Caches both hits and ``None`` misses by ``(int(action), nav.key(entity))``
    for the lifetime of a single request (no cross-request state).
    """

    def __init__(self, base_lookup: Callable[[int, str], str | None]) -> None:
        self._base = base_lookup
        self._cache: dict[tuple[int, str], str | None] = {}
        self.phase: str = "g"
        self.trace: list[list[Any]] = []
        self.cache_hits: int = 0
        self.phase_calls: dict[str, int] = {"g": 0, "s": 0, "f": 0, "w": 0}
        self.phase_hits: dict[str, int] = {"g": 0, "s": 0, "f": 0, "w": 0}
        self.phase_misses: dict[str, int] = {"g": 0, "s": 0, "f": 0, "w": 0}
        self.phase_cache_hits: dict[str, int] = {"g": 0, "s": 0, "f": 0, "w": 0}

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        ck = (act, nav.key(entity))
        if ck in self._cache:
            self.cache_hits += 1
            self.phase_cache_hits[self.phase] += 1
            return self._cache[ck]
        res = self._base(act, entity)
        self._cache[ck] = res
        self.phase_calls[self.phase] += 1
        if res is not None:
            self.phase_hits[self.phase] += 1
        else:
            self.phase_misses[self.phase] += 1
        self.trace.append([self.phase, act, entity, res])
        return res

    def begin_attempt(self) -> tuple[int, int, dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
        return (
            len(self.trace),
            self.cache_hits,
            dict(self.phase_calls),
            dict(self.phase_hits),
            dict(self.phase_misses),
            dict(self.phase_cache_hits),
        )

    def end_attempt(
        self,
        snap: tuple[int, int, dict[str, int], dict[str, int], dict[str, int], dict[str, int]],
    ) -> dict[str, Any]:
        tr_start, ch_start, pc0, ph0, pm0, pch0 = snap
        att_trace = self.trace[tr_start:]
        return {
            "trace": att_trace,
            "cache_hits": self.cache_hits - ch_start,
            "goal_calls": self.phase_calls["g"] - pc0["g"],
            "goal_hits": self.phase_hits["g"] - ph0["g"],
            "goal_misses": self.phase_misses["g"] - pm0["g"],
            "source_calls": self.phase_calls["s"] - pc0["s"],
            "source_hits": self.phase_hits["s"] - ph0["s"],
            "source_misses": self.phase_misses["s"] - pm0["s"],
            "followup_calls": self.phase_calls["f"] - pc0["f"],
            "followup_hits": self.phase_hits["f"] - ph0["f"],
            "followup_misses": self.phase_misses["f"] - pm0["f"],
            "witness_calls": self.phase_calls["w"] - pc0["w"],
            "witness_hits": self.phase_hits["w"] - ph0["w"],
            "witness_misses": self.phase_misses["w"] - pm0["w"],
            "calls": len(att_trace),
        }


def run_source_witness_request(
    system: le.LiveSystem,
    source_name: str,
    exemplar_name: str,
    *,
    query_id: int,
    retry_query_id: int,
    base_lookup: Callable[[int, str], str | None],
    clarify: Callable[[], str | None],
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    basis: np.ndarray,
    n_actions: int,
    depth: int = DEPTH,
    stream: expr.ExpressionStream | None = None,
    emit_text: Callable[[expr.TextSegment], None] | None = None,
) -> dict[str, Any]:
    """Run J107 primary, probe source witness on 4 goal misses, ask once on hit."""
    memo = RequestMemoLookup(base_lookup)
    attempts: list[dict[str, Any]] = []

    def _run_primary(ex_name: str, qid: int) -> tuple[Any, list[Any], bg.GoalRequestLookupCache, int | None, int | None, dict[str, Any]]:
        snap = memo.begin_attempt()
        # In this benchmark the exemplar and source triples are disjoint.
        # An uncached lookup on a third name is the second hop.
        def wrapped_base(action: int, entity: str) -> str | None:
            memo.phase = "g" if entity == ex_name else "s" if entity == source_name else "f"
            return memo(action, entity)

        ans, segs, cache, inf_src, inf_goal = bg.run_blind_goal_request(
            system,
            source_name,
            ex_name,
            query_id=qid,
            base_lookup=wrapped_base,
            plans_by_goal=plans_by_goal,
            action_candidates=action_candidates,
            basis=basis,
            mode="primary",
            n_actions=n_actions,
            depth=depth,
            stream=stream,
            emit_text=emit_text,
        )

        stats = memo.end_attempt(snap)
        return ans, segs, cache, inf_src, inf_goal, stats

    ans1, segs1, cache1, inf_src1, inf_goal1, stats1 = _run_primary(exemplar_name, query_id)
    attempts.append(
        {
            "attempt": 1,
            "stream_id": query_id,
            "exemplar": exemplar_name,
            "answer": ans1,
            "segs": segs1,
            "cache": cache1,
            "underlying": stats1,
            "inferred_source": inf_src1,
            "inferred_goal": inf_goal1,
        }
    )

    witness_probed = False
    witness_hit = False
    witness_action: int | None = None
    witness_trace: list[list[Any]] = []
    witness_calls = 0
    witness_hits = 0
    witness_misses = 0
    witness_cache_hits = 0

    callback_asked = False
    callback_exemplar: str | None = None
    final_ans = ans1
    final_src = inf_src1
    final_goal = inf_goal1

    is_external = source_name not in system.local_vocab
    absent_goal_evidence = (
        is_external
        and inf_goal1 is None
        and cache1.goal_calls == n_actions
        and cache1.goal_hits == 0
        and cache1.goal_misses == n_actions
    )
    if absent_goal_evidence:
        witness_probed = True
        memo.phase = "w"
        w_snap = memo.begin_attempt()
        for act in range(n_actions):
            res = memo(act, source_name)
            if res is not None:
                witness_hit = True
                witness_action = act
                break
        w_stats = memo.end_attempt(w_snap)
        witness_trace = w_stats["trace"]
        witness_calls = w_stats["witness_calls"]
        witness_hits = w_stats["witness_hits"]
        witness_misses = w_stats["witness_misses"]
        witness_cache_hits = w_stats["cache_hits"]

        if witness_hit:
            callback_asked = True
            callback_exemplar = clarify()
            if callback_exemplar is not None:
                ans2, segs2, cache2, inf_src2, inf_goal2, stats2 = _run_primary(
                    callback_exemplar, retry_query_id
                )
                attempts.append(
                    {
                        "attempt": 2,
                        "stream_id": retry_query_id,
                        "exemplar": callback_exemplar,
                        "answer": ans2,
                        "segs": segs2,
                        "cache": cache2,
                        "underlying": stats2,
                        "inferred_source": inf_src2,
                        "inferred_goal": inf_goal2,
                    }
                )
                final_ans = ans2
                final_src = inf_src2
                final_goal = inf_goal2

    return {
        "answer": final_ans,
        "inferred_source": final_src,
        "inferred_goal": final_goal,
        "witness_probed": witness_probed,
        "witness_hit": witness_hit,
        "witness_action": witness_action,
        "witness_trace": witness_trace,
        "witness_calls": witness_calls,
        "witness_hits": witness_hits,
        "witness_misses": witness_misses,
        "witness_cache_hits": witness_cache_hits,
        "callback_asked": callback_asked,
        "callback_exemplar": callback_exemplar,
        "underlying_cache_hits": memo.cache_hits,
        "underlying_total_calls": len(memo.trace),
        "attempts": attempts,
    }


def _run_arm(
    system: le.LiveSystem,
    queries: list[dict[str, Any]],
    *,
    base_lookup: Callable[[int, str], str | None],
    responder_map: dict[int, str] | None,
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    basis: np.ndarray,
    n_actions: int,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    all_seg_ids: list[tuple[int, int]] = []
    try:
        for q in queries:
            qid = int(q["qid"])

            def _clarify(_qid: int = qid) -> str | None:
                if responder_map is None:
                    return None
                return responder_map.get(_qid)

            res = run_source_witness_request(
                system,
                q["source"],
                q["exemplar"],
                query_id=qid,
                retry_query_id=qid + RETRY_STREAM_OFFSET,
                base_lookup=base_lookup,
                clarify=_clarify,
                plans_by_goal=plans_by_goal,
                action_candidates=action_candidates,
                basis=basis,
                n_actions=n_actions,
                depth=depth,
                stream=stream,
            )

            attempt_recs: list[dict[str, Any]] = []
            for att in res["attempts"]:
                segs = att["segs"]
                u = att["underlying"]
                facts, bad_inter = bm._audit_segments(segs, perm_inv, true_edges)
                seg_ids = [(s.query_id, s.segment_index) for s in segs]
                all_seg_ids.extend(seg_ids)
                seg_texts = [s.text for s in segs]
                attempt_recs.append({
                    "attempt": att["attempt"],
                    "stream_id": att["stream_id"],
                    "exemplar": att["exemplar"],
                    "answer": att["answer"],
                    "inferred_source": att["inferred_source"],
                    "inferred_goal": att["inferred_goal"],
                    "goal_calls": u["goal_calls"],
                    "goal_hits": u["goal_hits"],
                    "goal_misses": u["goal_misses"],
                    "source_calls": u["source_calls"],
                    "source_hits": u["source_hits"],
                    "source_misses": u["source_misses"],
                    "followup_calls": u["followup_calls"],
                    "followup_hits": u["followup_hits"],
                    "followup_misses": u["followup_misses"],
                    "cache_hits": u["cache_hits"],
                    "calls": u["calls"],
                    "trace": u["trace"],
                    "returned_facts": len(facts),
                    "bad_intermediate": bad_inter,
                    "n_segments": len(segs),
                    "seg_ids": seg_ids,
                    "text_digest": br._digest_list(seg_texts),
                })

            records.append({
                "qid": qid,
                "suite": q["suite"],
                "pair": q["pair"],
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
                "answer": res["answer"],
                "inferred_source": res["inferred_source"],
                "inferred_goal": res["inferred_goal"],
                "witness_probed": res["witness_probed"],
                "witness_hit": res["witness_hit"],
                "witness_action": res["witness_action"],
                "witness_calls": res["witness_calls"],
                "witness_hits": res["witness_hits"],
                "witness_misses": res["witness_misses"],
                "witness_cache_hits": res["witness_cache_hits"],
                "witness_trace": res["witness_trace"],
                "callback_asked": res["callback_asked"],
                "callback_exemplar": res["callback_exemplar"],
                "underlying_cache_hits": res["underlying_cache_hits"],
                "underlying_total_calls": res["underlying_total_calls"],
                "attempts": attempt_recs,
            })
    finally:
        tiles = stream.close()

    tile_ids = [(t.query_id, t.segment_index) for t in tiles]
    ordered_all = len(set(all_seg_ids)) == len(all_seg_ids) and all_seg_ids == tile_ids
    tiles_by_stream: dict[int, list[tuple[int, int, str]]] = {}
    for t in tiles:
        tiles_by_stream.setdefault(t.query_id, []).append((t.query_id, t.segment_index, t.digest))

    for rec in records:
        all_ok = True
        for att in rec["attempts"]:
            s_tiles = tiles_by_stream.get(att["stream_id"], [])
            att["n_tiles"] = len(s_tiles)
            att["tile_digest"] = br._digest_list([d for _, _, d in s_tiles])
            att["visuals_ok"] = (
                len(s_tiles) == att["n_segments"]
                and len(s_tiles) > 0
                and [(a, b) for a, b, _ in s_tiles] == att["seg_ids"]
                and ordered_all
            )
            all_ok = all_ok and att["visuals_ok"]
            del att["seg_ids"]
        rec["visuals_ok"] = all_ok
    return records


def _compact_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for r in records:
        if r["answer"] is None:
            outcome = "abstain"
        elif nav.key(r["answer"]) == nav.key(r["expected"]):
            outcome = "correct"
        else:
            outcome = "wrong"
        att_compact = [
            [
                a["attempt"],
                a["stream_id"],
                a["exemplar"],
                a["answer"],
                a["inferred_source"],
                a["inferred_goal"],
                a["goal_calls"],
                a["goal_hits"],
                a["goal_misses"],
                a["source_calls"],
                a["source_hits"],
                a["source_misses"],
                a["followup_calls"],
                a["followup_hits"],
                a["followup_misses"],
                a["cache_hits"],
                a["calls"],
                a["returned_facts"],
                a["bad_intermediate"],
                a["n_segments"],
                a["n_tiles"],
                a["visuals_ok"],
                a["text_digest"],
                a["tile_digest"],
                a["trace"],
            ]
            for a in r["attempts"]
        ]
        rows.append([
            r["qid"],
            r["suite"],
            r["pair"],
            outcome,
            r["source"],
            r["exemplar"],
            r["expected"],
            r["answer"],
            r["inferred_source"],
            r["inferred_goal"],
            r["witness_probed"],
            r["witness_hit"],
            r["witness_action"],
            r["witness_calls"],
            r["witness_hits"],
            r["witness_misses"],
            r["witness_cache_hits"],
            r["witness_trace"],
            r["callback_asked"],
            r["callback_exemplar"],
            r["visuals_ok"],
            att_compact,
        ])
    return rows


def _summarize_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    ext_recs = [r for r in records if r["suite"] == "external"]
    two_hop_recs = [r for r in ext_recs if tuple(r["pair"]) in bm.TWO_HOP]

    all_ext_atts = [a for r in ext_recs for a in r["attempts"]]
    retried_ext = [r for r in ext_recs if len(r["attempts"]) > 1]

    goal_calls = sum(a["goal_calls"] for a in all_ext_atts)
    goal_hits = sum(a["goal_hits"] for a in all_ext_atts)
    goal_misses = sum(a["goal_misses"] for a in all_ext_atts)
    source_calls = sum(a["source_calls"] for a in all_ext_atts)
    source_hits = sum(a["source_hits"] for a in all_ext_atts)
    source_misses = sum(a["source_misses"] for a in all_ext_atts)
    followup_calls = sum(a["followup_calls"] for a in all_ext_atts)
    followup_hits = sum(a["followup_hits"] for a in all_ext_atts)
    followup_misses = sum(a["followup_misses"] for a in all_ext_atts)
    witness_calls = sum(r["witness_calls"] for r in ext_recs)
    witness_hits = sum(r["witness_hits"] for r in ext_recs)
    witness_misses = sum(r["witness_misses"] for r in ext_recs)
    cache_hits = sum(r["underlying_cache_hits"] for r in ext_recs)
    store_calls = goal_calls + source_calls + followup_calls + witness_calls
    store_hits = goal_hits + source_hits + followup_hits + witness_hits
    store_misses = goal_misses + source_misses + followup_misses + witness_misses

    return {
        "total": len(records),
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
        "witness_probed": sum(1 for r in ext_recs if r["witness_probed"]),
        "witness_found": sum(1 for r in ext_recs if r["witness_hit"]),
        "callbacks_asked": sum(1 for r in ext_recs if r["callback_asked"]),
        "callbacks_with_response": sum(1 for r in ext_recs if r["callback_exemplar"] is not None),
        "retries": len(retried_ext),
        "retry_goal_supported": sum(1 for r in retried_ext if r["inferred_goal"] is not None),
        "retry_correct": sum(
            1 for r in retried_ext if r["answer"] is not None and nav.key(r["answer"]) == nav.key(r["expected"])
        ),
        "goal_calls": goal_calls,
        "goal_hits": goal_hits,
        "goal_misses": goal_misses,
        "source_calls": source_calls,
        "source_hits": source_hits,
        "source_misses": source_misses,
        "followup_calls": followup_calls,
        "followup_hits": followup_hits,
        "followup_misses": followup_misses,
        "witness_calls": witness_calls,
        "witness_hits": witness_hits,
        "witness_misses": witness_misses,
        "cache_hits": cache_hits,
        "store_calls": store_calls,
        "store_hits": store_hits,
        "store_misses": store_misses,
        "max_ext_calls_per_request": max(
            (r["underlying_total_calls"] for r in ext_recs), default=0
        ),
        "returned_facts": sum(a["returned_facts"] for a in all_ext_atts),
        "bad_intermediate": sum(a["bad_intermediate"] for a in all_ext_atts),
        "visuals_all_ok": all(r["visuals_ok"] for r in ext_recs),
    }


def compare_to_j108(
    primary_rows: list[list[Any]],
    empty_rows: list[list[Any]],
    j108_path: Path = J108_JSON_PATH,
) -> dict[str, Any]:
    if not j108_path.exists():
        return {"compared_j108": False, "reason": "j108_json_missing"}
    j108 = json.loads(j108_path.read_text(encoding="utf-8"))
    j108_clean_ext = [r for r in j108["cases"]["primary_clean"] if r[1] == "external"]
    j108_empty_ext = j108["cases"]["empty_responding"]

    if len(primary_rows) != len(j108_clean_ext) or len(empty_rows) != len(j108_empty_ext):
        return {"compared_j108": False, "reason": "row_count_mismatch"}

    answer_mismatches = 0
    unchanged_cb_checked = 0
    unchanged_output_mismatches = 0
    j108_ext_correct = 0
    primary_ext_correct = 0
    j108_clean_callbacks = j108["summary"]["primary_clean"]["callbacks_asked"]
    j108_empty_callbacks = j108["summary"]["empty_responding"]["callbacks_asked"]
    j108_clean_calls = j108["summary"]["primary_clean"]["store_calls"]
    j108_empty_calls = j108["summary"]["empty_responding"]["store_calls"]

    for pr, jr in zip(primary_rows, j108_clean_ext, strict=True):
        # J108 row: qid(0), suite(1), pair(2), outcome(3), source(4), exemplar(5), expected(6),
        #           answer(7), inferred_source(8), inferred_goal(9), callback_asked(10),
        #           callback_exemplar(11), visuals_ok(12), attempts(13)
        # J109 row: qid(0), suite(1), pair(2), outcome(3), source(4), exemplar(5), expected(6),
        #           answer(7), inferred_source(8), inferred_goal(9), witness_probed(10),
        #           witness_hit(11), witness_action(12), witness_calls(13), witness_hits(14),
        #           witness_misses(15), witness_cache_hits(16), witness_trace(17),
        #           callback_asked(18), callback_exemplar(19), visuals_ok(20), attempts(21)
        if (pr[0], pr[1], pr[2], pr[4], pr[5], pr[6]) != (jr[0], jr[1], jr[2], jr[4], jr[5], jr[6]):
            raise ValueError(f"Case identity mismatch vs J108 at qid={pr[0]}")
        if jr[3] == "correct":
            j108_ext_correct += 1
        if pr[3] == "correct":
            primary_ext_correct += 1
        if pr[7] != jr[7]:
            answer_mismatches += 1
        if bool(pr[18]) == bool(jr[10]):
            unchanged_cb_checked += 1
            p_atts = pr[21]
            j_atts = jr[13]
            if len(p_atts) != len(j_atts) or any(
                (pa[22], pa[23]) != (ja[22], ja[23]) for pa, ja in zip(p_atts, j_atts, strict=True)
            ):
                unchanged_output_mismatches += 1

    primary_calls = sum(a[16] for r in primary_rows for a in r[21]) + sum(r[13] for r in primary_rows)
    empty_calls = sum(a[16] for r in empty_rows for a in r[21]) + sum(r[13] for r in empty_rows)
    primary_callbacks = sum(1 for r in primary_rows if r[18])
    empty_callbacks = sum(1 for r in empty_rows if r[18])

    return {
        "compared_j108": True,
        "j108_external_correct": j108_ext_correct,
        "primary_external_correct": primary_ext_correct,
        "answer_mismatches_vs_j108": answer_mismatches,
        "exact_answers_vs_j108": answer_mismatches == 0,
        "unchanged_callback_checked": unchanged_cb_checked,
        "unchanged_output_mismatches": unchanged_output_mismatches,
        "unchanged_outputs_match_j108": unchanged_output_mismatches == 0,
        "j108_clean_callbacks": j108_clean_callbacks,
        "primary_clean_callbacks": primary_callbacks,
        "clean_callbacks_saved": j108_clean_callbacks - primary_callbacks,
        "j108_empty_callbacks": j108_empty_callbacks,
        "empty_callbacks": empty_callbacks,
        "empty_callbacks_saved": j108_empty_callbacks - empty_callbacks,
        "j108_clean_store_calls": j108_clean_calls,
        "primary_clean_store_calls": primary_calls,
        "clean_extra_calls_vs_j108": primary_calls - j108_clean_calls,
        "j108_empty_store_calls": j108_empty_calls,
        "empty_store_calls": empty_calls,
        "empty_extra_calls_vs_j108": empty_calls - j108_empty_calls,
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j108_path: Path = J108_JSON_PATH,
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

    action_candidates, _ = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _ = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
    local_bags, startup_lookups = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)

    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }

    by_key, collisions = s97.load_static_name_vectors(data_root)
    centroids_static, _ = s97.build_local_centroids(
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
    primary_store, _spellings, primary_compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )

    plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)
    clean_lookup = a100.make_dict_lookup(primary_store)
    empty_lookup = a100.make_dict_lookup({})

    # --- Freeze complete. Atlas used for benchmark query construction and audit only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_queries, training = bg.build_unfamiliar_goal_queries(atlas_facts)
    second_map = gc.build_second_exemplar_map(atlas_facts, ext_queries)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}

    prim_clean_rec = _run_arm(
        system,
        ext_queries,
        base_lookup=clean_lookup,
        responder_map=second_map,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    empty_resp_rec = _run_arm(
        system,
        ext_queries,
        base_lookup=empty_lookup,
        responder_map=second_map,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )

    prim_clean_rows = _compact_rows(prim_clean_rec)
    empty_resp_rows = _compact_rows(empty_resp_rec)

    sums = {
        "primary_clean": _summarize_arm(prim_clean_rec),
        "empty_responding": _summarize_arm(empty_resp_rec),
    }

    cmp = compare_to_j108(prim_clean_rows, empty_resp_rows, j108_path=j108_path)

    p = sums["primary_clean"]
    e = sums["empty_responding"]

    gates = {
        "exact_answers_vs_j108_clean": bool(cmp.get("exact_answers_vs_j108")) and p["external_correct"] == 228,
        "no_wrong_or_bad_intermediate": (
            p["external_wrong"] == 0 and p["bad_intermediate"] == 0
            and e["external_wrong"] == 0 and e["bad_intermediate"] == 0
        ),
        "unchanged_outputs_match_j108": bool(cmp.get("unchanged_outputs_match_j108")),
        "fewer_clean_callbacks_than_72": p["callbacks_asked"] < J108_CLEAN_CALLBACKS,
        "empty_zero_callbacks_330_refused": (
            e["callbacks_asked"] == 0
            and e["external_abstain"] == 330
            and e["returned_facts"] == 0
        ),
        "visuals_complete_ordered_all_arms": all(s["visuals_all_ok"] for s in sums.values()),
        "clean_calls_le_1850": p["store_calls"] <= REQUIRED_MAX_CLEAN_CALLS,
        "empty_calls_le_2640": e["store_calls"] <= REQUIRED_MAX_EMPTY_CALLS,
    }
    gates["passed"] = all(gates.values())

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "startup_lookups": startup_lookups,
            "depth": DEPTH,
            "transition_tol": bm.TRANSITION_TOL,
            "n_local": 240,
            "n_external": 330,
            "retry_stream_offset": RETRY_STREAM_OFFSET,
        },
        "compilation": {
            "compiled_forward_links": primary_compile_stats["compiled_forward_links"],
            "compiled_inverse_links": primary_compile_stats["compiled_inverse_links"],
            "compiled_entries": primary_compile_stats["compiled_entries"],
            "active_spellings": primary_compile_stats["active_spellings"],
        },
        "comparison": cmp,
        "summary": sums,
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with simulated cooperative same-role "
            "+2 cyclic exemplar responder and prefiltered known J100 anonymous evidence "
            "(83 bidirectional links). A source witness miss cannot distinguish an empty "
            "store from an unsupported source. No corruption test or generalization claim "
            "is made."
        ),
        "case_schema": [
            "qid", "suite", "pair", "outcome", "source", "exemplar", "expected",
            "answer", "inferred_source", "inferred_goal", "witness_probed",
            "witness_hit", "witness_action", "witness_calls", "witness_hits",
            "witness_misses", "witness_cache_hits", "witness_trace",
            "callback_asked", "callback_exemplar", "visuals_ok", "attempts",
        ],
        "attempt_schema": [
            "attempt", "stream_id", "exemplar", "answer", "inferred_source",
            "inferred_goal", "goal_calls", "goal_hits", "goal_misses",
            "source_calls", "source_hits", "source_misses", "followup_calls",
            "followup_hits", "followup_misses", "cache_hits", "calls",
            "returned_facts", "bad_intermediate", "n_segments", "n_tiles",
            "visuals_ok", "text_digest", "tile_digest", "trace",
        ],
        "cases": {
            "primary_clean": prim_clean_rows,
            "empty_responding": empty_resp_rows,
        },
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size = len(raw.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]
    cmp = report["comparison"]
    g = report["gates"]

    lines = [
        "# J109 Source Witness (Suppress Pointless Clarification When No Source Is Reachable)",
        "",
        "Uses J91 once (seeds 23/25/31) and J100's 83 clean anonymous bidirectional links as an opaque callable lookup only. On four goal misses in J107 primary, probes source actions ascending opaque ID until first hit or exhaustion (no emission of probe results) and asks the zero-argument callback once only on a witness hit. Uses request-scoped memoization across all stages including misses.",
        "",
        "## Results",
        "| Arm | Ext | Abstain | Wrong | Two-hop | Witness (hit) | Callbacks | Retries | Retry supp/ok | Goal (miss) | Witness calls (miss) | Src (miss) | Follow-up | Cache hits | Total calls | Facts | Bad inter | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *[
            (
                f"| {name} | {v['external_correct']}/{v['external_total']} "
                f"| {v['external_abstain']} | {v['external_wrong']} | {v['external_two_hop_correct']}/{v['external_two_hop_total']} "
                f"| {v['witness_probed']} ({v['witness_found']}) | {v['callbacks_asked']} | {v['retries']} | {v['retry_goal_supported']}/{v['retry_correct']} "
                f"| {v['goal_calls']} ({v['goal_misses']}) | {v['witness_calls']} ({v['witness_misses']}) "
                f"| {v['source_calls']} ({v['source_misses']}) | {v['followup_calls']} "
                f"| {v['cache_hits']} | {v['store_calls']} | {v['returned_facts']} "
                f"| {v['bad_intermediate']} | {v['visuals_all_ok']} |"
            )
            for name, v in s.items()
        ],
        "",
        "## Comparison vs J108",
        f"- Exact answers vs J108 clean: `{cmp.get('exact_answers_vs_j108')}` (`{cmp.get('j108_external_correct')}` -> `{cmp.get('primary_external_correct')}`, mismatches: `{cmp.get('answer_mismatches_vs_j108')}`)",
        f"- Unchanged-callback outputs identical to J108 (text/tile digests): `{cmp.get('unchanged_outputs_match_j108')}` (checked: `{cmp.get('unchanged_callback_checked')}`, mismatches: `{cmp.get('unchanged_output_mismatches')}`)",
        f"- Clean callbacks saved vs J108: `{cmp.get('clean_callbacks_saved')}` (`{cmp.get('j108_clean_callbacks')}` -> `{cmp.get('primary_clean_callbacks')}`)",
        f"- Empty callbacks saved vs J108: `{cmp.get('empty_callbacks_saved')}` (`{cmp.get('j108_empty_callbacks')}` -> `{cmp.get('empty_callbacks')}`)",
        f"- Underlying clean calls vs J108: `{cmp.get('primary_clean_store_calls')}` vs `{cmp.get('j108_clean_store_calls')}` (extra: `{cmp.get('clean_extra_calls_vs_j108')}`)",
        f"- Underlying empty calls vs J108: `{cmp.get('empty_store_calls')}` vs `{cmp.get('j108_empty_store_calls')}` (extra: `{cmp.get('empty_extra_calls_vs_j108')}`)",
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument("--facts", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j108-json", type=Path, default=J108_JSON_PATH)
    args = parser.parse_args()

    report = run_benchmark(
        args.data_root,
        facts_path=args.facts,
        j108_path=args.j108_json,
    )
    write_outputs(report)
    print(json.dumps(report["gates"], sort_keys=True))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
