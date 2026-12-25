"""Infer an unfamiliar goal through the same lookup-only interface (J107).

Loads J91 once (seeds 23/25/31), probes the 240 local vocabulary words, and
recomputes J100's 83 clean anonymous bidirectional links unchanged as an opaque
callable lookup only. No external membership table, support mask, adapter, role,
perm, gold, query ID, prior query cache, spelling heuristic, or enumeration
enters the blind reader.

For each external request, the reader sees only ``(source_spelling,
unfamiliar_exemplar)``, where the exemplar is the same target column of the
next external atlas triple cyclically (source and exemplar triples disjoint):
- Primary (``primary``):
  1. Probe exemplar actions in ascending opaque ID until the first hit.
     Derive the unique goal state from learned J85 ``action_candidates`` or
     fail closed (``None``).
  2. If no goal is inferred, perform zero source probes.
  3. Otherwise probe distinct first actions on source ordered by J106's
     precomputed depth-2 latent plans for the inferred goal until the first
     hit, deriving the unique source state from ``action_candidates`` or
     failing closed.
- Control (``exhaustive``):
  1. Probe all four actions on exemplar and infer goal via J94
     ``infer_states_from_support``.
  2. Probe all four actions on source and infer source via J94
     ``infer_states_from_support``.
- Follow-up: supply only one-hot adapters for inferred exemplar and source to
  unchanged ``live_expression.query_live`` with a per-request caching lookup
  wrapper and async visuals.

Trusted J31 ``perm`` is used ONLY in the independent segment audit.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.blind_goals \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import action_support as a93
from experiments import anonymous_store as a100
from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import support_states as s94
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/blind-goals.json"
OUT_MD_PATH = ROOT / "notes/results/blind-goals.md"
J106_JSON_PATH = br.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_MIN_EXT_CORRECT = 170
REQUIRED_MIN_TWO_HOP_CORRECT = 40
REQUIRED_MAX_CALLS_PER_EXT = 7
REQUIRED_SAVINGS_FRACTION = 0.25


class GoalRequestLookupCache:
    """Per-request caching wrapper tracking goal, source, and follow-up stages.

    Caches both hits and ``None`` misses by ``(int(action), nav.key(entity))``.
    """

    def __init__(self, base_lookup: Callable[[int, str], str | None]) -> None:
        self._base = base_lookup
        self._cache: dict[tuple[int, str], str | None] = {}
        self.phase: str = "goal"
        self.goal_calls: int = 0
        self.goal_hits: int = 0
        self.goal_misses: int = 0
        self.source_calls: int = 0
        self.source_hits: int = 0
        self.source_misses: int = 0
        self.followup_calls: int = 0
        self.followup_hits: int = 0
        self.followup_misses: int = 0
        self.cache_hits: int = 0
        self.trace: list[list[Any]] = []

    def __call__(self, action: int, entity: str) -> str | None:
        act = int(action)
        ck = (act, nav.key(entity))
        if ck in self._cache:
            self.cache_hits += 1
            return self._cache[ck]
        res = self._base(act, entity)
        self._cache[ck] = res
        hit = res is not None
        if self.phase == "goal":
            self.goal_calls += 1
            if hit:
                self.goal_hits += 1
            else:
                self.goal_misses += 1
        elif self.phase == "source":
            self.source_calls += 1
            if hit:
                self.source_hits += 1
            else:
                self.source_misses += 1
        else:
            self.followup_calls += 1
            if hit:
                self.followup_hits += 1
            else:
                self.followup_misses += 1
        self.trace.append([self.phase[0], act, entity, res])
        return res

    @property
    def total_calls(self) -> int:
        return self.goal_calls + self.source_calls + self.followup_calls

    @property
    def total_hits(self) -> int:
        return self.goal_hits + self.source_hits + self.followup_hits

    @property
    def total_misses(self) -> int:
        return self.goal_misses + self.source_misses + self.followup_misses


def build_unfamiliar_goal_queries(
    atlas_facts: list[list[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[list[str]]]:
    """Rebuild J93 queries with external exemplars from the next atlas triple cyclically."""
    all_queries, ext_queries, training = a93._build_queries(atlas_facts)
    n_triples = len(atlas_facts)
    if n_triples < 2:
        raise ValueError("Need at least 2 external atlas triples for disjoint exemplars")

    by_triple_col: dict[tuple[int, str], int] = {}
    for idx, triple in enumerate(atlas_facts):
        for col, name in enumerate(triple):
            by_triple_col[(col, name)] = idx

    def _replace_exemplar(q: dict[str, Any]) -> dict[str, Any]:
        if q["suite"] != "external":
            return q
        src_col, dst_col = int(q["pair"][0]), int(q["pair"][1])
        src_idx = by_triple_col[(src_col, q["source"])]
        ex_idx = (src_idx + 1) % n_triples
        assert ex_idx != src_idx, "Source and exemplar triples must be disjoint"
        updated = dict(q)
        updated["exemplar"] = atlas_facts[ex_idx][dst_col]
        return updated

    new_all = [_replace_exemplar(q) for q in all_queries]
    new_ext = [_replace_exemplar(q) for q in ext_queries]
    return new_all, new_ext, training


def run_blind_goal_request(
    system: le.LiveSystem,
    source_name: str,
    exemplar_name: str,
    *,
    query_id: int,
    base_lookup: Callable[[int, str], str | None],
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    basis: np.ndarray,
    mode: str,
    n_actions: int,
    depth: int = DEPTH,
    stream: expr.ExpressionStream | None = None,
    emit_text: Callable[[expr.TextSegment], None] | None = None,
) -> tuple[str | None, list[expr.TextSegment], GoalRequestLookupCache, int | None, int | None]:
    """Run one request inferring both exemplar goal and source state without a directory."""
    if source_name in system.local_vocab:
        cache = GoalRequestLookupCache(base_lookup)
        ans, segs = le.query_live(
            system,
            source_name,
            exemplar_name,
            query_id=query_id,
            external_lookup=None,
            centered_vectors=None,
            centroids=None,
            depth=depth,
            stream=stream,
            emit_text=emit_text,
        )
        return ans, segs, cache, system.estimate_local(source_name), system.estimate_local(exemplar_name)

    cache = GoalRequestLookupCache(base_lookup)
    inferred_goal: int | None = None
    inferred_source: int | None = None

    if mode == "primary":
        cache.phase = "goal"
        for act in range(n_actions):
            res = cache(act, exemplar_name)
            if res is not None:
                cands = action_candidates.get(act, frozenset())
                if len(cands) == 1:
                    inferred_goal = next(iter(cands))
                else:
                    inferred_goal = None
                break

        if inferred_goal is not None and inferred_goal in plans_by_goal:
            cache.phase = "source"
            probed_actions: set[int] = set()
            for _length, act_tup, _state_id in plans_by_goal[inferred_goal]:
                first_act = int(act_tup[0])
                if first_act in probed_actions:
                    continue
                probed_actions.add(first_act)
                res = cache(first_act, source_name)
                if res is not None:
                    cands = action_candidates.get(first_act, frozenset())
                    if len(cands) == 1:
                        inferred_source = next(iter(cands))
                    else:
                        inferred_source = None
                    break
    elif mode == "exhaustive":
        cache.phase = "goal"
        goal_mask = 0
        for act in range(n_actions):
            res = cache(act, exemplar_name)
            if res is not None:
                goal_mask |= (1 << act)
        goal_map, _ = s94.infer_states_from_support(
            {nav.key(exemplar_name): goal_mask},
            action_candidates,
            n_actions=n_actions,
        )
        inferred_goal = goal_map.get(nav.key(exemplar_name))

        cache.phase = "source"
        src_mask = 0
        for act in range(n_actions):
            res = cache(act, source_name)
            if res is not None:
                src_mask |= (1 << act)
        src_map, _ = s94.infer_states_from_support(
            {nav.key(source_name): src_mask},
            action_candidates,
            n_actions=n_actions,
        )
        inferred_source = src_map.get(nav.key(source_name))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    cache.phase = "followup"
    centered_vectors: dict[str, np.ndarray] = {}
    if inferred_goal is not None and 0 <= inferred_goal < basis.shape[0]:
        centered_vectors[exemplar_name] = basis[inferred_goal]
    if inferred_source is not None and 0 <= inferred_source < basis.shape[0]:
        centered_vectors[source_name] = basis[inferred_source]

    ans, segs = le.query_live(
        system,
        source_name,
        exemplar_name,
        query_id=query_id,
        external_lookup=cache,
        centered_vectors=centered_vectors,
        centroids=basis,
        depth=depth,
        stream=stream,
        emit_text=emit_text,
    )
    return ans, segs, cache, inferred_source, inferred_goal


def _run_arm(
    system: le.LiveSystem,
    queries: list[dict[str, Any]],
    *,
    base_lookup: Callable[[int, str], str | None],
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    basis: np.ndarray,
    mode: str,
    n_actions: int,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    depth: int = DEPTH,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, str]]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for q in queries:
            ans, segs, cache, inferred_source, inferred_goal = run_blind_goal_request(
                system,
                q["source"],
                q["exemplar"],
                query_id=q["qid"],
                base_lookup=base_lookup,
                plans_by_goal=plans_by_goal,
                action_candidates=action_candidates,
                basis=basis,
                mode=mode,
                n_actions=n_actions,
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
                "inferred_source": inferred_source,
                "inferred_goal": inferred_goal,
                "goal_calls": cache.goal_calls,
                "goal_hits": cache.goal_hits,
                "goal_misses": cache.goal_misses,
                "source_calls": cache.source_calls,
                "source_hits": cache.source_hits,
                "source_misses": cache.source_misses,
                "followup_calls": cache.followup_calls,
                "followup_hits": cache.followup_hits,
                "followup_misses": cache.followup_misses,
                "cache_hits": cache.cache_hits,
                "calls": cache.total_calls,
                "store_hits": cache.total_hits,
                "store_misses": cache.total_misses,
                "trace": cache.trace,
                "returned_facts": len(facts),
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": br._digest_list(seg_texts),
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
        rec["tile_digest"] = br._digest_list([d for _, _, d in q_tiles])
        rec["visuals_ok"] = (
            len(q_tiles) == rec["n_segments"]
            and len(q_tiles) > 0
            and [(a, b) for a, b, _ in q_tiles] == rec["seg_ids"]
            and ordered
        )
        del rec["seg_ids"]
    return records, tile_sig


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
            r["goal_calls"],
            r["goal_hits"],
            r["goal_misses"],
            r["source_calls"],
            r["source_hits"],
            r["source_misses"],
            r["followup_calls"],
            r["followup_hits"],
            r["followup_misses"],
            r["cache_hits"],
            r["calls"],
            r["returned_facts"],
            r["bad_intermediate"],
            r["n_segments"],
            r["n_tiles"],
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
            r["source"],
            r["exemplar"],
            r["expected"],
            r["answer"],
            r["inferred_source"],
            r["inferred_goal"],
            r["trace"],
        ])
    return rows


def _summarize_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    local_recs = [r for r in records if r["suite"] == "local"]
    ext_recs = [r for r in records if r["suite"] == "external"]
    two_hop_recs = [r for r in ext_recs if tuple(r["pair"]) in bm.TWO_HOP]

    max_ext_calls = max((r["calls"] for r in ext_recs), default=0)
    unsupported_ext = [r for r in ext_recs if r["inferred_goal"] is None]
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
        "external_goal_supported": sum(1 for r in ext_recs if r["inferred_goal"] is not None),
        "external_goal_unsupported": len(unsupported_ext),
        "unsupported_source_probes": sum(r["source_calls"] for r in unsupported_ext),
        "unsupported_non_abstain": sum(1 for r in unsupported_ext if r["answer"] is not None),
        "goal_calls": sum(r["goal_calls"] for r in ext_recs),
        "goal_hits": sum(r["goal_hits"] for r in ext_recs),
        "goal_misses": sum(r["goal_misses"] for r in ext_recs),
        "source_calls": sum(r["source_calls"] for r in ext_recs),
        "source_hits": sum(r["source_hits"] for r in ext_recs),
        "source_misses": sum(r["source_misses"] for r in ext_recs),
        "followup_calls": sum(r["followup_calls"] for r in ext_recs),
        "followup_hits": sum(r["followup_hits"] for r in ext_recs),
        "followup_misses": sum(r["followup_misses"] for r in ext_recs),
        "cache_hits": sum(r["cache_hits"] for r in ext_recs),
        "store_calls": sum(r["calls"] for r in ext_recs),
        "store_hits": sum(r["store_hits"] for r in ext_recs),
        "store_misses": sum(r["store_misses"] for r in ext_recs),
        "max_ext_calls_per_request": max_ext_calls,
        "returned_facts": sum(r["returned_facts"] for r in records),
        "bad_intermediate": sum(r["bad_intermediate"] for r in records),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def compare_to_j106_clean(
    primary_clean_rows: list[list[Any]],
    j106_path: Path = J106_JSON_PATH,
) -> dict[str, Any]:
    """Compare per-identity answers vs J106 primary_clean where exemplar is supported."""
    if not j106_path.exists():
        return {"compared": False, "reason": "j106_json_missing"}
    j106 = json.loads(j106_path.read_text(encoding="utf-8"))
    ref_rows = j106["cases"]["primary_clean"]
    if len(primary_clean_rows) != len(ref_rows):
        return {
            "compared": False,
            "reason": "row_count_mismatch",
            "primary_rows": len(primary_clean_rows),
            "j106_rows": len(ref_rows),
        }
    supported_checked = 0
    answer_mismatches = 0
    j106_ext_correct = 0
    primary_ext_correct = 0
    for pr, rr in zip(primary_clean_rows, ref_rows, strict=True):
        # J106 schema: qid(0), suite(1), pair(2), outcome(3), ..., source(19), exemplar(20), expected(21), answer(22)
        # J107 schema: qid(0), suite(1), pair(2), outcome(3), ..., source(22), exemplar(23), expected(24), answer(25), inferred_source(26), inferred_goal(27)
        if (pr[0], pr[1], pr[2], pr[22], pr[24]) != (rr[0], rr[1], rr[2], rr[19], rr[21]):
            raise ValueError(f"Case identity mismatch vs J106 at qid={pr[0]}")
        if pr[1] == "external":
            if rr[3] == "correct":
                j106_ext_correct += 1
            if pr[3] == "correct":
                primary_ext_correct += 1
            if pr[27] is not None:
                supported_checked += 1
                if pr[25] != rr[22]:
                    answer_mismatches += 1
    return {
        "compared": True,
        "supported_checked": supported_checked,
        "exact_answer_match_where_supported": answer_mismatches == 0,
        "answer_mismatches": answer_mismatches,
        "j106_external_correct": j106_ext_correct,
        "primary_external_correct": primary_ext_correct,
        "answer_loss_vs_familiar_goals": j106_ext_correct - primary_ext_correct,
        "j106_clean_store_calls": j106["summary"]["primary_clean"]["store_calls"],
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j106_path: Path = J106_JSON_PATH,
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

    action_candidates, _cand_rec = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _inv_rec = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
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
    primary_store, _primary_spellings, primary_compile_stats = a100.compile_anonymous_store(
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
    all_queries, ext_queries, training = build_unfamiliar_goal_queries(atlas_facts)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}

    prim_clean_rec, _ = _run_arm(
        system,
        all_queries,
        base_lookup=clean_lookup,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        mode="primary",
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    prim_empty_rec, _ = _run_arm(
        system,
        ext_queries,
        base_lookup=empty_lookup,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        mode="primary",
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    exh_clean_rec, _ = _run_arm(
        system,
        all_queries,
        base_lookup=clean_lookup,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        mode="exhaustive",
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    exh_empty_rec, _ = _run_arm(
        system,
        ext_queries,
        base_lookup=empty_lookup,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        mode="exhaustive",
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )

    prim_clean_rows = _compact_rows(prim_clean_rec)
    prim_empty_rows = _compact_rows(prim_empty_rec)
    exh_clean_rows = _compact_rows(exh_clean_rec)
    exh_empty_rows = _compact_rows(exh_empty_rec)

    sums = {
        "primary_clean": _summarize_arm(prim_clean_rec),
        "primary_empty": _summarize_arm(prim_empty_rec),
        "exhaustive_clean": _summarize_arm(exh_clean_rec),
        "exhaustive_empty": _summarize_arm(exh_empty_rec),
    }

    j106_cmp = compare_to_j106_clean(prim_clean_rows, j106_path=j106_path)
    prim_calls = sums["primary_clean"]["store_calls"]
    exh_calls = sums["exhaustive_clean"]["store_calls"]
    savings_vs_exhaustive = (exh_calls - prim_calls) / exh_calls if exh_calls > 0 else 0.0

    gates = {
        "exact_answers_vs_j106_where_supported": bool(
            j106_cmp.get("exact_answer_match_where_supported")
        ),
        "unsupported_abstain_zero_source_probes": (
            sums["primary_clean"]["unsupported_non_abstain"] == 0
            and sums["primary_clean"]["unsupported_source_probes"] == 0
        ),
        "external_ge_170_two_hop_ge_40": (
            sums["primary_clean"]["external_correct"] >= REQUIRED_MIN_EXT_CORRECT
            and sums["primary_clean"]["external_two_hop_correct"] >= REQUIRED_MIN_TWO_HOP_CORRECT
        ),
        "no_wrong_or_bad_intermediate": (
            sums["primary_clean"]["external_wrong"] == 0
            and sums["primary_clean"]["bad_intermediate"] == 0
            and sums["primary_empty"]["external_wrong"] == 0
            and sums["primary_empty"]["bad_intermediate"] == 0
            and sums["exhaustive_clean"]["external_wrong"] == 0
            and sums["exhaustive_clean"]["bad_intermediate"] == 0
            and sums["exhaustive_empty"]["external_wrong"] == 0
            and sums["exhaustive_empty"]["bad_intermediate"] == 0
        ),
        "all_empty_abstain_no_facts": (
            sums["primary_empty"]["external_abstain"] == 330
            and sums["primary_empty"]["returned_facts"] == 0
            and sums["exhaustive_empty"]["external_abstain"] == 330
            and sums["exhaustive_empty"]["returned_facts"] == 0
        ),
        "visuals_complete_ordered_all_arms": all(s["visuals_all_ok"] for s in sums.values()),
        "primary_le_7_calls_per_ext": (
            sums["primary_clean"]["max_ext_calls_per_request"] <= REQUIRED_MAX_CALLS_PER_EXT
        ),
        "primary_ge_25pct_fewer_calls_vs_exhaustive": (
            savings_vs_exhaustive >= REQUIRED_SAVINGS_FRACTION
        ),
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
        },
        "compilation": {
            "compiled_forward_links": primary_compile_stats["compiled_forward_links"],
            "compiled_inverse_links": primary_compile_stats["compiled_inverse_links"],
            "compiled_entries": primary_compile_stats["compiled_entries"],
            "active_spellings": primary_compile_stats["active_spellings"],
        },
        "cost_comparison": {
            "primary_clean_store_calls": prim_calls,
            "exhaustive_clean_store_calls": exh_calls,
            "savings_vs_exhaustive_fraction": round(savings_vs_exhaustive, 6),
            "j106_clean_store_calls": j106_cmp.get("j106_clean_store_calls"),
            "primary_vs_j106_extra_calls": (
                prim_calls - j106_cmp["j106_clean_store_calls"]
                if j106_cmp.get("j106_clean_store_calls") is not None
                else None
            ),
        },
        "j106_comparison": j106_cmp,
        "summary": sums,
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with prefiltered known J100 "
            "anonymous evidence (83 bidirectional links). No corruption test "
            "or generalization claim is made. Blind goals eliminate the familiar "
            "exemplar assumption by probing the unfamiliar exemplar first."
        ),
        "case_schema": [
            "qid", "suite", "pair", "outcome", "goal_calls", "goal_hits",
            "goal_misses", "source_calls", "source_hits", "source_misses",
            "followup_calls", "followup_hits", "followup_misses", "cache_hits",
            "calls", "returned_facts", "bad_intermediate", "segments", "tiles",
            "visuals_ok", "text_digest", "tile_digest", "source", "exemplar",
            "expected", "answer", "inferred_source", "inferred_goal", "trace",
        ],
        "cases": {
            "primary_clean": prim_clean_rows,
            "primary_empty": prim_empty_rows,
            "exhaustive_clean": exh_clean_rows,
            "exhaustive_empty": exh_empty_rows,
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
    cc = report["cost_comparison"]
    jc = report["j106_comparison"]
    g = report["gates"]

    lines = [
        "# J107 Blind Goals (Infer an Unfamiliar Goal Through the Same Lookup-Only Interface)",
        "",
        "Uses J91 once (seeds 23/25/31) and J100's 83 clean anonymous bidirectional links as an opaque callable lookup only. External exemplars come from the same target column of the next external atlas triple cyclically (disjoint triples).",
        "",
        "## Results",
        "| Arm | Local | Ext | Abstain | Wrong | Two-hop | Goal supp/unsupp | Goal calls | Src calls | Follow-up | Total calls | Misses | Cache hits | Max/req | Facts | Bad inter | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *[
            (
                f"| {name} | {v['local_correct']}/{v['local_total']} | {v['external_correct']}/{v['external_total']} "
                f"| {v['external_abstain']} | {v['external_wrong']} | {v['external_two_hop_correct']}/{v['external_two_hop_total']} "
                f"| {v['external_goal_supported']}/{v['external_goal_unsupported']} "
                f"| {v['goal_calls']} | {v['source_calls']} | {v['followup_calls']} | {v['store_calls']} | {v['store_misses']} "
                f"| {v['cache_hits']} | {v['max_ext_calls_per_request']} | {v['returned_facts']} "
                f"| {v['bad_intermediate']} | {v['visuals_all_ok']} |"
            )
            for name, v in s.items()
        ],
        "",
        "## Comparison vs J106 Clean and Exhaustive Control",
        f"- Exact answer match vs J106 clean (where supported): `{jc.get('exact_answer_match_where_supported')}` (checked: `{jc.get('supported_checked')}`, mismatches: `{jc.get('answer_mismatches')}`)",
        f"- Answer loss vs familiar goals (J106): `{jc.get('answer_loss_vs_familiar_goals')}` (`{jc.get('j106_external_correct')}` -> `{jc.get('primary_external_correct')}`)",
        f"- Calls: primary=`{cc['primary_clean_store_calls']}`, exhaustive=`{cc['exhaustive_clean_store_calls']}` (savings: `{cc['savings_vs_exhaustive_fraction']:.2%}`)",
        f"- Extra calls vs J106 clean (`{cc['j106_clean_store_calls']}`): `{cc['primary_vs_j106_extra_calls']}`",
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
    parser.add_argument("--j106-json", type=Path, default=J106_JSON_PATH)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts, j106_path=args.j106_json)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "cost_comparison": report["cost_comparison"],
        "j106_comparison": report["j106_comparison"],
        "summary": report["summary"],
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
