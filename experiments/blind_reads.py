"""Form external reads without a source directory (J106).

Loads J91 once (seeds 23/25/31), probes the 240 local vocabulary words, and
recomputes J100's 83 clean anonymous bidirectional links unchanged as an opaque
callable lookup only. No external membership table, support mask, adapter, role,
perm, gold, query ID, prior query cache, spelling heuristic, or enumeration
enters the blind reader.

For each request:
- Local queries (source in local vocabulary) pass through to ``query_live``
  unchanged with zero external calls.
- External queries receive only ``(source_spelling, local_exemplar)``:
  1. Infer goal state via ``system.estimate_local(exemplar)``.
  2. Look up precomputed depth-2 latent plans for every hypothetical non-missing
     source state != goal, ordered by ``(length, action_tuple, state_id)``.
  3. Primary (``blind_reads``): probe each distinct first action on source until
     a hit, then infer the source state only if that first action uniquely
     identifies a single candidate in learned J85 ``action_candidates`` (fail
     closed otherwise).
  4. Control (``exhaustive_probe``): probe all four actions on source before
     execution, then infer source state from positive support via J94
     ``infer_states_from_support``.
  5. Supply only the inferred one-hot vector (if any) to unchanged
     ``live_expression.query_live`` with a per-request caching lookup wrapper
     that reuses all probe results including ``None`` misses.

Trusted J31 ``perm`` is used ONLY in the independent segment audit.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.blind_reads \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import action_support as a93
from experiments import anonymous_store as a100
from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import own_reads
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import support_states as s94
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/blind-reads.json"
OUT_MD_PATH = ROOT / "notes/results/blind-reads.md"
J100_JSON_PATH = a100.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_MAX_CALLS_PER_EXT = 3
REQUIRED_SAVINGS_FRACTION = 0.40


class RequestLookupCache:
    """Per-request caching wrapper around an opaque ``(action, entity) -> str | None``.

    Caches both hits and ``None`` misses by ``(int(action), nav.key(entity))``.
    Tracks distinct probe vs follow-up underlying calls and cache reuses.
    """

    def __init__(self, base_lookup: Callable[[int, str], str | None]) -> None:
        self._base = base_lookup
        self._cache: dict[tuple[int, str], str | None] = {}
        self.phase: str = "probe"
        self.probe_calls: int = 0
        self.probe_hits: int = 0
        self.probe_misses: int = 0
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
        if self.phase == "probe":
            self.probe_calls += 1
            if hit:
                self.probe_hits += 1
            else:
                self.probe_misses += 1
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
        return self.probe_calls + self.followup_calls

    @property
    def total_hits(self) -> int:
        return self.probe_hits + self.followup_hits

    @property
    def total_misses(self) -> int:
        return self.probe_misses + self.followup_misses


def precompute_goal_plans(
    navigator: nav.Navigator,
    missing_state: int,
    n_states: int,
    depth: int = DEPTH,
) -> dict[int, list[tuple[int, tuple[int, ...], int]]]:
    """For each non-missing goal, precompute viable depth-<=2 plans ordered by (len, actions, state_id)."""
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]] = {}
    for goal in range(n_states):
        if goal == missing_state:
            continue
        viable: list[tuple[int, tuple[int, ...], int]] = []
        for state_id in range(n_states):
            if state_id == missing_state or state_id == goal:
                continue
            plan = own_reads.plan_sequence(
                navigator, state_id, goal, missing_state, depth=depth
            )
            if plan is not None:
                act_tup = tuple(int(a) for a in plan)
                viable.append((len(act_tup), act_tup, int(state_id)))
        viable.sort(key=lambda item: (item[0], item[1], item[2]))
        plans_by_goal[goal] = viable
    return plans_by_goal


def _digest_list(items: list[str]) -> str:
    payload = json.dumps(items, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def run_blind_request(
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
) -> tuple[str | None, list[expr.TextSegment], RequestLookupCache, int | None]:
    """Run one request under ``primary`` (goal-ordered probe) or ``exhaustive`` (all-4 probe)."""
    if source_name in system.local_vocab:
        cache = RequestLookupCache(base_lookup)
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
        )
        return ans, segs, cache, system.estimate_local(source_name)

    cache = RequestLookupCache(base_lookup)
    cache.phase = "probe"
    goal = system.estimate_local(exemplar_name)
    inferred_state: int | None = None

    if mode == "primary":
        if goal is not None and goal in plans_by_goal:
            probed_actions: set[int] = set()
            for _length, act_tup, _state_id in plans_by_goal[goal]:
                first_act = int(act_tup[0])
                if first_act in probed_actions:
                    continue
                probed_actions.add(first_act)
                res = cache(first_act, source_name)
                if res is not None:
                    cands = action_candidates.get(first_act, frozenset())
                    if len(cands) == 1:
                        inferred_state = next(iter(cands))
                    else:
                        inferred_state = None
                    break
    elif mode == "exhaustive":
        mask = 0
        for act in range(n_actions):
            res = cache(act, source_name)
            if res is not None:
                mask |= (1 << act)
        inferred_map, _stats = s94.infer_states_from_support(
            {nav.key(source_name): mask},
            action_candidates,
            n_actions=n_actions,
        )
        inferred_state = inferred_map.get(nav.key(source_name))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    cache.phase = "followup"
    centered_vectors: dict[str, np.ndarray] = {}
    if inferred_state is not None and 0 <= inferred_state < basis.shape[0]:
        centered_vectors[source_name] = basis[inferred_state]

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
    )
    return ans, segs, cache, inferred_state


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
            ans, segs, cache, inferred_state = run_blind_request(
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
                "inferred_state": inferred_state,
                "probe_calls": cache.probe_calls,
                "probe_hits": cache.probe_hits,
                "probe_misses": cache.probe_misses,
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
                "text_digest": _digest_list(seg_texts),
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
            r["probe_calls"],
            r["probe_hits"],
            r["probe_misses"],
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
            r["inferred_state"],
            r["trace"],
        ])
    return rows


def _summarize_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    local_recs = [r for r in records if r["suite"] == "local"]
    ext_recs = [r for r in records if r["suite"] == "external"]
    two_hop_recs = [r for r in ext_recs if tuple(r["pair"]) in bm.TWO_HOP]

    max_ext_calls = max((r["calls"] for r in ext_recs), default=0)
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
        "probe_calls": sum(r["probe_calls"] for r in ext_recs),
        "probe_hits": sum(r["probe_hits"] for r in ext_recs),
        "probe_misses": sum(r["probe_misses"] for r in ext_recs),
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


def compare_to_j100_clean(
    primary_clean_rows: list[list[Any]],
    j100_path: Path = J100_JSON_PATH,
) -> dict[str, Any]:
    """Compare per-identity final answers and output digests against saved J100 primary_clean."""
    if not j100_path.exists():
        return {"compared": False, "reason": "j100_json_missing"}
    j100 = json.loads(j100_path.read_text(encoding="utf-8"))
    ref_rows = j100["cases"]["primary_clean"]
    if len(primary_clean_rows) != len(ref_rows):
        return {
            "compared": False,
            "reason": "row_count_mismatch",
            "primary_rows": len(primary_clean_rows),
            "j100_rows": len(ref_rows),
        }
    answer_mismatches = 0
    text_digest_diffs = 0
    tile_digest_diffs = 0
    abstention_digest_diffs = 0
    for pr, rr in zip(primary_clean_rows, ref_rows, strict=True):
        # J100 schema: qid(0), suite(1), pair(2), outcome(3), ..., text_digest(14), tile_digest(15), source(16), exemplar(17), expected(18), answer(19)
        # J106 schema: qid(0), suite(1), pair(2), outcome(3), ..., text_digest(17), tile_digest(18), source(19), exemplar(20), expected(21), answer(22)
        if (pr[0], pr[1], pr[2], pr[19], pr[20], pr[21]) != (
            rr[0], rr[1], rr[2], rr[16], rr[17], rr[18]
        ):
            raise ValueError(f"Case identity mismatch vs J100 at qid={pr[0]}")
        if pr[22] != rr[19]:
            answer_mismatches += 1
        if pr[17] != rr[14]:
            text_digest_diffs += 1
            if pr[3] == "abstain" and rr[3] == "abstain":
                abstention_digest_diffs += 1
        if pr[18] != rr[15]:
            tile_digest_diffs += 1
    return {
        "compared": True,
        "total_cases": len(primary_clean_rows),
        "exact_answer_match": answer_mismatches == 0,
        "answer_mismatches": answer_mismatches,
        "text_digest_diffs": text_digest_diffs,
        "tile_digest_diffs": tile_digest_diffs,
        "abstention_digest_diffs": abstention_digest_diffs,
        "j100_clean_store_calls": j100["summary"]["primary_clean"]["store_calls"],
        "j100_clean_mask_checks": j100["summary"]["primary_clean"]["mask_checks"],
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j100_path: Path = J100_JSON_PATH,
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

    # Precompute depth-2 latent plans per non-missing goal state on loaded maps.
    plans_by_goal = precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)
    clean_lookup = a100.make_dict_lookup(primary_store)
    empty_lookup = a100.make_dict_lookup({})

    # --- Freeze complete. Atlas used for benchmark query construction and audit only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    all_queries, ext_queries, training = a93._build_queries(atlas_facts)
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

    j100_cmp = compare_to_j100_clean(prim_clean_rows, j100_path=j100_path)
    prim_calls = sums["primary_clean"]["store_calls"]
    exh_calls = sums["exhaustive_clean"]["store_calls"]
    savings_vs_exhaustive = (exh_calls - prim_calls) / exh_calls if exh_calls > 0 else 0.0

    gates = {
        "exact_answers_vs_j100_clean": bool(j100_cmp.get("exact_answer_match")),
        "local_240_zero_ext_calls": (
            sums["primary_clean"]["local_correct"] == 240
            and sums["primary_clean"]["local_external_calls"] == 0
        ),
        "external_240_two_hop_74": (
            sums["primary_clean"]["external_correct"] == 240
            and sums["primary_clean"]["external_two_hop_correct"] == 74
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
        "primary_le_3_calls_per_ext": (
            sums["primary_clean"]["max_ext_calls_per_request"] <= REQUIRED_MAX_CALLS_PER_EXT
        ),
        "primary_ge_40pct_fewer_calls_vs_exhaustive": (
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
            "j100_clean_store_calls": j100_cmp.get("j100_clean_store_calls"),
            "j100_clean_mask_checks": j100_cmp.get("j100_clean_mask_checks"),
            "primary_vs_j100_extra_calls": (
                prim_calls - j100_cmp["j100_clean_store_calls"]
                if j100_cmp.get("j100_clean_store_calls") is not None
                else None
            ),
        },
        "j100_comparison": j100_cmp,
        "summary": sums,
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with prefiltered known J100 "
            "anonymous evidence (83 bidirectional links). No corruption test "
            "or generalization claim is made. Blind reads eliminate the external "
            "support-mask/adapter directory at the cost of extra probe lookups."
        ),
        "case_schema": [
            "qid", "suite", "pair", "outcome", "probe_calls", "probe_hits",
            "probe_misses", "followup_calls", "followup_hits", "followup_misses",
            "cache_hits", "calls", "returned_facts", "bad_intermediate",
            "segments", "tiles", "visuals_ok", "text_digest", "tile_digest",
            "source", "exemplar", "expected", "answer", "inferred_state", "trace",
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
    jc = report["j100_comparison"]
    g = report["gates"]

    lines = [
        "# J106 Blind Reads (Form External Reads Without a Source Directory)",
        "",
        "Uses J91 once (seeds 23/25/31) and J100's 83 clean anonymous bidirectional links as an opaque callable lookup only. Precomputes depth-2 latent plans per goal ordered by `(length, action_tuple, state_id)` and probes first actions until a hit.",
        "",
        "## Results",
        "| Arm | Local | Ext | Abstain | Wrong | Two-hop | Probe calls | Follow-up | Total calls | Misses | Cache hits | Max/req | Facts | Bad inter | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *[
            (
                f"| {name} | {v['local_correct']}/{v['local_total']} | {v['external_correct']}/{v['external_total']} "
                f"| {v['external_abstain']} | {v['external_wrong']} | {v['external_two_hop_correct']}/{v['external_two_hop_total']} "
                f"| {v['probe_calls']} | {v['followup_calls']} | {v['store_calls']} | {v['store_misses']} "
                f"| {v['cache_hits']} | {v['max_ext_calls_per_request']} | {v['returned_facts']} "
                f"| {v['bad_intermediate']} | {v['visuals_all_ok']} |"
            )
            for name, v in s.items()
        ],
        "",
        "## Comparison vs J100 Clean and Exhaustive Control",
        f"- Exact answer match vs J100 clean: `{jc.get('exact_answer_match')}` (mismatches: `{jc.get('answer_mismatches')}`)",
        f"- Text digest diffs vs J100 clean: `{jc.get('text_digest_diffs')}` (abstention digest diffs: `{jc.get('abstention_digest_diffs')}`, tile digest diffs: `{jc.get('tile_digest_diffs')}`)",
        f"- Calls: primary=`{cc['primary_clean_store_calls']}`, exhaustive=`{cc['exhaustive_clean_store_calls']}` (savings: `{cc['savings_vs_exhaustive_fraction']:.2%}`)",
        f"- J100 directory baseline: store_calls=`{cc['j100_clean_store_calls']}`, mask_checks=`{cc['j100_clean_mask_checks']}`, extra calls vs J100=`{cc['primary_vs_j100_extra_calls']}`",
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
    parser.add_argument("--j100-json", type=Path, default=J100_JSON_PATH)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts, j100_path=args.j100_json)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "cost_comparison": report["cost_comparison"],
        "j100_comparison": report["j100_comparison"],
        "summary": report["summary"],
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
