"""Compose J119 goal stopping and J121 source stopping in live retrieval (J122).

Runs J119 owner stopping at the goal stage, then J121 source owner stopping
(including non-plan actions, with plan-hit projection) at the source stage,
sharing a single J111 ``InverseCheckedLookup`` inside J107
``GoalRequestLookupCache`` per cold request (no repeated stages).

On either conflict stage: stops immediately, executes zero later-stage calls,
emits zero facts, returns ``None``, and streams an explicit stage-specific
abstention text with the missing latent tile via the same ordered async visual
worker as J120.

On clean requests: preserves ``live_expression.query_live`` and all J120 clean
answers, text/tile digests, inferred goals, source states, emitted facts, and
followup costs.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.dual_stream \\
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
from experiments import checked_reads as cr
from experiments import compact_evidence as ce
from experiments import conflict_stream as c120
from experiments import goal_conflict as gc
from experiments import goal_order as go
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import owner_stop as o119
from experiments import source_conflict as s121
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/dual-stream.json"
OUT_MD_PATH = ROOT / "notes/results/dual-stream.md"
J119_JSON_PATH = o119.OUT_JSON_PATH
J120_JSON_PATH = c120.OUT_JSON_PATH
J121_JSON_PATH = s121.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

CLEAN_TOTAL_CALL_BUDGET = 2800
GOAL_CONFLICT_TEXT = c120.CONFLICT_TEXT
SOURCE_CONFLICT_TEXT = "I cannot answer: conflicting evidence for source."
MIDDLE_CONFLICT_TEXT = "I cannot answer: conflicting evidence for intermediate."
ANSWER_CONFLICT_TEXT = "I cannot answer: conflicting evidence for answer."


def run_dual_stream_request(
    system: le.LiveSystem,
    source_name: str,
    exemplar_name: str,
    *,
    query_id: int,
    base_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    suffix_index: dict[int, dict[str, Any]],
    basis: np.ndarray,
    n_actions: int,
    depth: int = DEPTH,
    stream: expr.ExpressionStream | None = None,
    emit_text: Callable[[expr.TextSegment], None] | None = None,
    middle_guard: Callable[
        [str, int | None, int | None, list[Any], Callable[[int, str], str | None]],
        dict[str, Any] | None,
    ] | None = None,
    answer_guard: Callable[
        [
            str,
            int | None,
            int | None,
            list[Any],
            bg.GoalRequestLookupCache,
            cr.InverseCheckedLookup,
            Callable[[int, str], str | None],
        ],
        dict[str, Any] | None,
    ] | None = None,
    goal_base_lookup: Callable[[int, str], str | None] | None = None,
) -> tuple[
    str | None,
    list[expr.TextSegment],
    bg.GoalRequestLookupCache,
    cr.InverseCheckedLookup,
    int | None,
    int | None,
    dict[str, Any],
]:
    """Run one cold external request with J119 goal stopping and J121 source stopping."""
    checker = cr.InverseCheckedLookup(base_lookup, inverse_map)
    cache = bg.GoalRequestLookupCache(checker)
    if goal_base_lookup is None:
        goal_checker = checker
        goal_cache = cache
    else:
        goal_checker = cr.InverseCheckedLookup(goal_base_lookup, inverse_map)
        goal_cache = bg.GoalRequestLookupCache(goal_checker)

    # 1. Goal stage (no source input ever passed here).
    goal_order, _goal_scores = go.order_goal_actions(
        exemplar_name,
        action_candidates,
        suffix_index,
        n_actions=n_actions,
        use_scores=True,
    )
    goal_cache.phase = "goal"
    g_base0, g_ver0 = goal_checker.base_calls, goal_checker.verify_calls

    g_owners_seen: list[int] = []
    g_owners_set: set[int] = set()
    g_skipped: list[int] = []
    g_hit_count = 0

    for act in goal_order:
        a = int(act)
        owner = gc._unique_owner(a, action_candidates)
        if len(g_owners_set) == 1 and owner in g_owners_set:
            g_skipped.append(a)
            continue

        res = goal_cache(a, exemplar_name)
        if res is None:
            continue

        g_hit_count += 1
        if owner not in g_owners_set:
            g_owners_set.add(owner)
            g_owners_seen.append(owner)
            if len(g_owners_set) >= 2:
                break

    goal_base_calls = goal_checker.base_calls - g_base0
    goal_verify_calls = goal_checker.verify_calls - g_ver0
    goal_trace = list(goal_checker.trace)
    g_owners = sorted(g_owners_seen)

    if len(g_owners) >= 2:
        seg = expr.TextSegment(
            query_id=query_id,
            segment_index=0,
            text=GOAL_CONFLICT_TEXT,
            action=None,
            key=exemplar_name,
            returned=None,
            is_unknown=True,
        )
        if emit_text is not None:
            emit_text(seg)
        if stream is not None:
            missing_code = np.asarray(system.navigator.codes[system.missing_state], dtype=np.float32)
            stream.submit(query_id, 0, missing_code)
        stage_info = {
            "conflict_stage": "goal",
            "goal_status": "conflict",
            "goal_owners": g_owners,
            "goal_hit_count": g_hit_count,
            "goal_skipped": g_skipped,
            "goal_order": goal_order,
            "goal_trace": goal_trace,
            "source_status": "skipped",
            "source_owner": None,
            "source_owners": [],
            "source_skipped": [],
            "source_order": [],
            "source_trace": [],
            "goal_base_calls": goal_base_calls,
            "goal_verify_calls": goal_verify_calls,
            "source_base_calls": 0,
            "source_verify_calls": 0,
            "followup_base_calls": 0,
            "followup_verify_calls": 0,
        }
        return None, [seg], cache, checker, None, None, stage_info

    if len(g_owners) == 0:
        goal_status = "missing"
        inferred_goal: int | None = None
    else:
        goal_status = "ok"
        inferred_goal = g_owners[0]

    # 2. Source stage (J121 owner stopping including non-plan actions; only usable plan hits allowed).
    cache.phase = "source"
    s_base0, s_ver0 = checker.base_calls, checker.verify_calls
    s_trace_start = len(checker.trace)

    inferred_source: int | None = None
    source_owner: int | None = None
    source_status = "skipped"
    source_owners: list[int] = []
    source_skipped: list[int] = []
    source_full_order: list[int] = []
    source_trace: list[Any] = []

    if inferred_goal is not None:
        plan_first, source_full_order = s121.build_source_action_order(
            source_name,
            inferred_goal,
            base_plans_by_goal,
            suffix_index,
            n_actions,
        )
        plan_set = {int(a) for a in plan_first}
        s_owners_seen: list[int] = []
        s_owners_set: set[int] = set()
        plan_hit_owners: set[int] = set()

        for act in source_full_order:
            a = int(act)
            owner = gc._unique_owner(a, action_candidates)
            if len(s_owners_set) == 1 and owner in s_owners_set:
                source_skipped.append(a)
                continue

            res = cache(a, source_name)
            if res is None:
                continue

            if a in plan_set:
                plan_hit_owners.add(owner)
            if owner not in s_owners_set:
                s_owners_set.add(owner)
                s_owners_seen.append(owner)
                if len(s_owners_set) >= 2:
                    break

        source_owners = sorted(s_owners_seen)
        source_trace = list(checker.trace[s_trace_start:])
        source_base_calls = checker.base_calls - s_base0
        source_verify_calls = checker.verify_calls - s_ver0

        if len(source_owners) >= 2:
            seg = expr.TextSegment(
                query_id=query_id,
                segment_index=0,
                text=SOURCE_CONFLICT_TEXT,
                action=None,
                key=source_name,
                returned=None,
                is_unknown=True,
            )
            if emit_text is not None:
                emit_text(seg)
            if stream is not None:
                missing_code = np.asarray(system.navigator.codes[system.missing_state], dtype=np.float32)
                stream.submit(query_id, 0, missing_code)
            stage_info = {
                "conflict_stage": "source",
                "goal_status": goal_status,
                "goal_owners": g_owners,
                "goal_hit_count": g_hit_count,
                "goal_skipped": g_skipped,
                "goal_order": goal_order,
                "goal_trace": goal_trace,
                "source_status": "conflict",
                "source_owner": None,
                "source_owners": source_owners,
                "source_skipped": source_skipped,
                "source_order": source_full_order,
                "source_trace": source_trace,
                "goal_base_calls": goal_base_calls,
                "goal_verify_calls": goal_verify_calls,
                "source_base_calls": source_base_calls,
                "source_verify_calls": source_verify_calls,
                "followup_base_calls": 0,
                "followup_verify_calls": 0,
            }
            return None, [seg], cache, checker, None, inferred_goal, stage_info

        if len(source_owners) == 0:
            source_status = "missing"
        else:
            source_status = "ok"
            source_owner = source_owners[0]
            if source_owner in plan_hit_owners:
                inferred_source = source_owner
    else:
        source_base_calls = 0
        source_verify_calls = 0

    # Optional default-off intermediate conflict guard immediately before query_live.
    middle_info: dict[str, Any] | None = None
    if middle_guard is not None:
        middle_info = middle_guard(
            source_name,
            inferred_source,
            inferred_goal,
            source_trace,
            base_lookup,
        )
        if middle_info is not None and middle_info.get("allow") is not True:
            seg = expr.TextSegment(
                query_id=query_id,
                segment_index=0,
                text=MIDDLE_CONFLICT_TEXT,
                action=None,
                key=source_name,
                returned=None,
                is_unknown=True,
            )
            if emit_text is not None:
                emit_text(seg)
            if stream is not None:
                missing_code = np.asarray(system.navigator.codes[system.missing_state], dtype=np.float32)
                stream.submit(query_id, 0, missing_code)
            stage_info = {
                "conflict_stage": "middle",
                "goal_status": goal_status,
                "goal_owners": g_owners,
                "goal_hit_count": g_hit_count,
                "goal_skipped": g_skipped,
                "goal_order": goal_order,
                "goal_trace": goal_trace,
                "source_status": source_status,
                "source_owner": source_owner,
                "source_owners": source_owners,
                "source_skipped": source_skipped,
                "source_order": source_full_order,
                "source_trace": source_trace,
                "goal_base_calls": goal_base_calls,
                "goal_verify_calls": goal_verify_calls,
                "source_base_calls": source_base_calls,
                "source_verify_calls": source_verify_calls,
                "followup_base_calls": 0,
                "followup_verify_calls": 0,
                "middle_info": middle_info,
            }
            return None, [seg], cache, checker, inferred_source, inferred_goal, stage_info

    # Optional default-off final-answer conflict guard immediately before query_live.
    answer_info: dict[str, Any] | None = None
    if answer_guard is not None:
        answer_info = answer_guard(
            source_name,
            inferred_source,
            inferred_goal,
            source_trace,
            cache,
            checker,
            base_lookup,
        )
        if answer_info is not None and answer_info.get("allow") is not True:
            seg = expr.TextSegment(
                query_id=query_id,
                segment_index=0,
                text=ANSWER_CONFLICT_TEXT,
                action=None,
                key=source_name,
                returned=None,
                is_unknown=True,
            )
            if emit_text is not None:
                emit_text(seg)
            if stream is not None:
                missing_code = np.asarray(system.navigator.codes[system.missing_state], dtype=np.float32)
                stream.submit(query_id, 0, missing_code)
            stage_info = {
                "conflict_stage": "answer",
                "goal_status": goal_status,
                "goal_owners": g_owners,
                "goal_hit_count": g_hit_count,
                "goal_skipped": g_skipped,
                "goal_order": goal_order,
                "goal_trace": goal_trace,
                "source_status": source_status,
                "source_owner": source_owner,
                "source_owners": source_owners,
                "source_skipped": source_skipped,
                "source_order": source_full_order,
                "source_trace": source_trace,
                "goal_base_calls": goal_base_calls,
                "goal_verify_calls": goal_verify_calls,
                "source_base_calls": source_base_calls,
                "source_verify_calls": source_verify_calls,
                "followup_base_calls": 0,
                "followup_verify_calls": 0,
                "middle_info": middle_info,
                "answer_info": answer_info,
            }
            return None, [seg], cache, checker, inferred_source, inferred_goal, stage_info

    # 3. Follow-up stage via unchanged live_expression.query_live.
    cache.phase = "followup"
    f_base0, f_ver0 = checker.base_calls, checker.verify_calls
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
    followup_base_calls = checker.base_calls - f_base0
    followup_verify_calls = checker.verify_calls - f_ver0

    stage_info = {
        "conflict_stage": None,
        "goal_status": goal_status,
        "goal_owners": g_owners,
        "goal_hit_count": g_hit_count,
        "goal_skipped": g_skipped,
        "goal_order": goal_order,
        "goal_trace": goal_trace,
        "source_status": source_status,
        "source_owner": source_owner,
        "source_owners": source_owners,
        "source_skipped": source_skipped,
        "source_order": source_full_order,
        "source_trace": source_trace,
        "goal_base_calls": goal_base_calls,
        "goal_verify_calls": goal_verify_calls,
        "source_base_calls": source_base_calls,
        "source_verify_calls": source_verify_calls,
        "followup_base_calls": followup_base_calls,
        "followup_verify_calls": followup_verify_calls,
    }
    if middle_info is not None:
        stage_info["middle_info"] = middle_info
    if answer_info is not None:
        stage_info["answer_info"] = answer_info
    return ans, segs, cache, checker, inferred_source, inferred_goal, stage_info


def _run_suite(
    system: le.LiveSystem,
    requests: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, int | None, int | None]],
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
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for stream_id, q, lookup, fault_action, j119_idx, j121_idx in requests:
            ans, segs, cache, checker, inf_src, inf_goal, info = run_dual_stream_request(
                system,
                q["source"],
                q["exemplar"],
                query_id=stream_id,
                base_lookup=lookup,
                inverse_map=inverse_map,
                base_plans_by_goal=base_plans_by_goal,
                action_candidates=action_candidates,
                suffix_index=suffix_index,
                basis=basis,
                n_actions=n_actions,
                depth=depth,
                stream=stream,
            )
            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
            expected_abstention = (
                GOAL_CONFLICT_TEXT if info["conflict_stage"] == "goal"
                else SOURCE_CONFLICT_TEXT if info["conflict_stage"] == "source"
                else None
            )
            records.append({
                "stream_id": stream_id,
                "qid": int(q["qid"]),
                "req_idx": int(q["req_idx"]),
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
                "fault_action": fault_action,
                "j119_idx": j119_idx,
                "j121_idx": j121_idx,
                "answer": ans,
                "inferred_source": inf_src,
                "inferred_goal": inf_goal,
                "conflict_stage": info["conflict_stage"],
                "goal_status": info["goal_status"],
                "goal_owners": info["goal_owners"],
                "goal_hit_count": info["goal_hit_count"],
                "goal_skipped": info["goal_skipped"],
                "goal_order": info["goal_order"],
                "goal_trace": info["goal_trace"],
                "source_status": info["source_status"],
                "source_owner": info["source_owner"],
                "source_owners": info["source_owners"],
                "source_skipped": info["source_skipped"],
                "source_order": info["source_order"],
                "source_trace": info["source_trace"],
                "goal_base_calls": info["goal_base_calls"],
                "goal_verify_calls": info["goal_verify_calls"],
                "source_base_calls": info["source_base_calls"],
                "source_verify_calls": info["source_verify_calls"],
                "followup_base_calls": info["followup_base_calls"],
                "followup_verify_calls": info["followup_verify_calls"],
                "base_calls": checker.base_calls,
                "verify_calls": checker.verify_calls,
                "total_calls": checker.total_calls,
                "cache_hits": cache.cache_hits,
                "facts": facts,
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": cr._digest_list(seg_texts),
                "is_abstention_text": (
                    expected_abstention is not None and seg_texts == [expected_abstention]
                ),
            })
    finally:
        tiles = stream.close()
    ordered = c120._attach_visuals(records, tiles)
    return records, ordered


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j119_path: Path = J119_JSON_PATH,
    j120_path: Path = J120_JSON_PATH,
    j121_path: Path = J121_JSON_PATH,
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
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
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
    clean_store, active_spellings, compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )
    active_spellings_sorted = sorted(active_spellings, key=lambda s: (nav.key(s), s))

    suffix_index, local_estimate_calls = so.build_local_suffix_index(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)
    clean_lookup = a100.make_dict_lookup(clean_store)

    # --- Freeze complete. Atlas and trusted perm used for benchmark & audit only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_queries, training = bg.build_unfamiliar_goal_queries(atlas_facts)
    for _ri, _q in enumerate(ext_queries):
        _q["req_idx"] = _ri
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}

    seen_keys: dict[str, str] = {}
    for q in ext_queries:
        k = nav.key(str(q["exemplar"]))
        if k not in seen_keys:
            seen_keys[k] = str(q["exemplar"])
    distinct_keys = sorted(seen_keys)
    clean_j119_idx_by_key = {k: i for i, k in enumerate(distinct_keys)}

    clean_reqs = [
        (int(q["qid"]), q, clean_lookup, None, clean_j119_idx_by_key[nav.key(str(q["exemplar"]))], None)
        for q in ext_queries
    ]
    clean_records, clean_stream_ordered = _run_suite(
        system,
        clean_reqs,
        inverse_map=inverse_map,
        base_plans_by_goal=base_plans_by_goal,
        action_candidates=action_candidates,
        suffix_index=suffix_index,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )

    # Assign j121_clean_idx for clean supported-goal rows.
    j121_clean_idx = 0
    for rec in clean_records:
        if rec["inferred_goal"] is not None:
            rec["j121_idx"] = j121_clean_idx
            j121_clean_idx += 1

    # --- Goal fault worlds (682 cases, rebuilt live) ---
    queries_by_key: dict[str, list[dict[str, Any]]] = {}
    for q in ext_queries:
        queries_by_key.setdefault(nav.key(str(q["exemplar"])), []).append(q)

    owner_of = {a: gc._unique_owner(a, action_candidates) for a in range(n_actions)}
    clean_owner_by_key: dict[str, int | None] = {}
    for rec in clean_records:
        k = nav.key(rec["exemplar"])
        if k not in clean_owner_by_key:
            clean_owner_by_key[k] = rec["inferred_goal"]

    goal_fault_reqs: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, int | None, int | None]] = []
    stream_id = 0
    j119_fault_idx = 0
    for k in distinct_keys:
        clean_owner = clean_owner_by_key.get(k)
        if clean_owner is None:
            continue
        ex = seen_keys[k]
        for act in range(n_actions):
            if owner_of[act] == clean_owner:
                continue
            inv_act = int(inverse_map[act])
            partner = gc.choose_fault_partner(ex, inv_act, clean_store, active_spellings_sorted)
            fault_store = gc.inject_reciprocal_fault(clean_store, act, inv_act, ex, partner)
            fault_lookup = a100.make_dict_lookup(fault_store)
            for q in queries_by_key[k]:
                goal_fault_reqs.append((stream_id, q, fault_lookup, act, j119_fault_idx, None))
                stream_id += 1
            j119_fault_idx += 1

    goal_fault_records, goal_fault_ordered = _run_suite(
        system,
        goal_fault_reqs,
        inverse_map=inverse_map,
        base_plans_by_goal=base_plans_by_goal,
        action_candidates=action_candidates,
        suffix_index=suffix_index,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )

    # --- Source fault worlds (536 cases, rebuilt live) ---
    ext_by_qid = {int(q["qid"]): q for q in ext_queries}
    source_fault_reqs: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, int | None, int | None]] = []
    stream_id = 0
    j121_fault_idx = 0
    for rec in clean_records:
        if rec["inferred_goal"] is None or rec["source_owner"] is None:
            continue
        q = ext_by_qid[rec["qid"]]
        src = str(q["source"])
        ex = str(q["exemplar"])
        clean_src_owner = rec["source_owner"]
        for act in range(n_actions):
            if owner_of[act] == clean_src_owner:
                continue
            inv_act = int(inverse_map[act])
            partner = s121.choose_source_fault_partner(src, ex, inv_act, clean_store, active_spellings_sorted)
            fault_store = gc.inject_reciprocal_fault(clean_store, act, inv_act, src, partner)
            fault_lookup = a100.make_dict_lookup(fault_store)
            source_fault_reqs.append((stream_id, q, fault_lookup, act, rec["j119_idx"], j121_fault_idx))
            stream_id += 1
            j121_fault_idx += 1

    source_fault_records, source_fault_ordered = _run_suite(
        system,
        source_fault_reqs,
        inverse_map=inverse_map,
        base_plans_by_goal=base_plans_by_goal,
        action_candidates=action_candidates,
        suffix_index=suffix_index,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )

    # --- Post-scoring comparisons against J119, J120, J121 ---
    j120_cmp: dict[str, Any] = {"compared": False, "reason": "j120_json_missing"}
    if j120_path.exists():
        j120 = json.loads(j120_path.read_text(encoding="utf-8"))
        c_refs = j120["clean_cases"]
        # J120 clean_schema: [0:qid, 1:j119_clean_idx, 2:outcome, 3:goal_calls, 4:source_base,
        #                     5:source_verify, 6:followup_base, 7:followup_verify, 8:total_calls,
        #                     9:inferred_goal, 10:inferred_source, 11:visuals_ok, 12:text_digest,
        #                     13:tile_digest, 14:answer, 15:facts, 16:bad_intermediate, 17:goal_status]
        ans_mm = txt_mm = tile_mm = goal_mm = src_mm = facts_mm = fol_mm = 0
        for rec, ref in zip(clean_records, c_refs, strict=True):
            if rec["qid"] != ref[0]:
                raise ValueError(f"J120 qid mismatch: {rec['qid']} vs {ref[0]}")
            if rec["answer"] != ref[14]:
                ans_mm += 1
            if rec["text_digest"] != ref[12]:
                txt_mm += 1
            if rec["tile_digest"] != ref[13]:
                tile_mm += 1
            if rec["inferred_goal"] != ref[9]:
                goal_mm += 1
            if rec["inferred_source"] != ref[10]:
                src_mm += 1
            if rec["facts"] != ref[15]:
                facts_mm += 1
            if rec["followup_base_calls"] != ref[6] or rec["followup_verify_calls"] != ref[7]:
                fol_mm += 1
        j120_cmp = {
            "compared": True,
            "checked": len(clean_records),
            "answer_mismatches": ans_mm,
            "text_digest_mismatches": txt_mm,
            "tile_digest_mismatches": tile_mm,
            "inferred_goal_mismatches": goal_mm,
            "inferred_source_mismatches": src_mm,
            "facts_mismatches": facts_mm,
            "followup_cost_mismatches": fol_mm,
            "exact_parity": (
                ans_mm == 0 and txt_mm == 0 and tile_mm == 0
                and goal_mm == 0 and src_mm == 0 and facts_mm == 0 and fol_mm == 0
            ),
        }

    j119_cmp: dict[str, Any] = {"compared": False, "reason": "j119_json_missing"}
    if j119_path.exists():
        j119 = json.loads(j119_path.read_text(encoding="utf-8"))
        c_refs = j119["clean_cases"]
        f_refs = j119["fault_cases"]
        clean_goal_mm = 0
        source_goal_mm = 0
        for idx, rec in enumerate(clean_records + source_fault_records):
            ref = c_refs[rec["j119_idx"]]
            if (
                nav.key(rec["exemplar"]) != nav.key(ref[0])
                or rec["goal_order"] != ref[1]
                or rec["goal_status"] != ref[2]
                or rec["inferred_goal"] != ref[3]
                or rec["goal_owners"] != ref[4]
                or rec["goal_hit_count"] != ref[5]
                or (rec["goal_base_calls"] + rec["goal_verify_calls"]) != ref[6]
                or rec["goal_skipped"] != ref[7]
                or rec["goal_trace"] != ref[8]
            ):
                if idx < len(clean_records):
                    clean_goal_mm += 1
                else:
                    source_goal_mm += 1
        fault_goal_mm = 0
        for rec in goal_fault_records:
            ref = f_refs[rec["j119_idx"]]
            if (
                nav.key(rec["exemplar"]) != nav.key(ref[0])
                or rec["fault_action"] != ref[1]
                or rec["goal_order"] != ref[6]
                or rec["goal_status"] != ref[7]
                or rec["inferred_goal"] != ref[8]
                or rec["goal_owners"] != ref[9]
                or rec["goal_hit_count"] != ref[10]
                or (rec["goal_base_calls"] + rec["goal_verify_calls"]) != ref[11]
                or rec["goal_skipped"] != ref[12]
                or rec["goal_trace"] != ref[13]
            ):
                fault_goal_mm += 1
        j119_cmp = {
            "compared": True,
            "clean_checked": len(clean_records),
            "source_fault_checked": len(source_fault_records),
            "source_fault_goal_mismatches": source_goal_mm,
            "goal_fault_checked": len(goal_fault_records),
            "clean_goal_mismatches": clean_goal_mm,
            "goal_fault_mismatches": fault_goal_mm,
            "exact_parity": clean_goal_mm == source_goal_mm == fault_goal_mm == 0,
        }

    j121_cmp: dict[str, Any] = {"compared": False, "reason": "j121_json_missing"}
    if j121_path.exists():
        j121 = json.loads(j121_path.read_text(encoding="utf-8"))
        c_refs = j121["clean_cases"]
        f_refs = j121["fault_cases"]
        clean_src_mm = 0
        clean_checked = 0
        for rec in clean_records:
            if rec["j121_idx"] is None:
                continue
            clean_checked += 1
            ref = c_refs[rec["j121_idx"]]
            # J121 clean_cases: [0:req_idx, 1:src, 2:ex, 3:inferred_goal, 4:plan_first,
            #                    ..., 9:gs_status, 10:gs_owner, 11:gs_usable, 12:gs_calls,
            #                    13:gs_skipped, 14:gs_trace]
            if (
                rec["req_idx"] != ref[0]
                or rec["source"] != ref[1]
                or rec["exemplar"] != ref[2]
                or rec["inferred_goal"] != ref[3]
                or rec["source_status"] != ref[9]
                or rec["source_owner"] != ref[10]
                or rec["inferred_source"] != ref[11]
                or (rec["source_base_calls"] + rec["source_verify_calls"]) != ref[12]
                or rec["source_skipped"] != ref[13]
                or rec["source_trace"] != ref[14]
            ):
                clean_src_mm += 1
        fault_src_mm = 0
        for rec in source_fault_records:
            ref = f_refs[rec["j121_idx"]]
            # J121 fault_cases: [0:req_idx, 1:src, 2:ex, 3:inferred_goal, 4:clean_owner,
            #                    5:fault_action, ..., 16:gs_status, 17:gs_owner, 18:gs_usable,
            #                    19:gs_calls, 20:gs_skipped, 21:gs_trace]
            if (
                rec["req_idx"] != ref[0]
                or rec["source"] != ref[1]
                or rec["exemplar"] != ref[2]
                or rec["inferred_goal"] != ref[3]
                or rec["fault_action"] != ref[5]
                or rec["source_status"] != ref[16]
                or rec["source_owner"] != ref[17]
                or rec["inferred_source"] != ref[18]
                or (rec["source_base_calls"] + rec["source_verify_calls"]) != ref[19]
                or rec["source_skipped"] != ref[20]
                or rec["source_trace"] != ref[21]
            ):
                fault_src_mm += 1
        j121_cmp = {
            "compared": True,
            "clean_checked": clean_checked,
            "source_fault_checked": len(source_fault_records),
            "clean_source_mismatches": clean_src_mm,
            "source_fault_mismatches": fault_src_mm,
            "exact_parity": clean_src_mm == 0 and fault_src_mm == 0,
        }

    # --- Summaries & Gates ---
    clean_total = len(clean_records)
    clean_outcomes = [cr._outcome(r["answer"], r["expected"]) for r in clean_records]
    clean_calls = sum(r["total_calls"] for r in clean_records)
    clean_goal_calls = sum(r["goal_base_calls"] + r["goal_verify_calls"] for r in clean_records)
    clean_src_calls = sum(r["source_base_calls"] + r["source_verify_calls"] for r in clean_records)
    clean_fol_calls = sum(r["followup_base_calls"] + r["followup_verify_calls"] for r in clean_records)
    clean_visuals_ok = clean_stream_ordered and all(r["visuals_ok"] for r in clean_records)
    clean_bad_int = sum(r["bad_intermediate"] for r in clean_records)
    clean_false_conflicts = sum(1 for r in clean_records if r["conflict_stage"] is not None)

    missing_tile_digest = cr._digest_list([
        expr.tile_digest(system.renderer.render(system.navigator.codes[missing_state]))
    ])

    def _summarize_faults(recs: list[dict[str, Any]], ordered: bool, expected_stage: str) -> dict[str, Any]:
        total = len(recs)
        flagged = sum(1 for r in recs if r["conflict_stage"] == expected_stage)
        abstained = sum(1 for r in recs if r["answer"] is None and r["is_abstention_text"])
        src_calls = sum(r["source_base_calls"] + r["source_verify_calls"] for r in recs)
        fol_calls = sum(r["followup_base_calls"] + r["followup_verify_calls"] for r in recs)
        goal_calls = sum(r["goal_base_calls"] + r["goal_verify_calls"] for r in recs)
        facts_emitted = sum(len(r["facts"]) for r in recs)
        tile_missing = sum(1 for r in recs if r["tile_digest"] == missing_tile_digest)
        vis_ok = ordered and all(r["visuals_ok"] for r in recs)
        return {
            "total": total,
            "flagged": flagged,
            "abstained_with_text": abstained,
            "tile_matches_missing": tile_missing,
            "goal_calls": goal_calls,
            "source_calls": src_calls,
            "followup_calls": fol_calls,
            "facts_emitted": facts_emitted,
            "visuals_all_ok": vis_ok,
        }

    gf = _summarize_faults(goal_fault_records, goal_fault_ordered, "goal")
    sf = _summarize_faults(source_fault_records, source_fault_ordered, "source")

    gates = {
        "clean_exact_j120_parity": bool(j120_cmp.get("exact_parity")) and clean_total == 330,
        "clean_visuals_complete_ordered": clean_visuals_ok,
        "clean_zero_false_conflicts_and_bad_intermediate": clean_false_conflicts == 0 and clean_bad_int == 0,
        "all_1218_faults_flagged_correct_stage": (
            gf["total"] == 682 and gf["flagged"] == 682
            and sf["total"] == 536 and sf["flagged"] == 536
        ),
        "zero_later_stage_calls_or_facts_on_conflict": (
            gf["source_calls"] == 0 and gf["followup_calls"] == 0 and gf["facts_emitted"] == 0
            and sf["followup_calls"] == 0 and sf["facts_emitted"] == 0
        ),
        "each_conflict_abstains_with_missing_visual": (
            gf["abstained_with_text"] == 682 and gf["visuals_all_ok"] and gf["tile_matches_missing"] == 682
            and sf["abstained_with_text"] == 536 and sf["visuals_all_ok"] and sf["tile_matches_missing"] == 536
        ),
        "exact_j119_goal_traces_and_costs": bool(j119_cmp.get("exact_parity")),
        "exact_j121_source_traces_and_costs": bool(j121_cmp.get("exact_parity")),
        "clean_total_calls_le_2800": clean_calls <= CLEAN_TOTAL_CALL_BUDGET,
    }
    gates["passed"] = all(gates.values())

    compact_clean = [
        [
            r["qid"],
            r["j119_idx"],
            r["j121_idx"],
            cr._outcome(r["answer"], r["expected"]),
            r["goal_base_calls"] + r["goal_verify_calls"],
            r["source_base_calls"],
            r["source_verify_calls"],
            r["followup_base_calls"],
            r["followup_verify_calls"],
            r["total_calls"],
            r["inferred_goal"],
            r["inferred_source"],
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
            r["answer"],
            r["facts"],
            r["bad_intermediate"],
            r["goal_status"],
            r["source_status"],
        ]
        for r in clean_records
    ]
    compact_goal_fault = [
        [
            r["qid"],
            r["fault_action"],
            r["j119_idx"],
            r["conflict_stage"],
            r["goal_status"],
            r["source_status"],
            r["answer"] is None,
            r["is_abstention_text"],
            r["goal_base_calls"] + r["goal_verify_calls"],
            r["source_base_calls"] + r["source_verify_calls"],
            r["followup_base_calls"] + r["followup_verify_calls"],
            len(r["facts"]),
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
        ]
        for r in goal_fault_records
    ]
    compact_source_fault = [
        [
            r["qid"],
            r["fault_action"],
            r["j121_idx"],
            r["conflict_stage"],
            r["goal_status"],
            r["source_status"],
            r["answer"] is None,
            r["is_abstention_text"],
            r["goal_base_calls"] + r["goal_verify_calls"],
            r["source_base_calls"] + r["source_verify_calls"],
            r["followup_base_calls"] + r["followup_verify_calls"],
            len(r["facts"]),
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
        ]
        for r in source_fault_records
    ]

    return {
        "experiment": "J122-dual-stream",
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "startup_lookups": startup_lookups,
            "startup_local_estimate_calls": local_estimate_calls,
            "suffix_lengths": list(so.SUFFIX_LENGTHS),
            "depth": DEPTH,
            "transition_tol": bm.TRANSITION_TOL,
            "n_actions": n_actions,
            "n_clean": clean_total,
            "n_goal_fault": gf["total"],
            "n_source_fault": sf["total"],
            "clean_total_call_budget": CLEAN_TOTAL_CALL_BUDGET,
            "goal_conflict_text": GOAL_CONFLICT_TEXT,
            "source_conflict_text": SOURCE_CONFLICT_TEXT,
            "missing_tile_digest": missing_tile_digest,
        },
        "compilation": {
            "compiled_forward_links": compile_stats["compiled_forward_links"],
            "compiled_inverse_links": compile_stats["compiled_inverse_links"],
            "compiled_entries": compile_stats["compiled_entries"],
            "active_spellings": compile_stats["active_spellings"],
        },
        "j119_comparison": j119_cmp,
        "j120_comparison": j120_cmp,
        "j121_comparison": j121_cmp,
        "summary": {
            "clean": {
                "total": clean_total,
                "correct": sum(o == "correct" for o in clean_outcomes),
                "abstain": sum(o == "abstain" for o in clean_outcomes),
                "wrong": sum(o == "wrong" for o in clean_outcomes),
                "false_conflicts": clean_false_conflicts,
                "bad_intermediate": clean_bad_int,
                "goal_calls": clean_goal_calls,
                "source_calls": clean_src_calls,
                "followup_calls": clean_fol_calls,
                "total_calls": clean_calls,
                "visuals_all_ok": clean_visuals_ok,
            },
            "goal_fault": gf,
            "source_fault": sf,
        },
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with closed prefiltered J100 "
            "anonymous evidence (83 bidirectional links / 166 directed keys). "
            "Single partner per fault action. J119 goal stopping and J121 source "
            "stopping detect conflicting reciprocal additions that leave clean "
            "links intact and stop before later stages, but cannot catch "
            "replacements that leave only one owner, do not guarantee correctness "
            "on unsupported roles, and provide no intermediate-stage conflict defense."
        ),
        "clean_schema": [
            "qid", "j119_clean_idx", "j121_clean_idx", "outcome",
            "goal_calls", "source_base", "source_verify",
            "followup_base", "followup_verify", "total_calls",
            "inferred_goal", "inferred_source",
            "visuals_ok", "text_digest", "tile_digest",
            "answer", "facts", "bad_intermediate", "goal_status", "source_status",
        ],
        "fault_schema": [
            "qid", "fault_action", "ref_fault_idx", "conflict_stage",
            "goal_status", "source_status", "answer_is_none", "is_abstention_text",
            "goal_calls", "source_calls", "followup_calls", "n_facts",
            "visuals_ok", "text_digest", "tile_digest",
        ],
        "clean_cases": compact_clean,
        "goal_fault_cases": compact_goal_fault,
        "source_fault_cases": compact_source_fault,
    }


def write_outputs(report: dict[str, Any], out_json: Path = OUT_JSON_PATH, out_md: Path = OUT_MD_PATH) -> int:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size = len(raw.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size}")
    out_json.write_text(raw, encoding="utf-8")

    sc = report["summary"]["clean"]
    gf = report["summary"]["goal_fault"]
    sf = report["summary"]["source_fault"]
    g = report["gates"]
    lines = [
        "# J122 Dual Stream (J119 Goal Stopping + J121 Source Stopping)",
        "",
        "Live composition of J119 goal owner stopping and J121 source owner stopping (including non-plan actions, plan-hit projection) over a single shared request cache with J111 inverse verification, `query_live`, and ordered async visual rendering.",
        "",
        "## Clean Summary (330 J107 External Requests)",
        "| Metric | Value |",
        "|---|---:|",
        f"| Correct / Abstain / Wrong | {sc['correct']} / {sc['abstain']} / {sc['wrong']} |",
        f"| False conflicts / Bad intermediate | {sc['false_conflicts']} / {sc['bad_intermediate']} |",
        f"| Goal / Source / Followup calls | {sc['goal_calls']} / {sc['source_calls']} / {sc['followup_calls']} |",
        f"| Total physical calls (budget <= {CLEAN_TOTAL_CALL_BUDGET}) | {sc['total_calls']} |",
        f"| Visuals complete & ordered | `{sc['visuals_all_ok']}` |",
        f"| J120 exact parity | `{report['j120_comparison'].get('exact_parity')}` |",
        f"| J119 clean goal mismatches | `{report['j119_comparison'].get('clean_goal_mismatches')}` |",
        f"| J121 clean source mismatches | `{report['j121_comparison'].get('clean_source_mismatches')}` |",
        "",
        "## Fault Summary (1218 Conflicting Reciprocal Addition Cases)",
        "| Metric | Goal Faults (682) | Source Faults (536) |",
        "|---|---:|---:|",
        f"| Total | {gf['total']} | {sf['total']} |",
        f"| Flagged correct stage | {gf['flagged']} | {sf['flagged']} |",
        f"| Abstained with explicit text | {gf['abstained_with_text']} | {sf['abstained_with_text']} |",
        f"| Tile matches missing latent | {gf['tile_matches_missing']} | {sf['tile_matches_missing']} |",
        f"| Goal / Source / Followup calls | {gf['goal_calls']} / {gf['source_calls']} / {gf['followup_calls']} | {sf['goal_calls']} / {sf['source_calls']} / {sf['followup_calls']} |",
        f"| Facts emitted | {gf['facts_emitted']} | {sf['facts_emitted']} |",
        f"| Visuals complete & ordered | `{gf['visuals_all_ok']}` | `{sf['visuals_all_ok']}` |",
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description="Run J122 dual-stream benchmark.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to .data directory.")
    parser.add_argument("--facts", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_PATH)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_PATH)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts)
    size = write_outputs(report, out_json=args.out_json, out_md=args.out_md)
    sc = report["summary"]["clean"]
    gf = report["summary"]["goal_fault"]
    sf = report["summary"]["source_fault"]
    print(
        f"J122 clean={sc['total']} calls={sc['total_calls']} "
        f"(g={sc['goal_calls']}, s={sc['source_calls']}, f={sc['followup_calls']}) "
        f"goal_fault={gf['flagged']}/{gf['total']} source_fault={sf['flagged']}/{sf['total']} "
        f"json_bytes={size} passed={report['gates']['passed']}"
    )


if __name__ == "__main__":
    main()
