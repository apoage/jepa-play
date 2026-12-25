"""Carry J119 goal conflicts through to an abstention and a visual (J120).

Combines J119 learned owner stopping at the goal stage with J117 adaptive
source ordering and J111 inverse verification on all uncached hits (no repeated
goal stage). Preserves ``live_expression.query_live`` and the ordered async
visual worker on clean requests (including missing goals). On goal conflict,
runs no source stage, emits no facts, returns ``None``, and streams an explicit
conflicting-evidence abstention text plus matching tile via the same async
renderer using the missing latent.

Loads J91 once (seeds 23/25/31, shuffle 96), runs 240 local probes, recomputes
J100's 83 clean anonymous bidirectional links (166 directed keys) as an opaque
callable lookup, and evaluates:
- all 330 J107 external requests (+1 cyclic atlas, cold per request) clean,
- both external requests for each of the 341 J118 conflicting reciprocal
  addition worlds rebuilt live (682 fault cases, cold per request).

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.conflict_stream \\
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
from experiments import goal_conflict as gc
from experiments import goal_order as go
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import ordered_reads as o117
from experiments import outer_agreement as o98
from experiments import owner_stop as o119
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/conflict-stream.json"
OUT_MD_PATH = ROOT / "notes/results/conflict-stream.md"
J117_JSON_PATH = o117.OUT_JSON_PATH
J119_JSON_PATH = o119.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

CLEAN_TOTAL_CALL_BUDGET = 2200
CONFLICT_TEXT = "I cannot answer: conflicting evidence for goal."


def run_conflict_aware_request(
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
) -> tuple[
    str | None,
    list[expr.TextSegment],
    bg.GoalRequestLookupCache,
    cr.InverseCheckedLookup,
    int | None,
    int | None,
    dict[str, Any],
]:
    """Run one cold external request with J119 owner stopping and conflict stream.

    Uses a single J111 ``InverseCheckedLookup`` inside J107
    ``GoalRequestLookupCache`` so the goal stage runs once and every uncached
    hit is verified and cached per request.
    """
    checker = cr.InverseCheckedLookup(base_lookup, inverse_map)
    cache = bg.GoalRequestLookupCache(checker)

    # 1. Goal stage (no source input ever passed here).
    goal_order, _goal_scores = go.order_goal_actions(
        exemplar_name,
        action_candidates,
        suffix_index,
        n_actions=n_actions,
        use_scores=True,
    )
    cache.phase = "goal"
    g_base0, g_ver0 = checker.base_calls, checker.verify_calls

    owners_seen: list[int] = []
    owners_set: set[int] = set()
    skipped_actions: list[int] = []
    hit_count = 0

    for act in goal_order:
        a = int(act)
        owner = gc._unique_owner(a, action_candidates)
        if len(owners_set) == 1 and owner in owners_set:
            skipped_actions.append(a)
            continue

        res = cache(a, exemplar_name)
        if res is None:
            continue

        hit_count += 1
        if owner not in owners_set:
            owners_set.add(owner)
            owners_seen.append(owner)
            if len(owners_set) >= 2:
                break

    goal_base_calls = checker.base_calls - g_base0
    goal_verify_calls = checker.verify_calls - g_ver0
    goal_trace = list(checker.trace)
    owners = sorted(owners_seen)

    if len(owners) >= 2:
        # Conflict: no source stage, no facts, answer None, explicit abstention + missing tile.
        seg = expr.TextSegment(
            query_id=query_id,
            segment_index=0,
            text=CONFLICT_TEXT,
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
            "goal_status": "conflict",
            "goal_owners": owners,
            "goal_hit_count": hit_count,
            "goal_skipped": skipped_actions,
            "goal_order": goal_order,
            "goal_trace": goal_trace,
            "source_order": [],
            "goal_base_calls": goal_base_calls,
            "goal_verify_calls": goal_verify_calls,
            "source_base_calls": 0,
            "source_verify_calls": 0,
            "followup_base_calls": 0,
            "followup_verify_calls": 0,
        }
        return None, [seg], cache, checker, None, None, stage_info

    if len(owners) == 0:
        goal_status = "missing"
        inferred_goal: int | None = None
    else:
        goal_status = "ok"
        inferred_goal = owners[0]

    # 2. Source stage (J117 adaptive order; zero source probes if goal is absent).
    inferred_source: int | None = None
    source_action_order: list[int] = []
    cache.phase = "source"
    s_base0, s_ver0 = checker.base_calls, checker.verify_calls
    if inferred_goal is not None and inferred_goal in base_plans_by_goal:
        ordered_plans, _src_scores = so.order_plans_by_spelling(
            source_name,
            {inferred_goal: base_plans_by_goal[inferred_goal]},
            suffix_index,
        )
        active_plans = ordered_plans[inferred_goal]
        probed_actions: set[int] = set()
        for _length, act_tup, _state_id in active_plans:
            first_act = int(act_tup[0])
            if first_act in probed_actions:
                continue
            probed_actions.add(first_act)
            source_action_order.append(first_act)
            res = cache(first_act, source_name)
            if res is not None:
                cands = action_candidates.get(first_act, frozenset())
                inferred_source = int(next(iter(cands))) if len(cands) == 1 else None
                break
    source_base_calls = checker.base_calls - s_base0
    source_verify_calls = checker.verify_calls - s_ver0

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
        "goal_status": goal_status,
        "goal_owners": owners,
        "goal_hit_count": hit_count,
        "goal_skipped": skipped_actions,
        "goal_order": goal_order,
        "goal_trace": goal_trace,
        "source_order": source_action_order,
        "goal_base_calls": goal_base_calls,
        "goal_verify_calls": goal_verify_calls,
        "source_base_calls": source_base_calls,
        "source_verify_calls": source_verify_calls,
        "followup_base_calls": followup_base_calls,
        "followup_verify_calls": followup_verify_calls,
    }
    return ans, segs, cache, checker, inferred_source, inferred_goal, stage_info


def _attach_visuals(
    records: list[dict[str, Any]],
    tiles: list[expr.RenderedTile],
    *,
    stream_id_field: str = "stream_id",
) -> bool:
    """Attach tile digests and alignment flags to records; return global ordering ok."""
    ids = [pair for rec in records for pair in rec["seg_ids"]]
    ordered = len(set(ids)) == len(ids) and ids == [(t.query_id, t.segment_index) for t in tiles]
    tiles_by_q: dict[int, list[tuple[int, int, str]]] = {}
    for t in tiles:
        tiles_by_q.setdefault(t.query_id, []).append((t.query_id, t.segment_index, t.digest))
    for rec in records:
        sid = rec[stream_id_field]
        q_tiles = tiles_by_q.get(sid, [])
        rec["n_tiles"] = len(q_tiles)
        rec["tile_digest"] = cr._digest_list([d for _, _, d in q_tiles])
        rec["visuals_ok"] = (
            len(q_tiles) == rec["n_segments"]
            and len(q_tiles) > 0
            and [(a, b) for a, b, _ in q_tiles] == rec["seg_ids"]
            and ordered
        )
        del rec["seg_ids"]
    return ordered


def _run_suite(
    system: le.LiveSystem,
    requests: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, int]],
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
        for stream_id, q, lookup, fault_action, j119_idx in requests:
            ans, segs, cache, checker, inf_src, inf_goal, info = run_conflict_aware_request(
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
            records.append({
                "stream_id": stream_id,
                "qid": int(q["qid"]),
                "pair": list(q["pair"]),
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
                "fault_action": fault_action,
                "j119_idx": j119_idx,
                "answer": ans,
                "inferred_source": inf_src,
                "inferred_goal": inf_goal,
                "goal_status": info["goal_status"],
                "goal_owners": info["goal_owners"],
                "goal_hit_count": info["goal_hit_count"],
                "goal_skipped": info["goal_skipped"],
                "goal_order": info["goal_order"],
                "goal_trace": info["goal_trace"],
                "source_order": info["source_order"],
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
                "is_abstention_text": seg_texts == [CONFLICT_TEXT],
            })
    finally:
        tiles = stream.close()
    ordered = _attach_visuals(records, tiles)
    return records, ordered


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j117_path: Path = J117_JSON_PATH,
    j119_path: Path = J119_JSON_PATH,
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
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}

    # Build distinct exemplar index for J119 clean_cases alignment.
    seen_keys: dict[str, str] = {}
    for q in ext_queries:
        k = nav.key(str(q["exemplar"]))
        if k not in seen_keys:
            seen_keys[k] = str(q["exemplar"])
    distinct_keys = sorted(seen_keys)
    clean_j119_idx_by_key = {k: i for i, k in enumerate(distinct_keys)}

    clean_reqs = [
        (int(q["qid"]), q, clean_lookup, None, clean_j119_idx_by_key[nav.key(str(q["exemplar"]))])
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

    # Group external queries by normalized exemplar key for fault worlds.
    queries_by_key: dict[str, list[dict[str, Any]]] = {}
    for q in ext_queries:
        queries_by_key.setdefault(nav.key(str(q["exemplar"])), []).append(q)

    owner_of = {a: gc._unique_owner(a, action_candidates) for a in range(n_actions)}
    clean_owner_by_key: dict[str, int | None] = {}
    for rec in clean_records:
        k = nav.key(rec["exemplar"])
        if k not in clean_owner_by_key:
            clean_owner_by_key[k] = rec["inferred_goal"]

    fault_reqs: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, int]] = []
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
                fault_reqs.append((stream_id, q, fault_lookup, act, j119_fault_idx))
                stream_id += 1
            j119_fault_idx += 1

    fault_records, fault_stream_ordered = _run_suite(
        system,
        fault_reqs,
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

    # --- Compare to J117 clean both_adaptive after scoring ---
    j117_cmp: dict[str, Any] = {"compared": False, "reason": "j117_json_missing"}
    if j117_path.exists():
        j117 = json.loads(j117_path.read_text(encoding="utf-8"))
        ref_rows = j117["cases"]["both_adaptive"]
        ans_mm = txt_mm = tile_mm = goal_mm = facts_mm = cost_mm = 0
        for rec, ref in zip(clean_records, ref_rows, strict=True):
            # J117 schema: [0:qid, 1:pair, 2:outcome, 3:gb, 4:gv, 5:sb, 6:sv, 7:fb, 8:fv,
            #               9:total, 10:inf_goal, 11:inf_src, 12:bad_int, 13:vis_ok,
            #               14:text_d, 15:tile_d, 16:src, 17:ex, 18:exp, 19:ans,
            #               20:g_ord, 21:s_ord, 22:facts, 23:trace]
            if (rec["qid"], rec["source"], rec["exemplar"], rec["expected"]) != (
                ref[0], ref[16], ref[17], ref[18]
            ):
                raise ValueError(f"J117 identity mismatch at qid={rec['qid']}")
            if rec["answer"] != ref[19]:
                ans_mm += 1
            if rec["text_digest"] != ref[14]:
                txt_mm += 1
            if rec["tile_digest"] != ref[15]:
                tile_mm += 1
            if rec["inferred_goal"] != ref[10]:
                goal_mm += 1
            if rec["facts"] != ref[22]:
                facts_mm += 1
            if (
                rec["source_base_calls"] != ref[5]
                or rec["source_verify_calls"] != ref[6]
                or rec["followup_base_calls"] != ref[7]
                or rec["followup_verify_calls"] != ref[8]
            ):
                cost_mm += 1
        j117_cmp = {
            "compared": True,
            "checked": len(clean_records),
            "answer_mismatches": ans_mm,
            "text_digest_mismatches": txt_mm,
            "tile_digest_mismatches": tile_mm,
            "inferred_goal_mismatches": goal_mm,
            "facts_mismatches": facts_mm,
            "source_followup_cost_mismatches": cost_mm,
            "exact_parity": (ans_mm == 0 and txt_mm == 0 and tile_mm == 0 and goal_mm == 0 and facts_mm == 0 and cost_mm == 0),
        }

    # --- Compare goal traces & costs to J119 after scoring ---
    j119_cmp: dict[str, Any] = {"compared": False, "reason": "j119_json_missing"}
    if j119_path.exists():
        j119 = json.loads(j119_path.read_text(encoding="utf-8"))
        c_refs = j119["clean_cases"]
        f_refs = j119["fault_cases"]
        clean_goal_mm = 0
        for rec in clean_records:
            ref = c_refs[rec["j119_idx"]]
            # J119 clean_schema: [0:ex, 1:order, 2:os_status, 3:os_owner, 4:os_owners,
            #                     5:os_hit_count, 6:os_calls, 7:os_skipped, 8:os_trace, ...]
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
                clean_goal_mm += 1
        fault_goal_mm = 0
        for rec in fault_records:
            ref = f_refs[rec["j119_idx"]]
            # J119 fault_schema: [0:ex, 1:fault_action, 2:fault_inv, 3:fault_owner, 4:clean_owner,
            #                     5:partner, 6:order, 7:os_status, 8:os_owner, 9:os_owners,
            #                     10:os_hit_count, 11:os_calls, 12:os_skipped, 13:os_trace, ...]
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
            "fault_checked": len(fault_records),
            "clean_goal_mismatches": clean_goal_mm,
            "fault_goal_mismatches": fault_goal_mm,
            "exact_parity": clean_goal_mm == 0 and fault_goal_mm == 0,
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
    clean_false_conflicts = sum(1 for r in clean_records if r["goal_status"] == "conflict")

    fault_total = len(fault_records)
    fault_flagged = sum(1 for r in fault_records if r["goal_status"] == "conflict")
    fault_abstained = sum(1 for r in fault_records if r["answer"] is None and r["is_abstention_text"])
    fault_src_calls = sum(r["source_base_calls"] + r["source_verify_calls"] for r in fault_records)
    fault_fol_calls = sum(r["followup_base_calls"] + r["followup_verify_calls"] for r in fault_records)
    fault_facts = sum(len(r["facts"]) for r in fault_records)
    fault_calls = sum(r["total_calls"] for r in fault_records)
    fault_visuals_ok = fault_stream_ordered and all(r["visuals_ok"] for r in fault_records)

    missing_tile_digest = cr._digest_list([
        expr.tile_digest(system.renderer.render(system.navigator.codes[missing_state]))
    ])
    fault_tile_matches_missing = sum(1 for r in fault_records if r["tile_digest"] == missing_tile_digest)

    gates = {
        "clean_exact_j117_parity": bool(j117_cmp.get("exact_parity")) and clean_total == 330,
        "clean_visuals_complete_ordered": clean_visuals_ok,
        "clean_zero_false_conflicts_and_bad_intermediate": clean_false_conflicts == 0 and clean_bad_int == 0,
        "all_682_faults_flagged": fault_total == 682 and fault_flagged == 682,
        "zero_source_followup_or_facts_on_conflict": fault_src_calls == 0 and fault_fol_calls == 0 and fault_facts == 0,
        "each_conflict_abstains_with_missing_visual": (
            fault_abstained == 682
            and fault_visuals_ok
            and fault_tile_matches_missing == 682
        ),
        "exact_j119_goal_traces_and_costs": bool(j119_cmp.get("exact_parity")),
        "clean_total_calls_le_2200": clean_calls <= CLEAN_TOTAL_CALL_BUDGET,
    }
    gates["passed"] = all(gates.values())

    compact_clean = [
        [
            r["qid"],
            r["j119_idx"],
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
            r["answer"], r["facts"], r["bad_intermediate"], r["goal_status"],
        ]
        for r in clean_records
    ]
    compact_fault = [
        [
            r["qid"],
            r["fault_action"],
            r["j119_idx"],
            r["goal_status"],
            r["answer"] is None,
            r["is_abstention_text"],
            r["goal_base_calls"] + r["goal_verify_calls"],
            r["source_base_calls"] + r["source_verify_calls"],
            len(r["facts"]),
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
            r["followup_base_calls"] + r["followup_verify_calls"],
        ]
        for r in fault_records
    ]

    return {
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
            "n_fault": fault_total,
            "clean_total_call_budget": CLEAN_TOTAL_CALL_BUDGET,
            "conflict_text": CONFLICT_TEXT,
            "missing_tile_digest": missing_tile_digest,
        },
        "compilation": {
            "compiled_forward_links": compile_stats["compiled_forward_links"],
            "compiled_inverse_links": compile_stats["compiled_inverse_links"],
            "compiled_entries": compile_stats["compiled_entries"],
            "active_spellings": compile_stats["active_spellings"],
        },
        "j117_comparison": j117_cmp,
        "j119_comparison": j119_cmp,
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
            "fault": {
                "total": fault_total,
                "flagged": fault_flagged,
                "abstained_with_text": fault_abstained,
                "tile_matches_missing": fault_tile_matches_missing,
                "source_calls": fault_src_calls,
                "followup_calls": fault_fol_calls,
                "facts_emitted": fault_facts,
                "goal_calls": fault_calls,
                "visuals_all_ok": fault_visuals_ok,
            },
        },
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with closed prefiltered J100 "
            "anonymous evidence (83 bidirectional links / 166 directed keys). "
            "Single partner per fault action. J119 owner stopping detects "
            "conflicting reciprocal additions that leave clean links intact and "
            "stops before source reads, but cannot catch replacements that leave "
            "only one owner, does not guarantee correctness on unsupported goals, "
            "and provides no source-stage conflict defense."
        ),
        "clean_schema": [
            "qid", "j119_clean_idx", "outcome",
            "goal_calls", "source_base", "source_verify",
            "followup_base", "followup_verify", "total_calls",
            "inferred_goal", "inferred_source",
            "visuals_ok", "text_digest", "tile_digest",
            "answer", "facts", "bad_intermediate", "goal_status",
        ],
        "fault_schema": [
            "qid", "fault_action", "j119_fault_idx", "goal_status",
            "answer_is_none", "is_abstention_text",
            "goal_calls", "source_calls", "n_facts",
            "visuals_ok", "text_digest", "tile_digest",
            "followup_calls",
        ],
        "clean_cases": compact_clean,
        "fault_cases": compact_fault,
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size = len(raw.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    sc = report["summary"]["clean"]
    sf = report["summary"]["fault"]
    g = report["gates"]
    lines = [
        "# J120 Conflict Stream (Owner Stopping + Abstention Text + Visual Tile)",
        "",
        "End-to-end integration of J119 learned owner stopping at the goal stage with J117 adaptive source ordering, J111 inverse verification on all uncached hits (no repeated goal stage), `query_live`, and ordered async visual rendering.",
        "",
        "## Clean Summary (330 J107 External Requests)",
        "| Metric | Value |",
        "|---|---:|",
        f"| Correct / Abstain / Wrong | {sc['correct']} / {sc['abstain']} / {sc['wrong']} |",
        f"| False conflicts / Bad intermediate | {sc['false_conflicts']} / {sc['bad_intermediate']} |",
        f"| Goal / Source / Followup calls | {sc['goal_calls']} / {sc['source_calls']} / {sc['followup_calls']} |",
        f"| Total physical calls (budget <= {CLEAN_TOTAL_CALL_BUDGET}) | {sc['total_calls']} |",
        f"| Visuals complete & ordered | `{sc['visuals_all_ok']}` |",
        f"| J117 parity | `{report['j117_comparison']}` |",
        f"| J119 clean goal parity | `{report['j119_comparison']['clean_goal_mismatches']}` mismatches |",
        "",
        "## Fault Summary (682 Conflicting Reciprocal Addition Cases)",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total fault cases | {sf['total']} |",
        f"| Flagged conflict | {sf['flagged']} |",
        f"| Abstained with explicit text | {sf['abstained_with_text']} |",
        f"| Tile matches missing latent | {sf['tile_matches_missing']} |",
        f"| Source / Followup calls | {sf['source_calls']} / {sf['followup_calls']} |",
        f"| Facts emitted | {sf['facts_emitted']} |",
        f"| Total goal calls | {sf['goal_calls']} |",
        f"| Visuals complete & ordered | `{sf['visuals_all_ok']}` |",
        f"| J119 fault goal parity | `{report['j119_comparison']['fault_goal_mismatches']}` mismatches |",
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
    parser = argparse.ArgumentParser(description="J120 conflict-stream benchmark.")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "passed": report["gates"]["passed"],
        "gates": report["gates"],
        "clean": report["summary"]["clean"],
        "fault": report["summary"]["fault"],
        "j117_exact": report["j117_comparison"].get("exact_parity"),
        "j119_exact": report["j119_comparison"].get("exact_parity"),
        "json_bytes": OUT_JSON_PATH.stat().st_size,
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
