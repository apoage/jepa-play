"""Check the final answer before streaming the first fact (J126).

Runs J122 ``dual_stream`` with both J124 ``middle_guard`` and a default-off
``answer_guard`` hook immediately before ``live_expression.query_live``.

For direct (1-hop) learned plans, the returned answer witness is already in
``source_trace``. For two-hop learned plans, only after ``middle_guard`` passes,
``answer_guard`` prefetches the continuation once through the same verified
``GoalRequestLookupCache`` (``phase="followup"``), avoiding duplicate reads when
``query_live`` runs on allow. Missing continuations are preserved via
unchanged ``query_live``; missing verification for a returned answer fails
closed.

On conflict (or missing verification), stops before ``query_live`` with zero
emitted facts, answer ``None``, and streams one explicit
``ANSWER_CONFLICT_TEXT`` abstention with the missing latent tile via the same
ordered async visual worker.

Compares saved J124 and J125 outputs only after scoring.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.answer_stream \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import anonymous_store as a100
from experiments import answer_conflict as ac
from experiments import blind_goals as bg
from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import checked_reads as cr
from experiments import compact_evidence as ce
from experiments import conflict_stream as c120
from experiments import dual_stream as ds
from experiments import goal_conflict as gc
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import middle_stream as ms
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/answer-stream.json"
OUT_MD_PATH = ROOT / "notes/results/answer-stream.md"
J124_JSON_PATH = ms.OUT_JSON_PATH
J125_JSON_PATH = ac.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

ANSWER_CONFLICT_TEXT = ds.ANSWER_CONFLICT_TEXT
EXPECTED_CLEAN_ANSWER_CHECKS = 190
EXPECTED_FAULT_COUNT = 501
MAX_CLEAN_TOTAL_PHYSICAL_CALLS = 3410


def make_answer_guard(
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    inverse_map: dict[int, int],
    action_candidates: dict[int, frozenset[int]],
    n_actions: int,
) -> Callable[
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
]:
    """Create the default-off J125 pre-stream final-answer guard hook for dual_stream."""

    def _guard(
        source_name: str,
        inferred_source: int | None,
        inferred_goal: int | None,
        source_trace: list[Any],
        cache: bg.GoalRequestLookupCache,
        checker: cr.InverseCheckedLookup,
        base_lookup: Callable[[int, str], str | None],
    ) -> dict[str, Any] | None:
        plan_actions = ac.find_plan_actions(
            inferred_source, inferred_goal, base_plans_by_goal
        )
        if not plan_actions:
            return None

        if len(plan_actions) == 1:
            last_action = int(plan_actions[0])
            hit = ac._find_incoming_hit(source_name, last_action, source_trace)
            if hit is None:
                return None
            ans_name = str(hit[2])
            inv_action = int(hit[4])
            witness_owner = gc._unique_owner(inv_action, action_candidates)
            res = ac.check_answer_conflict(
                ans_name,
                witness_owner,
                base_lookup,
                inverse_map,
                action_candidates,
                n_actions,
            )
            res.update({
                "answer": ans_name,
                "path_kind": "direct",
                "intermediate": None,
                "incoming_action": last_action,
                "incoming_inverse_action": inv_action,
                "witness_owner": witness_owner,
                "prefetch_base_calls": 0,
                "prefetch_verify_calls": 0,
            })
            return res

        # Two-hop (or longer) learned plan: middle_guard has already passed.
        first_action = int(plan_actions[0])
        first_hit = ac._find_incoming_hit(source_name, first_action, source_trace)
        if first_hit is None:
            res = ac.check_answer_conflict(
                None,
                None,
                base_lookup,
                inverse_map,
                action_candidates,
                n_actions,
            )
            res.update({
                "answer": None,
                "path_kind": "two_hop",
                "intermediate": None,
                "incoming_action": int(plan_actions[-1]),
                "incoming_inverse_action": None,
                "witness_owner": None,
                "prefetch_base_calls": 0,
                "prefetch_verify_calls": 0,
            })
            return res

        intermediate = str(first_hit[2])
        last_action = int(plan_actions[-1])
        prev_phase = cache.phase
        cache.phase = "followup"
        b0, v0 = checker.base_calls, checker.verify_calls
        try:
            cont = cache(last_action, intermediate)
        finally:
            cache.phase = prev_phase
        prefetch_base = checker.base_calls - b0
        prefetch_verify = checker.verify_calls - v0

        if cont is None:
            return None

        last_hit = ac._find_incoming_hit(intermediate, last_action, checker.trace)
        if last_hit is None:
            res = ac.check_answer_conflict(
                None,
                None,
                base_lookup,
                inverse_map,
                action_candidates,
                n_actions,
            )
            res.update({
                "answer": str(cont),
                "path_kind": "two_hop",
                "intermediate": intermediate,
                "incoming_action": last_action,
                "incoming_inverse_action": None,
                "witness_owner": None,
                "prefetch_base_calls": prefetch_base,
                "prefetch_verify_calls": prefetch_verify,
            })
            return res

        ans_name = str(last_hit[2])
        inv_action = int(last_hit[4])
        witness_owner = gc._unique_owner(inv_action, action_candidates)
        res = ac.check_answer_conflict(
            ans_name,
            witness_owner,
            base_lookup,
            inverse_map,
            action_candidates,
            n_actions,
        )
        res.update({
            "answer": ans_name,
            "path_kind": "two_hop",
            "intermediate": intermediate,
            "incoming_action": last_action,
            "incoming_inverse_action": inv_action,
            "witness_owner": witness_owner,
            "prefetch_base_calls": prefetch_base,
            "prefetch_verify_calls": prefetch_verify,
        })
        return res

    return _guard


def _run_suite(
    system: le.LiveSystem,
    requests: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, str | None]],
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
    mid_guard = ms.make_middle_guard(
        base_plans_by_goal, inverse_map, action_candidates, n_actions
    )
    ans_guard = make_answer_guard(
        base_plans_by_goal, inverse_map, action_candidates, n_actions
    )
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for stream_id, q, lookup, fault_action, fault_partner in requests:
            ans, segs, _cache, _checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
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
                middle_guard=mid_guard,
                answer_guard=ans_guard,
            )
            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
            mid = info.get("middle_info")
            mid_calls = int(mid["calls"]) if mid is not None else 0
            mid_base = int(mid["base_calls"]) if mid is not None else 0
            mid_verify = int(mid["verify_calls"]) if mid is not None else 0

            ai = info.get("answer_info")
            ans_calls = int(ai["calls"]) if ai is not None else 0
            ans_base = int(ai["base_calls"]) if ai is not None else 0
            ans_verify = int(ai["verify_calls"]) if ai is not None else 0

            goal_base = int(info["goal_base_calls"])
            goal_verify = int(info["goal_verify_calls"])
            src_base = int(info["source_base_calls"])
            src_verify = int(info["source_verify_calls"])
            f_base = int(_checker.base_calls) - goal_base - src_base
            f_verify = int(_checker.verify_calls) - goal_verify - src_verify
            # query_live counters exclude the prefetch, including a cached miss.
            prefetch_base = f_base - info["followup_base_calls"]
            prefetch_verify = f_verify - info["followup_verify_calls"]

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
                "source_owner": info["source_owner"],
                "inferred_source": inf_src,
                "inferred_goal": inf_goal,
                "answer": ans,
                "facts": facts,
                "bad_intermediate": bad_intermediate,
                "segment_count": len(segs),
                "seg_ids": seg_ids,
                "text_digest": cr._digest_list(seg_texts),
                "goal_base_calls": goal_base,
                "goal_verify_calls": goal_verify,
                "source_base_calls": src_base,
                "source_verify_calls": src_verify,
                "middle_base_calls": mid_base,
                "middle_verify_calls": mid_verify,
                "middle_calls": mid_calls,
                "followup_base_calls": f_base,
                "followup_verify_calls": f_verify,
                "prefetch_base_calls": prefetch_base,
                "prefetch_verify_calls": prefetch_verify,
                "answer_base_calls": ans_base,
                "answer_verify_calls": ans_verify,
                "answer_calls": ans_calls,
                "total_calls": (
                    goal_base + goal_verify
                    + src_base + src_verify
                    + mid_calls
                    + f_base + f_verify
                    + ans_calls
                ),
                "middle_trace": (
                    {
                        "checked": True,
                        "allow": bool(mid["allow"]),
                        "status": mid.get("status"),
                        "reason": mid.get("reason", mid.get("status")),
                        "intermediate": mid["intermediate"],
                        "witness_owner": mid["witness_owner"],
                        "conflict_action": mid.get("conflict_action"),
                        "conflict_owner": mid.get("conflict_owner"),
                        "checked_actions": mid.get("checked_actions"),
                        "calls": mid_calls,
                    }
                    if mid is not None
                    else None
                ),
                "answer_trace": (
                    {
                        "checked": True,
                        "allow": bool(ai["allow"]),
                        "status": ai.get("status"),
                        "reason": ai.get("reason", ai.get("status")),
                        "path_kind": ai["path_kind"],
                        "answer": ai["answer"],
                        "intermediate": ai["intermediate"],
                        "incoming_action": ai["incoming_action"],
                        "incoming_inverse_action": ai["incoming_inverse_action"],
                        "witness_owner": ai["witness_owner"],
                        "conflict_action": ai.get("conflict_action"),
                        "conflict_owner": ai.get("conflict_owner"),
                        "checked_actions": ai.get("checked_actions"),
                        "calls": ans_calls,
                        "trace": ai["trace"],
                    }
                    if ai is not None
                    else None
                ),
                "abstention_text": seg_texts[0] if info["conflict_stage"] == "answer" and seg_texts else None,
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
    return records, ordered


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j124_path: Path = J124_JSON_PATH,
    j125_path: Path = J125_JSON_PATH,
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
    local_bags, _startup_lookups = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)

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
    clean_store, active_spellings, _compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )
    active_spellings = sorted(active_spellings, key=lambda s: (nav.key(s), s))

    suffix_index, _local_estimate_calls = so.build_local_suffix_index(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)

    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    true_edges = {
        (int(a), nav.key(str(s)), nav.key(str(t)))
        for a, pairs in atlas_facts.items()
        for s, t in pairs
    } if isinstance(atlas_facts, dict) else set()
    _all_queries, requests, _training = bg.build_unfamiliar_goal_queries(atlas_facts)
    for _ri, _q in enumerate(requests):
        _q["req_idx"] = _ri
    probes = all_pairs_sorted

    # 1. Run clean suite.
    clean_reqs = [(i, q, lambda a, n: clean_store.get((int(a), nav.key(str(n)))), None, None) for i, q in enumerate(requests)]
    clean_records, clean_ordered = _run_suite(
        system,
        clean_reqs,
        inverse_map=inverse_map,
        base_plans_by_goal=base_plans_by_goal,
        action_candidates=action_candidates,
        suffix_index=suffix_index,
        basis=basis,
        n_actions=n_actions,
        perm_inv=perm_inv,
        true_edges=true_edges,
    )

    # 2. Rebuild all 501 answer-conflict fault cases live from clean records.
    fault_reqs: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, str | None]] = []
    stream_id = len(clean_records)
    for rec, q in zip(clean_records, requests):
        at = rec["answer_trace"]
        if at is None or not at["checked"] or at["answer"] is None or at["witness_owner"] is None:
            continue
        ans_name = at["answer"]
        witness_owner = int(at["witness_owner"])
        inter_name = at["intermediate"]
        for a in range(n_actions):
            owners = action_candidates.get(a, frozenset())
            if len(owners) != 1 or next(iter(owners)) == witness_owner:
                continue
            inv_a = inverse_map.get(a)
            if inv_a is None:
                continue
            if (int(a), nav.key(ans_name)) in clean_store:
                continue
            partner = ac.choose_answer_fault_partner(
                ans_name,
                q["source"],
                q["exemplar"],
                inter_name,
                int(a),
                int(inv_a),
                clean_store,
                active_spellings,
            )
            fstore = dict(clean_store)
            fstore[(int(a), nav.key(ans_name))] = partner
            fstore[(int(inv_a), nav.key(partner))] = ans_name
            def _make_lookup(fs: dict[tuple[int, str], str]) -> Callable[[int, str], str | None]:
                return lambda act, name: fs.get((int(act), nav.key(str(name))))
            fault_reqs.append((stream_id, q, _make_lookup(fstore), int(a), partner))
            stream_id += 1

    fault_records, fault_ordered = _run_suite(
        system,
        fault_reqs,
        inverse_map=inverse_map,
        base_plans_by_goal=base_plans_by_goal,
        action_candidates=action_candidates,
        suffix_index=suffix_index,
        basis=basis,
        n_actions=n_actions,
        perm_inv=perm_inv,
        true_edges=true_edges,
    )

    # 3. Post-hoc comparison against saved J124 and J125.
    j124 = json.loads(j124_path.read_text())
    j125 = json.loads(j125_path.read_text())

    def _unpack(doc: dict[str, Any], schema_key: str, rows_key: str) -> list[dict[str, Any]]:
        cols = doc[schema_key]
        return [dict(zip(cols, row)) for row in doc[rows_key]]

    j124_clean_by_req = {int(r["req_idx"]): r for r in _unpack(j124, "clean_schema", "clean_cases")}
    j125_clean_by_req = {int(r["req_idx"]): r for r in _unpack(j125, "clean_schema", "clean_cases")}
    j125_fault_by_key = {
        (int(r["req_idx"]), int(r["fault_action"])): r
        for r in _unpack(j125, "fault_schema", "fault_cases")
    }

    clean_mismatches = 0
    for r in clean_records:
        r124 = j124_clean_by_req.get(r["req_idx"])
        if r124 is None:
            clean_mismatches += 1
            continue
        tile_digest = cr._digest_list([d for d in r["tile_digests"] if d is not None])
        if (
            r["answer"] != r124["answer"]
            or r["text_digest"] != r124["text_digest"]
            or tile_digest != r124["tile_digest"]
            or r["inferred_goal"] != r124["inferred_goal"]
            or r["inferred_source"] != r124["inferred_source"]
            or r["facts"] != r124["facts"]
            or r["goal_base_calls"] != r124["goal_base_calls"]
            or r["goal_verify_calls"] != r124["goal_verify_calls"]
            or r["source_base_calls"] != r124["source_base_calls"]
            or r["source_verify_calls"] != r124["source_verify_calls"]
            or r["middle_calls"] != r124["middle_calls"]
            or r["followup_base_calls"] != r124["followup_base_calls"]
            or r["followup_verify_calls"] != r124["followup_verify_calls"]
            or not r["visual_complete"]
        ):
            clean_mismatches += 1

    clean_checked = sum(1 for r in clean_records if r["answer_trace"] is not None)
    clean_total_calls = sum(r["total_calls"] for r in clean_records)
    clean_trace_mismatches = 0
    for r in clean_records:
        r125 = j125_clean_by_req.get(r["req_idx"])
        at = r["answer_trace"]
        if at is None:
            if r125 is not None:
                clean_trace_mismatches += 1
            continue
        if r125 is None:
            clean_trace_mismatches += 1
            continue
        if (
            at["allow"] != r125["guard_allow"]
            or at["status"] != r125["guard_status"]
            or at["calls"] != r125["guard_calls"]
            or at["trace"] != r125["guard_trace"]
        ):
            clean_trace_mismatches += 1

    fault_flagged = 0
    fault_abstention_ok = 0
    fault_trace_mismatches = 0
    missing_digest = expr.tile_digest(system.renderer.render(system.navigator.codes[missing_state]))
    for r in fault_records:
        if r["conflict_stage"] == "answer" and r["answer"] is None and r["facts"] == []:
            fault_flagged += 1
        if (
            r["abstention_text"] == ANSWER_CONFLICT_TEXT
            and r["segment_count"] == 1
            and r["tile_digests"] == [missing_digest]
            and r["visual_complete"]
        ):
            fault_abstention_ok += 1
        r125 = j125_fault_by_key.get((r["req_idx"], int(r["fault_action"])))
        at = r["answer_trace"]
        if r125 is None or at is None:
            fault_trace_mismatches += 1
            continue
        if (
            at["allow"] != r125["guard_allow"]
            or at["status"] != r125["guard_status"]
            or at["calls"] != r125["guard_calls"]
            or at["trace"] != r125["guard_trace"]
        ):
            fault_trace_mismatches += 1

    gates = {
        "exact_clean_vs_j124": clean_mismatches == 0 and clean_ordered,
        "clean_answer_checks_190": clean_checked == EXPECTED_CLEAN_ANSWER_CHECKS,
        "clean_total_calls_le_3410": clean_total_calls <= MAX_CLEAN_TOTAL_PHYSICAL_CALLS,
        "all_501_faults_flagged_before_fact": (
            len(fault_records) == EXPECTED_FAULT_COUNT and fault_flagged == EXPECTED_FAULT_COUNT
        ),
        "all_501_abstentions_and_visuals": (
            fault_abstention_ok == EXPECTED_FAULT_COUNT and fault_ordered
        ),
        "exact_guard_traces_vs_j125_clean": clean_trace_mismatches == 0,
        "exact_guard_traces_vs_j125_fault": fault_trace_mismatches == 0,
    }
    passed = all(gates.values())

    clean_schema = [
        "qid", "req_idx", "answer", "inferred_goal", "inferred_source",
        "source_status", "source_owner", "conflict_stage", "facts",
        "visual_complete", "text_digest", "tile_digest",
        "goal_base_calls", "goal_verify_calls",
        "source_base_calls", "source_verify_calls",
        "middle_calls", "followup_base_calls", "followup_verify_calls",
        "prefetch_base_calls", "prefetch_verify_calls",
        "answer_calls", "total_calls",
        "answer_checked", "answer_allow", "answer_status", "answer_path_kind",
    ]
    clean_schema.append("guard_trace")
    clean_cases = [
        [
            r["qid"], r["req_idx"], r["answer"], r["inferred_goal"], r["inferred_source"],
            r["source_status"], r["source_owner"], r["conflict_stage"], r["facts"],
            r["visual_complete"], r["text_digest"], cr._digest_list([d for d in r["tile_digests"] if d is not None]),
            r["goal_base_calls"], r["goal_verify_calls"],
            r["source_base_calls"], r["source_verify_calls"],
            r["middle_calls"], r["followup_base_calls"], r["followup_verify_calls"],
            r["prefetch_base_calls"], r["prefetch_verify_calls"],
            r["answer_calls"], r["total_calls"],
            r["answer_trace"] is not None,
            r["answer_trace"]["allow"] if r["answer_trace"] else None,
            r["answer_trace"]["status"] if r["answer_trace"] else None,
            r["answer_trace"]["path_kind"] if r["answer_trace"] else None,
            r["answer_trace"]["trace"] if r["answer_trace"] else [],
        ]
        for r in clean_records
    ]
    fault_schema = [
        "qid", "req_idx", "fault_action", "fault_partner",
        "conflict_stage", "answer", "facts", "segment_count",
        "visual_complete", "is_answer_abstention_text",
        "text_digest", "tile_digest",
        "goal_base_calls", "goal_verify_calls",
        "source_base_calls", "source_verify_calls",
        "middle_calls", "followup_base_calls", "followup_verify_calls",
        "answer_calls", "total_calls",
        "answer_allow", "answer_status",
    ]
    fault_schema.append("guard_trace")
    fault_cases = [
        [
            r["qid"], r["req_idx"], r["fault_action"], r["fault_partner"],
            r["conflict_stage"], r["answer"], r["facts"], r["segment_count"],
            r["visual_complete"], r["abstention_text"] == ANSWER_CONFLICT_TEXT,
            r["text_digest"], cr._digest_list([d for d in r["tile_digests"] if d is not None]),
            r["goal_base_calls"], r["goal_verify_calls"],
            r["source_base_calls"], r["source_verify_calls"],
            r["middle_calls"], r["followup_base_calls"], r["followup_verify_calls"],
            r["answer_calls"], r["total_calls"],
            r["answer_trace"]["allow"] if r["answer_trace"] else None,
            r["answer_trace"]["status"] if r["answer_trace"] else None,
            r["answer_trace"]["trace"] if r["answer_trace"] else [],
        ]
        for r in fault_records
    ]

    summary = {
        "experiment": "J126-answer-stream",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "probes": len(probes),
            "store_links": len(clean_store),
            "requests": len(clean_records),
            "depth": DEPTH,
            "answer_conflict_text": ANSWER_CONFLICT_TEXT,
        },
        "metrics": {
            "clean_requests": len(clean_records),
            "clean_checked": clean_checked,
            "clean_total_calls": clean_total_calls,
            "clean_ordered_visuals": clean_ordered,
            "clean_mismatches_vs_j124": clean_mismatches,
            "clean_trace_mismatches_vs_j125": clean_trace_mismatches,
            "fault_count": len(fault_records),
            "fault_flagged_before_fact": fault_flagged,
            "fault_abstention_and_visual_ok": fault_abstention_ok,
            "fault_ordered_visuals": fault_ordered,
            "fault_trace_mismatches_vs_j125": fault_trace_mismatches,
            "fault_total_calls": sum(r["total_calls"] for r in fault_records),
        },
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Fixed topology; prefiltered evidence; single partner per fault action.",
            "Replacement and unsupported-role limitations inherited from J125.",
            "Prefetching the continuation for two-hop plans delays time to first text.",
            "No latency claims.",
        ],
        "clean_schema": clean_schema,
        "clean_cases": clean_cases,
        "fault_schema": fault_schema,
        "fault_cases": fault_cases,
    }
    return summary


def write_outputs(summary: dict[str, Any], json_path: Path = OUT_JSON_PATH, md_path: Path = OUT_MD_PATH) -> None:
    payload = json.dumps(summary, separators=(",", ":"))
    if len(payload.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"JSON size {len(payload.encode('utf-8'))} exceeds {MAX_JSON_BYTES} bytes")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(payload + "\n")

    m = summary["metrics"]
    lines = [
        "# J126 answer-stream",
        "",
        f"Status: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Metrics",
        f"- Clean requests: {m['clean_requests']} (answer checks: {m['clean_checked']})",
        f"- Clean total physical calls: {m['clean_total_calls']} (budget <= {MAX_CLEAN_TOTAL_PHYSICAL_CALLS})",
        f"- Clean mismatches vs J124: {m['clean_mismatches_vs_j124']}",
        f"- Clean trace mismatches vs J125: {m['clean_trace_mismatches_vs_j125']}",
        f"- Fault cases: {m['fault_count']} (flagged before any fact: {m['fault_flagged_before_fact']}, abstentions+visuals ok: {m['fault_abstention_and_visual_ok']})",
        f"- Fault trace mismatches vs J125: {m['fault_trace_mismatches_vs_j125']}",
        "",
        "## Gates",
    ]
    for k, v in summary["gates"].items():
        lines.append(f"- `{k}`: {'PASS' if v else 'FAIL'}")
    lines.extend(["", "## Limitations"])
    for item in summary["limitations"]:
        lines.append(f"- {item}")
    md_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="J126 answer-stream benchmark")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--facts-path", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j124-json", type=Path, default=J124_JSON_PATH)
    parser.add_argument("--j125-json", type=Path, default=J125_JSON_PATH)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_PATH)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_PATH)
    args = parser.parse_args()

    summary = run_benchmark(
        args.data_root,
        facts_path=args.facts_path,
        j124_path=args.j124_json,
        j125_path=args.j125_json,
    )
    write_outputs(summary, json_path=args.out_json, md_path=args.out_md)
    print(json.dumps({"passed": summary["passed"], "metrics": summary["metrics"], "gates": summary["gates"]}, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
