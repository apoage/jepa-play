"""Integrate J123 intermediate conflict guard into live streaming reader (J124).

Runs J122 ``dual_stream`` with the optional ``middle_guard`` hook enabled
immediately before ``live_expression.query_live``. Detects two-hop plans from
``(inferred_source, inferred_goal, base_plans_by_goal)`` and derives the
intermediate spelling and verified owner witness strictly from this request's
verified first action in ``source_trace`` (no J123 retrospective extractor in
policy, no second-hop input).

On allow: streams unchanged ``live_expression.query_live``.
On conflict or missing witness: stops immediately with zero continuation calls,
zero emitted facts, answer ``None``, and streams one explicit
``MIDDLE_CONFLICT_TEXT`` abstention with the missing latent tile via the same
ordered async visual worker.

Compares saved J122 and J123 outputs only after scoring.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.middle_stream \\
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
from experiments import dual_stream as ds
from experiments import goal_conflict as gc
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import middle_conflict as mc
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/middle-stream.json"
OUT_MD_PATH = ROOT / "notes/results/middle-stream.md"
J122_JSON_PATH = ds.OUT_JSON_PATH
J123_JSON_PATH = mc.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

MIDDLE_CONFLICT_TEXT = ds.MIDDLE_CONFLICT_TEXT
EXPECTED_CLEAN_MIDDLE_CHECKS = 63
EXPECTED_CLEAN_MIDDLE_INCOMPLETE = 6
EXPECTED_FAULT_COUNT = 126
MAX_CLEAN_TOTAL_PHYSICAL_CALLS = 2910


def find_two_hop_first_action(
    inferred_source: int | None,
    inferred_goal: int | None,
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
) -> int | None:
    """Return the first action if the learned plan for (source, goal) has >= 2 hops."""
    if inferred_source is None or inferred_goal is None:
        return None
    for plan_len, act_tup, state_id in base_plans_by_goal.get(int(inferred_goal), []):
        if int(state_id) == int(inferred_source):
            if int(plan_len) >= 2 and len(act_tup) >= 2:
                return int(act_tup[0])
            return None
    return None


def derive_first_hop_witness(
    source_name: str,
    first_action: int,
    source_trace: list[list[Any]],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any] | None:
    """Derive intermediate spelling and verified owner witness from source_trace."""
    src_k = nav.key(source_name)
    first_act = int(first_action)
    for entry in source_trace:
        if len(entry) < 6:
            continue
        act, ent, target, status, inv_act, _back = entry
        if (
            int(act) == first_act
            and nav.key(str(ent)) == src_k
            and status == "ok"
            and target is not None
            and inv_act is not None
        ):
            inv_action = int(inv_act)
            witness_owner = gc._unique_owner(inv_action, action_candidates)
            return {
                "intermediate": str(target),
                "incoming_action": first_act,
                "incoming_inverse_action": inv_action,
                "witness_owner": witness_owner,
            }
    return None


def make_middle_guard(
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    inverse_map: dict[int, int],
    action_candidates: dict[int, frozenset[int]],
    n_actions: int,
) -> Callable[
    [str, int | None, int | None, list[Any], Callable[[int, str], str | None]],
    dict[str, Any] | None,
]:
    """Create the default-off J123 preflight guard hook for dual_stream."""

    def _guard(
        source_name: str,
        inferred_source: int | None,
        inferred_goal: int | None,
        source_trace: list[Any],
        base_lookup: Callable[[int, str], str | None],
    ) -> dict[str, Any] | None:
        first_action = find_two_hop_first_action(
            inferred_source, inferred_goal, base_plans_by_goal
        )
        if first_action is None:
            return None

        witness = derive_first_hop_witness(
            source_name, first_action, source_trace, action_candidates
        )
        if witness is None:
            res = mc.check_middle_conflict(
                None, None, base_lookup, inverse_map, action_candidates, n_actions
            )
            res["intermediate"] = None
            res["incoming_action"] = first_action
            res["incoming_inverse_action"] = None
            return res

        res = mc.check_middle_conflict(
            witness["intermediate"],
            witness["witness_owner"],
            base_lookup,
            inverse_map,
            action_candidates,
            n_actions,
        )
        res["intermediate"] = witness["intermediate"]
        res["incoming_action"] = witness["incoming_action"]
        res["incoming_inverse_action"] = witness["incoming_inverse_action"]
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
    guard_fn = make_middle_guard(
        base_plans_by_goal, inverse_map, action_candidates, n_actions
    )
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for stream_id, q, lookup, fault_action, fault_partner in requests:
            ans, segs, cache, checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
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
                middle_guard=guard_fn,
            )
            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
            mid = info.get("middle_info")
            mid_calls = int(mid["calls"]) if mid is not None else 0
            mid_base = int(mid["base_calls"]) if mid is not None else 0
            mid_verify = int(mid["verify_calls"]) if mid is not None else 0
            records.append({
                "stream_id": stream_id,
                "qid": int(q["qid"]),
                "req_idx": int(q["req_idx"]),
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
                "fault_action": fault_action,
                "fault_partner": fault_partner,
                "answer": ans,
                "inferred_source": inf_src,
                "inferred_goal": inf_goal,
                "conflict_stage": info["conflict_stage"],
                "goal_base_calls": info["goal_base_calls"],
                "goal_verify_calls": info["goal_verify_calls"],
                "source_base_calls": info["source_base_calls"],
                "source_verify_calls": info["source_verify_calls"],
                "followup_base_calls": info["followup_base_calls"],
                "followup_verify_calls": info["followup_verify_calls"],
                "base_calls": checker.base_calls,
                "verify_calls": checker.verify_calls,
                "non_guard_calls": checker.total_calls,
                "cache_hits": cache.cache_hits,
                "middle_checked": mid is not None,
                "middle_status": mid["status"] if mid is not None else None,
                "middle_allow": mid["allow"] if mid is not None else None,
                "middle_intermediate": mid["intermediate"] if mid is not None else None,
                "middle_witness_owner": mid["witness_owner"] if mid is not None else None,
                "middle_competitor_owner": mid["competitor_owner"] if mid is not None else None,
                "middle_competitor_action": mid["competitor_action"] if mid is not None else None,
                "middle_calls": mid_calls,
                "middle_base_calls": mid_base,
                "middle_verify_calls": mid_verify,
                "middle_trace": mid["trace"] if mid is not None else [],
                "total_physical_calls": checker.total_calls + mid_calls,
                "facts": facts,
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": cr._digest_list(seg_texts),
                "is_middle_abstention_text": (
                    info["conflict_stage"] == "middle"
                    and seg_texts == [MIDDLE_CONFLICT_TEXT]
                ),
            })
    finally:
        tiles = stream.close()
    ordered = c120._attach_visuals(records, tiles)
    return records, ordered


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j122_path: Path = J122_JSON_PATH,
    j123_path: Path = J123_JSON_PATH,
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
    clean_store, active_spellings, _compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )
    active_spellings_sorted = sorted(active_spellings, key=lambda s: (nav.key(s), s))

    suffix_index, _local_estimate_calls = so.build_local_suffix_index(system, missing_state)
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
    assert len(ext_queries) == 330
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}

    clean_reqs = [(int(q["qid"]), q, clean_lookup, None, None) for q in ext_queries]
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

    # --- Rebuild all 126 J123 middle fault cases live ---
    owner_of = {a: gc._unique_owner(a, action_candidates) for a in range(n_actions)}
    ext_by_qid = {int(q["qid"]): q for q in ext_queries}
    fault_reqs: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, str | None]] = []
    stream_id = 0
    for rec in clean_records:
        if not rec["middle_checked"]:
            continue
        q = ext_by_qid[rec["qid"]]
        mid_name = str(rec["middle_intermediate"])
        w_owner = int(rec["middle_witness_owner"])
        clean_second_hop_target = rec["answer"]
        for fault_act in range(n_actions):
            if owner_of[fault_act] == w_owner:
                continue
            inv_act = int(inverse_map[fault_act])
            partner = mc.choose_middle_fault_partner(
                mid_name,
                str(q["source"]),
                str(q["exemplar"]),
                clean_second_hop_target,
                fault_act,
                inv_act,
                clean_store,
                active_spellings_sorted,
            )
            mid_k = nav.key(mid_name)
            part_k = nav.key(partner)
            fault_store = dict(clean_store)
            fault_store[(int(fault_act), mid_k)] = partner
            fault_store[(inv_act, part_k)] = mid_name
            fault_lookup = a100.make_dict_lookup(fault_store)
            fault_reqs.append((stream_id, q, fault_lookup, int(fault_act), partner))
            stream_id += 1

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

    # --- Post-scoring comparisons against J122 and J123 ---
    j122_cmp: dict[str, Any] = {"compared": False, "reason": "j122_json_missing"}
    if j122_path.exists():
        j122 = json.loads(j122_path.read_text(encoding="utf-8"))
        j122_schema = j122["clean_schema"]
        j122_clean = [dict(zip(j122_schema, row)) for row in j122["clean_cases"]]
        ans_mm = txt_mm = tile_mm = goal_mm = src_mm = facts_mm = cost_mm = 0
        for rec, ref in zip(clean_records, j122_clean, strict=True):
            if rec["qid"] != ref["qid"]:
                raise ValueError(f"J122 qid mismatch: {rec['qid']} vs {ref['qid']}")
            if rec["answer"] != ref["answer"]:
                ans_mm += 1
            if rec["text_digest"] != ref["text_digest"]:
                txt_mm += 1
            if rec["tile_digest"] != ref["tile_digest"]:
                tile_mm += 1
            if rec["inferred_goal"] != ref["inferred_goal"]:
                goal_mm += 1
            if rec["inferred_source"] != ref["inferred_source"]:
                src_mm += 1
            if rec["facts"] != ref["facts"]:
                facts_mm += 1
            if rec["non_guard_calls"] != ref["total_calls"]:
                cost_mm += 1
        j122_cmp = {
            "compared": True,
            "checked": len(clean_records),
            "answer_mismatches": ans_mm,
            "text_digest_mismatches": txt_mm,
            "tile_digest_mismatches": tile_mm,
            "inferred_goal_mismatches": goal_mm,
            "inferred_source_mismatches": src_mm,
            "facts_mismatches": facts_mm,
            "non_guard_cost_mismatches": cost_mm,
            "exact_parity": (
                ans_mm == 0 and txt_mm == 0 and tile_mm == 0
                and goal_mm == 0 and src_mm == 0 and facts_mm == 0 and cost_mm == 0
            ),
        }

    j123_cmp: dict[str, Any] = {"compared": False, "reason": "j123_json_missing"}
    if j123_path.exists():
        j123 = json.loads(j123_path.read_text(encoding="utf-8"))
        j123_clean = j123["selected_clean_cases"]
        j123_fault = j123["fault_cases"]
        clean_checked = [r for r in clean_records if r["middle_checked"]]
        clean_mm = 0
        if len(clean_checked) != len(j123_clean):
            clean_mm = abs(len(clean_checked) - len(j123_clean))
        else:
            for rec, ref in zip(clean_checked, j123_clean, strict=True):
                if (
                    rec["qid"] != ref["qid"]
                    or rec["middle_intermediate"] != ref["intermediate"]
                    or rec["middle_witness_owner"] != ref["witness_owner"]
                    or rec["middle_status"] != ref["guard_status"]
                    or rec["middle_allow"] != ref["guard_allow"]
                    or rec["middle_calls"] != ref["guard_calls"]
                    or rec["middle_base_calls"] != ref["guard_base_calls"]
                    or rec["middle_verify_calls"] != ref["guard_verify_calls"]
                    or rec["middle_trace"] != ref["guard_trace"]
                ):
                    clean_mm += 1
        fault_mm = 0
        if len(fault_records) != len(j123_fault):
            fault_mm = abs(len(fault_records) - len(j123_fault))
        else:
            for rec, ref in zip(fault_records, j123_fault, strict=True):
                if (
                    rec["qid"] != ref["qid"]
                    or rec["fault_action"] != ref["fault_action"]
                    or rec["fault_partner"] != ref["fault_partner"]
                    or rec["middle_status"] != ref["guard_status"]
                    or rec["middle_allow"] != ref["guard_allow"]
                    or rec["middle_competitor_owner"] != ref["guard_competitor_owner"]
                    or rec["middle_competitor_action"] != ref["guard_competitor_action"]
                    or rec["middle_calls"] != ref["guard_calls"]
                    or rec["middle_base_calls"] != ref["guard_base_calls"]
                    or rec["middle_verify_calls"] != ref["guard_verify_calls"]
                    or rec["middle_trace"] != ref["guard_trace"]
                ):
                    fault_mm += 1
        j123_cmp = {
            "compared": True,
            "clean_checked": len(clean_checked),
            "clean_mismatches": clean_mm,
            "fault_checked": len(fault_records),
            "fault_mismatches": fault_mm,
            "exact_parity": clean_mm == 0 and fault_mm == 0,
        }

    # --- Summaries & Gates ---
    missing_tile_digest = cr._digest_list([
        expr.tile_digest(system.renderer.render(system.navigator.codes[missing_state]))
    ])
    clean_middle_checked = sum(1 for r in clean_records if r["middle_checked"])
    clean_middle_incomplete = sum(1 for r in clean_records if r["middle_checked"] and r["answer"] is None)
    clean_non_guard_calls = sum(r["non_guard_calls"] for r in clean_records)
    clean_middle_calls = sum(r["middle_calls"] for r in clean_records)
    clean_total_physical_calls = sum(r["total_physical_calls"] for r in clean_records)
    clean_visuals_ok = clean_stream_ordered and all(r["visuals_ok"] for r in clean_records)
    clean_false_conflicts = sum(1 for r in clean_records if r["conflict_stage"] is not None)

    fault_flagged = sum(1 for r in fault_records if r["conflict_stage"] == "middle")
    fault_abstention_and_visual = sum(
        1
        for r in fault_records
        if r["answer"] is None
        and r["is_middle_abstention_text"]
        and r["tile_digest"] == missing_tile_digest
        and r["visuals_ok"]
    )
    fault_followup_calls = sum(r["followup_base_calls"] + r["followup_verify_calls"] for r in fault_records)
    fault_facts_emitted = sum(len(r["facts"]) for r in fault_records)
    fault_middle_calls = sum(r["middle_calls"] for r in fault_records)
    fault_visuals_ok = fault_stream_ordered and all(r["visuals_ok"] for r in fault_records)

    gates = {
        "j122_clean_parity": bool(j122_cmp.get("exact_parity")),
        "clean_visuals_all_ok": clean_visuals_ok,
        "clean_no_false_conflicts": clean_false_conflicts == 0,
        "exact_clean_middle_checks_63": clean_middle_checked == EXPECTED_CLEAN_MIDDLE_CHECKS,
        "clean_middle_incomplete_6": clean_middle_incomplete == EXPECTED_CLEAN_MIDDLE_INCOMPLETE,
        "clean_total_physical_calls_le_2910": clean_total_physical_calls <= MAX_CLEAN_TOTAL_PHYSICAL_CALLS,
        "fault_count_126": len(fault_records) == EXPECTED_FAULT_COUNT,
        "fault_all_flagged_126": fault_flagged == EXPECTED_FAULT_COUNT,
        "fault_all_abstention_and_visual": fault_visuals_ok and fault_abstention_and_visual == EXPECTED_FAULT_COUNT,
        "fault_zero_followup_and_facts": fault_followup_calls == 0 and fault_facts_emitted == 0,
        "j123_exact_guard_parity": bool(j123_cmp.get("exact_parity")),
    }
    gates["passed"] = all(gates.values())

    clean_schema = [
        "qid", "req_idx", "answer", "inferred_goal", "inferred_source",
        "conflict_stage", "non_guard_calls", "middle_checked", "middle_status",
        "middle_calls", "middle_base_calls", "middle_verify_calls",
        "total_physical_calls", "facts", "visuals_ok", "text_digest", "tile_digest",
        "middle_trace",
    ]
    stage_fields = ["goal_base_calls", "goal_verify_calls", "source_base_calls", "source_verify_calls"]
    clean_schema.extend(stage_fields + ["followup_base_calls", "followup_verify_calls"])
    clean_rows = [
        [r[k] for k in clean_schema] for r in clean_records
    ]
    fault_schema = [
        "qid", "req_idx", "fault_action", "fault_partner", "answer",
        "conflict_stage", "middle_status", "middle_competitor_owner",
        "middle_competitor_action", "middle_calls", "middle_base_calls",
        "middle_verify_calls", "followup_base_calls", "followup_verify_calls",
        "facts", "visuals_ok", "is_middle_abstention_text", "text_digest",
        "tile_digest", "middle_trace",
    ]
    fault_schema.extend(stage_fields + ["non_guard_calls", "total_physical_calls"])
    fault_rows = [
        [r[k] for k in fault_schema] for r in fault_records
    ]

    return {
        "experiment": "J124-middle-stream",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "local_probes": startup_lookups,
            "anonymous_links": len(clean_store) // 2,
            "depth": DEPTH,
        },
        "summary": {
            "n_external_requests": len(clean_records),
            "clean_middle_checked": clean_middle_checked,
            "clean_middle_incomplete": clean_middle_incomplete,
            "clean_non_guard_calls": clean_non_guard_calls,
            "clean_middle_calls": clean_middle_calls,
            "clean_total_physical_calls": clean_total_physical_calls,
            "clean_visuals_all_ok": clean_visuals_ok,
            "n_fault_cases": len(fault_records),
            "fault_flagged": fault_flagged,
            "fault_abstention_and_visual": fault_abstention_and_visual,
            "fault_followup_calls": fault_followup_calls,
            "fault_facts_emitted": fault_facts_emitted,
            "fault_middle_calls": fault_middle_calls,
            "missing_tile_digest": missing_tile_digest,
        },
        "j122_comparison": j122_cmp,
        "j123_comparison": j123_cmp,
        "gates": gates,
        "limitations": [
            "Fixed topology with four actions and three roles. Each intermediate has two competing roles.",
            "Prefiltered J100 83-link anonymous store with checked-evidence.",
            "Single partner injected per fault action; no multi-partner fan-out.",
            "Does not test replacement/overwrite attacks or unsupported-role additions.",
            "No final answer role guard.",
        ],
        "clean_schema": clean_schema,
        "clean_cases": clean_rows,
        "fault_schema": fault_schema,
        "fault_cases": fault_rows,
    }


def _render_md(result: dict[str, Any]) -> str:
    s = result["summary"]
    g = result["gates"]
    lines = [
        "# J124 Middle Stream Integration",
        "",
        f"Status: **{'PASS' if g['passed'] else 'FAIL'}**",
        "",
        "## Summary",
        f"- Clean external requests: {s['n_external_requests']}",
        f"- Clean middle checks: {s['clean_middle_checked']} (incomplete: {s['clean_middle_incomplete']})",
        f"- Clean physical calls: {s['clean_total_physical_calls']} (non-guard: {s['clean_non_guard_calls']}, guard: {s['clean_middle_calls']}, limit <= {MAX_CLEAN_TOTAL_PHYSICAL_CALLS})",
        f"- Clean visuals all ok: {s['clean_visuals_all_ok']}",
        f"- Middle faults: {s['n_fault_cases']} (flagged: {s['fault_flagged']}, abstention+missing tile: {s['fault_abstention_and_visual']})",
        f"- Fault followup calls: {s['fault_followup_calls']}, facts emitted: {s['fault_facts_emitted']}",
        f"- J122 exact parity: {result['j122_comparison'].get('exact_parity')}",
        f"- J123 exact guard parity: {result['j123_comparison'].get('exact_parity')}",
        "",
        "## Gates",
    ]
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")
    lines.extend(["", "## Limitations"])
    for item in result["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_PATH)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_PATH)
    args = parser.parse_args()

    result = run_benchmark(args.data_root)
    payload = json.dumps(result, separators=(",", ":"))
    raw = payload.encode("utf-8")
    if len(raw) > MAX_JSON_BYTES:
        raise RuntimeError(f"Output JSON exceeds {MAX_JSON_BYTES} bytes: {len(raw)}")
    if "/home/" in payload or "/run/" in payload:
        raise RuntimeError("Output JSON must not contain absolute paths")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(payload + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_render_md(result), encoding="utf-8")
    print(f"wrote {args.out_json} ({len(raw)} bytes) passed={result['gates']['passed']}")
    return 0 if result["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
