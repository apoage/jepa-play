"""Can role evidence preserve coverage without trusting swapped facts? (J129).

Separates visibility between the J119 goal role stage and all factual stages:
- J119 goal stage alone may access the unfiltered dirty lookup through inverse
  verification and role conflict stopping. It passes ONLY the inferred goal
  role (``int | None``) forward; raw goal values never enter the factual cache,
  factual stages, or emitted output.
- Source, middle guard, continuation prefetch, final-answer guard, and
  ``query_live`` see ONLY the J102 fixed-pool mutual strict top-1 filtered
  lookup, even on repeated keys.

Both sets of physical calls (goal unfiltered + factual filtered, including
inverse checks) are counted separately and summed into ``total_calls``.

Loads J91 once (seeds 23/25/31, shuffle 96, 240 probes), recomputes J100
anonymous 83 links, reconstructs J127's same 330 clean J107 external requests,
all 190 completed paths, and same lex-first last-step swaps with inverses live.
Also verifies goal role support invariance (exact action key sets + full inverse
closure) and zero false links retained across all 1687 J102 same-action
transpositions (3374 transposed link opportunities).

Compares saved J127 and J126 outputs only after scoring.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.role_only \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import itertools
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
from experiments import coherent_store as c102
from experiments import compact_evidence as ce
from experiments import dual_stream as ds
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
OUT_JSON_PATH = ROOT / "notes/results/role-only.json"
OUT_MD_PATH = ROOT / "notes/results/role-only.md"
J126_JSON_PATH = a126.OUT_JSON_PATH
J127_JSON_PATH = a127.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

MIN_CLEAN_RETAINED = 140
EXPECTED_TRANSPOSITIONS = 1687
EXPECTED_FALSE_OPPORTUNITIES = 3374


def _run_role_only_suite(
    system: le.LiveSystem,
    requests: list[
        tuple[
            int,
            dict[str, Any],
            Callable[[int, str], str | None],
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
    """Run requests with unfiltered goal_base_lookup and filtered factual base_lookup."""
    mid_guard = ms.make_middle_guard(
        base_plans_by_goal, inverse_map, action_candidates, n_actions
    )
    ans_guard = a126.make_answer_guard(
        base_plans_by_goal, inverse_map, action_candidates, n_actions
    )
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for stream_id, q, fact_lookup, goal_lookup, fault_action, fault_partner in requests:
            ans, segs, _cache, _checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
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
            # When goal_base_lookup is separate, _checker only sees factual calls.
            f_base = int(_checker.base_calls) - src_base
            f_verify = int(_checker.verify_calls) - src_verify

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
                "goal_owners": info["goal_owners"],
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
                "answer_base_calls": ans_base,
                "answer_verify_calls": ans_verify,
                "answer_calls": ans_calls,
                "factual_calls": src_base + src_verify + mid_calls + f_base + f_verify + ans_calls,
                "goal_calls": goal_base + goal_verify,
                "total_calls": (
                    goal_base + goal_verify
                    + src_base + src_verify
                    + mid_calls
                    + f_base + f_verify
                    + ans_calls
                ),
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


def verify_all_j102_transpositions(
    clean_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> dict[str, Any]:
    """Verify key-set/inverse-closure invariance and zero false links kept across all 1687 swaps."""
    coh = c102.precompute_action_coherence(
        clean_store, inverse_map, forward_actions, by_key, collisions
    )
    mut_elig = coh["mutual_eligible"]
    clean_keys = set(clean_store.keys())

    n_swaps = 0
    false_opps = 0
    false_kept = 0
    key_set_mismatches = 0
    inverse_closure_failures = 0

    for act_i in sorted(int(a) for a in forward_actions):
        inv_i = int(inverse_map[act_i])
        links = sorted(
            (src_k, dst_raw)
            for (a, src_k), dst_raw in clean_store.items()
            if int(a) == act_i
        )
        for (xk, y_raw), (uk, v_raw) in itertools.combinations(links, 2):
            n_swaps += 1
            yk = nav.key(y_raw)
            vk = nav.key(v_raw)
            false_opps += 2

            swapped = dict(clean_store)
            swapped[(act_i, xk)] = v_raw
            swapped[(act_i, uk)] = y_raw
            swapped[(inv_i, yk)] = u_raw if (u_raw := clean_store.get((inv_i, vk))) is not None else uk
            swapped[(inv_i, vk)] = x_raw if (x_raw := clean_store.get((inv_i, yk))) is not None else xk

            if set(swapped.keys()) != clean_keys:
                key_set_mismatches += 1
            else:
                ok_closure = True
                for (a, sk), dr in swapped.items():
                    back = swapped.get((int(inverse_map[int(a)]), nav.key(dr)))
                    if back is None or nav.key(back) != sk:
                        ok_closure = False
                        break
                if not ok_closure:
                    inverse_closure_failures += 1

            # Mutual strict top-1 filter keeps a transposed link iff it is in mut_elig.
            if (act_i, xk, vk) in mut_elig:
                false_kept += 1
            if (act_i, uk, yk) in mut_elig:
                false_kept += 1

    return {
        "transpositions": n_swaps,
        "false_link_opportunities": false_opps,
        "false_links_kept": false_kept,
        "key_set_mismatches": key_set_mismatches,
        "inverse_closure_failures": inverse_closure_failures,
        "role_support_invariant": (key_set_mismatches == 0 and inverse_closure_failures == 0),
    }


def _summarize_role_only(
    records: list[dict[str, Any]],
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
) -> dict[str, Any]:
    base = a127._summarize_records(records, perm_inv, true_edges)
    base["goal_physical_calls"] = sum(r["goal_calls"] for r in records)
    base["factual_physical_calls"] = sum(r["factual_calls"] for r in records)
    return base


def _compact_record(
    rec: dict[str, Any],
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
) -> list[Any]:
    c = a127.classify_record(rec, perm_inv, true_edges)
    tile_digest = cr._digest_list([d for d in rec["tile_digests"] if d is not None])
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
        tile_digest,
        rec["goal_calls"],
        rec["factual_calls"],
        rec["total_calls"],
        rec["inferred_goal"],
    ]


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j126_path: Path = J126_JSON_PATH,
    j127_path: Path = J127_JSON_PATH,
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

    # 1. Exhaustive J102 transposition invariance check (1687 swaps / 3374 opps).
    trans_check = verify_all_j102_transpositions(
        clean_store, inverse_map, forward_actions, by_key, collisions
    )

    # 2. Reconstruct J127 clean unfiltered to select the same 190 completed requests.
    clean_unfiltered_reqs = [
        (i, q, a127._make_lookup(clean_store), None, None) for i, q in enumerate(requests)
    ]
    clean_unfiltered_records, _clean_unf_ordered = a126._run_suite(
        system, clean_unfiltered_reqs, **suite_kwargs
    )

    # 3. Clean role-only: goal sees unfiltered clean_store, factual sees J102 filtered.
    clean_filtered_store, clean_accepted_ids, clean_filter_stats = a127.filter_store_j102(
        clean_store, inverse_map, forward_actions, by_key, collisions
    )
    clean_role_only_reqs = [
        (1000 + i, q, a127._make_lookup(clean_filtered_store), a127._make_lookup(clean_store), None, None)
        for i, q in enumerate(requests)
    ]
    clean_ro_records, clean_ro_ordered = _run_role_only_suite(
        system, clean_role_only_reqs, **suite_kwargs
    )

    # 4. Same 190 completed requests & lex-first last-step swaps as J127.
    selected: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (rec, q) for rec, q in zip(clean_unfiltered_records, requests) if rec["answer"] is not None
    ]
    swap_meta: list[dict[str, Any]] = []
    swap_ro_reqs: list[
        tuple[
            int,
            dict[str, Any],
            Callable[[int, str], str | None],
            Callable[[int, str], str | None],
            int | None,
            str | None,
        ]
    ] = []
    swap_filter_pairs_scored = 0

    for s_idx, (rec, q) in enumerate(selected):
        last_fact = rec["facts"][-1]
        act = int(last_fact[0])
        x_raw = str(last_fact[1])
        y_raw = str(last_fact[2])
        at = rec["answer_trace"]
        path_kind = at["path_kind"] if at is not None else "unknown"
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
        swapped_filtered_store, swapped_acc_ids, sw_stats = a127.filter_store_j102(
            swapped_store, inverse_map, forward_actions, by_key, collisions
        )
        swap_filter_pairs_scored += sw_stats["embedding_pairs_scored"]

        swap_meta.append({
            "req_idx": int(q["req_idx"]),
            "qid": int(q["qid"]),
            "path_kind": path_kind,
            "action": act,
            "x": x_raw,
            "y": y_raw,
            "u": u_raw,
            "v": v_raw,
            "accepted_fwd_links": sw_stats["accepted_fwd_links"],
            "accepted_ids_match_clean": swapped_acc_ids == clean_accepted_ids,
            "removed_ids": sorted(set(clean_accepted_ids) - set(swapped_acc_ids)),
            "added_ids": sorted(set(swapped_acc_ids) - set(clean_accepted_ids)),
        })
        swap_ro_reqs.append(
            (
                3000 + s_idx,
                q,
                a127._make_lookup(swapped_filtered_store),
                a127._make_lookup(swapped_store),
                act,
                u_raw,
            )
        )

    swap_ro_records, swap_ro_ordered = _run_role_only_suite(
        system, swap_ro_reqs, **suite_kwargs
    )

    # 5. Post-hoc comparisons against saved J126 and J127.
    j126 = json.loads(j126_path.read_text(encoding="utf-8"))
    j126_cols = j126["clean_schema"]
    j126_clean_by_req = {
        int(r["req_idx"]): r for r in (dict(zip(j126_cols, row)) for row in j126["clean_cases"])
    }
    clean_goal_mismatches_vs_j126 = 0
    for r in clean_ro_records:
        r126 = j126_clean_by_req.get(r["req_idx"])
        if (
            r126 is None
            or r["inferred_goal"] != r126["inferred_goal"]
            or r["goal_base_calls"] != r126["goal_base_calls"]
            or r["goal_verify_calls"] != r126["goal_verify_calls"]
            or (r["conflict_stage"] == "goal") != (r126["conflict_stage"] == "goal")
        ):
            clean_goal_mismatches_vs_j126 += 1

    j127 = json.loads(j127_path.read_text(encoding="utf-8"))
    link_ids_match_j127 = clean_accepted_ids == j127["clean_accepted_link_ids"] and swap_meta == j127["swaps"]
    j127_cols = j127["record_schema"]
    j127_cf_by_req = {
        int(r["req_idx"]): r for r in (dict(zip(j127_cols, row)) for row in j127["clean_filtered_cases"])
    }
    paired_gained = 0
    paired_lost = 0
    paired_kept = 0
    paired_both_missing = 0
    for r in clean_ro_records:
        r127 = j127_cf_by_req[r["req_idx"]]
        ro_ans = r["answer"] is not None
        j127_ans = r127["answer"] is not None
        if ro_ans and not j127_ans:
            paired_gained += 1
        elif j127_ans and not ro_ans:
            paired_lost += 1
        elif ro_ans and j127_ans:
            paired_kept += 1
        else:
            paired_both_missing += 1

    # 6. Summaries & gates.
    cf_sum = _summarize_role_only(clean_ro_records, perm_inv, true_edges)
    sf_sum = _summarize_role_only(swap_ro_records, perm_inv, true_edges)
    completed_req_ids = {int(rec["req_idx"]) for rec, _q in selected}
    retained_of_190 = sum(
        1
        for r in clean_ro_records
        if int(r["req_idx"]) in completed_req_ids and r["answer"] is not None
    )

    gates = {
        "exact_clean_goal_vs_j126": clean_goal_mismatches_vs_j126 == 0,
        "zero_false_links_on_3374_opps": (
            trans_check["transpositions"] == EXPECTED_TRANSPOSITIONS
            and trans_check["false_link_opportunities"] == EXPECTED_FALSE_OPPORTUNITIES
            and trans_check["false_links_kept"] == 0
            and trans_check["role_support_invariant"]
        ),
        "filtered_zero_wrong_clean_and_swap": (
            cf_sum["wrong_answers"] == 0
            and cf_sum["total_wrong_facts"] == 0
            and sf_sum["wrong_answers"] == 0
            and sf_sum["total_wrong_facts"] == 0
        ),
        "filtered_complete_ordered_visuals": (
            clean_ro_ordered
            and cf_sum["visual_complete"] == cf_sum["count"]
            and swap_ro_ordered
            and sf_sum["visual_complete"] == sf_sum["count"]
        ),
        "filtered_clean_retained_ge_140": retained_of_190 >= MIN_CLEAN_RETAINED,
    }
    passed = all(gates.values())

    rec_schema = [
        "qid", "req_idx", "answer", "conflict_stage", "facts",
        "answer_correct", "answer_wrong", "wrong_facts", "silent_wrong",
        "visual_complete", "text_digest", "tile_digest",
        "goal_calls", "factual_calls", "total_calls", "inferred_goal",
    ]
    return {
        "experiment": "J129-role-only",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "probes": startup_lookups,
            "candidate_pairs": len(all_pairs_sorted),
            "store_fwd_links": len(clean_store) // 2,
            "forward_actions": forward_actions,
            "requests": len(requests),
            "selected_completed": len(selected),
            "depth": DEPTH,
        },
        "metrics": {
            "clean_goal_mismatches_vs_j126": clean_goal_mismatches_vs_j126,
            "link_ids_match_j127": link_ids_match_j127,
            "transposition_check": trans_check,
            "clean_role_only": {
                **cf_sum,
                "ordered_visuals": clean_ro_ordered,
                "retained_of_190": retained_of_190,
                "coverage_lost_of_190": len(selected) - retained_of_190,
            },
            "swap_role_only": {**sf_sum, "ordered_visuals": swap_ro_ordered},
            "paired_vs_j127_clean": {
                "gained": paired_gained,
                "lost": paired_lost,
                "kept": paired_kept,
                "both_missing": paired_both_missing,
                "j127_retained_of_190": j127["metrics"]["clean_filtered"]["retained_of_190"],
                "j127_calls": j127["metrics"]["clean_filtered"]["total_physical_calls"],
            },
            "compilation_cost": {
                "clean_filter": clean_filter_stats,
                "swap_filter_total_embedding_pairs_scored": swap_filter_pairs_scored,
            },
        },
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Fixed topology; prefiltered evidence; single partner per live request.",
            "Uses external frozen J97 static name embeddings (scoring cost reported separately).",
            "No unseen-entity or shrinking-pool claims.",
            "Tests same-action replacements only; conflicting additions could be hidden by the filter.",
        ],
        "clean_accepted_link_ids": clean_accepted_ids,
        "swaps": swap_meta,
        "record_schema": rec_schema,
        "clean_role_only_cases": [_compact_record(r, perm_inv, true_edges) for r in clean_ro_records],
        "swap_role_only_cases": [_compact_record(r, perm_inv, true_edges) for r in swap_ro_records],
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
    cf = m["clean_role_only"]
    sf = m["swap_role_only"]
    tc_m = m["transposition_check"]
    pv = m["paired_vs_j127_clean"]
    lines = [
        "# J129 role-only",
        "",
        f"Status: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Metrics",
        f"- Clean goal mismatches vs J126: {m['clean_goal_mismatches_vs_j126']}",
        f"- Filtered link IDs match J127: {m['link_ids_match_j127']}",
        f"- J102 transpositions: {tc_m['transpositions']} swaps, {tc_m['false_link_opportunities']} opps, {tc_m['false_links_kept']} false kept, role_support_invariant={tc_m['role_support_invariant']}",
        f"- Clean role-only: retained {cf['retained_of_190']}/190 (lost {cf['coverage_lost_of_190']}), missing {cf['missing']}, explicit conflict {cf['explicit_conflicts']}, wrong answers {cf['wrong_answers']}, wrong facts {cf['total_wrong_facts']}, calls {cf['total_physical_calls']} (goal {cf['goal_physical_calls']}, factual {cf['factual_physical_calls']})",
        f"- Paired vs J127 clean filtered: gained {pv['gained']}, lost {pv['lost']}, kept {pv['kept']}, both_missing {pv['both_missing']} (J127 retained {pv['j127_retained_of_190']}/190, calls {pv['j127_calls']})",
        f"- Swap role-only: {sf['count']} swaps, wrong answers {sf['wrong_answers']}, wrong facts {sf['total_wrong_facts']}, missing {sf['missing']}, explicit conflict {sf['explicit_conflicts']}, calls {sf['total_physical_calls']} (goal {sf['goal_physical_calls']}, factual {sf['factual_physical_calls']})",
        f"- Compilation cost (separate from physical calls): clean filter scored {m['compilation_cost']['clean_filter']['embedding_pairs_scored']} pairs ({m['compilation_cost']['clean_filter']['accepted_fwd_links']}/{m['compilation_cost']['clean_filter']['total_fwd_links']} fwd links accepted); swap filter scored {m['compilation_cost']['swap_filter_total_embedding_pairs_scored']} pairs total",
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
    parser = argparse.ArgumentParser(description="J129 role-only benchmark")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--facts-path", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j126-json", type=Path, default=J126_JSON_PATH)
    parser.add_argument("--j127-json", type=Path, default=J127_JSON_PATH)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_PATH)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_PATH)
    args = parser.parse_args()

    summary = run_benchmark(
        args.data_root,
        facts_path=args.facts_path,
        j126_path=args.j126_json,
        j127_path=args.j127_json,
    )
    write_outputs(summary, json_path=args.out_json, md_path=args.out_md)
    print(json.dumps({"passed": summary["passed"], "metrics": summary["metrics"], "gates": summary["gates"]}, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
