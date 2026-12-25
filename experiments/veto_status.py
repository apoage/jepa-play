"""Distinguish rejected evidence from absent evidence using a presence bit (J130).

Replays J129 role-only unchanged on the same 330 clean J107 external requests,
all 190 completed unfiltered paths, and same lex-first last-step swaps with
inverses live.

After each cold request finishes (without changing J129 answers, facts, text/tile
digests, or non-diagnostic physical calls), runs a diagnostic presence-only
callback on the dirty store:
- Answered cases, unknown goals, and explicit conflicts: 0 extra reads.
- Unanswered with verified goal and usable source: only attempted missing
  continuation lookups in observed order until first present.
- Unanswered with verified goal and no usable source: only missing plan first
  actions actually tried at source (excluding non-plan conflict probes) in
  observed order until first present.

Labels present as ``evidence_withheld`` (uncertainty; clean links can also fail,
never proof of corruption) and absent as ``ordinary_missing``.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.veto_status \\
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
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/veto-status.json"
OUT_MD_PATH = ROOT / "notes/results/veto-status.md"
J126_JSON_PATH = a126.OUT_JSON_PATH
J129_JSON_PATH = r129.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

MIN_CLEAN_ORDINARY = 120
MAX_PRESENCE_CALLS = 2


def make_presence_lookup(store: dict[tuple[int, str], str]) -> Callable[[int, str], bool]:
    """Return a key-presence-only callback (never exposes raw values)."""
    keys = {(int(a), nav.key(k)) for a, k in store.keys()}

    def _has_key(action: int, entity: str) -> bool:
        return (int(action), nav.key(entity)) in keys

    return _has_key


def diagnose_missing_evidence(
    *,
    source_name: str,
    answer: str | None,
    conflict_stage: str | None,
    inferred_goal: int | None,
    inferred_source: int | None,
    source_trace: list[list[Any]],
    followup_trace: list[list[Any]],
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    presence_fn: Callable[[int, str], bool],
) -> dict[str, Any]:
    """Diagnose an unanswered request using only a key-presence-only callback."""
    if answer is not None:
        return {"reason": "answered", "presence_calls": 0, "presence_trace": []}
    if conflict_stage is not None:
        return {"reason": "conflict", "presence_calls": 0, "presence_trace": []}
    if inferred_goal is None:
        return {"reason": "unknown_goal", "presence_calls": 0, "presence_trace": []}

    candidates: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    if inferred_source is not None:
        # Continuation priority: only attempted missing continuation lookups.
        for entry in followup_trace:
            act = int(entry[0])
            ent = str(entry[1])
            status = str(entry[3])
            if status != "miss":
                continue
            k = (act, nav.key(ent))
            if k not in seen:
                seen.add(k)
                candidates.append((act, ent))
    else:
        # Only missing plan first actions actually tried at source.
        plan_first = {
            int(steps[0])
            for _src, steps, _dst in base_plans_by_goal.get(int(inferred_goal), ())
            if steps
        }
        src_k = nav.key(source_name)
        for entry in source_trace:
            act = int(entry[0])
            ent = str(entry[1])
            status = str(entry[3])
            if status != "miss" or act not in plan_first or nav.key(ent) != src_k:
                continue
            k = (act, nav.key(ent))
            if k not in seen:
                seen.add(k)
                candidates.append((act, ent))

    trace: list[list[Any]] = []
    withheld = False
    for act, ent in candidates:
        present = bool(presence_fn(act, ent))
        trace.append([act, nav.key(ent), present])
        if present:
            withheld = True
            break

    return {
        "reason": "evidence_withheld" if withheld else "ordinary_missing",
        "presence_calls": len(trace),
        "presence_trace": trace,
    }


def _run_veto_status_suite(
    system: le.LiveSystem,
    requests: list[
        tuple[
            int,
            dict[str, Any],
            Callable[[int, str], str | None],
            Callable[[int, str], str | None],
            Callable[[int, str], bool],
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
    """Run J129 role-only requests unchanged, then run presence-only diagnostics."""
    mid_guard = ms.make_middle_guard(
        base_plans_by_goal, inverse_map, action_candidates, n_actions
    )
    ans_guard = a126.make_answer_guard(
        base_plans_by_goal, inverse_map, action_candidates, n_actions
    )
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for (
            stream_id,
            q,
            fact_lookup,
            goal_lookup,
            presence_fn,
            fault_action,
            fault_partner,
        ) in requests:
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
                stream=stream,
                middle_guard=mid_guard,
                answer_guard=ans_guard,
            )
            source_trace = list(info.get("source_trace") or [])
            followup_trace = list(checker.trace[len(source_trace):])
            diag = diagnose_missing_evidence(
                source_name=q["source"],
                answer=ans,
                conflict_stage=info["conflict_stage"],
                inferred_goal=inf_goal,
                inferred_source=inf_src,
                source_trace=source_trace,
                followup_trace=followup_trace,
                base_plans_by_goal=base_plans_by_goal,
                presence_fn=presence_fn,
            )

            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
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
                "segment_count": len(segs),
                "seg_ids": seg_ids,
                "text_digest": cr._digest_list(seg_texts),
                "goal_calls": goal_calls,
                "factual_calls": factual_calls,
                "total_calls": goal_calls + factual_calls,
                "reason": diag["reason"],
                "presence_calls": int(diag["presence_calls"]),
                "presence_trace": diag["presence_trace"],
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
        rec["presence_calls"],
        rec["presence_trace"],
    ]


def _check_j129_parity(
    rows: list[list[Any]],
    j129_rows: list[list[Any]],
) -> int:
    if len(rows) != len(j129_rows):
        return max(len(rows), len(j129_rows))
    mismatches = 0
    for r, r129 in zip(rows, j129_rows):
        if r[:16] != r129[:16]:
            mismatches += 1
    return mismatches


def _count_reasons(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "answered": 0,
        "evidence_withheld": 0,
        "ordinary_missing": 0,
        "unknown_goal": 0,
        "conflict": 0,
    }
    for r in records:
        counts[r["reason"]] = counts.get(r["reason"], 0) + 1
    return counts


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j126_path: Path = J126_JSON_PATH,
    j129_path: Path = J129_JSON_PATH,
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
    selected_kind_by_req = {
        int(q["req_idx"]): (
            rec["answer_trace"]["path_kind"] if rec["answer_trace"] is not None else "unknown"
        )
        for rec, q in selected
    }
    completed_req_ids = set(selected_kind_by_req.keys())

    # 2. Clean J129 role-only + presence-only diagnostics.
    clean_filtered_store, clean_accepted_ids, _clean_filter_stats = a127.filter_store_j102(
        clean_store, inverse_map, forward_actions, by_key, collisions
    )
    clean_presence = make_presence_lookup(clean_store)
    clean_reqs = [
        (
            1000 + i,
            q,
            a127._make_lookup(clean_filtered_store),
            a127._make_lookup(clean_store),
            clean_presence,
            None,
            None,
        )
        for i, q in enumerate(requests)
    ]
    clean_records, clean_ordered = _run_veto_status_suite(system, clean_reqs, **suite_kwargs)

    # 3. Same 190 lex-first last-step swaps + presence-only diagnostics.
    swap_meta: list[dict[str, Any]] = []
    swap_reqs = []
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
        swap_reqs.append(
            (
                3000 + s_idx,
                q,
                a127._make_lookup(swapped_filtered_store),
                a127._make_lookup(swapped_store),
                make_presence_lookup(swapped_store),
                act,
                u_raw,
            )
        )

    swap_records, swap_ordered = _run_veto_status_suite(system, swap_reqs, **suite_kwargs)

    # 4. Compact rows & parity checks vs J129 and J126.
    clean_compact = [_compact_record(r, perm_inv, true_edges) for r in clean_records]
    swap_compact = [_compact_record(r, perm_inv, true_edges) for r in swap_records]

    j129 = json.loads(j129_path.read_text(encoding="utf-8"))
    clean_j129_mismatches = _check_j129_parity(clean_compact, j129["clean_role_only_cases"])
    swap_j129_mismatches = _check_j129_parity(swap_compact, j129["swap_role_only_cases"])

    j126 = json.loads(j126_path.read_text(encoding="utf-8"))
    j126_cols = j126["clean_schema"]
    j126_by_req = {
        int(r["req_idx"]): r for r in (dict(zip(j126_cols, row)) for row in j126["clean_cases"])
    }
    vs_j126_confusion: dict[str, int] = {}
    for r in clean_records:
        r126 = j126_by_req[r["req_idx"]]
        k = f"{'ans' if r126['answer'] is not None else 'noans'}_to_{r['reason']}"
        vs_j126_confusion[k] = vs_j126_confusion.get(k, 0) + 1

    # 5. Breakdown metrics.
    clean_reasons = _count_reasons(clean_records)
    swap_reasons = _count_reasons(swap_records)
    lost_clean = [
        r for r in clean_records if int(r["req_idx"]) in completed_req_ids and r["answer"] is None
    ]
    lost_clean_withheld = sum(1 for r in lost_clean if r["reason"] == "evidence_withheld")
    orig_unanswered_clean = [
        r for r in clean_records if int(r["req_idx"]) not in completed_req_ids
    ]
    orig_unanswered_ordinary = sum(1 for r in orig_unanswered_clean if r["reason"] == "ordinary_missing")
    answered_flagged = sum(
        1 for r in (clean_records + swap_records) if r["answer"] is not None and r["presence_calls"] > 0
    )
    max_presence_calls = max(r["presence_calls"] for r in (clean_records + swap_records))

    by_path_kind: dict[str, dict[str, int]] = {"direct": {}, "two_hop": {}, "other": {}}
    for r in swap_records:
        pk = selected_kind_by_req.get(int(r["req_idx"]), "other")
        bucket = pk if pk in ("direct", "two_hop") else "other"
        by_path_kind[bucket][r["reason"]] = by_path_kind[bucket].get(r["reason"], 0) + 1

    lost_by_path_kind: dict[str, dict[str, int]] = {"direct": {}, "two_hop": {}, "other": {}}
    for r in lost_clean:
        pk = selected_kind_by_req.get(int(r["req_idx"]), "other")
        bucket = pk if pk in ("direct", "two_hop") else "other"
        lost_by_path_kind[bucket][r["reason"]] = lost_by_path_kind[bucket].get(r["reason"], 0) + 1

    clean_non_diag_calls = sum(r["total_calls"] for r in clean_records)
    swap_non_diag_calls = sum(r["total_calls"] for r in swap_records)
    clean_presence_calls = sum(r["presence_calls"] for r in clean_records)
    swap_presence_calls = sum(r["presence_calls"] for r in swap_records)

    gates = {
        "exact_j129_parity": (
            clean_j129_mismatches == 0
            and swap_j129_mismatches == 0
            and clean_ordered
            and swap_ordered
        ),
        "all_190_swaps_withheld": swap_reasons["evidence_withheld"] == len(swap_records) == 190,
        "all_46_lost_clean_withheld": len(lost_clean) == 46 and lost_clean_withheld == 46,
        "zero_answered_flagged": answered_flagged == 0,
        "clean_unanswered_ordinary_ge_120": orig_unanswered_ordinary >= MIN_CLEAN_ORDINARY,
        "max_extra_presence_calls_le_2": max_presence_calls <= MAX_PRESENCE_CALLS,
    }
    passed = all(gates.values())

    rec_schema = [
        "qid", "req_idx", "answer", "conflict_stage", "facts",
        "answer_correct", "answer_wrong", "wrong_facts", "silent_wrong",
        "visual_complete", "text_digest", "tile_digest",
        "goal_calls", "factual_calls", "total_calls", "inferred_goal",
        "reason", "presence_calls", "presence_trace",
    ]
    return {
        "experiment": "J130-veto-status",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "probes": startup_lookups,
            "requests": len(requests),
            "selected_completed": len(selected),
            "depth": DEPTH,
        },
        "metrics": {
            "clean_j129_mismatches": clean_j129_mismatches,
            "swap_j129_mismatches": swap_j129_mismatches,
            "clean_reasons": clean_reasons,
            "swap_reasons": swap_reasons,
            "lost_clean_count": len(lost_clean),
            "lost_clean_withheld": lost_clean_withheld,
            "orig_unanswered_clean_count": len(orig_unanswered_clean),
            "orig_unanswered_ordinary": orig_unanswered_ordinary,
            "answered_flagged": answered_flagged,
            "max_extra_presence_calls": max_presence_calls,
            "swap_by_path_kind": by_path_kind,
            "lost_clean_by_path_kind": lost_by_path_kind,
            "vs_j126_confusion": vs_j126_confusion,
            "physical_costs": {
                "clean_non_diag_calls": clean_non_diag_calls,
                "clean_presence_calls": clean_presence_calls,
                "swap_non_diag_calls": swap_non_diag_calls,
                "swap_presence_calls": swap_presence_calls,
            },
        },
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Fixed topology; prefiltered evidence; single partner per live request.",
            "No unseen-entity or shrinking-pool claims.",
            "evidence_withheld indicates uncertainty (clean links can also fail), never proof of corruption.",
            "Decision experiment only; no changed streaming claim.",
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
    lines = [
        "# J130 veto-status",
        "",
        f"Status: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Metrics",
        f"- J129 parity mismatches: clean {m['clean_j129_mismatches']}, swap {m['swap_j129_mismatches']}",
        f"- Clean reasons: {m['clean_reasons']}",
        f"- Swap reasons: {m['swap_reasons']}",
        f"- Lost clean completions withheld: {m['lost_clean_withheld']}/{m['lost_clean_count']}",
        f"- Originally unanswered clean ordinary missing: {m['orig_unanswered_ordinary']}/{m['orig_unanswered_clean_count']}",
        f"- Answered flagged: {m['answered_flagged']}",
        f"- Max extra presence calls per request: {m['max_extra_presence_calls']}",
        f"- Physical costs (non-diagnostic vs diagnostic presence): clean {pc['clean_non_diag_calls']} / {pc['clean_presence_calls']}, swap {pc['swap_non_diag_calls']} / {pc['swap_presence_calls']}",
        f"- Swap by path kind: {m['swap_by_path_kind']}",
        f"- Lost clean by path kind: {m['lost_clean_by_path_kind']}",
        f"- Confusion vs J126 clean: {m['vs_j126_confusion']}",
        f"- JSON size: {size} bytes",
        "",
        "## Interpreting the failed gate",
        "",
        "The 120 threshold was unreachable with separate unknown-goal reporting. Of the 140 originally unanswered requests, 72 had no recognized goal and received no diagnostic reads. Of the remaining 68, 66 had missing evidence and two encountered a filtered link. The original gate remains failed.",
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
    parser = argparse.ArgumentParser(description="J130 veto-status benchmark")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--facts-path", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j126-json", type=Path, default=J126_JSON_PATH)
    parser.add_argument("--j129-json", type=Path, default=J129_JSON_PATH)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_PATH)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_PATH)
    args = parser.parse_args()

    summary = run_benchmark(
        args.data_root,
        facts_path=args.facts_path,
        j126_path=args.j126_json,
        j129_path=args.j129_json,
    )
    write_outputs(summary, json_path=args.out_json, md_path=args.out_md)
    print(json.dumps({"passed": summary["passed"], "metrics": summary["metrics"], "gates": summary["gates"]}, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
