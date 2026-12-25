"""Recover unknown-goal requests with one verified retry via J131 (J132).

Loads J91 once (seeds 23/25/31, shuffle 96, 240 probes), recomputes J100
anonymous 83 links and J129 separate goal vs J102 filtered factual lookup,
and runs the same 330 clean J107 external requests cold per case.

Policy (per request):
- First attempt via unchanged J131 (``ds.run_dual_stream_request`` with
  ``r131.TombstoneLookup`` and ``v130.diagnose_missing_evidence``).
- Only when first attempt returns ``reason == "unknown_goal"``:
  - In witness arms, probe filtered source actions in ascending opaque ID
    via ``cr.InverseCheckedLookup`` (J111 inverse verification) until the
    first verified hit or exhaustion.
  - On no witness hit: suppress the callback, emit one abstention
    (``evidence_withheld`` if any observed source veto bit was True, else
    ``ordinary_missing``) and one missing tile.
  - On witness hit (or in ``ask_all_unknown`` control): emit the
    ``unknown_goal`` request and matching missing tile BEFORE calling the
    zero-argument ``clarify()`` callback.
  - If ``clarify()`` returns a non-``None`` exemplar, retry once through
    unchanged J131 with a distinct stream ID (``stream_id + 1000``). If the
    retry also produces ``unknown_goal``, emit ``ordinary_missing`` so no
    second question is asked.
- All 258 non-unknown J131 responses are preserved verbatim.

Arms:
- ``witness_retry``: witness-gated retry with J108 +2 cyclic responder.
- ``ask_all_unknown``: control asking on all 72 unknown goals (no witness).
- ``no_reply``: witness-gated with callback returning ``None``.
- ``empty_store``: both goal and factual stores empty, witness-gated.

Trusted J31 ``perm``, atlas, and saved J131/J129 outputs are used only for
benchmark query construction, simulated responder fixture, and post-hoc
scoring/comparison.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.verified_retry \\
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
from experiments import goal_clarification as gc
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import middle_stream as ms
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import reason_stream as r131
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import veto_status as v130
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/verified-retry.json"
OUT_MD_PATH = ROOT / "notes/results/verified-retry.md"
J131_JSON_PATH = r131.OUT_JSON_PATH
J129_JSON_PATH = r131.J129_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

RETRY_STREAM_OFFSET = 1000
J131_CLEAN_ANSWERED = 144
J131_CLEAN_UNKNOWN = 72
J131_NON_UNKNOWN = 258
MIN_ADDITIONAL_CORRECT = 20
MAX_CALLBACKS = 55


def run_verified_retry_request(
    system: le.LiveSystem,
    q: dict[str, Any],
    *,
    stream_id: int,
    retry_stream_id: int,
    tombstone_table: dict[tuple[int, str], tuple[str | None, bool]],
    goal_lookup_raw: Callable[[int, str], str | None],
    clarify: Callable[[], str | None],
    use_witness: bool,
    inverse_map: dict[int, int],
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    suffix_index: dict[int, dict[str, Any]],
    basis: np.ndarray,
    n_actions: int,
    mid_guard: Any,
    ans_guard: Any,
    missing_code: np.ndarray,
    stream: Any,
    on_question: Callable[[expr.TextSegment, expr.RenderedTile], None] | None = None,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    depth: int = DEPTH,
) -> dict[str, Any]:
    """Run one cold request with J131 first attempt, optional witness probe, and at most one retry."""
    fact_lookup = r131.TombstoneLookup(tombstone_table)
    goal_lookup = r131._SpyLookup(goal_lookup_raw)
    buf1 = r131._BufferingStream()

    ans1, segs1, _cache1, checker1, inf_src1, inf_goal1, info1 = ds.run_dual_stream_request(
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
        stream=buf1,
        middle_guard=mid_guard,
        answer_guard=ans_guard,
    )

    source_trace1 = list(info1.get("source_trace") or [])
    followup_trace1 = list(checker1.trace[len(source_trace1):])
    diag1 = v130.diagnose_missing_evidence(
        source_name=q["source"],
        answer=ans1,
        conflict_stage=info1["conflict_stage"],
        inferred_goal=inf_goal1,
        inferred_source=inf_src1,
        source_trace=source_trace1,
        followup_trace=followup_trace1,
        base_plans_by_goal=base_plans_by_goal,
        presence_fn=fact_lookup.was_withheld,
    )
    reason1 = str(diag1["reason"])

    emitted_segs: list[expr.TextSegment] = []
    witness_probed = False
    witness_hit = False
    witness_action: int | None = None
    witness_trace: list[list[Any]] = []
    witness_base_calls = 0
    witness_verify_calls = 0

    callback_asked = False
    callback_exemplar: str | None = None
    retried = False
    retry_reason: str | None = None
    final_ans = ans1
    final_reason = reason1
    final_conflict_stage = info1["conflict_stage"]
    final_inferred_goal = inf_goal1
    final_inferred_source = inf_src1

    if reason1 != "unknown_goal":
        r131.emit_decision(stream_id, reason1, segs1, buf1, missing_code, stream, emitted_segs.append)
    else:
        should_ask = True
        if use_witness:
            witness_probed = True
            w_checker = cr.InverseCheckedLookup(fact_lookup, inverse_map)
            for act in range(n_actions):
                res = w_checker(act, q["source"])
                if res is not None:
                    witness_hit = True
                    witness_action = act
                    break
            witness_trace = w_checker.trace
            witness_base_calls = int(w_checker.base_calls)
            witness_verify_calls = int(w_checker.verify_calls)
            should_ask = witness_hit

        if not should_ask:
            any_withheld = any(
                fact_lookup.was_withheld(int(tr[0]), str(tr[1])) for tr in witness_trace
            )
            final_reason = "evidence_withheld" if any_withheld else "ordinary_missing"
            r131.emit_decision(
                stream_id, final_reason, [], r131._BufferingStream(), missing_code, stream, emitted_segs.append
            )
        else:
            # Show the request and its matching tile BEFORE accepting reply.
            r131.emit_decision(
                stream_id, "unknown_goal", [], r131._BufferingStream(), missing_code, stream, emitted_segs.append
            )
            tile = stream.drain()[-1]
            if (tile.query_id, tile.segment_index) != (stream_id, 0):
                raise RuntimeError("Question tile out of order")
            if on_question is not None:
                on_question(emitted_segs[-1], tile)
            callback_asked = True
            callback_exemplar = clarify()
            if callback_exemplar is not None:
                retried = True
                buf2 = r131._BufferingStream()
                ans2, segs2, _cache2, checker2, inf_src2, inf_goal2, info2 = ds.run_dual_stream_request(
                    system,
                    q["source"],
                    callback_exemplar,
                    query_id=retry_stream_id,
                    base_lookup=fact_lookup,
                    goal_base_lookup=goal_lookup,
                    inverse_map=inverse_map,
                    base_plans_by_goal=base_plans_by_goal,
                    action_candidates=action_candidates,
                    suffix_index=suffix_index,
                    basis=basis,
                    n_actions=n_actions,
                    depth=depth,
                    stream=buf2,
                    middle_guard=mid_guard,
                    answer_guard=ans_guard,
                )
                source_trace2 = list(info2.get("source_trace") or [])
                followup_trace2 = list(checker2.trace[len(source_trace2):])
                diag2 = v130.diagnose_missing_evidence(
                    source_name=q["source"],
                    answer=ans2,
                    conflict_stage=info2["conflict_stage"],
                    inferred_goal=inf_goal2,
                    inferred_source=inf_src2,
                    source_trace=source_trace2,
                    followup_trace=followup_trace2,
                    base_plans_by_goal=base_plans_by_goal,
                    presence_fn=fact_lookup.was_withheld,
                )
                retry_reason = str(diag2["reason"])
                # Never ask a second question if the retry also yields unknown_goal.
                emitted_retry_reason = (
                    "ordinary_missing" if retry_reason == "unknown_goal" else retry_reason
                )
                r131.emit_decision(
                    retry_stream_id,
                    emitted_retry_reason,
                    segs2,
                    buf2,
                    missing_code,
                    stream,
                    emitted_segs.append,
                )
                final_ans = ans2
                final_reason = emitted_retry_reason
                final_conflict_stage = info2["conflict_stage"]
                final_inferred_goal = inf_goal2
                final_inferred_source = inf_src2

    facts, bad_intermediate = bm._audit_segments(emitted_segs, perm_inv, true_edges)
    seg_ids = [(s.query_id, s.segment_index) for s in emitted_segs]
    seg_texts = [s.text for s in emitted_segs]

    return {
        "stream_id": stream_id,
        "retry_stream_id": retry_stream_id if retried else None,
        "qid": int(q["qid"]),
        "req_idx": int(q["req_idx"]),
        "pair": [int(q["pair"][0]), int(q["pair"][1])],
        "source": q["source"],
        "exemplar": q["exemplar"],
        "expected": q["expected"],
        "initial_reason": reason1,
        "final_reason": final_reason,
        "retry_reason": retry_reason,
        "conflict_stage": final_conflict_stage,
        "inferred_source": final_inferred_source,
        "inferred_goal": final_inferred_goal,
        "answer": final_ans,
        "facts": facts,
        "bad_intermediate": bad_intermediate,
        "witness_probed": witness_probed,
        "witness_hit": witness_hit,
        "witness_action": witness_action,
        "witness_base_calls": witness_base_calls,
        "witness_verify_calls": witness_verify_calls,
        "witness_calls": witness_base_calls + witness_verify_calls,
        "witness_trace": witness_trace,
        "callback_asked": callback_asked,
        "callback_exemplar": callback_exemplar,
        "retried": retried,
        "segment_count": len(emitted_segs),
        "seg_ids": seg_ids,
        "seg_texts": seg_texts,
        "text_digest": cr._digest_list(seg_texts),
        "spy_goal_calls": int(goal_lookup.spy_calls),
        "spy_factual_calls": int(fact_lookup.spy_calls),
        "spy_total_calls": int(goal_lookup.spy_calls) + int(fact_lookup.spy_calls),
    }


def _run_arm(
    system: le.LiveSystem,
    requests: list[dict[str, Any]],
    *,
    tombstone_table: dict[tuple[int, str], tuple[str | None, bool]],
    goal_lookup_raw: Callable[[int, str], str | None],
    responder_map: dict[int, str] | None,
    use_witness: bool,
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
    mid_guard = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, n_actions)
    ans_guard = a126.make_answer_guard(base_plans_by_goal, inverse_map, action_candidates, n_actions)
    missing_code = np.asarray(system.navigator.codes[system.missing_state], dtype=np.float32)
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=True)
    records: list[dict[str, Any]] = []
    try:
        for i, q in enumerate(requests):
            qid = int(q["qid"])

            def _clarify(_qid: int = qid) -> str | None:
                if responder_map is None:
                    return None
                return responder_map.get(_qid)

            rec = run_verified_retry_request(
                system,
                q,
                stream_id=1000 + i,
                retry_stream_id=1000 + RETRY_STREAM_OFFSET + i,
                tombstone_table=tombstone_table,
                goal_lookup_raw=goal_lookup_raw,
                clarify=_clarify,
                use_witness=use_witness,
                inverse_map=inverse_map,
                base_plans_by_goal=base_plans_by_goal,
                action_candidates=action_candidates,
                suffix_index=suffix_index,
                basis=basis,
                n_actions=n_actions,
                mid_guard=mid_guard,
                ans_guard=ans_guard,
                missing_code=missing_code,
                stream=stream,
                perm_inv=perm_inv,
                true_edges=true_edges,
                depth=depth,
            )
            records.append(rec)
        tiles = stream.close()
        tile_digests = {(t.query_id, t.segment_index): t.digest for t in tiles}
        expected_ids = [k for rec in records for k in rec["seg_ids"]]
        got_ids = [(t.query_id, t.segment_index) for t in tiles]
        ordered = got_ids == expected_ids
    except Exception:
        stream.close()
        raise

    offset = 0
    for rec in records:
        ids = rec["seg_ids"]
        rec["rendered_ids"] = got_ids[offset:offset + len(ids)]
        offset += len(ids)
        rec["tile_digests"] = [tile_digests.get(k) for k in ids]
        rec["visual_complete"] = (
            len(rec["tile_digests"]) == rec["segment_count"]
            and all(d is not None for d in rec["tile_digests"])
        )
        rec["tile_digest"] = cr._digest_list([d for d in rec["tile_digests"] if d is not None])
    return records, ordered


def _summarize_arm(
    records: list[dict[str, Any]],
    ordered: bool,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
) -> dict[str, Any]:
    answered = 0
    correct = 0
    wrong_answers = 0
    wrong_facts = 0
    bad_intermediate = 0
    direct_recovered = 0
    two_hop_recovered = 0
    callbacks_asked = 0
    witness_probed = 0
    witness_hits = 0
    witness_calls = 0
    retried = 0
    transitions: dict[str, int] = {}

    for rec in records:
        c = a127.classify_record(rec, perm_inv, true_edges)
        if rec["answer"] is not None:
            answered += 1
        if c["answer_correct"]:
            correct += 1
            if rec["retried"]:
                if tuple(rec["pair"]) in bm.TWO_HOP:
                    two_hop_recovered += 1
                else:
                    direct_recovered += 1
        if c["answer_wrong"]:
            wrong_answers += 1
        wrong_facts += int(c["wrong_facts"])
        bad_intermediate += int(rec["bad_intermediate"])
        if rec["callback_asked"]:
            callbacks_asked += 1
        if rec["witness_probed"]:
            witness_probed += 1
        if rec["witness_hit"]:
            witness_hits += 1
        witness_calls += int(rec["witness_calls"])
        if rec["retried"]:
            retried += 1
        key = f"{rec['initial_reason']}->{rec['final_reason']}"
        transitions[key] = transitions.get(key, 0) + 1

    recovered_total = direct_recovered + two_hop_recovered
    return {
        "count": len(records),
        "answered": answered,
        "correct": correct,
        "wrong_answers": wrong_answers,
        "wrong_facts": wrong_facts,
        "bad_intermediate": bad_intermediate,
        "additional_correct_vs_j131": correct - J131_CLEAN_ANSWERED,
        "direct_recovered": direct_recovered,
        "two_hop_recovered": two_hop_recovered,
        "recovered_total": recovered_total,
        "witness_probed": witness_probed,
        "witness_hits": witness_hits,
        "witness_calls": witness_calls,
        "callbacks_asked": callbacks_asked,
        "callback_yield": round(recovered_total / callbacks_asked, 4) if callbacks_asked else 0.0,
        "retried": retried,
        "spy_goal_calls": sum(r["spy_goal_calls"] for r in records),
        "spy_factual_calls": sum(r["spy_factual_calls"] for r in records),
        "spy_total_calls": sum(r["spy_total_calls"] for r in records),
        "visual_complete_count": sum(1 for r in records if r["visual_complete"]),
        "ordered_visuals": ordered,
        "reason_transitions": dict(sorted(transitions.items())),
    }


def _compact_record(
    rec: dict[str, Any],
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
) -> list[Any]:
    c = a127.classify_record(rec, perm_inv, true_edges)
    return [
        rec["qid"],
        rec["req_idx"],
        rec["pair"],
        rec["initial_reason"],
        rec["final_reason"],
        rec["retry_reason"],
        rec["answer"],
        rec["facts"],
        c["answer_correct"],
        c["answer_wrong"],
        c["wrong_facts"],
        rec["witness_probed"],
        rec["witness_hit"],
        rec["witness_action"],
        rec["witness_calls"],
        rec["witness_trace"],
        rec["callback_asked"],
        rec["retried"],
        rec["segment_count"],
        rec["visual_complete"],
        rec["text_digest"],
        rec["tile_digest"],
        rec["spy_goal_calls"],
        rec["spy_factual_calls"],
        rec["spy_total_calls"],
        rec["callback_exemplar"],
        rec["tile_digests"], rec["rendered_ids"],
    ]


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j131_path: Path = J131_JSON_PATH,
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

    action_candidates, _ = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _ = li.select_latent_inverses(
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
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    perm_idx = np.random.default_rng(SHUFFLE_SEED).permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )
    clean_store, _spellings, _compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )

    clean_filtered_store, _accepted_ids, clean_filter_stats = a127.filter_store_j102(
        clean_store, inverse_map, forward_actions, by_key, collisions
    )
    clean_table, clean_tombstone_stats = r131.build_tombstone_table(
        clean_store, clean_filtered_store
    )
    empty_table: dict[tuple[int, str], tuple[str | None, bool]] = {}

    suffix_index, _ = so.build_local_suffix_index(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)

    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, requests, training = bg.build_unfamiliar_goal_queries(atlas_facts)
    second_map = gc.build_second_exemplar_map(atlas_facts, requests)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))
    for ri, q in enumerate(requests):
        q["req_idx"] = ri

    common_kwargs = dict(
        inverse_map=inverse_map,
        base_plans_by_goal=base_plans_by_goal,
        action_candidates=action_candidates,
        suffix_index=suffix_index,
        basis=basis,
        n_actions=n_actions,
        perm_inv=perm_inv,
        true_edges=true_edges,
        depth=DEPTH,
    )

    clean_goal_lookup = a127._make_lookup(clean_store)
    empty_goal_lookup = a127._make_lookup({})

    witness_recs, witness_ordered = _run_arm(
        system,
        requests,
        tombstone_table=clean_table,
        goal_lookup_raw=clean_goal_lookup,
        responder_map=second_map,
        use_witness=True,
        **common_kwargs,
    )
    ask_all_recs, ask_all_ordered = _run_arm(
        system,
        requests,
        tombstone_table=clean_table,
        goal_lookup_raw=clean_goal_lookup,
        responder_map=second_map,
        use_witness=False,
        **common_kwargs,
    )
    no_reply_recs, no_reply_ordered = _run_arm(
        system,
        requests,
        tombstone_table=clean_table,
        goal_lookup_raw=clean_goal_lookup,
        responder_map=None,
        use_witness=True,
        **common_kwargs,
    )
    empty_recs, empty_ordered = _run_arm(
        system,
        requests,
        tombstone_table=empty_table,
        goal_lookup_raw=empty_goal_lookup,
        responder_map=second_map,
        use_witness=True,
        **common_kwargs,
    )

    summaries = {
        "witness_retry": _summarize_arm(witness_recs, witness_ordered, perm_inv, true_edges),
        "ask_all_unknown": _summarize_arm(ask_all_recs, ask_all_ordered, perm_inv, true_edges),
        "no_reply": _summarize_arm(no_reply_recs, no_reply_ordered, perm_inv, true_edges),
        "empty_store": _summarize_arm(empty_recs, empty_ordered, perm_inv, true_edges),
    }

    # Post-hoc comparison against saved J131 (and J129 loaded only for record parity check).
    j131 = json.loads(j131_path.read_text(encoding="utf-8"))
    j131_clean = j131["clean_cases"]
    non_unknown_mismatches = 0
    non_unknown_checked = 0
    callback_on_non_unknown = 0
    for rec, r131_row in zip(witness_recs, j131_clean, strict=True):
        # J131 row: qid(0), req_idx(1), answer(2), ..., text_digest(10), tile_digest(11), ..., reason(16)
        j131_reason = r131_row[16]
        if j131_reason != "unknown_goal":
            non_unknown_checked += 1
            if (
                rec["answer"] != r131_row[2]
                or rec["text_digest"] != r131_row[10]
                or rec["tile_digest"] != r131_row[11]
                or rec["final_reason"] != j131_reason
            ):
                non_unknown_mismatches += 1
            if rec["callback_asked"]:
                callback_on_non_unknown += 1

    answer_mismatches_vs_ask_all = sum(
        1 for w, a in zip(witness_recs, ask_all_recs, strict=True) if w["answer"] != a["answer"]
    )

    wr = summaries["witness_retry"]
    nr = summaries["no_reply"]
    em = summaries["empty_store"]

    gates = {
        "exact_answers_vs_ask_all_control": answer_mismatches_vs_ask_all == 0,
        "at_least_20_additional_correct_vs_j131": (
            wr["additional_correct_vs_j131"] >= MIN_ADDITIONAL_CORRECT
        ),
        "callbacks_le_55": wr["callbacks_asked"] <= MAX_CALLBACKS,
        "zero_wrong_answers_or_facts": (
            all(s["wrong_answers"] == 0 and s["wrong_facts"] == 0 for s in summaries.values())
        ),
        "no_extra_answers_on_no_reply": nr["answered"] == J131_CLEAN_ANSWERED,
        "no_empty_store_callbacks": em["callbacks_asked"] == 0 and em["answered"] == 0,
        "complete_ordered_visuals": (
            all(s["ordered_visuals"] and s["visual_complete_count"] == s["count"] for s in summaries.values())
        ),
        "unchanged_258_non_unknown_j131": (
            non_unknown_checked == J131_NON_UNKNOWN
            and non_unknown_mismatches == 0
            and callback_on_non_unknown == 0
        ),
    }
    passed = all(gates.values())

    rec_schema = [
        "qid", "req_idx", "pair", "initial_reason", "final_reason", "retry_reason",
        "answer", "facts", "answer_correct", "answer_wrong", "wrong_facts",
        "witness_probed", "witness_hit", "witness_action", "witness_calls",
        "witness_trace", "callback_asked", "retried", "segment_count",
        "visual_complete", "text_digest", "tile_digest",
        "spy_goal_calls", "spy_factual_calls", "spy_total_calls", "callback_exemplar", "tile_digests", "rendered_ids",
    ]
    return {
        "experiment": "J132-verified-retry",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "probes": startup_lookups,
            "requests": len(requests),
            "depth": DEPTH,
            "retry_stream_offset": RETRY_STREAM_OFFSET,
        },
        "metrics": {
            "summaries": summaries,
            "answer_mismatches_vs_ask_all": answer_mismatches_vs_ask_all,
            "non_unknown_checked": non_unknown_checked,
            "non_unknown_mismatches_vs_j131": non_unknown_mismatches,
            "callback_on_non_unknown": callback_on_non_unknown,
            "compilation_and_tombstone_cost": {
                "clean_filter": clean_filter_stats,
                "clean_tombstones": clean_tombstone_stats,
            },
        },
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Fixed topology and prefiltered J102 factual evidence.",
            "Cooperative +2 cyclic exemplar responder fixture only; no adversarial reply claims.",
            "No generalization or unseen-entity claims.",
            "Buffering holds back partial outputs until decision; no latency claim.",
        ],
        "record_schema": rec_schema,
        "witness_retry_cases": [_compact_record(r, perm_inv, true_edges) for r in witness_recs],
        "ask_all_unknown_cases": [_compact_record(r, perm_inv, true_edges) for r in ask_all_recs],
        "no_reply_cases": [_compact_record(r, perm_inv, true_edges) for r in no_reply_recs],
        "empty_store_cases": [_compact_record(r, perm_inv, true_edges) for r in empty_recs],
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
    s = m["summaries"]
    wr = s["witness_retry"]
    aa = s["ask_all_unknown"]
    nr = s["no_reply"]
    em = s["empty_store"]
    lines = [
        "# J132 verified-retry",
        "",
        f"Status: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Metrics",
        f"- Witness retry: correct {wr['correct']}/330 (+{wr['additional_correct_vs_j131']} vs J131 144), direct recovered {wr['direct_recovered']}, two-hop recovered {wr['two_hop_recovered']}, callbacks {wr['callbacks_asked']} (yield {wr['callback_yield']}), witness calls {wr['witness_calls']}, total spy calls {wr['spy_total_calls']} (goal {wr['spy_goal_calls']}, factual {wr['spy_factual_calls']})",
        f"- Ask-all-unknown control: correct {aa['correct']}/330, callbacks {aa['callbacks_asked']}, total spy calls {aa['spy_total_calls']} (answer mismatches vs witness retry: {m['answer_mismatches_vs_ask_all']})",
        f"- No-reply control: correct {nr['correct']}/330, callbacks {nr['callbacks_asked']}, total spy calls {nr['spy_total_calls']}",
        f"- Empty-store control: correct {em['correct']}/330, callbacks {em['callbacks_asked']}, total spy calls {em['spy_total_calls']}",
        f"- Non-unknown J131 parity: {m['non_unknown_checked']}/258 checked, {m['non_unknown_mismatches_vs_j131']} mismatches, {m['callback_on_non_unknown']} callbacks on non-unknown",
        f"- Reason transitions (witness retry): {wr['reason_transitions']}",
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
    parser = argparse.ArgumentParser(description="J132 verified-retry benchmark")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--facts-path", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j131-json", type=Path, default=J131_JSON_PATH)
    parser.add_argument("--j129-json", type=Path, default=J129_JSON_PATH)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_PATH)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_PATH)
    args = parser.parse_args()

    summary = run_benchmark(
        args.data_root,
        facts_path=args.facts_path,
        j131_path=args.j131_json,
        j129_path=args.j129_json,
    )
    write_outputs(summary, json_path=args.out_json, md_path=args.out_md)
    print(json.dumps({"passed": summary["passed"], "gates": summary["gates"], "witness_retry": summary["metrics"]["summaries"]["witness_retry"]}, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
