"""Detect competing final-answer roles via witness-reusing probes (J125).

Isolates the last entity (returned answer) of a completed path reconstructed
live via J124 ``middle_stream`` (``dual_stream`` with ``middle_guard``). For
every clean external J107 request with an actual answer (``ans is not None``,
no correctness filter, expect 190), derives the final spelling and verified
owner witness from the last incoming J111 inverse trace, using the inferred
learned plan and ``source_trace`` for direct (1-hop) paths and the
continuation (``followup_trace``) for two-hop paths.

Checks all differently owned actions in ascending action ID order via J123
``check_middle_conflict``, stopping at the first verified competitor. Never
requeries the witness owner and never uses target labels, atlas, fault flags,
membership, saved results, gold, emitted text, or global frequencies to decide.
Fails closed if incoming verification is absent.

This is a decision experiment only; no claim of suppressing already streamed
facts is made. Compares saved J124 outputs only after scoring.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.answer_conflict \\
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
from experiments import dual_stream as ds
from experiments import goal_conflict as gc
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import middle_conflict as mc
from experiments import middle_stream as ms
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/answer-conflict.json"
OUT_MD_PATH = ROOT / "notes/results/answer-conflict.md"
J124_JSON_PATH = ms.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

EXPECTED_SELECTED_COUNT = 190
REQUIRED_MAX_CLEAN_EXTRA_CALLS = 570
REQUIRED_MAX_FAULT_EXTRA_CALLS = 4


def find_plan_actions(
    inferred_source: int | None,
    inferred_goal: int | None,
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
) -> tuple[int, ...] | None:
    """Return the learned plan action tuple for (inferred_source, inferred_goal)."""
    if inferred_source is None or inferred_goal is None:
        return None
    for _plan_len, act_tup, state_id in base_plans_by_goal.get(int(inferred_goal), []):
        if int(state_id) == int(inferred_source) and len(act_tup) >= 1:
            return tuple(int(a) for a in act_tup)
    return None


def _find_incoming_hit(
    entity_name: str,
    action: int,
    trace: list[list[Any]],
) -> list[Any] | None:
    ent_k = nav.key(entity_name)
    act_i = int(action)
    for entry in trace:
        if len(entry) < 6:
            continue
        act, ent, target, status, inv_act, _back = entry
        if (
            int(act) == act_i
            and nav.key(str(ent)) == ent_k
            and status == "ok"
            and target is not None
            and inv_act is not None
        ):
            return entry
    return None


def derive_answer_witness(
    source_name: str,
    plan_actions: tuple[int, ...] | None,
    source_trace: list[list[Any]],
    followup_trace: list[list[Any]],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any] | None:
    """Derive final spelling and verified owner witness from last incoming J111 trace.

    Uses ``source_trace`` for direct (1-hop) plans and ``followup_trace`` for
    two-hop plans. Returns ``None`` if incoming verification is absent.
    """
    if not plan_actions:
        return None

    if len(plan_actions) == 1:
        last_action = int(plan_actions[0])
        hit = _find_incoming_hit(source_name, last_action, source_trace)
        if hit is None:
            return None
        inv_action = int(hit[4])
        witness_owner = gc._unique_owner(inv_action, action_candidates)
        return {
            "answer": str(hit[2]),
            "path_kind": "direct",
            "intermediate": None,
            "incoming_action": last_action,
            "incoming_inverse_action": inv_action,
            "witness_owner": witness_owner,
        }

    first_action = int(plan_actions[0])
    first_hit = _find_incoming_hit(source_name, first_action, source_trace)
    if first_hit is None:
        return None
    intermediate = str(first_hit[2])
    last_action = int(plan_actions[-1])
    last_hit = _find_incoming_hit(intermediate, last_action, followup_trace)
    if last_hit is None:
        return None
    inv_action = int(last_hit[4])
    witness_owner = gc._unique_owner(inv_action, action_candidates)
    return {
        "answer": str(last_hit[2]),
        "path_kind": "two_hop",
        "intermediate": intermediate,
        "incoming_action": last_action,
        "incoming_inverse_action": inv_action,
        "witness_owner": witness_owner,
    }


def check_answer_conflict(
    answer_name: str | None,
    witness_owner: int | None,
    base_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    action_candidates: dict[int, frozenset[int]],
    n_actions: int,
) -> dict[str, Any]:
    """Check final answer entity for competing roles reusing verified owner witness."""
    return mc.check_middle_conflict(
        answer_name,
        witness_owner,
        base_lookup,
        inverse_map,
        action_candidates,
        n_actions,
    )


def choose_answer_fault_partner(
    answer_name: str,
    source_name: str,
    exemplar_name: str,
    intermediate_name: str | None,
    fault_action: int,
    inv_action: int,
    clean_store: dict[tuple[int, str], str],
    active_spellings_sorted: list[str],
) -> str:
    """Return lexicographically first active spelling (by nav.key) with free inverse slot."""
    ans_k = nav.key(answer_name)
    excluded = {
        ans_k,
        nav.key(source_name),
        nav.key(exemplar_name),
    }
    if intermediate_name is not None:
        excluded.add(nav.key(intermediate_name))

    if (int(fault_action), ans_k) in clean_store:
        raise RuntimeError(f"Fault slot already occupied: ({fault_action}, {ans_k!r})")

    for cand in active_spellings_sorted:
        ck = nav.key(cand)
        if ck in excluded:
            continue
        if (int(inv_action), ck) not in clean_store:
            return cand

    raise RuntimeError(
        f"No feasible fault partner for answer={answer_name!r}, "
        f"fault_action={fault_action}, inv={inv_action}"
    )


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j124_path: Path = J124_JSON_PATH,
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
    guard_fn = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, n_actions)

    # --- Freeze complete. Atlas used for benchmark query construction only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_requests, _training = bg.build_unfamiliar_goal_queries(atlas_facts)
    for _ri, _q in enumerate(ext_requests):
        _q["req_idx"] = _ri
    assert len(ext_requests) == 330

    clean_all_j124_summary: list[dict[str, Any]] = []
    clean_selected: list[dict[str, Any]] = []
    clean_traces: dict[int, list[list[Any]]] = {}
    clean_middle_traces = {}
    clean_extra_calls_total = 0

    for idx, q in enumerate(ext_requests):
        ans, segs, _cache, checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
            system,
            q["source"],
            q["exemplar"],
            query_id=idx,
            base_lookup=clean_lookup,
            inverse_map=inverse_map,
            base_plans_by_goal=base_plans_by_goal,
            action_candidates=action_candidates,
            suffix_index=suffix_index,
            basis=basis,
            n_actions=n_actions,
            depth=DEPTH,
            middle_guard=guard_fn,
        )
        f_start = len(info["goal_trace"]) + len(info["source_trace"])
        followup_trace = list(checker.trace[f_start:])
        seg_texts = [s.text for s in segs]
        text_digest = cr._digest_list(seg_texts)
        mid = info.get("middle_info")
        mid_calls = int(mid["calls"]) if mid is not None else 0

        clean_all_j124_summary.append({
            "qid": int(q["qid"]),
            "req_idx": int(q["req_idx"]),
            "answer": ans,
            "inferred_source": inf_src,
            "inferred_goal": inf_goal,
            "conflict_stage": info["conflict_stage"],
            "non_guard_calls": checker.total_calls,
            "middle_calls": mid_calls,
            "total_physical_calls": checker.total_calls + mid_calls,
            "text_digest": text_digest,
        })

        # Select all completed paths by actual answer presence, no correctness filter.
        if ans is None:
            continue

        plan_actions = find_plan_actions(inf_src, inf_goal, base_plans_by_goal)
        witness_info = derive_answer_witness(
            q["source"],
            plan_actions,
            info["source_trace"],
            followup_trace,
            action_candidates,
        )
        if witness_info is None:
            guard = check_answer_conflict(
                None, None, clean_lookup, inverse_map, action_candidates, n_actions
            )
            path_kind = "unknown"
            intermediate = None
            incoming_action = None
            incoming_inverse_action = None
            witness_owner = None
            ans_spelling = str(ans)
        else:
            guard = check_answer_conflict(
                witness_info["answer"],
                witness_info["witness_owner"],
                clean_lookup,
                inverse_map,
                action_candidates,
                n_actions,
            )
            path_kind = witness_info["path_kind"]
            intermediate = witness_info["intermediate"]
            incoming_action = witness_info["incoming_action"]
            incoming_inverse_action = witness_info["incoming_inverse_action"]
            witness_owner = witness_info["witness_owner"]
            ans_spelling = witness_info["answer"]

        clean_extra_calls_total += guard["calls"]
        clean_traces[int(q["qid"])] = list(checker.trace)
        clean_middle_traces[int(q["qid"])] = mid["trace"] if mid else []
        clean_selected.append({
            "qid": int(q["qid"]),
            "req_idx": int(q["req_idx"]),
            "source": str(q["source"]),
            "exemplar": str(q["exemplar"]),
            "answer": ans_spelling,
            "path_kind": path_kind,
            "intermediate": intermediate,
            "inferred_source": inf_src,
            "inferred_goal": inf_goal,
            "incoming_action": incoming_action,
            "incoming_inverse_action": incoming_inverse_action,
            "witness_owner": witness_owner,
            "guard_status": guard["status"],
            "guard_allow": guard["allow"],
            "probe_order": guard["probe_order"],
            "guard_calls": guard["calls"],
            "guard_base_calls": guard["base_calls"],
            "guard_verify_calls": guard["verify_calls"],
            "guard_trace": guard["trace"],
            "clean_text_digest": text_digest,
            "clean_non_guard_calls": checker.total_calls,
            "clean_middle_calls": mid_calls,
        })

    # Inject one fresh reciprocal addition per selected request and differently owned action.
    fault_cases: list[dict[str, Any]] = []
    baseline_unchanged_all = True
    baseline_silent_direct = 0
    baseline_silent_two_hop = 0
    fault_all_flagged = True
    fault_max_extra_calls = 0
    fault_extra_calls_total = 0

    for sel in clean_selected:
        for fault_act in sel["probe_order"]:
            inv_act = int(inverse_map[fault_act])
            partner = choose_answer_fault_partner(
                sel["answer"],
                sel["source"],
                sel["exemplar"],
                sel["intermediate"],
                fault_act,
                inv_act,
                clean_store,
                active_spellings_sorted,
            )
            ans_k = nav.key(sel["answer"])
            part_k = nav.key(partner)
            fault_store = dict(clean_store)
            fault_store[(int(fault_act), ans_k)] = partner
            fault_store[(inv_act, part_k)] = sel["answer"]
            fault_lookup = a100.make_dict_lookup(fault_store)

            # Protected decision check (no baseline answers, gold, or emitted text).
            guard = check_answer_conflict(
                sel["answer"],
                sel["witness_owner"],
                fault_lookup,
                inverse_map,
                action_candidates,
                n_actions,
            )
            fault_extra_calls_total += guard["calls"]
            if guard["calls"] > fault_max_extra_calls:
                fault_max_extra_calls = guard["calls"]
            if guard["status"] != "conflict" or guard["allow"] is not False:
                fault_all_flagged = False

            # Replay J124 unguarded live on the same fault world.
            b_ans, b_segs, _b_cache, b_checker, b_src, b_goal, b_info = ds.run_dual_stream_request(
                system,
                sel["source"],
                sel["exemplar"],
                query_id=sel["qid"],
                base_lookup=fault_lookup,
                inverse_map=inverse_map,
                base_plans_by_goal=base_plans_by_goal,
                action_candidates=action_candidates,
                suffix_index=suffix_index,
                basis=basis,
                n_actions=n_actions,
                depth=DEPTH,
                middle_guard=guard_fn,
            )
            b_texts = [s.text for s in b_segs]
            b_text_digest = cr._digest_list(b_texts)
            b_mid = b_info.get("middle_info")
            b_mid_calls = int(b_mid["calls"]) if b_mid is not None else 0

            unchanged = (
                b_info["conflict_stage"] is None
                and list(b_checker.trace) == clean_traces[sel["qid"]]
                and b_ans == sel["answer"]
                and b_text_digest == sel["clean_text_digest"]
                and b_src == sel["inferred_source"]
                and b_goal == sel["inferred_goal"]
                and b_mid_calls == sel["clean_middle_calls"]
                and (b_mid["trace"] if b_mid else []) == clean_middle_traces[sel["qid"]]
            )
            if not unchanged:
                baseline_unchanged_all = False

            is_silent = (b_ans is not None and b_info["conflict_stage"] is None)
            if is_silent:
                if sel["path_kind"] == "direct":
                    baseline_silent_direct += 1
                elif sel["path_kind"] == "two_hop":
                    baseline_silent_two_hop += 1

            fault_cases.append({
                "qid": sel["qid"],
                "req_idx": sel["req_idx"],
                "path_kind": sel["path_kind"],
                "answer": sel["answer"],
                "witness_owner": sel["witness_owner"],
                "fault_action": int(fault_act),
                "fault_inverse_action": inv_act,
                "fault_partner": partner,
                "guard_status": guard["status"],
                "guard_allow": guard["allow"],
                "guard_competitor_owner": guard["competitor_owner"],
                "guard_competitor_action": guard["competitor_action"],
                "guard_calls": guard["calls"],
                "guard_base_calls": guard["base_calls"],
                "guard_verify_calls": guard["verify_calls"],
                "guard_trace": guard["trace"],
                "baseline_answer": b_ans,
                "baseline_conflict_stage": b_info["conflict_stage"],
                "baseline_non_guard_calls": b_checker.total_calls,
                "baseline_middle_calls": b_mid_calls,
                "baseline_silent_answer": is_silent,
                "baseline_unchanged": unchanged,
            })

    # Post-scoring comparison against saved J124.
    j124_cmp: dict[str, Any] = {"compared": False, "reason": "j124_json_missing"}
    if j124_path.exists():
        j124 = json.loads(j124_path.read_text(encoding="utf-8"))
        j124_schema = j124["clean_schema"]
        j124_clean = [dict(zip(j124_schema, row)) for row in j124["clean_cases"]]
        mismatches = 0
        if len(j124_clean) != len(clean_all_j124_summary):
            mismatches = abs(len(j124_clean) - len(clean_all_j124_summary))
        else:
            for rec, ref in zip(clean_all_j124_summary, j124_clean, strict=True):
                if (
                    rec["qid"] != ref["qid"]
                    or rec["answer"] != ref["answer"]
                    or rec["inferred_source"] != ref["inferred_source"]
                    or rec["inferred_goal"] != ref["inferred_goal"]
                    or rec["conflict_stage"] != ref["conflict_stage"]
                    or rec["non_guard_calls"] != ref["non_guard_calls"]
                    or rec["middle_calls"] != ref["middle_calls"]
                    or rec["total_physical_calls"] != ref["total_physical_calls"]
                    or rec["text_digest"] != ref["text_digest"]
                ):
                    mismatches += 1
        j124_cmp = {
            "compared": True,
            "checked": len(clean_all_j124_summary),
            "mismatches": mismatches,
            "exact_parity": mismatches == 0,
        }

    clean_direct_count = sum(1 for c in clean_selected if c["path_kind"] == "direct")
    clean_two_hop_count = sum(1 for c in clean_selected if c["path_kind"] == "two_hop")
    clean_all_allow = all(c["guard_allow"] is True and c["guard_status"] == "ok" for c in clean_selected)

    gates = {
        "exact_selected_190": len(clean_selected) == EXPECTED_SELECTED_COUNT,
        "clean_all_allow": clean_all_allow,
        "clean_extra_calls_le_570": clean_extra_calls_total <= REQUIRED_MAX_CLEAN_EXTRA_CALLS,
        "fault_all_flagged_and_abstain": fault_all_flagged and len(fault_cases) > 0,
        "fault_max_extra_calls_le_4": fault_max_extra_calls <= REQUIRED_MAX_FAULT_EXTRA_CALLS,
        "baseline_silent_direct_ge_1": baseline_silent_direct >= 1,
        "baseline_silent_two_hop_ge_1": baseline_silent_two_hop >= 1,
        "baseline_unchanged_all": baseline_unchanged_all,
        "j124_clean_parity": bool(j124_cmp.get("exact_parity")),
    }
    gates["passed"] = all(gates.values())

    clean_schema = [
        "qid", "req_idx", "source", "exemplar", "answer", "path_kind",
        "intermediate", "inferred_source", "inferred_goal",
        "incoming_action", "incoming_inverse_action", "witness_owner",
        "guard_status", "guard_allow", "probe_order",
        "guard_calls", "guard_base_calls", "guard_verify_calls",
        "guard_trace", "clean_text_digest", "clean_non_guard_calls", "clean_middle_calls",
    ]
    clean_rows = [[c[k] for k in clean_schema] for c in clean_selected]

    fault_schema = [
        "qid", "req_idx", "path_kind", "answer", "witness_owner",
        "fault_action", "fault_inverse_action", "fault_partner",
        "guard_status", "guard_allow", "guard_competitor_owner",
        "guard_competitor_action", "guard_calls", "guard_base_calls",
        "guard_verify_calls", "guard_trace", "baseline_answer",
        "baseline_conflict_stage", "baseline_non_guard_calls",
        "baseline_middle_calls", "baseline_silent_answer", "baseline_unchanged",
    ]
    fault_rows = [[f[k] for k in fault_schema] for f in fault_cases]

    return {
        "experiment": "J125-answer-conflict",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "local_probes": startup_lookups,
            "anonymous_links": len(clean_store) // 2,
            "depth": DEPTH,
            "decision_only": True,
        },
        "summary": {
            "n_external_requests": len(ext_requests),
            "n_selected_clean": len(clean_selected),
            "clean_direct_count": clean_direct_count,
            "clean_two_hop_count": clean_two_hop_count,
            "clean_extra_calls_total": clean_extra_calls_total,
            "n_fault_cases": len(fault_cases),
            "fault_extra_calls_total": fault_extra_calls_total,
            "fault_max_extra_calls": fault_max_extra_calls,
            "baseline_silent_direct": baseline_silent_direct,
            "baseline_silent_two_hop": baseline_silent_two_hop,
            "baseline_unchanged_all": baseline_unchanged_all,
            "cost_note": "Incremental decision calls only; no claim of suppressing already streamed facts.",
        },
        "j124_comparison": j124_cmp,
        "gates": gates,
        "limitations": [
            "Fixed topology with four actions and three roles.",
            "Prefiltered J100 83-link anonymous store with checked-evidence.",
            "Single partner injected per fault action; no multi-partner fan-out.",
            "Does not test replacement/overwrite attacks or unsupported-role additions.",
            "Decision experiment only; no claim of suppressing already streamed facts.",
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
        "# J125 Answer Conflict Decision Check",
        "",
        f"Status: **{'PASS' if g['passed'] else 'FAIL'}**",
        "",
        "## Summary",
        f"- Clean external requests replayed via J124: {s['n_external_requests']}",
        f"- Selected completed paths (ans != None): {s['n_selected_clean']} (direct: {s['clean_direct_count']}, two-hop: {s['clean_two_hop_count']})",
        f"- Clean incremental extra calls: {s['clean_extra_calls_total']} (limit <= {REQUIRED_MAX_CLEAN_EXTRA_CALLS})",
        f"- Fault cases (one fresh reciprocal addition per differently owned action): {s['n_fault_cases']}",
        f"- Fault incremental extra calls: {s['fault_extra_calls_total']} (max per fault: {s['fault_max_extra_calls']}, limit <= {REQUIRED_MAX_FAULT_EXTRA_CALLS})",
        f"- Unguarded J124 baseline silent answers: direct={s['baseline_silent_direct']}, two_hop={s['baseline_silent_two_hop']}",
        f"- Baseline unchanged across all faults: {s['baseline_unchanged_all']}",
        f"- J124 clean replay parity: {result['j124_comparison'].get('exact_parity')}",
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
