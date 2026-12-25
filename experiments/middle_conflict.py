"""Detect competing intermediate roles via preflight witness-reusing probes (J123).

Isolates the middle entity of a two-hop plan reconstructed live via J122
``dual_stream``. For every clean external J107 request whose verified source
leads to an attempted second hop (including missing continuations, expect 63),
derives the intermediate spelling and verified owner witness from the incoming
first hit's inverse trace (``InverseCheckedLookup``).

The protected preflight policy probes every differently owned action on the
intermediate entity in ascending action ID order via J111 inverse verification,
stopping at the first verified competitor. It never requeries the witness
owner and never uses target role labels, atlas, fault flags, membership, saved
results, source/goal identities, or global frequencies. If the incoming
verification witness is absent, it fails closed.

This is a preflight decision experiment, not streaming integration. Unguarded
J122 behavior is compared by separate live replay.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.middle_conflict \\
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
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/middle-conflict.json"
OUT_MD_PATH = ROOT / "notes/results/middle-conflict.md"
J122_JSON_PATH = ds.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

EXPECTED_SELECTED_COUNT = 63
REQUIRED_MAX_CLEAN_EXTRA_CALLS = 126
REQUIRED_MAX_FAULT_EXTRA_CALLS = 3


def extract_middle_witness(
    source_name: str,
    followup_trace: list[list[Any]],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any] | None:
    """Extract intermediate spelling and verified owner witness from incoming first hit.

    Returns ``None`` if no verified first-hop hit from ``source_name`` leads to
    an attempted second hop on that intermediate entity.
    """
    src_k = nav.key(source_name)
    first_hit_idx: int | None = None
    first_hit: list[Any] | None = None
    for idx, entry in enumerate(followup_trace):
        if len(entry) < 6:
            continue
        _act, ent, target, status, inv_act, _back = entry
        if nav.key(str(ent)) == src_k and status == "ok" and target is not None and inv_act is not None:
            first_hit_idx = idx
            first_hit = entry
            break

    if first_hit is None or first_hit_idx is None:
        return None

    in_act = int(first_hit[0])
    intermediate = str(first_hit[2])
    inv_action = int(first_hit[4])
    witness_owner = gc._unique_owner(inv_action, action_candidates)
    mid_k = nav.key(intermediate)

    second_hop_attempted = False
    clean_second_hop_target: str | None = None
    second_hop_status: str | None = None
    for entry in followup_trace[first_hit_idx + 1 :]:
        if len(entry) < 6:
            continue
        _act, ent, target, status, _inv_act, _back = entry
        if nav.key(str(ent)) == mid_k:
            second_hop_attempted = True
            second_hop_status = str(status)
            if status == "ok" and target is not None:
                clean_second_hop_target = str(target)
                break

    if not second_hop_attempted:
        return None

    return {
        "intermediate": intermediate,
        "incoming_action": in_act,
        "incoming_inverse_action": inv_action,
        "witness_owner": witness_owner,
        "second_hop_status": second_hop_status,
        "clean_second_hop_target": clean_second_hop_target,
    }


def check_middle_conflict(
    intermediate_name: str | None,
    witness_owner: int | None,
    base_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    action_candidates: dict[int, frozenset[int]],
    n_actions: int,
) -> dict[str, Any]:
    """Preflight check on intermediate entity reusing the verified owner witness.

    Fails closed if ``intermediate_name`` or ``witness_owner`` is absent.
    Probes every differently owned action in ascending order via J111
    inverse verification, stopping at the first verified competitor.
    Never requeries the witness owner.
    """
    if intermediate_name is None or witness_owner is None:
        return {
            "status": "fail_closed",
            "allow": False,
            "witness_owner": witness_owner,
            "competitor_owner": None,
            "competitor_action": None,
            "competitor_target": None,
            "probe_order": [],
            "calls": 0,
            "base_calls": 0,
            "verify_calls": 0,
            "trace": [],
        }

    w_owner = int(witness_owner)
    probe_order = [
        int(a)
        for a in range(int(n_actions))
        if gc._unique_owner(int(a), action_candidates) != w_owner
    ]

    checker = cr.InverseCheckedLookup(base_lookup, inverse_map)
    for act in probe_order:
        res = checker(act, intermediate_name)
        if res is not None:
            comp_owner = gc._unique_owner(act, action_candidates)
            return {
                "status": "conflict",
                "allow": False,
                "witness_owner": w_owner,
                "competitor_owner": comp_owner,
                "competitor_action": act,
                "competitor_target": res,
                "probe_order": probe_order,
                "calls": checker.total_calls,
                "base_calls": checker.base_calls,
                "verify_calls": checker.verify_calls,
                "trace": checker.trace,
            }

    return {
        "status": "ok",
        "allow": True,
        "witness_owner": w_owner,
        "competitor_owner": None,
        "competitor_action": None,
        "competitor_target": None,
        "probe_order": probe_order,
        "calls": checker.total_calls,
        "base_calls": checker.base_calls,
        "verify_calls": checker.verify_calls,
        "trace": checker.trace,
    }


def choose_middle_fault_partner(
    intermediate_name: str,
    source_name: str,
    exemplar_name: str,
    clean_second_hop_target: str | None,
    fault_action: int,
    inv_action: int,
    clean_store: dict[tuple[int, str], str],
    active_spellings_sorted: list[str],
) -> str:
    """Return lexicographically first active spelling (by nav.key) with free inverse slot."""
    mid_k = nav.key(intermediate_name)
    src_k = nav.key(source_name)
    ex_k = nav.key(exemplar_name)
    excluded = {mid_k, src_k, ex_k}
    if clean_second_hop_target is not None:
        excluded.add(nav.key(clean_second_hop_target))

    if (int(fault_action), mid_k) in clean_store:
        raise RuntimeError(
            f"Fault slot already occupied: ({fault_action}, {mid_k!r})"
        )

    for cand in active_spellings_sorted:
        ck = nav.key(cand)
        if ck in excluded:
            continue
        if (int(inv_action), ck) not in clean_store:
            return cand

    raise RuntimeError(
        f"No feasible fault partner for intermediate={intermediate_name!r}, "
        f"fault_action={fault_action}, inv={inv_action}"
    )


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j122_path: Path = J122_JSON_PATH,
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

    suffix_index, _local_estimate_calls = so.build_local_suffix_index(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)
    clean_lookup = a100.make_dict_lookup(clean_store)

    # --- Freeze complete. Atlas used for benchmark query construction only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_requests, _training = bg.build_unfamiliar_goal_queries(atlas_facts)
    for _ri, _q in enumerate(ext_requests):
        _q["req_idx"] = _ri
    assert len(ext_requests) == 330

    clean_traces = {}
    clean_selected: list[dict[str, Any]] = []
    clean_all_j122_summary: list[dict[str, Any]] = []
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
        )
        f_trace_start = len(info["goal_trace"]) + len(info["source_trace"])
        followup_trace = list(checker.trace[f_trace_start:])
        seg_texts = [s.text for s in segs]

        clean_all_j122_summary.append({
            "qid": int(q["qid"]),
            "req_idx": int(q["req_idx"]),
            "answer": ans,
            "conflict_stage": info["conflict_stage"],
            "inferred_source": inf_src,
            "inferred_goal": inf_goal,
            "total_calls": checker.total_calls,
            "text_digest": cr._digest_list(seg_texts),
        })

        if info["conflict_stage"] is not None or inf_src is None:
            continue

        witness_info = extract_middle_witness(
            q["source"], info["source_trace"] + followup_trace, action_candidates
        )
        if witness_info is None:
            continue

        guard = check_middle_conflict(
            witness_info["intermediate"],
            witness_info["witness_owner"],
            clean_lookup,
            inverse_map,
            action_candidates,
            n_actions,
        )
        clean_extra_calls_total += guard["calls"]

        clean_traces[q["qid"]] = checker.trace
        clean_selected.append({
            "qid": int(q["qid"]),
            "req_idx": int(q["req_idx"]),
            "source": q["source"],
            "exemplar": q["exemplar"],
            "expected": q["expected"],
            "clean_answer": ans,
            "clean_text_digest": cr._digest_list(seg_texts),
            "clean_total_calls": checker.total_calls,
            "inferred_source": inf_src,
            "inferred_goal": inf_goal,
            "intermediate": witness_info["intermediate"],
            "incoming_action": witness_info["incoming_action"],
            "incoming_inverse_action": witness_info["incoming_inverse_action"],
            "witness_owner": witness_info["witness_owner"],
            "second_hop_status": witness_info["second_hop_status"],
            "clean_second_hop_target": witness_info["clean_second_hop_target"],
            "guard_status": guard["status"],
            "guard_allow": guard["allow"],
            "probe_order": guard["probe_order"],
            "guard_calls": guard["calls"],
            "guard_base_calls": guard["base_calls"],
            "guard_verify_calls": guard["verify_calls"],
            "guard_trace": guard["trace"],
            "clean_followup_trace": followup_trace,
        })

    # Inject one fresh reciprocal addition per selected request and differently owned action.
    fault_cases: list[dict[str, Any]] = []
    endpoints_unchanged_all = True
    baseline_silent_answers = 0
    baseline_partial_cases = 0
    fault_max_extra_calls = 0
    fault_all_flagged = True
    fault_extra_calls_total = 0

    for sel in clean_selected:
        probe_order = sel["probe_order"]
        for fault_act in probe_order:
            inv_act = int(inverse_map[fault_act])
            partner = choose_middle_fault_partner(
                sel["intermediate"],
                sel["source"],
                sel["exemplar"],
                sel["clean_second_hop_target"],
                fault_act,
                inv_act,
                clean_store,
                active_spellings_sorted,
            )
            mid_k = nav.key(sel["intermediate"])
            part_k = nav.key(partner)
            fault_store = dict(clean_store)
            fault_store[(int(fault_act), mid_k)] = partner
            fault_store[(inv_act, part_k)] = sel["intermediate"]
            fault_lookup = a100.make_dict_lookup(fault_store)

            # Protected preflight guard (does NOT receive baseline answers, second hop, or text).
            guard = check_middle_conflict(
                sel["intermediate"],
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

            # Separate live replay of unguarded J122 on the same fault store.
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
            )
            b_f_start = len(b_info["goal_trace"]) + len(b_info["source_trace"])
            b_followup_trace = list(b_checker.trace[b_f_start:])
            b_texts = [s.text for s in b_segs]

            ep_unchanged = (
                b_info["conflict_stage"] is None
                and b_checker.trace == clean_traces[sel["qid"]]
                and b_ans == sel["clean_answer"]
                and cr._digest_list(b_texts) == sel["clean_text_digest"]
                and b_src == sel["inferred_source"]
                and b_goal == sel["inferred_goal"]
            )
            if not ep_unchanged:
                endpoints_unchanged_all = False

            is_silent_answer = (b_ans is not None and b_info["conflict_stage"] is None)
            if is_silent_answer:
                baseline_silent_answers += 1
            else:
                baseline_partial_cases += 1

            fault_cases.append({
                "qid": sel["qid"],
                "req_idx": sel["req_idx"],
                "source": sel["source"],
                "exemplar": sel["exemplar"],
                "intermediate": sel["intermediate"],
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
                "baseline_text_digest": cr._digest_list(b_texts),
                "baseline_total_calls": b_checker.total_calls,
                "baseline_silent_answer": is_silent_answer,
                "endpoints_unchanged": ep_unchanged,
                "baseline_followup_trace": b_followup_trace,
            })

    # Compare saved J122 ONLY after scoring.
    j122_data = json.loads(j122_path.read_text(encoding="utf-8"))
    j122_schema = j122_data["clean_schema"]
    j122_clean = [dict(zip(j122_schema, row)) for row in j122_data["clean_cases"]]
    j122_parity = len(j122_clean) == len(clean_all_j122_summary) and all(
        a["qid"] == b["qid"]
        and a["answer"] == b["answer"]
        and a["inferred_source"] == b["inferred_source"]
        and a["inferred_goal"] == b["inferred_goal"]
        and a["total_calls"] == b["total_calls"]
        and a["text_digest"] == b["text_digest"]
        for a, b in zip(clean_all_j122_summary, j122_clean)
    )

    clean_all_allow = all(c["guard_allow"] is True and c["guard_status"] == "ok" for c in clean_selected)
    clean_partial_count = sum(1 for c in clean_selected if c["second_hop_status"] != "ok")

    gates = {
        "exact_selected_63": len(clean_selected) == EXPECTED_SELECTED_COUNT,
        "clean_all_allow": clean_all_allow,
        "clean_extra_calls_le_126": clean_extra_calls_total <= REQUIRED_MAX_CLEAN_EXTRA_CALLS,
        "fault_all_flagged": fault_all_flagged,
        "fault_max_extra_calls_le_3": fault_max_extra_calls <= REQUIRED_MAX_FAULT_EXTRA_CALLS,
        "baseline_silent_answers_ge_1": baseline_silent_answers >= 1,
        "endpoints_unchanged_all": endpoints_unchanged_all,
        "j122_clean_parity": j122_parity,
    }
    gates["passed"] = all(gates.values())

    return {
        "experiment": "J123-middle-conflict",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "local_probes": startup_lookups,
            "anonymous_links": len(clean_store) // 2,
            "depth": DEPTH,
            "preflight_only": True,
        },
        "summary": {
            "n_external_requests": len(ext_requests),
            "n_selected_clean": len(clean_selected),
            "n_clean_partial": clean_partial_count,
            "clean_extra_calls_total": clean_extra_calls_total,
            "n_fault_cases": len(fault_cases),
            "fault_extra_calls_total": fault_extra_calls_total,
            "fault_max_extra_calls": fault_max_extra_calls,
            "baseline_silent_answers": baseline_silent_answers,
            "baseline_partial_cases": baseline_partial_cases,
            "cost_note": "Incremental preflight calls only; no execution savings or streaming claims.",
        },
        "gates": gates,
        "j122_comparison": {
            "exact_parity": j122_parity,
            "n_clean_compared": len(j122_clean),
        },
        "limitations": [
            "Fixed topology with four actions and three roles. Each intermediate has two competing roles.",
            "Prefiltered J100 83-link anonymous store with checked-evidence.",
            "Single partner injected per fault action; no multi-partner fan-out.",
            "Does not test replacement/overwrite attacks or unsupported-role additions.",
            "Preflight decision experiment only; not integrated into async streaming.",
        ],
        "selected_clean_cases": clean_selected,
        "fault_cases": fault_cases,
    }


def _render_md(result: dict[str, Any]) -> str:
    s = result["summary"]
    g = result["gates"]
    lines = [
        "# J123 Middle Conflict Preflight",
        "",
        f"Status: **{'PASS' if g['passed'] else 'FAIL'}**",
        "",
        "## Summary",
        f"- Clean external requests replayed via J122: {s['n_external_requests']}",
        f"- Selected clean two-hop requests (incl. partial): {s['n_selected_clean']} (partial: {s['n_clean_partial']})",
        f"- Clean incremental extra calls: {s['clean_extra_calls_total']} (limit <= {REQUIRED_MAX_CLEAN_EXTRA_CALLS})",
        f"- Fault cases (one fresh reciprocal addition per differently owned action): {s['n_fault_cases']}",
        f"- Fault incremental extra calls: {s['fault_extra_calls_total']} (max per fault: {s['fault_max_extra_calls']}, limit <= {REQUIRED_MAX_FAULT_EXTRA_CALLS})",
        f"- Unguarded J122 baseline silent completed answers: {s['baseline_silent_answers']} (partial: {s['baseline_partial_cases']})",
        f"- J122 clean replay parity: {result['j122_comparison']['exact_parity']}",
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
    payload = json.dumps(result, indent=2)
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
