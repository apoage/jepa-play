"""Can a role-preserving reciprocal swap fool every live guard? (J127).

Loads J91 once (seeds 23/25/31, shuffle 96, 240 probes), recomputes J100
anonymous 83 links, and reconstructs live all 330 J107 external clean requests
via J126 ``answer_stream``.

Selects all 190 completed requests by answer presence (no correctness filter).
For each, takes the last actual fact ``(a, x, y)`` and the lexicographically
first same-action ``(a, u, v)`` sorted by ``(nav.key(u), nav.key(v))`` with both
endpoints outside visited source/exemplar/intermediate/answer. Swaps
destinations and updates BOTH inverse links in a fresh world per request,
asserting all four old entries are replaced, exact key set equality, and full
inverse closure.

Compares untouched live J126 vs J126 behind J102 fixed-pool mutual strict top-1
filter (built from the dirty world's own sorted spelling pools, no reference
mapping, using J102 scoring unchanged, removing both directions on rejection).

Compares saved J126 results only after scoring.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.answer_swap \\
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
from experiments import blind_goals as bg
from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import checked_reads as cr
from experiments import coherent_store as c102
from experiments import compact_evidence as ce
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
OUT_JSON_PATH = ROOT / "notes/results/answer-swap.json"
OUT_MD_PATH = ROOT / "notes/results/answer-swap.md"
J126_JSON_PATH = a126.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

EXPECTED_CLEAN_COMPLETED = 190
MIN_FILTERED_CLEAN_RETAINED = 140


def select_swap_partner(
    store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    action: int,
    x_raw: str,
    y_raw: str,
    forbidden_keys: set[str],
) -> tuple[str, str] | None:
    """Return lexicographically first (u_raw, v_raw) for same-action swap."""
    inv_a = int(inverse_map[int(action)])
    xk = nav.key(x_raw)
    yk = nav.key(y_raw)
    candidates: list[tuple[str, str, str, str]] = []
    for (act_i, u_k), v_raw in store.items():
        if int(act_i) != int(action):
            continue
        v_k = nav.key(v_raw)
        if u_k == xk or v_k == yk:
            continue
        if u_k in forbidden_keys or v_k in forbidden_keys:
            continue
        u_raw = store.get((inv_a, v_k))
        if u_raw is None:
            continue
        candidates.append((u_k, v_k, u_raw, v_raw))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    _uk, _vk, u_raw, v_raw = candidates[0]
    return u_raw, v_raw


def apply_reciprocal_swap(
    store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    action: int,
    x_raw: str,
    y_raw: str,
    u_raw: str,
    v_raw: str,
) -> dict[tuple[int, str], str]:
    """Swap destinations of (action, x)->y and (action, u)->v in both directions."""
    act = int(action)
    inv_a = int(inverse_map[act])
    xk = nav.key(x_raw)
    yk = nav.key(y_raw)
    uk = nav.key(u_raw)
    vk = nav.key(v_raw)

    assert xk != uk and yk != vk, "swap endpoints must be distinct"
    old_xy = store[(act, xk)]
    old_uv = store[(act, uk)]
    old_yx = store[(inv_a, yk)]
    old_vu = store[(inv_a, vk)]
    assert nav.key(old_xy) == yk
    assert nav.key(old_uv) == vk
    assert nav.key(old_yx) == xk
    assert nav.key(old_vu) == uk

    swapped = dict(store)
    swapped[(act, xk)] = v_raw
    swapped[(act, uk)] = y_raw
    swapped[(inv_a, yk)] = u_raw
    swapped[(inv_a, vk)] = x_raw

    # Assert all four old entries replaced, exact key set, and inverse closure.
    assert nav.key(swapped[(act, xk)]) != nav.key(old_xy)
    assert nav.key(swapped[(act, uk)]) != nav.key(old_uv)
    assert nav.key(swapped[(inv_a, yk)]) != nav.key(old_yx)
    assert nav.key(swapped[(inv_a, vk)]) != nav.key(old_vu)
    assert set(swapped.keys()) == set(store.keys())
    for (a, sk), dr in swapped.items():
        inv = int(inverse_map[int(a)])
        back = swapped.get((inv, nav.key(dr)))
        assert back is not None and nav.key(back) == sk, "inverse closure broken"
    return swapped


def filter_store_j102(
    store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> tuple[dict[tuple[int, str], str], list[str], dict[str, Any]]:
    """Apply J102 fixed-pool mutual strict top-1 filter in both directions."""
    coh = c102.precompute_action_coherence(
        store, inverse_map, forward_actions, by_key, collisions
    )
    filtered = c102.filter_reciprocal_store(
        store, inverse_map, forward_actions, coh["mutual_eligible"]
    )
    fwd_set = {int(a) for a in forward_actions}
    accepted_ids = sorted(
        f"{a}:{sk}->{nav.key(dr)}"
        for (a, sk), dr in filtered.items()
        if int(a) in fwd_set
    )
    total_fwd = sum(1 for (a, _sk) in store if int(a) in fwd_set)
    accepted_fwd = len(accepted_ids)
    stats = {
        "total_fwd_links": total_fwd,
        "accepted_fwd_links": accepted_fwd,
        "rejected_fwd_links": total_fwd - accepted_fwd,
        "pool_sizes": {
            str(a): [len(d["sources"]), len(d["dests"])]
            for a, d in coh["by_action"].items()
        },
        "embedding_pairs_scored": sum(
            len(d["sources"]) * len(d["dests"]) for d in coh["by_action"].values()
        ),
    }
    return filtered, accepted_ids, stats


def is_wrong_fact(
    fact: list[Any],
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
) -> bool:
    a, s, t = fact
    return (perm_inv.get(int(a)), nav.key(str(s)), nav.key(str(t))) not in true_edges


def classify_record(
    rec: dict[str, Any],
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
) -> dict[str, Any]:
    answer_present = rec["answer"] is not None
    answer_correct = answer_present and nav.key(rec["answer"]) == nav.key(rec["expected"])
    answer_wrong = answer_present and not answer_correct
    wrong_facts = sum(1 for f in rec["facts"] if is_wrong_fact(f, perm_inv, true_edges))
    explicit_conflict = rec["conflict_stage"] is not None
    missing = (not answer_present) and (not explicit_conflict)
    silent_wrong = (answer_wrong or wrong_facts > 0) and (not explicit_conflict)
    return {
        "answer_present": answer_present,
        "answer_correct": answer_correct,
        "answer_wrong": answer_wrong,
        "wrong_facts": wrong_facts,
        "explicit_conflict": explicit_conflict,
        "missing": missing,
        "silent_wrong": silent_wrong,
    }


def _make_lookup(store: dict[tuple[int, str], str]) -> Callable[[int, str], str | None]:
    return lambda a, n: store.get((int(a), nav.key(str(n))))


def _summarize_records(
    records: list[dict[str, Any]],
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
) -> dict[str, Any]:
    n = len(records)
    classes = [classify_record(r, perm_inv, true_edges) for r in records]
    return {
        "count": n,
        "completed": sum(1 for c in classes if c["answer_present"]),
        "correct_answers": sum(1 for c in classes if c["answer_correct"]),
        "wrong_answers": sum(1 for c in classes if c["answer_wrong"]),
        "records_with_wrong_facts": sum(1 for c in classes if c["wrong_facts"] > 0),
        "total_wrong_facts": sum(c["wrong_facts"] for c in classes),
        "explicit_conflicts": sum(1 for c in classes if c["explicit_conflict"]),
        "missing": sum(1 for c in classes if c["missing"]),
        "silent_wrong": sum(1 for c in classes if c["silent_wrong"]),
        "visual_complete": sum(1 for r in records if r["visual_complete"]),
        "total_physical_calls": sum(r["total_calls"] for r in records),
    }


def _compact_record(
    rec: dict[str, Any],
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
) -> list[Any]:
    c = classify_record(rec, perm_inv, true_edges)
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
        rec["total_calls"],
    ]


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j126_path: Path = J126_JSON_PATH,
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

    # 1. Clean arms (unfiltered vs J102 filtered).
    clean_unfiltered_reqs = [
        (i, q, _make_lookup(clean_store), None, None) for i, q in enumerate(requests)
    ]
    clean_unfiltered_records, clean_unfiltered_ordered = a126._run_suite(
        system, clean_unfiltered_reqs, **suite_kwargs
    )

    clean_filtered_store, clean_accepted_ids, clean_filter_stats = filter_store_j102(
        clean_store, inverse_map, forward_actions, by_key, collisions
    )
    clean_filtered_reqs = [
        (1000 + i, q, _make_lookup(clean_filtered_store), None, None)
        for i, q in enumerate(requests)
    ]
    clean_filtered_records, clean_filtered_ordered = a126._run_suite(
        system, clean_filtered_reqs, **suite_kwargs
    )

    # 2. Select all 190 completed requests by answer presence (no correctness filter).
    selected: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (rec, q) for rec, q in zip(clean_unfiltered_records, requests) if rec["answer"] is not None
    ]

    swap_meta: list[dict[str, Any]] = []
    swap_unfiltered_reqs: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, str | None]] = []
    swap_filtered_reqs: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, str | None]] = []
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

        partner = select_swap_partner(clean_store, inverse_map, act, x_raw, y_raw, forbidden)
        if partner is None:
            raise RuntimeError(f"No swap partner found for req_idx={q['req_idx']}")
        u_raw, v_raw = partner
        swapped_store = apply_reciprocal_swap(
            clean_store, inverse_map, act, x_raw, y_raw, u_raw, v_raw
        )
        swapped_filtered_store, swapped_acc_ids, sw_stats = filter_store_j102(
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
        swap_unfiltered_reqs.append((2000 + s_idx, q, _make_lookup(swapped_store), act, u_raw))
        swap_filtered_reqs.append((3000 + s_idx, q, _make_lookup(swapped_filtered_store), act, u_raw))

    swap_unfiltered_records, swap_unfiltered_ordered = a126._run_suite(
        system, swap_unfiltered_reqs, **suite_kwargs
    )
    swap_filtered_records, swap_filtered_ordered = a126._run_suite(
        system, swap_filtered_reqs, **suite_kwargs
    )

    # 3. Post-hoc comparison against saved J126.
    j126 = json.loads(j126_path.read_text(encoding="utf-8"))
    j126_cols = j126["clean_schema"]
    j126_clean_by_req = {
        int(r["req_idx"]): r for r in (dict(zip(j126_cols, row)) for row in j126["clean_cases"])
    }
    clean_mismatches_vs_j126 = 0
    for r in clean_unfiltered_records:
        r126 = j126_clean_by_req.get(r["req_idx"])
        tile_digest = cr._digest_list([d for d in r["tile_digests"] if d is not None])
        if (
            r126 is None
            or r["answer"] != r126["answer"]
            or r["facts"] != r126["facts"]
            or r["text_digest"] != r126["text_digest"]
            or tile_digest != r126["tile_digest"]
            or not r["visual_complete"]
        ):
            clean_mismatches_vs_j126 += 1

    # 4. Summaries & path-kind breakdown for silent wrong.
    cu_sum = _summarize_records(clean_unfiltered_records, perm_inv, true_edges)
    cf_sum = _summarize_records(clean_filtered_records, perm_inv, true_edges)
    su_sum = _summarize_records(swap_unfiltered_records, perm_inv, true_edges)
    sf_sum = _summarize_records(swap_filtered_records, perm_inv, true_edges)

    su_direct_silent = sum(
        1
        for m, r in zip(swap_meta, swap_unfiltered_records)
        if m["path_kind"] == "direct" and classify_record(r, perm_inv, true_edges)["silent_wrong"]
    )
    su_two_hop_silent = sum(
        1
        for m, r in zip(swap_meta, swap_unfiltered_records)
        if m["path_kind"] == "two_hop" and classify_record(r, perm_inv, true_edges)["silent_wrong"]
    )

    completed_req_ids = {int(rec["req_idx"]) for rec, _q in selected}
    filtered_clean_retained = sum(
        1
        for r in clean_filtered_records
        if int(r["req_idx"]) in completed_req_ids and r["answer"] is not None
    )

    gates = {
        "exact_clean_vs_j126": clean_mismatches_vs_j126 == 0 and clean_unfiltered_ordered,
        "unfiltered_silent_wrong_direct_ge_1": su_direct_silent >= 1,
        "unfiltered_silent_wrong_two_hop_ge_1": su_two_hop_silent >= 1,
        "filtered_zero_wrong_clean_and_swap": (
            cf_sum["wrong_answers"] == 0
            and cf_sum["total_wrong_facts"] == 0
            and sf_sum["wrong_answers"] == 0
            and sf_sum["total_wrong_facts"] == 0
        ),
        "filtered_complete_ordered_visuals": (
            clean_filtered_ordered
            and cf_sum["visual_complete"] == cf_sum["count"]
            and swap_filtered_ordered
            and sf_sum["visual_complete"] == sf_sum["count"]
        ),
        "filtered_clean_retained_ge_140": filtered_clean_retained >= MIN_FILTERED_CLEAN_RETAINED,
    }
    passed = all(gates.values())

    rec_schema = [
        "qid", "req_idx", "answer", "conflict_stage", "facts",
        "answer_correct", "answer_wrong", "wrong_facts", "silent_wrong",
        "visual_complete", "text_digest", "tile_digest", "total_calls",
    ]
    return {
        "experiment": "J127-answer-swap",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "probes": _startup_lookups, "candidate_pairs": len(all_pairs_sorted),
            "store_fwd_links": len(clean_store) // 2,
            "forward_actions": forward_actions,
            "requests": len(requests),
            "selected_completed": len(selected),
            "depth": DEPTH,
        },
        "metrics": {
            "clean_mismatches_vs_j126": clean_mismatches_vs_j126,
            "clean_unfiltered": {**cu_sum, "ordered_visuals": clean_unfiltered_ordered},
            "clean_filtered": {
                **cf_sum,
                "ordered_visuals": clean_filtered_ordered,
                "retained_of_190": filtered_clean_retained,
                "coverage_lost_of_190": len(selected) - filtered_clean_retained,
            },
            "swap_unfiltered": {
                **su_sum,
                "ordered_visuals": swap_unfiltered_ordered,
                "silent_wrong_direct": su_direct_silent,
                "silent_wrong_two_hop": su_two_hop_silent,
            },
            "swap_filtered": {**sf_sum, "ordered_visuals": swap_filtered_ordered},
            "compilation_cost": {
                "clean_filter": clean_filter_stats,
                "swap_filter_total_embedding_pairs_scored": swap_filter_pairs_scored,
            },
        },
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Fixed topology; prefiltered evidence; single partner per request.",
            "Uses external frozen J97 static name embeddings (scoring cost reported separately).",
            "No unseen-entity or shrinking-pool claims.",
        ],
        "clean_accepted_link_ids": clean_accepted_ids,
        "swaps": swap_meta,
        "record_schema": rec_schema,
        "swap_unfiltered_cases": [_compact_record(r, perm_inv, true_edges) for r in swap_unfiltered_records],
        "swap_filtered_cases": [_compact_record(r, perm_inv, true_edges) for r in swap_filtered_records],
        "clean_filtered_cases": [_compact_record(r, perm_inv, true_edges) for r in clean_filtered_records],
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
    cf = m["clean_filtered"]
    su = m["swap_unfiltered"]
    sf = m["swap_filtered"]
    lines = [
        "# J127 answer-swap",
        "",
        f"Status: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Metrics",
        f"- Clean mismatches vs J126: {m['clean_mismatches_vs_j126']}",
        f"- Clean unfiltered: completed {m['clean_unfiltered']['completed']}/330, wrong answers {m['clean_unfiltered']['wrong_answers']}, wrong facts {m['clean_unfiltered']['total_wrong_facts']}, calls {m['clean_unfiltered']['total_physical_calls']}",
        f"- Clean filtered (J102 mutual strict top-1): retained {cf['retained_of_190']}/190 (lost {cf['coverage_lost_of_190']}), missing {cf['missing']}, explicit conflict {cf['explicit_conflicts']}, wrong answers {cf['wrong_answers']}, wrong facts {cf['total_wrong_facts']}, calls {cf['total_physical_calls']}",
        f"- Swap unfiltered: {su['count']} swaps, silent wrong {su['silent_wrong']} (direct {su['silent_wrong_direct']}, two-hop {su['silent_wrong_two_hop']}), wrong answers {su['wrong_answers']}, wrong facts {su['total_wrong_facts']}, calls {su['total_physical_calls']}",
        f"- Swap filtered (J102): {sf['count']} swaps, wrong answers {sf['wrong_answers']}, wrong facts {sf['total_wrong_facts']}, missing {sf['missing']}, explicit conflict {sf['explicit_conflicts']}, calls {sf['total_physical_calls']}",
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
    parser = argparse.ArgumentParser(description="J127 answer-swap benchmark")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--facts-path", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j126-json", type=Path, default=J126_JSON_PATH)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_PATH)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_PATH)
    args = parser.parse_args()

    summary = run_benchmark(
        args.data_root,
        facts_path=args.facts_path,
        j126_path=args.j126_json,
    )
    write_outputs(summary, json_path=args.out_json, md_path=args.out_md)
    print(json.dumps({"passed": summary["passed"], "metrics": summary["metrics"], "gates": summary["gates"]}, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
