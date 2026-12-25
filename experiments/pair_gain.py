"""Can pairwise swap checks retain more clean answers than mutual top-1? (J128).

Loads J91 once (seeds 23/25/31, shuffle 96, 240 probes), recomputes J100
anonymous 83 links, and reconstructs live all 330 J107 external clean requests
via J126 ``answer_stream``, all 190 completed paths, and the exact same
lex-first last-step reciprocal swaps as J127.

Evaluates one deterministic parameter-free filter (no union with J102):
for each opaque forward action separately, inspect every unordered pair of
current links ``(x, y), (u, v)`` using J102 frozen float64 unit-vector cosine.
Require ``sim(x, y) + sim(u, v) > sim(x, v) + sim(u, y)`` strictly. Otherwise
mark BOTH links rejected in a single simultaneous pass on the original pairs
(no iteration or rematching). Missing or ambiguous vectors fail closed.
Rejected inverses are removed too.

Also tests the filter alone on all 1687 J102 same-action transpositions
(3374 false link opportunities) and counts false links retained and unrelated
clean-accepted link losses.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.pair_gain \\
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
OUT_JSON_PATH = ROOT / "notes/results/pair-gain.json"
OUT_MD_PATH = ROOT / "notes/results/pair-gain.md"
J126_JSON_PATH = a126.OUT_JSON_PATH
J127_JSON_PATH = a127.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

EXPECTED_CLEAN_COMPLETED = 190
EXPECTED_ALL_SWAPS = 1687
EXPECTED_FALSE_OPPORTUNITIES = 3374
MIN_FILTERED_CLEAN_RETAINED = 140


def _unit_vec_or_none(
    key: str,
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> np.ndarray | None:
    if key in collisions:
        return None
    vec = by_key.get(key)
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def filter_store_pair_gain(
    store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> tuple[dict[tuple[int, str], str], list[str], dict[str, Any]]:
    """Apply single-pass simultaneous pairwise swap filter in both directions."""
    filtered: dict[tuple[int, str], str] = {}
    accepted_ids: list[str] = []
    total_fwd = 0
    pairs_checked = 0
    pairs_rejected = 0
    missing_or_ambig_links = 0
    pool_sizes: dict[str, int] = {}

    for act_i in sorted(int(a) for a in forward_actions):
        inv_i = int(inverse_map[act_i])
        links: list[tuple[str, str, str]] = sorted(
            (src_k, nav.key(dst_raw), dst_raw)
            for (a, src_k), dst_raw in store.items()
            if int(a) == act_i
        )
        n = len(links)
        total_fwd += n
        pool_sizes[str(act_i)] = n

        vecs: list[tuple[np.ndarray | None, np.ndarray | None]] = [
            (_unit_vec_or_none(sk, by_key, collisions), _unit_vec_or_none(dk, by_key, collisions))
            for sk, dk, _dr in links
        ]
        rejected = [False] * n
        for idx, (sv, dv) in enumerate(vecs):
            if sv is None or dv is None:
                rejected[idx] = True
                missing_or_ambig_links += 1

        for i in range(n):
            sx, dy = vecs[i]
            for j in range(i + 1, n):
                su, dv = vecs[j]
                pairs_checked += 1
                if sx is None or dy is None or su is None or dv is None:
                    rejected[i] = True
                    rejected[j] = True
                    pairs_rejected += 1
                    continue
                keep_sum = float(np.dot(sx, dy)) + float(np.dot(su, dv))
                swap_sum = float(np.dot(sx, dv)) + float(np.dot(su, dy))
                if not (keep_sum > swap_sum):
                    rejected[i] = True
                    rejected[j] = True
                    pairs_rejected += 1

        for idx, (sk, dk, dr) in enumerate(links):
            if rejected[idx]:
                continue
            back = store.get((inv_i, dk))
            if back is None or nav.key(back) != sk:
                continue
            filtered[(act_i, sk)] = dr
            filtered[(inv_i, dk)] = back
            accepted_ids.append(f"{act_i}:{sk}->{dk}")

    accepted_ids.sort()
    stats = {
        "total_fwd_links": total_fwd,
        "accepted_fwd_links": len(accepted_ids),
        "rejected_fwd_links": total_fwd - len(accepted_ids),
        "pool_sizes": pool_sizes,
        "pairs_checked": pairs_checked,
        "pairs_rejected": pairs_rejected,
        "missing_or_ambig_links": missing_or_ambig_links,
        "embedding_dot_products": pairs_checked * 4,
    }
    return filtered, accepted_ids, stats


def evaluate_all_transpositions(
    clean_store: dict[tuple[int, str], str],
    clean_accepted_ids: list[str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> dict[str, Any]:
    """Test pair-gain filter alone on all 1687 J102 same-action transpositions."""
    clean_acc_set = set(clean_accepted_ids)
    total_swaps = 0
    false_retained = 0
    swaps_with_false = 0
    total_unrelated_losses = 0
    swaps_with_unrelated_losses = 0
    total_pairs_checked = 0
    by_action: dict[str, dict[str, int]] = {}

    for act_i in sorted(int(a) for a in forward_actions):
        inv_i = int(inverse_map[act_i])
        links = sorted(
            (src_k, nav.key(dst_raw), store_val_raw, dst_raw)
            for (a, src_k), dst_raw in clean_store.items()
            if int(a) == act_i
            for store_val_raw in [clean_store.get((inv_i, nav.key(dst_raw)))]
            if store_val_raw is not None
        )
        act_swaps = 0
        act_false = 0
        act_unrel_loss = 0
        for (xk, yk, x_raw, y_raw), (uk, vk, u_raw, v_raw) in itertools.combinations(links, 2):
            swapped = a127.apply_reciprocal_swap(
                clean_store, inverse_map, act_i, x_raw, y_raw, u_raw, v_raw
            )
            _filt, acc_ids, stats = filter_store_pair_gain(
                swapped, inverse_map, forward_actions, by_key, collisions
            )
            acc_set = set(acc_ids)
            total_pairs_checked += stats["pairs_checked"]
            swapped_false_ids = {f"{act_i}:{xk}->{vk}", f"{act_i}:{uk}->{yk}"}
            old_clean_ids = {f"{act_i}:{xk}->{yk}", f"{act_i}:{uk}->{vk}"}
            kept_false = len(acc_set & swapped_false_ids)
            unrel_lost = len((clean_acc_set - old_clean_ids) - acc_set)

            total_swaps += 1
            act_swaps += 1
            false_retained += kept_false
            act_false += kept_false
            if kept_false > 0:
                swaps_with_false += 1
            total_unrelated_losses += unrel_lost
            act_unrel_loss += unrel_lost
            if unrel_lost > 0:
                swaps_with_unrelated_losses += 1

        by_action[str(act_i)] = {
            "swaps": act_swaps,
            "false_links_retained": act_false,
            "unrelated_losses": act_unrel_loss,
        }

    return {
        "total_swaps": total_swaps,
        "false_opportunities": total_swaps * 2,
        "false_links_retained": false_retained,
        "swaps_with_false_retained": swaps_with_false,
        "total_unrelated_losses": total_unrelated_losses,
        "swaps_with_unrelated_losses": swaps_with_unrelated_losses,
        "total_pairs_checked": total_pairs_checked,
        "total_dot_products": total_pairs_checked * 4,
        "by_action": by_action,
    }


def _make_lookup(store: dict[tuple[int, str], str]) -> Callable[[int, str], str | None]:
    return lambda a, n: store.get((int(a), nav.key(str(n))))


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

    # 1. Clean arms (unfiltered vs pair-gain filtered).
    clean_unfiltered_reqs = [
        (i, q, _make_lookup(clean_store), None, None) for i, q in enumerate(requests)
    ]
    clean_unfiltered_records, clean_unfiltered_ordered = a126._run_suite(
        system, clean_unfiltered_reqs, **suite_kwargs
    )

    clean_filtered_store, clean_accepted_ids, clean_filter_stats = filter_store_pair_gain(
        clean_store, inverse_map, forward_actions, by_key, collisions
    )
    clean_filtered_reqs = [
        (1000 + i, q, _make_lookup(clean_filtered_store), None, None)
        for i, q in enumerate(requests)
    ]
    clean_filtered_records, clean_filtered_ordered = a126._run_suite(
        system, clean_filtered_reqs, **suite_kwargs
    )

    # 2. All 1687 J102 transpositions (filter alone).
    all_transpositions = evaluate_all_transpositions(
        clean_store, clean_accepted_ids, inverse_map, forward_actions, by_key, collisions
    )

    # 3. Same 190 completed requests and lex-first last-step swaps as J127.
    selected: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (rec, q) for rec, q in zip(clean_unfiltered_records, requests) if rec["answer"] is not None
    ]

    swap_meta: list[dict[str, Any]] = []
    swap_filtered_reqs: list[tuple[int, dict[str, Any], Callable[[int, str], str | None], int | None, str | None]] = []
    swap_filter_pairs_checked = 0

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
        swapped_filtered_store, swapped_acc_ids, sw_stats = filter_store_pair_gain(
            swapped_store, inverse_map, forward_actions, by_key, collisions
        )
        swap_filter_pairs_checked += sw_stats["pairs_checked"]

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
            "removed_ids": sorted(set(clean_accepted_ids) - set(swapped_acc_ids)),
            "added_ids": sorted(set(swapped_acc_ids) - set(clean_accepted_ids)),
        })
        swap_filtered_reqs.append((3000 + s_idx, q, _make_lookup(swapped_filtered_store), act, u_raw))

    swap_filtered_records, swap_filtered_ordered = a126._run_suite(
        system, swap_filtered_reqs, **suite_kwargs
    )

    # Audit only. Rows and columns follow sorted clean forward links.
    audit_scores = {}
    for action in forward_actions:
        links = sorted((s, nav.key(t)) for (a, s), t in clean_store.items() if a == action)
        audit_scores[str(action)] = [
            [float(np.dot(by_key[s], by_key[t])) for _, t in links] for s, _ in links
        ]

    # 4. Post-hoc comparisons against saved J126 and J127.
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

    j127 = json.loads(j127_path.read_text(encoding="utf-8"))
    j127_cf_by_req = {int(row[1]): row for row in j127["clean_filtered_cases"]}
    completed_req_ids = {int(rec["req_idx"]) for rec, _q in selected}

    gained_vs_j127 = 0
    lost_vs_j127 = 0
    both_retained = 0
    both_lost = 0
    for r in clean_filtered_records:
        ri = int(r["req_idx"])
        if ri not in completed_req_ids:
            continue
        j128_ok = r["answer"] is not None
        j127_ok = j127_cf_by_req[ri][2] is not None
        if j128_ok and not j127_ok:
            gained_vs_j127 += 1
        elif j127_ok and not j128_ok:
            lost_vs_j127 += 1
        elif j128_ok and j127_ok:
            both_retained += 1
        else:
            both_lost += 1

    cu_sum = a127._summarize_records(clean_unfiltered_records, perm_inv, true_edges)
    cf_sum = a127._summarize_records(clean_filtered_records, perm_inv, true_edges)
    sf_sum = a127._summarize_records(swap_filtered_records, perm_inv, true_edges)

    filtered_clean_retained = both_retained + gained_vs_j127

    gates = {
        "exact_clean_vs_j126": clean_mismatches_vs_j126 == 0 and clean_unfiltered_ordered,
        "zero_false_links_on_1687_swaps": all_transpositions["false_links_retained"] == 0,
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
        "experiment": "J128-pair-gain",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "probes": _startup_lookups,
            "candidate_pairs": len(all_pairs_sorted),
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
            "swap_filtered": {**sf_sum, "ordered_visuals": swap_filtered_ordered},
            "vs_j127": {
                "j127_retained_of_190": both_retained + lost_vs_j127,
                "j128_retained_of_190": filtered_clean_retained,
                "gained": gained_vs_j127,
                "lost": lost_vs_j127,
                "both_retained": both_retained,
                "both_lost": both_lost,
                "net_delta": gained_vs_j127 - lost_vs_j127,
            },
            "all_transpositions": all_transpositions,
            "compilation_cost": {
                "clean_filter": clean_filter_stats,
                "swap_filter_total_pairs_checked": swap_filter_pairs_checked,
                "swap_filter_total_dot_products": swap_filter_pairs_checked * 4,
            },
        },
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Fixed topology; prefiltered evidence; single partner per live request.",
            "Uses external frozen J97 static name embeddings (scoring cost reported separately).",
            "No unseen-entity or shrinking-pool claims.",
        ],
        "clean_accepted_link_ids": clean_accepted_ids,
        "audit_cosines": audit_scores,
        "swaps": swap_meta,
        "record_schema": rec_schema,
        "swap_filtered_cases": [
            a127._compact_record(r, perm_inv, true_edges) for r in swap_filtered_records
        ],
        "clean_filtered_cases": [
            a127._compact_record(r, perm_inv, true_edges) for r in clean_filtered_records
        ],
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
    sf = m["swap_filtered"]
    vs = m["vs_j127"]
    at = m["all_transpositions"]
    lines = [
        "# J128 pair-gain",
        "",
        f"Status: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Metrics",
        f"- Clean mismatches vs J126: {m['clean_mismatches_vs_j126']}",
        f"- Clean unfiltered: completed {m['clean_unfiltered']['completed']}/330, wrong answers {m['clean_unfiltered']['wrong_answers']}, wrong facts {m['clean_unfiltered']['total_wrong_facts']}, calls {m['clean_unfiltered']['total_physical_calls']}",
        f"- Clean filtered (pair-gain): retained {cf['retained_of_190']}/190 (lost {cf['coverage_lost_of_190']}), missing {cf['missing']}, explicit conflict {cf['explicit_conflicts']}, wrong answers {cf['wrong_answers']}, wrong facts {cf['total_wrong_facts']}, calls {cf['total_physical_calls']}",
        f"- Paired vs J127: J128 {vs['j128_retained_of_190']}/190 vs J127 {vs['j127_retained_of_190']}/190 (gained {vs['gained']}, lost {vs['lost']}, net {vs['net_delta']:+d})",
        f"- Swap filtered (pair-gain): {sf['count']} swaps, wrong answers {sf['wrong_answers']}, wrong facts {sf['total_wrong_facts']}, missing {sf['missing']}, explicit conflict {sf['explicit_conflicts']}, calls {sf['total_physical_calls']}",
        f"- All 1687 J102 transpositions (filter alone): {at['false_links_retained']}/{at['false_opportunities']} false links retained ({at['swaps_with_false_retained']} swaps), {at['total_unrelated_losses']} unrelated losses ({at['swaps_with_unrelated_losses']} swaps)",
        f"- Compilation cost (separate from physical calls): clean filter checked {m['compilation_cost']['clean_filter']['pairs_checked']} pairs ({m['compilation_cost']['clean_filter']['accepted_fwd_links']}/{m['compilation_cost']['clean_filter']['total_fwd_links']} fwd links accepted); swap filter checked {m['compilation_cost']['swap_filter_total_pairs_checked']} pairs; all-transpositions checked {at['total_pairs_checked']} pairs",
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
    parser = argparse.ArgumentParser(description="J128 pair-gain benchmark")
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
