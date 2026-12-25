"""J150-role-pools: Stabilize J102 competitors using independent paired role assignments.

Single change before J102:
1. On current untyped forward pairs, run J98 exactly as J143.
2. For any hub with two forward edges and two distinct J98 assignments reversing
   the stored actions, exchange the two destinations (updating reciprocal entries
   too) ONLY in a scratch store for computing J102 mutual eligible forward IDs.
3. Intersect eligible forward IDs with actual current forward IDs (full action,
   source, and destination).
4. Rebuild the reciprocal filtered table from that intersection (from raw_store,
   never scratch_store).

All other logic including raw goals, J146, and J148 is unchanged.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.role_pools \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments import fact_quarantine as fq
from experiments import coherent_store as c102
from experiments import goal_presence as gp
from experiments import goal_role_veto as rv
from experiments import lexical_alignment as l95
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import quarantine_impact as qi
from experiments import reason_stream as r131
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import union_hubs as uh
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J150-role-pools"
DEFAULT_ATLAS_PATH = qi.DEFAULT_ATLAS_PATH
DEFAULT_J102_PATH = qi.DEFAULT_J102_PATH
DEFAULT_J107_PATH = qi.DEFAULT_J107_PATH
DEFAULT_J144_PATH = qi.DEFAULT_J144_PATH
DEFAULT_J148_PATH = qi.DEFAULT_J148_PATH
DEFAULT_J149_PATH = qi.DEFAULT_JSON_OUT
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "role-pools.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "role-pools.md"
JSON_SIZE_LIMIT = 900_000

_OUT_CHAR = {"correct": "c", "wrong": "w", "abstain": "a"}


def build_role_pool_scratch_store(
    raw_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    reassigned_by_pair: dict[tuple[str, str], int | None],
) -> tuple[dict[tuple[int, str], str], dict[str, Any]]:
    """Build a scratch store swapping destinations for hubs with reversed J98 pairs.

    For any hub with exactly two forward edges having distinct stored actions
    where J98 returns two distinct assignments reversing those stored actions,
    exchange the two destinations and update their reciprocal entries ONLY in
    the returned scratch store.
    """
    fwd_set = {int(a) for a in forward_actions}
    by_hub: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
    for (act, src_k), dst_sp in sorted(raw_store.items()):
        act_i = int(act)
        if act_i in fwd_set:
            by_hub[str(src_k)].append((act_i, str(src_k), nav.key(dst_sp), str(dst_sp)))

    scratch = dict(raw_store)
    reassigned_hubs: list[str] = []
    reassigned_fwd_tuples: list[tuple[int, str, str]] = []
    reassigned_fwd_ids: list[str] = []
    reassigned_entry_keys: list[tuple[int, str]] = []

    for hub_k, edges in sorted(by_hub.items()):
        if len(edges) != 2:
            continue
        edges_sorted = sorted(edges, key=lambda e: (e[0], e[2]))
        (a0, _, d0_k, d0_sp), (a1, _, d1_k, d1_sp) = edges_sorted
        if a0 == a1:
            continue
        j0 = reassigned_by_pair.get((hub_k, d0_k))
        j1 = reassigned_by_pair.get((hub_k, d1_k))
        if j0 is None or j1 is None or int(j0) == int(j1):
            continue
        if int(j0) != a1 or int(j1) != a0:
            continue

        inv_a0 = int(inverse_map[a0])
        inv_a1 = int(inverse_map[a1])
        rev_0_sp = raw_store[(inv_a0, d0_k)]
        rev_1_sp = raw_store[(inv_a1, d1_k)]

        # Exchange destinations and update reciprocal entries in scratch only.
        if nav.key(rev_0_sp) != hub_k or nav.key(rev_1_sp) != hub_k:
            raise ValueError("Inconsistent reciprocal source")
        del scratch[inv_a0, d0_k], scratch[inv_a1, d1_k]
        if (inv_a0, d1_k) in scratch or (inv_a1, d0_k) in scratch:
            raise ValueError("Role exchange would overwrite another reciprocal")
        scratch[(a0, hub_k)] = d1_sp
        scratch[(a1, hub_k)] = d0_sp
        scratch[(inv_a0, d1_k)] = rev_1_sp
        scratch[(inv_a1, d0_k)] = rev_0_sp

        reassigned_hubs.append(hub_k)
        reassigned_fwd_tuples.extend([(a0, hub_k, d0_k), (a1, hub_k, d1_k)])
        reassigned_fwd_ids.extend([f"{a0}:{hub_k}->{d0_k}", f"{a1}:{hub_k}->{d1_k}"])
        reassigned_entry_keys.extend([(a0, hub_k), (a1, hub_k), (inv_a0, d0_k), (inv_a1, d1_k)])

    info = {
        "reassigned_hubs": reassigned_hubs,
        "reassigned_fwd_tuples": sorted(reassigned_fwd_tuples),
        "reassigned_fwd_ids": sorted(reassigned_fwd_ids),
        "reassigned_entry_keys": sorted(set(reassigned_entry_keys)),
    }
    return scratch, info


def filter_store_j102_with_role_pools(
    raw_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    reassigned_by_pair: dict[tuple[str, str], int | None],
) -> tuple[dict[tuple[int, str], str], list[str], dict[str, Any]]:
    """Compute J102 mutual eligible forward IDs on scratch, intersect with raw, rebuild reciprocal."""
    fwd_set = {int(a) for a in forward_actions}
    scratch_store, pool_info = build_role_pool_scratch_store(
        raw_store, inverse_map, forward_actions, reassigned_by_pair
    )
    coh = c102.precompute_action_coherence(
        scratch_store, inverse_map, forward_actions, by_key, collisions
    )
    eligible_fwd = set(coh["mutual_eligible"])
    actual_fwd = {
        (int(a), str(sk), nav.key(dr))
        for (a, sk), dr in raw_store.items()
        if int(a) in fwd_set
    }
    intersection = eligible_fwd & actual_fwd
    scratch_only = eligible_fwd - actual_fwd

    filtered = c102.filter_reciprocal_store(
        raw_store, inverse_map, forward_actions, intersection
    )
    accepted_ids = sorted(
        f"{a}:{sk}->{nav.key(dr)}"
        for (a, sk), dr in filtered.items()
        if int(a) in fwd_set
    )

    reassigned_withheld_ok = all(
        ek not in filtered for ek in pool_info["reassigned_entry_keys"]
    )
    scratch_only_excluded_ok = all(
        (a, sk) not in filtered or nav.key(filtered[(a, sk)]) != dk
        for (a, sk, dk) in scratch_only
    )
    audit = {
        "n_reassigned_hubs": len(pool_info["reassigned_hubs"]),
        "reassigned_hubs": pool_info["reassigned_hubs"],
        "reassigned_fwd_ids": pool_info["reassigned_fwd_ids"],
        "n_eligible_scratch": len(eligible_fwd),
        "n_actual_fwd": len(actual_fwd),
        "n_intersection": len(intersection),
        "n_scratch_only": len(scratch_only),
        "n_accepted_fwd": len(accepted_ids),
        "reassigned_withheld_ok": reassigned_withheld_ok,
        "scratch_only_excluded_ok": scratch_only_excluded_ok,
    }
    return filtered, accepted_ids, audit


def rebuild_context_with_role_pools(
    base_ctx: dict[str, Any],
    raw_store: dict[tuple[int, str], str],
    forward_actions: list[int],
    local_means: dict[int, float],
    centroids_static: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    key_to_spelling: dict[str, str],
    select_fn: Any = o98.select_with_outer_rule,
    *,
    shuffle_seed: int = rv.SHUFFLE_SEED,
) -> tuple[dict[str, Any], list[str], dict[str, Any], dict[str, Any]]:
    """Run J98 on current untyped forward pairs, then J102 with scratch role pools + J131."""
    inverse_map = base_ctx["inverse_map"]
    raw_fwd_ids = sorted(us._forward_link_ids(raw_store, forward_actions))
    reassigned_by_pair = rv.run_j98_on_raw_world(
        raw_fwd_ids,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        select_fn,
        shuffle_seed=shuffle_seed,
    )
    filtered_store, accepted_ids, pool_audit = filter_store_j102_with_role_pools(
        raw_store, inverse_map, forward_actions, by_key, collisions, reassigned_by_pair
    )
    tombstone_table, tombstone_stats = r131.build_tombstone_table(raw_store, filtered_store)
    # Double-check both directions are withheld in tombstone_table for reassigned edges.
    for ek in (
        [(int(a), str(sk)) for a, sk, _dk in (
            (int(eid.split(":", 1)[0]), eid.split(":", 1)[1].split("->", 1)[0], eid.split("->", 1)[1])
            for eid in pool_audit["reassigned_fwd_ids"]
        )]
        + [(int(inverse_map[int(eid.split(":", 1)[0])]), eid.split("->", 1)[1])
           for eid in pool_audit["reassigned_fwd_ids"]]
    ):
        if tombstone_table.get(ek) != (None, True):
            pool_audit["reassigned_withheld_ok"] = False

    rebuilt_ctx = dict(base_ctx)
    rebuilt_ctx["tombstone_table"] = tombstone_table
    rebuilt_ctx["goal_lookup_raw"] = sr.a127._make_lookup(raw_store)
    return rebuilt_ctx, accepted_ids, pool_audit, tombstone_stats


def _summarize_vs_j149(
    j149_world: dict[str, Any],
    j149_clean: list[dict[str, Any]],
    j150_records: list[dict[str, Any]],
) -> dict[str, Any]:
    ov_map = {ov["i"]: {k: v for k, v in ov.items() if k != "i"} for ov in j149_world["overrides"]}
    trans: Counter[str] = Counter()
    changed_vs_j149 = 0
    for i, cur in enumerate(j150_records):
        prev = ov_map.get(i, j149_clean[i])
        trans[f"{prev['out']}->{cur['out']}"] += 1
        if not qi.responses_equal(prev, cur):
            changed_vs_j149 += 1
    return {
        "changed_vs_j149": changed_vs_j149,
        "transitions_vs_j149": dict(sorted(trans.items())),
    }


def run_experiment(
    data_root: Path,
    *,
    atlas_path: Path = DEFAULT_ATLAS_PATH,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j144_path: Path = DEFAULT_J144_PATH,
    j148_path: Path = DEFAULT_J148_PATH,
    j149_path: Path = DEFAULT_J149_PATH,
) -> dict[str, Any]:
    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    inverse_map = ctx["inverse_map"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], inverse_map
    )
    forward_actions = sorted((int(h2l_a), int(h2l_b)))

    local_bags, _startup = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)
    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }
    by_key, collisions = s97.load_static_name_vectors(root)
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))
    key_to_spelling = rv.build_key_to_spelling(full_evidence)
    untyped_pairs: list[tuple[str, str]] = [
        (str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]
    ] + [
        (str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]
    ]

    j107_requests = us._load_external_requests(j107_path)
    vocab_set: set[str] = set()
    for a, b in untyped_pairs:
        vocab_set.add(a)
        vocab_set.add(b)
    for r in j107_requests:
        vocab_set.add(r["source"])
        vocab_set.add(r["exemplar"])
    vocab_words = sorted(vocab_set, key=lambda w: nav.key(w))
    clean_enumerated_store = sr.enumerate_raw_store(ctx["goal_lookup_raw"], vocab_words, n_actions)

    # Scorer-only clean J102 edges and atlas triples (never passed to policy).
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_clean_edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        j102_clean_edges[(act, sk)] = dk
        j102_clean_edges[(int(inverse_map[act]), dk)] = sk
    atlas_triples: list[list[str]] = json.loads(atlas_path.read_text(encoding="utf-8"))

    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}

    # --- 1. Fresh clean context with J150 role-pool J102 + J148 build-time quarantine ---
    clean_ctx_raw, clean_accepted_ids, clean_pool_audit, _cts = rebuild_context_with_role_pools(
        ctx,
        clean_enumerated_store,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
    )
    _cj143, _cunion, clean_comb_v, _cud, _cbstats = uh.build_combined_vetoed_dest_keys(
        clean_enumerated_store,
        clean_accepted_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
        nearest_cache=nearest_cache,
    )
    clean_q_table, clean_q_audit = fq.quarantine_tombstone_table(
        clean_ctx_raw["tombstone_table"],
        clean_enumerated_store,
        forward_actions,
        inverse_map,
        clean_comb_v,
    )
    clean_ctx = dict(clean_ctx_raw)
    clean_ctx["tombstone_table"] = clean_q_table
    clean_presence = gp.live_presence_keys(clean_q_table)

    clean_cases_raw = [
        fq._run_case(
            system,
            r["source"],
            r["exemplar"],
            clean_ctx,
            clean_presence,
            clean_comb_v,
            r["expected"],
            j102_clean_edges,
            id_key="qid",
            case_id=r["qid"],
        )
        for r in j107_requests
    ]
    clean_compact = [fq._compact_case(c, id_key="qid") for c in clean_cases_raw]
    clean_summary = fq._summarize_cases(clean_cases_raw)
    clean_out_mask = "".join(_OUT_CHAR[c["out"]] for c in clean_compact)
    clean_hops = [int(c["nf"]) if c["out"] == "correct" else 0 for c in clean_compact]

    j148_ref = json.loads(j148_path.read_text(encoding="utf-8"))
    j149_ref = json.loads(j149_path.read_text(encoding="utf-8"))
    clean_parity = fq._check_parity(clean_compact, j148_ref["records"]["j146_j143_clean"], "qid")

    # --- 2. All 330 requests in each of the 40 distinct J148 corrupt worlds ---
    j144_ref = json.loads(j144_path.read_text(encoding="utf-8"))
    distinct_worlds = qi._extract_distinct_worlds(j144_ref)
    assert len(distinct_worlds) == len(set(distinct_worlds))

    agg_touched = qi._empty_bucket()
    agg_unrelated = qi._empty_bucket()
    agg_vs_j149_trans: Counter[str] = Counter()
    agg_changed_vs_j149 = 0
    world_results: dict[str, dict[str, Any]] = {}
    pool_changes_per_world: dict[str, dict[str, Any]] = {}

    for a_key, b_key in distinct_worlds:
        wstr = f"{a_key}|{b_key}"
        a_sp = key_to_spelling.get(a_key, a_key)
        b_sp = key_to_spelling.get(b_key, b_key)
        swapped_store = sr.relabel_raw_store(clean_enumerated_store, a_sp, b_sp)
        rebuilt_ctx_raw, accepted_ids, pool_audit, _ts = rebuild_context_with_role_pools(
            ctx,
            swapped_store,
            forward_actions,
            local_means,
            centroids_static,
            by_key,
            collisions,
            key_to_spelling,
            o98.select_with_outer_rule,
        )
        _j143_v, _union_v, comb_v, _u_det, _b_st = uh.build_combined_vetoed_dest_keys(
            swapped_store,
            accepted_ids,
            forward_actions,
            local_means,
            centroids_static,
            by_key,
            collisions,
            key_to_spelling,
            o98.select_with_outer_rule,
            nearest_cache=nearest_cache,
        )
        q_table, q_audit = fq.quarantine_tombstone_table(
            rebuilt_ctx_raw["tombstone_table"],
            swapped_store,
            forward_actions,
            inverse_map,
            comb_v,
        )
        rebuilt_ctx = dict(rebuilt_ctx_raw)
        rebuilt_ctx["tombstone_table"] = q_table
        rebuilt_presence = gp.live_presence_keys(q_table)

        t_keys = qi.touched_entity_keys(atlas_triples, a_key, b_key)
        wt = qi._empty_bucket()
        wu = qi._empty_bucket()
        t_chars: list[str] = []
        chg_chars: list[str] = []
        out_chars: list[str] = []
        diff_indices: list[int] = []
        overrides: list[dict[str, Any]] = []
        world_records: list[dict[str, Any]] = []

        for idx, (r, cc) in enumerate(zip(j107_requests, clean_compact, strict=True)):
            cur_raw = fq._run_case(
                system,
                r["source"],
                r["exemplar"],
                rebuilt_ctx,
                rebuilt_presence,
                comb_v,
                r["expected"],
                j102_clean_edges,
                id_key="qid",
                case_id=r["qid"],
            )
            cur = fq._compact_case(cur_raw, id_key="qid")
            world_records.append(cur)
            touched = qi.is_request_touched(r["source"], r["exemplar"], t_keys)
            changed = not qi.responses_equal(cc, cur)
            t_chars.append("1" if touched else "0")
            chg_chars.append("1" if changed else "0")
            out_chars.append(_OUT_CHAR[cur["out"]])
            qi._add_to_bucket(wt if touched else wu, cc, cur, changed)
            if changed:
                diff_indices.append(idx)
            if cur != cc:
                ov = {"i": idx}
                ov.update(cur)
                overrides.append(ov)

        vs_j149 = _summarize_vs_j149(j149_ref["worlds"][wstr], j149_ref["clean_records"], world_records)
        agg_changed_vs_j149 += vs_j149["changed_vs_j149"]
        agg_vs_j149_trans.update(vs_j149["transitions_vs_j149"])

        qi._merge_buckets(agg_touched, wt)
        qi._merge_buckets(agg_unrelated, wu)
        world_results[wstr] = {
            "audit": q_audit,
            "touched_mask": "".join(t_chars),
            "changed_mask": "".join(chg_chars),
            "out_mask": "".join(out_chars),
            "touched": qi._finalize_bucket(wt),
            "unrelated": qi._finalize_bucket(wu),
            "diff_indices": diff_indices,
            "overrides": overrides,
        }
        pool_changes_per_world[wstr] = {
            **pool_audit,
            **vs_j149,
        }

    touched_final = qi._finalize_bucket(agg_touched)
    unrelated_final = qi._finalize_bucket(agg_unrelated)
    n_worlds = len(world_results)
    n_reqs = len(j107_requests)
    total_corrupt = sum(w["touched"]["total"] + w["unrelated"]["total"] for w in world_results.values())

    all_audits = [clean_q_audit, *(w["audit"] for w in world_results.values())]
    all_pool_audits = [clean_pool_audit, *(pool_changes_per_world[k] for k in sorted(pool_changes_per_world))]

    gates = {
        "complete_distinct_coverage": (
            n_reqs == 330
            and n_worlds == 40
            and total_corrupt == 13200
            and set(world_results.keys()) == set(j148_ref["quarantine_audit"]["corrupt_worlds"].keys())
        ),
        "clean_parity_with_j148": (
            clean_parity["ok"] and clean_summary["correct"] == j148_ref["summaries"]["j146_j143_clean"]["correct"]
        ),
        "nonzero_unrelated_correct_per_world": all(
            w["unrelated"]["correct"] > 0 for w in world_results.values()
        ),
        "exact_unrelated_response_parity": (
            unrelated_final["changed"] == 0
            and all(w["unrelated"]["changed"] == 0 for w in world_results.values())
        ),
        "zero_wrong_answers_everywhere": (
            clean_summary["wrong"] == 0
            and touched_final["wrong"] == 0
            and unrelated_final["wrong"] == 0
        ),
        "zero_wrong_facts_everywhere": (
            clean_summary["wrong_facts"] == 0
            and touched_final["wrong_facts"] == 0
            and unrelated_final["wrong_facts"] == 0
        ),
        "ordered_visual_coverage": (
            clean_summary["visuals_ok"]
            and touched_final["visuals_ok"]
            and unrelated_final["visuals_ok"]
        ),
        "one_membership_per_goal_read": (
            clean_summary["one_membership_per_read"]
            and touched_final["one_membership_per_read"]
            and unrelated_final["one_membership_per_read"]
        ),
        "quarantine_support_invariants": all(
            a["support_unchanged"] and a["unrelated_unchanged"] and a["asymmetric"] == 0
            for a in all_audits
        ),
        "no_scratch_only_edges_served": all(a["scratch_only_excluded_ok"] for a in all_pool_audits),
        "reassigned_edges_withheld_both_directions": all(a["reassigned_withheld_ok"] for a in all_pool_audits),
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": rv.SHUFFLE_SEED,
            "forward_actions": forward_actions,
            "n_requests": n_reqs,
            "n_worlds": n_worlds,
            "n_corrupt_evals": total_corrupt,
            "cold_no_reply": True,
        },
        "request_ids": [r["qid"] for r in j107_requests],
        "clean_records": clean_compact,
        "clean_out_mask": clean_out_mask,
        "clean_hops": clean_hops,
        "clean_audit": clean_q_audit,
        "clean_pool_audit": clean_pool_audit,
        "clean_summary": clean_summary,
        "clean_parity": clean_parity,
        "aggregate": {
            "touched": touched_final,
            "unrelated": unrelated_final,
            "changed_vs_j149": agg_changed_vs_j149,
            "transitions_vs_j149": dict(sorted(agg_vs_j149_trans.items())),
        },
        "pool_changes_per_world": dict(sorted(pool_changes_per_world.items())),
        "worlds": dict(sorted(world_results.items())),
        "gates": gates,
        "disclosures": [
            "Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.",
            "Selected repeated faults: uses J148's 40 distinct corrupt worlds where at least one swapped direction had aa=1.",
            "Post-compilation relabeling and build-time role-pool scratch + quarantine only (no upstream re-induction).",
            "Development suite; no generalization claims beyond this compiled store.",
        ],
    }


def _render_md(data: dict[str, Any]) -> str:
    g = data["gates"]
    cfg = data["config"]
    cs = data["clean_summary"]
    at = data["aggregate"]["touched"]
    au = data["aggregate"]["unrelated"]
    lines = [
        f"# {data['experiment']}",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Requests per world: `{cfg['n_requests']}`, distinct corrupt worlds: `{cfg['n_worlds']}`",
        f"- Total corrupt evaluations: `{cfg['n_corrupt_evals']}`",
        f"- Clean summary: correct=`{cs['correct']}`, wrong=`{cs['wrong']}`, abstain=`{cs['abstain']}`, wrong_facts=`{cs['wrong_facts']}`",
        "",
        "## Aggregate Impact (40 worlds x 330 requests = 13,200)",
        "| Partition | Total | Correct | Wrong | Abstain | Changed | Lost 1h | Lost 2h | Gained 1h | Gained 2h | Wrong Facts | Callbacks | Mem Checks | Raw Reads | Visuals OK |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, b in (("touched", at), ("unrelated", au)):
        lines.append(
            f"| `{name}` | {b['total']} | {b['correct']} | {b['wrong']} | {b['abstain']} | "
            f"{b['changed']} | {b['lost_1hop']} | {b['lost_2hop']} | {b['gained_1hop']} | "
            f"{b['gained_2hop']} | {b['wrong_facts']} | {b['callbacks']} | {b['membership_checks']} | "
            f"{b['raw_reads']} | {b['visuals_ok']} |"
        )

    lines.extend(["", "## Transitions (clean -> corrupt)"])
    lines.append(f"- `touched`: `{at['transitions']}`")
    lines.append(f"- `unrelated`: `{au['transitions']}`")
    lines.append(f"- `vs_j149` changed: `{data['aggregate']['changed_vs_j149']}`")
    lines.append(f"- `vs_j149` transitions: `{data['aggregate']['transitions_vs_j149']}`")

    lines.extend(["", "## Gates"])
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", "## Pool Changes Summary"])
    reassigned_worlds = sum(1 for v in data["pool_changes_per_world"].values() if v["n_reassigned_hubs"] > 0)
    lines.append(f"- Worlds with reassigned hubs: `{reassigned_worlds}` / `{cfg['n_worlds']}`")
    for wstr, info in sorted(data["pool_changes_per_world"].items()):
        if info["n_reassigned_hubs"] > 0 or info["changed_vs_j149"] > 0:
            lines.append(
                f"  - `{wstr}`: reassigned_hubs={info['reassigned_hubs']} "
                f"scratch_only={info['n_scratch_only']} changed_vs_j149={info['changed_vs_j149']}"
            )

    lines.extend(["", "## Disclosures"])
    for d in data["disclosures"]:
        lines.append(f"- {d}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args()

    result = run_experiment(args.data_root)
    payload = json.dumps(result, separators=(",", ":"))
    assert len(payload.encode("utf-8")) < JSON_SIZE_LIMIT, (
        f"JSON size {len(payload.encode('utf-8'))} exceeds limit {JSON_SIZE_LIMIT}"
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(payload, encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(_render_md(result), encoding="utf-8")
    at = result["aggregate"]["touched"]
    au = result["aggregate"]["unrelated"]
    print(
        f"{EXPERIMENT}: pass={result['gates']['pass']} "
        f"worlds={result['config']['n_worlds']} evals={result['config']['n_corrupt_evals']} "
        f"touched_chg={at['changed']}/{at['total']} unrelated_chg={au['changed']}/{au['total']} "
        f"vs_j149={result['aggregate']['changed_vs_j149']} "
        f"bytes={len(payload.encode('utf-8'))}"
    )


if __name__ == "__main__":
    main()
