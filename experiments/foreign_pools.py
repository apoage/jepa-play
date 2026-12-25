"""J152-foreign-pools: Exclude foreign competitors with strong lexical role disagreement.

Single intervention AFTER J150 scratch swaps and BEFORE J102 scoring:
1. Build the J150 scratch store from current raw store + J98 reversed pairs.
2. Using J146 union-nearest hub lookup (cached by vocabulary), for each scratch
   destination whose strict union-nearest hub differs from its scratch source,
   compute J95 normalized LCP between nearest hub and destination using existing
   spelling rules.
3. Exclude that destination from its action's J102 competitor columns iff:
   - LCP strictly exceeds the higher of the two frozen local action means, AND
   - the current action has the strictly lower frozen local action mean.
   Missing/collision/tie keep. Preserve ALL source rows for reverse ranking.
   Never add candidates.
4. Intersect mutual-eligible triples with current raw forward triples and serve
   only reciprocal raw entries via J131 tombstones, as in J150.
5. Keep J146 combined veto on current raw and J148 reciprocal quarantine unchanged.

No live queries, no training, CPU only, deterministic.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.foreign_pools \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import coherent_store as c102
from experiments import fact_quarantine as fq
from experiments import lexical_alignment as l95
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import pool_sweep as ps
from experiments import reason_stream as r131
from experiments import role_pools as rp
from experiments import role_sweep as rs
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import union_hubs as uh
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J152-foreign-pools"
DEFAULT_J102_PATH = rp.DEFAULT_J102_PATH
DEFAULT_J107_PATH = rp.DEFAULT_J107_PATH
DEFAULT_J150_PATH = rp.DEFAULT_JSON_OUT
DEFAULT_J151_PATH = ps.DEFAULT_JSON_OUT
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "foreign-pools.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "foreign-pools.md"
JSON_SIZE_LIMIT = 900_000


def find_foreign_excluded_dests(
    scratch_store: dict[tuple[int, str], str],
    forward_actions: list[int],
    local_means: dict[int, float],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    key_to_spelling: dict[str, str],
    *,
    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] | None = None,
) -> tuple[dict[int, frozenset[str]], dict[str, Any]]:
    """Identify foreign destination keys to exclude from each action's J102 columns.

    For each scratch destination whose strict J146 union-nearest hub differs
    from its scratch source, compute J95 normalized LCP between nearest hub and
    destination using existing spelling rules. Exclude that destination from its
    action's competitor columns iff LCP strictly exceeds ``max(local_means)`` AND
    the current action has the strictly lower frozen local action mean.
    Missing, collision, and tie keep.
    """
    fwd_sorted = sorted(int(a) for a in forward_actions)
    fwd_set = set(fwd_sorted)
    excluded_by_act: dict[int, set[str]] = {a: set() for a in fwd_sorted}

    if len(fwd_sorted) != 2:
        return (
            {a: frozenset() for a in fwd_sorted},
            {"n_excluded": 0, "excluded_by_action": {str(a): [] for a in fwd_sorted}},
        )

    a0, a1 = fwd_sorted[0], fwd_sorted[1]
    m0 = float(local_means[a0])
    m1 = float(local_means[a1])
    high_mean = max(m0, m1)
    if m0 < m1:
        lower_action: int | None = a0
    elif m1 < m0:
        lower_action = a1
    else:
        lower_action = None

    if lower_action is None:
        return (
            {a: frozenset() for a in fwd_sorted},
            {"n_excluded": 0, "excluded_by_action": {str(a): [] for a in fwd_sorted}},
        )

    source_keys = frozenset(
        nav.key(str(src_k))
        for (act, src_k) in scratch_store
        if int(act) in fwd_set
    )
    dest_keys = frozenset(
        nav.key(str(dst_sp))
        for (act, _src_k), dst_sp in scratch_store.items()
        if int(act) in fwd_set
    )
    cache_key = (source_keys, dest_keys)
    if nearest_cache is not None and cache_key in nearest_cache:
        nearest_map = nearest_cache[cache_key]
    else:
        nearest_map = uh.compute_nearest_hubs(source_keys, dest_keys, by_key, collisions)
        if nearest_cache is not None:
            nearest_cache[cache_key] = nearest_map

    for (act, src_k), dst_sp in sorted(scratch_store.items()):
        act_i = int(act)
        if act_i != lower_action:
            continue
        sk = nav.key(str(src_k))
        dk = nav.key(str(dst_sp))
        nn = nearest_map.get(dk)
        if nn is None or nn.get("status") != "ok":
            continue
        nearest_hub = nn.get("nearest_hub")
        if nearest_hub is None or nearest_hub == sk:
            continue
        hub_sp = key_to_spelling.get(nearest_hub, nearest_hub)
        dst_spell = key_to_spelling.get(dk, str(dst_sp))
        lcp = l95.normalized_lcp_score([(hub_sp, dst_spell)])
        if lcp > high_mean:
            excluded_by_act[act_i].add(dk)

    frozen = {a: frozenset(excluded_by_act[a]) for a in fwd_sorted}
    info = {
        "n_excluded": sum(len(s) for s in frozen.values()),
        "excluded_by_action": {str(a): sorted(frozen[a]) for a in fwd_sorted},
        "lower_action": lower_action,
        "high_mean": high_mean,
    }
    return frozen, info


def precompute_action_coherence_excluding_dests(
    reciprocal_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    excluded_dests_by_action: dict[int, frozenset[str]],
) -> dict[str, Any]:
    """Same as J102 ``precompute_action_coherence``, minus excluded competitor columns.

    Preserves ALL source rows for reverse ranking. Never adds candidates.
    """
    action_data: dict[int, dict[str, Any]] = {}
    forward_eligible: set[tuple[int, str, str]] = set()
    mutual_eligible: set[tuple[int, str, str]] = set()

    for act_i in sorted(int(a) for a in forward_actions):
        excluded = excluded_dests_by_action.get(act_i, frozenset())
        src_keys = sorted({src_k for (a, src_k) in reciprocal_store if a == act_i})
        dst_keys = sorted(
            {
                nav.key(dst_raw)
                for (a, _src_k), dst_raw in reciprocal_store.items()
                if a == act_i and nav.key(dst_raw) not in excluded
            }
        )

        src_missing = [k for k in src_keys if k not in by_key and k not in collisions]
        src_ambiguous = [k for k in src_keys if k in collisions]
        dst_missing = [k for k in dst_keys if k not in by_key and k not in collisions]
        dst_ambiguous = [k for k in dst_keys if k in collisions]

        src_vecs = [by_key.get(k) for k in src_keys]
        dst_vecs = [by_key.get(k) for k in dst_keys]

        n_src = len(src_keys)
        n_dst = len(dst_keys)
        sim_matrix: list[list[float | None]] = []
        for s_vec in src_vecs:
            row: list[float | None] = []
            for d_vec in dst_vecs:
                if s_vec is None or d_vec is None:
                    row.append(None)
                else:
                    row.append(float(np.dot(s_vec, d_vec)))
            sim_matrix.append(row)

        fwd_top1: list[int | None] = [
            c102._strict_top1_index(sim_matrix[i]) for i in range(n_src)
        ]
        bwd_top1: list[int | None] = [
            c102._strict_top1_index([sim_matrix[i][j] for i in range(n_src)])
            for j in range(n_dst)
        ]

        for i, src_k in enumerate(src_keys):
            j_best = fwd_top1[i]
            if j_best is not None:
                dst_k = dst_keys[j_best]
                forward_eligible.add((act_i, src_k, dst_k))
                if bwd_top1[j_best] == i:
                    mutual_eligible.add((act_i, src_k, dst_k))

        action_data[act_i] = {
            "action": act_i,
            "inverse_action": int(inverse_map[act_i]),
            "sources": src_keys,
            "dests": dst_keys,
            "src_missing": src_missing,
            "src_ambiguous": src_ambiguous,
            "dst_missing": dst_missing,
            "dst_ambiguous": dst_ambiguous,
            "fwd_top1": fwd_top1,
            "bwd_top1": bwd_top1,
            "sim_matrix": sim_matrix,
        }

    return {
        "by_action": action_data,
        "forward_eligible": forward_eligible,
        "mutual_eligible": mutual_eligible,
    }


def filter_store_j102_with_foreign_pools(
    raw_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    local_means: dict[int, float],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    key_to_spelling: dict[str, str],
    reassigned_by_pair: dict[tuple[str, str], int | None],
    *,
    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] | None = None,
) -> tuple[dict[tuple[int, str], str], list[str], dict[str, Any]]:
    """J150 scratch swap + J152 foreign competitor exclusion before J102 scoring."""
    fwd_set = {int(a) for a in forward_actions}
    scratch_store, pool_info = rp.build_role_pool_scratch_store(
        raw_store, inverse_map, forward_actions, reassigned_by_pair
    )
    excluded_by_action, foreign_info = find_foreign_excluded_dests(
        scratch_store,
        forward_actions,
        local_means,
        by_key,
        collisions,
        key_to_spelling,
        nearest_cache=nearest_cache,
    )
    coh = precompute_action_coherence_excluding_dests(
        scratch_store, inverse_map, forward_actions, by_key, collisions, excluded_by_action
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
        "n_foreign_excluded": foreign_info["n_excluded"],
        "foreign_excluded_by_action": foreign_info["excluded_by_action"],
        "n_eligible_scratch": len(eligible_fwd),
        "n_actual_fwd": len(actual_fwd),
        "n_intersection": len(intersection),
        "n_scratch_only": len(scratch_only),
        "n_accepted_fwd": len(accepted_ids),
        "reassigned_withheld_ok": reassigned_withheld_ok,
        "scratch_only_excluded_ok": scratch_only_excluded_ok,
    }
    return filtered, accepted_ids, audit


def rebuild_context_with_foreign_pools(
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
    shuffle_seed: int = rp.rv.SHUFFLE_SEED,
    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], list[str], dict[str, Any], dict[str, Any]]:
    """Run J98 on current untyped forward pairs, then J102 with foreign-pool exclusion + J131."""
    inverse_map = base_ctx["inverse_map"]
    raw_fwd_ids = sorted(us._forward_link_ids(raw_store, forward_actions))
    reassigned_by_pair = rp.rv.run_j98_on_raw_world(
        raw_fwd_ids,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        select_fn,
        shuffle_seed=shuffle_seed,
    )
    filtered_store, accepted_ids, pool_audit = filter_store_j102_with_foreign_pools(
        raw_store,
        inverse_map,
        forward_actions,
        local_means,
        by_key,
        collisions,
        key_to_spelling,
        reassigned_by_pair,
        nearest_cache=nearest_cache,
    )
    tombstone_table, tombstone_stats = r131.build_tombstone_table(raw_store, filtered_store)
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


def _empty_vs_j151() -> dict[str, int]:
    return {
        "fwd_recovered": 0,
        "fwd_new_loss": 0,
        "fwd_new_gain": 0,
        "fwd_gain_lost": 0,
        "rev_recovered": 0,
        "rev_new_loss": 0,
        "rev_new_gain": 0,
        "rev_gain_lost": 0,
        "goal_recovered": 0,
        "goal_new_loss": 0,
        "goal_new_gain": 0,
        "goal_gain_lost": 0,
    }


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j150_path: Path = DEFAULT_J150_PATH,
    j151_path: Path = DEFAULT_J151_PATH,
) -> dict[str, Any]:
    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    inverse_map = ctx["inverse_map"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], inverse_map
    )
    forward_actions = sorted((int(h2l_a), int(h2l_b)))
    fwd_set = set(forward_actions)

    local_bags, _startup = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)
    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }
    by_key, collisions = s97.load_static_name_vectors(root)
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))
    key_to_spelling = rp.rv.build_key_to_spelling(full_evidence)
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

    orig_fwd_links: list[tuple[int, str, str]] = sorted(
        (int(act), str(src_k), nav.key(dst_sp))
        for (act, src_k), dst_sp in clean_enumerated_store.items()
        if int(act) in fwd_set
    )

    j102_ref = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_links = {
        (int(entry["action"]), nav.key(entry["pair"][0]), nav.key(entry["pair"][1]))
        for entry in j102_ref["clean_links"]
    }
    clean_matches_j102 = set(orig_fwd_links) == j102_links and len(orig_fwd_links) == 83

    j150_ref = json.loads(j150_path.read_text(encoding="utf-8"))
    j150_selected_keys = set(j150_ref["worlds"].keys())
    j150_clean_live_fwd = (
        int(j150_ref["clean_audit"]["n_keys"]) // 2
        - int(j150_ref["clean_audit"]["n_vetoed_fwd_links"])
    )

    j151_ref = json.loads(j151_path.read_text(encoding="utf-8"))
    j151_clean = j151_ref["clean"]
    j151_worlds_map = {(w["a"], w["b"]): w for w in j151_ref["worlds"]}

    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}

    # --- 1. Clean world ---
    clean_ctx_raw, clean_accepted_ids, clean_pool_audit, _cts = rebuild_context_with_foreign_pools(
        ctx,
        clean_enumerated_store,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
        nearest_cache=nearest_cache,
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
    clean_val = ps.validate_tombstone_table(clean_q_table, clean_enumerated_store, inverse_map)

    clean_fwd_bits: list[str] = []
    clean_rev_bits: list[str] = []
    clean_goal_bits: list[str] = []
    for act, src_k, orig_dk in orig_fwd_links:
        inv_a = int(inverse_map[act])
        fwd_ok = clean_q_table.get((act, src_k)) == (clean_enumerated_store[(act, src_k)], False)
        rev_ok = clean_q_table.get((inv_a, orig_dk)) == (
            clean_enumerated_store[(inv_a, orig_dk)],
            False,
        )
        goal_ok = orig_dk not in clean_comb_v
        clean_fwd_bits.append("1" if fwd_ok else "0")
        clean_rev_bits.append("1" if rev_ok else "0")
        clean_goal_bits.append("1" if goal_ok else "0")

    clean_fwd_mask = "".join(clean_fwd_bits)
    clean_rev_mask = "".join(clean_rev_bits)
    clean_goal_mask = "".join(clean_goal_bits)
    clean_usable_fwd = clean_fwd_mask.count("1")
    clean_usable_rev = clean_rev_mask.count("1")

    clean_exact_eq_j151 = (
        clean_fwd_mask == j151_clean["fwd_mask"]
        and clean_rev_mask == j151_clean["rev_mask"]
        and clean_goal_mask == j151_clean["goal_mask"]
    )

    # --- 2. Exhaustive 44x39 cross-action destination swaps ---
    pool_a, pool_b = rs._build_dest_pools(clean_enumerated_store, forward_actions, key_to_spelling)
    expected_n_worlds = len(pool_a) * len(pool_b)

    part_all = ps._empty_partition()
    part_sel = ps._empty_partition()
    part_rem = ps._empty_partition()
    vs_j151 = _empty_vs_j151()
    world_records: list[dict[str, Any]] = []
    unrelated_change_examples: list[dict[str, Any]] = []
    altered_leak_examples: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    total_foreign_excluded = 0
    worlds_with_foreign_excluded = 0

    for ai, ea in enumerate(pool_a):
        for bi, eb in enumerate(pool_b):
            pair_key = (ea["dest_key"], eb["dest_key"])
            assert pair_key not in seen_pairs
            seen_pairs.add(pair_key)
            wstr = f"{ea['dest_key']}|{eb['dest_key']}"
            in_j150 = wstr in j150_selected_keys

            swapped_store = sr.relabel_raw_store(
                clean_enumerated_store, ea["spelling"], eb["spelling"]
            )
            rebuilt_ctx_raw, accepted_ids, pool_audit, _ts = rebuild_context_with_foreign_pools(
                ctx,
                swapped_store,
                forward_actions,
                local_means,
                centroids_static,
                by_key,
                collisions,
                key_to_spelling,
                o98.select_with_outer_rule,
                nearest_cache=nearest_cache,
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
            q_table, _q_audit = fq.quarantine_tombstone_table(
                rebuilt_ctx_raw["tombstone_table"],
                swapped_store,
                forward_actions,
                inverse_map,
                comb_v,
            )
            val = ps.validate_tombstone_table(q_table, swapped_store, inverse_map)

            n_ex = int(pool_audit["n_foreign_excluded"])
            total_foreign_excluded += n_ex
            if n_ex > 0:
                worlds_with_foreign_excluded += 1

            swapped_dests = {ea["dest_key"], eb["dest_key"]}
            swapped_hubs = {ea["hub_key"], eb["hub_key"]}
            j151_w = j151_worlds_map[(ai, bi)]

            w_stats = ps._empty_partition()
            w_stats["support_ok"] = val["exact_keys"]
            w_stats["asymmetric"] = val["asymmetric"]
            w_stats["invented"] = val["invented"]
            w_stats["scratch_only_excluded_ok"] = pool_audit["scratch_only_excluded_ok"]
            w_stats["reassigned_withheld_ok"] = pool_audit["reassigned_withheld_ok"]

            fwd_bits: list[str] = []
            rev_bits: list[str] = []
            goal_bits: list[str] = []

            for idx, (act, src_k, orig_dk) in enumerate(orig_fwd_links):
                inv_a = int(inverse_map[act])
                cur_dst = swapped_store[(act, src_k)]
                cur_dk = nav.key(cur_dst)
                fwd_ok = q_table.get((act, src_k)) == (cur_dst, False)
                rev_ok = q_table.get((inv_a, cur_dk)) == (swapped_store[(inv_a, cur_dk)], False)
                goal_ok = cur_dk not in comb_v

                fwd_bits.append("1" if fwd_ok else "0")
                rev_bits.append("1" if rev_ok else "0")
                goal_bits.append("1" if goal_ok else "0")

                if orig_dk in swapped_dests:
                    w_stats["n_altered_links"] += 1
                    if not fwd_ok:
                        w_stats["altered_fwd_withheld"] += 1
                    if not rev_ok:
                        w_stats["altered_rev_withheld"] += 1
                    if not goal_ok:
                        w_stats["altered_goal_vetoed"] += 1
                    if (fwd_ok or rev_ok or goal_ok) and len(altered_leak_examples) < 20:
                        altered_leak_examples.append({
                            "w": wstr,
                            "link": idx,
                            "fwd_ok": fwd_ok,
                            "rev_ok": rev_ok,
                            "goal_ok": goal_ok,
                        })

                if src_k not in swapped_hubs:
                    w_stats["n_unrelated_links"] += 1
                    cf = clean_fwd_mask[idx] == "1"
                    cr = clean_rev_mask[idx] == "1"
                    cg = clean_goal_mask[idx] == "1"
                    pf = j151_w["f"][idx] == "1"
                    pr = j151_w["r"][idx] == "1"
                    pg = j151_w["g"][idx] == "1"

                    for kind, cur_v, prev_v, cln_v in (
                        ("fwd", fwd_ok, pf, cf),
                        ("rev", rev_ok, pr, cr),
                        ("goal", goal_ok, pg, cg),
                    ):
                        if cur_v != cln_v:
                            if cur_v:
                                w_stats[f"unrelated_{kind}_gains"] += 1
                            else:
                                w_stats[f"unrelated_{kind}_losses"] += 1
                            if len(unrelated_change_examples) < 20:
                                unrelated_change_examples.append({
                                    "w": wstr,
                                    "link": idx,
                                    "kind": kind,
                                    "clean": int(cln_v),
                                    "cur": int(cur_v),
                                })
                        if cur_v != prev_v:
                            if cln_v and not prev_v and cur_v:
                                vs_j151[f"{kind}_recovered"] += 1
                            elif cln_v and prev_v and not cur_v:
                                vs_j151[f"{kind}_new_loss"] += 1
                            elif not cln_v and not prev_v and cur_v:
                                vs_j151[f"{kind}_new_gain"] += 1
                            elif not cln_v and prev_v and not cur_v:
                                vs_j151[f"{kind}_gain_lost"] += 1

            ps._merge_partition(part_all, w_stats)
            ps._merge_partition(part_sel if in_j150 else part_rem, w_stats)

            world_records.append({
                "a": ai,
                "b": bi,
                "s": int(in_j150),
                "x": n_ex,
                "f": "".join(fwd_bits),
                "r": "".join(rev_bits),
                "g": "".join(goal_bits),
            })

    gates = {
        "exact_clean_and_1716_coverage": (
            clean_matches_j102
            and len(world_records) == expected_n_worlds == 1716
            and len(seen_pairs) == 1716
            and part_sel["n_worlds"] == 40
            and part_rem["n_worlds"] == 1676
        ),
        "exact_clean_masks_equal_j151": clean_exact_eq_j151,
        "clean_64_of_83_matches_j150": (
            clean_usable_fwd == 64
            and clean_usable_rev == 64
            and clean_usable_fwd == j150_clean_live_fwd
        ),
        "all_3432_altered_withheld_both_ways": (
            part_all["n_altered_links"] == 3432
            and part_all["altered_fwd_withheld"] == 3432
            and part_all["altered_rev_withheld"] == 3432
        ),
        "all_3432_altered_vetoed_as_goals": (
            part_all["n_altered_links"] == 3432
            and part_all["altered_goal_vetoed"] == 3432
        ),
        "exact_unrelated_factual_parity": (
            part_all["n_unrelated_links"] == 135999
            and part_all["unrelated_fwd_gains"] == 0
            and part_all["unrelated_fwd_losses"] == 0
            and part_all["unrelated_rev_gains"] == 0
            and part_all["unrelated_rev_losses"] == 0
        ),
        "exact_unrelated_goal_parity": (
            part_all["n_unrelated_links"] == 135999
            and part_all["unrelated_goal_gains"] == 0
            and part_all["unrelated_goal_losses"] == 0
        ),
        "no_asymmetric_or_invented_values": (
            clean_val["asymmetric"] == 0
            and clean_val["invented"] == 0
            and part_all["asymmetric"] == 0
            and part_all["invented"] == 0
        ),
        "support_unchanged_vs_raw": (
            clean_val["exact_keys"]
            and part_all["support_ok"]
            and part_all["scratch_only_excluded_ok"]
            and part_all["reassigned_withheld_ok"]
        ),
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": rp.rv.SHUFFLE_SEED,
            "forward_actions": forward_actions,
            "local_means": {str(k): v for k, v in sorted(local_means.items())},
            "pool_a_size": len(pool_a),
            "pool_b_size": len(pool_b),
            "n_worlds": len(world_records),
            "n_selected_j150": part_sel["n_worlds"],
            "n_remaining": part_rem["n_worlds"],
            "n_orig_links": len(orig_fwd_links),
        },
        "pool_a": [e["dest_key"] for e in pool_a],
        "pool_b": [e["dest_key"] for e in pool_b],
        "orig_fwd_links": [f"{a}:{h}->{d}" for a, h, d in orig_fwd_links],
        "clean": {
            "fwd_mask": clean_fwd_mask,
            "rev_mask": clean_rev_mask,
            "goal_mask": clean_goal_mask,
            "usable_fwd": clean_usable_fwd,
            "usable_rev": clean_usable_rev,
            "usable_goal": clean_goal_mask.count("1"),
            "n_foreign_excluded": clean_pool_audit["n_foreign_excluded"],
            "foreign_excluded_by_action": clean_pool_audit["foreign_excluded_by_action"],
            "validation": clean_val,
            "pool_audit": {
                "n_reassigned_hubs": clean_pool_audit["n_reassigned_hubs"],
                "n_accepted_fwd": clean_pool_audit["n_accepted_fwd"],
                "n_scratch_only": clean_pool_audit["n_scratch_only"],
                "reassigned_withheld_ok": clean_pool_audit["reassigned_withheld_ok"],
                "scratch_only_excluded_ok": clean_pool_audit["scratch_only_excluded_ok"],
            },
            "quarantine_support_unchanged": clean_q_audit["support_unchanged"],
        },
        "exclusion_summary": {
            "clean_excluded": clean_pool_audit["n_foreign_excluded"],
            "total_world_exclusions": total_foreign_excluded,
            "worlds_with_exclusions": worlds_with_foreign_excluded,
        },
        "vs_j151": vs_j151,
        "partitions": {
            "all": part_all,
            "selected_40": part_sel,
            "remaining_1676": part_rem,
        },
        "unrelated_change_examples": unrelated_change_examples,
        "altered_leak_examples": altered_leak_examples,
        "gates": gates,
        "worlds": world_records,
        "disclosures": [
            "Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.",
            "Post-compilation relabeling and build-time foreign-pool exclusion + quarantine audit only.",
            "Development suite; no live query execution, no live response or generalization claims.",
        ],
    }


def _render_md(data: dict[str, Any]) -> str:
    g = data["gates"]
    cfg = data["config"]
    c = data["clean"]
    ex = data["exclusion_summary"]
    vj = data["vs_j151"]
    lines = [
        f"# {data['experiment']}",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Local action means: `{cfg['local_means']}`",
        f"- Pools: `{cfg['pool_a_size']} x {cfg['pool_b_size']}` = `{cfg['n_worlds']}` distinct worlds",
        f"- Partition: selected J150=`{cfg['n_selected_j150']}`, remaining=`{cfg['n_remaining']}`",
        f"- Clean usable links: fwd=`{c['usable_fwd']}/{cfg['n_orig_links']}`, rev=`{c['usable_rev']}/{cfg['n_orig_links']}`, goal_allowed=`{c['usable_goal']}/{cfg['n_orig_links']}`",
        f"- Clean foreign exclusions: `{ex['clean_excluded']}`",
        f"- World foreign exclusions: total=`{ex['total_world_exclusions']}` across `{ex['worlds_with_exclusions']}` worlds",
        "",
        "## Partition Summary",
        "| Partition | Worlds | Altered | Alt Fwd WH | Alt Rev WH | Alt Goal Veto | Unrel Links | Unrel Fwd +/− | Unrel Rev +/− | Unrel Goal +/− | Asym | Inv |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |",
    ]
    for name in ("all", "selected_40", "remaining_1676"):
        p = data["partitions"][name]
        lines.append(
            f"| `{name}` | {p['n_worlds']} | {p['n_altered_links']} | "
            f"{p['altered_fwd_withheld']} | {p['altered_rev_withheld']} | {p['altered_goal_vetoed']} | "
            f"{p['n_unrelated_links']} | {p['unrelated_fwd_gains']}/{p['unrelated_fwd_losses']} | "
            f"{p['unrelated_rev_gains']}/{p['unrelated_rev_losses']} | "
            f"{p['unrelated_goal_gains']}/{p['unrelated_goal_losses']} | "
            f"{p['asymmetric']} | {p['invented']} |"
        )

    lines.extend([
        "",
        "## Unrelated Changes vs J151",
        f"- Forward: recovered=`{vj['fwd_recovered']}`, new_loss=`{vj['fwd_new_loss']}`, new_gain=`{vj['fwd_new_gain']}`, gain_lost=`{vj['fwd_gain_lost']}`",
        f"- Reverse: recovered=`{vj['rev_recovered']}`, new_loss=`{vj['rev_new_loss']}`, new_gain=`{vj['rev_new_gain']}`, gain_lost=`{vj['rev_gain_lost']}`",
        f"- Goal: recovered=`{vj['goal_recovered']}`, new_loss=`{vj['goal_new_loss']}`, new_gain=`{vj['goal_new_gain']}`, gain_lost=`{vj['goal_gain_lost']}`",
        "",
        "## Gates",
    ])
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", f"## Unrelated Change Examples ({len(data['unrelated_change_examples'])})"])
    if not data["unrelated_change_examples"]:
        lines.append("- None.")
    else:
        for e in data["unrelated_change_examples"]:
            lines.append(f"- `{e['w']}` link={e['link']} kind={e['kind']} {e['clean']}->{e['cur']}")

    lines.extend(["", f"## Altered Leak Examples ({len(data['altered_leak_examples'])})"])
    if not data["altered_leak_examples"]:
        lines.append("- None.")
    else:
        for e in data["altered_leak_examples"]:
            lines.append(
                f"- `{e['w']}` link={e['link']} fwd={e['fwd_ok']} rev={e['rev_ok']} goal={e['goal_ok']}"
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
    size = len(payload.encode("utf-8"))
    if size >= JSON_SIZE_LIMIT:
        raise ValueError(f"JSON size {size} exceeds limit {JSON_SIZE_LIMIT}")

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(payload, encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(_render_md(result), encoding="utf-8")

    pa = result["partitions"]["all"]
    vj = result["vs_j151"]
    ex = result["exclusion_summary"]
    print(
        f"{EXPERIMENT}: pass={result['gates']['pass']} "
        f"worlds={result['config']['n_worlds']} "
        f"clean={result['clean']['usable_fwd']}/{result['config']['n_orig_links']} "
        f"ex={ex['clean_excluded']}/{ex['total_world_exclusions']}@{ex['worlds_with_exclusions']} "
        f"altered={pa['altered_fwd_withheld']}/{pa['altered_rev_withheld']}/{pa['altered_goal_vetoed']}/{pa['n_altered_links']} "
        f"unrel_chg={pa['unrelated_fwd_gains']+pa['unrelated_fwd_losses']+pa['unrelated_rev_gains']+pa['unrelated_rev_losses']+pa['unrelated_goal_gains']+pa['unrelated_goal_losses']} "
        f"rec={vj['fwd_recovered']} new_loss={vj['fwd_new_loss']} "
        f"bytes={size}"
    )


if __name__ == "__main__":
    main()
