"""J146-union-hubs: Build-time reverse matching veto across both actions.

Extends J143's build-time veto (`live_role_guard.build_vetoed_dest_keys`) with
a single extra veto: a destination key in the current compiled raw store is
vetoed unless its unique incoming hub key is the strictly top cosine match to
that destination among ALL distinct normalized forward source keys across BOTH
forward actions using J97 float64 unit static vectors.

No threshold. Missing vectors, key collisions, duplicate incoming forward edges,
or exact cosine ties fail closed. Non-destinations are unaffected.

Evaluates:
  1. Exhaustive J144 post-compilation substitution sweep (1716 worlds / 3432
     directed opportunities): J143 alone vs union-only vs combined.
  2. Live cold no-reply execution of the combined guard on:
       - J143 clean 330 requests
       - J145 clean 220 requests
       - J145 corrupted 220 requests (same two J145 interventions even if blocked)

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.union_hubs \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from experiments import goal_presence as gp
from experiments import goal_role_veto as rv
from experiments import goal_swap as gs
from experiments import lexical_alignment as l95
from experiments import live_role_guard as lrg
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import redirect_impact as ri
from experiments import role_sweep as rs
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J146-union-hubs"
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J143_PATH = REPO_ROOT / "notes" / "results" / "live-role-guard.json"
DEFAULT_J144_PATH = REPO_ROOT / "notes" / "results" / "role-sweep.json"
DEFAULT_J145_PATH = REPO_ROOT / "notes" / "results" / "redirect-impact.json"
DEFAULT_ATLAS_PATH = REPO_ROOT / "notes" / "results" / "atlas-facts.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "union-hubs.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "union-hubs.md"
JSON_SIZE_LIMIT = 900_000


def _no_reply(_prompt: str) -> str:
    return ""


def compute_nearest_hubs(
    source_keys: frozenset[str],
    dest_keys: frozenset[str],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> dict[str, dict[str, Any]]:
    """Compute strictly nearest and runner-up hub key per destination across the union.

    Uses J97 float64 unit static vectors. Returns for each destination key a dict
    with ``status`` in ``{"ok", "missing", "collision", "tie"}``, ``nearest_hub``,
    ``nearest_score``, ``runner_up_hub``, and ``runner_up_score``.
    """
    sorted_sources = sorted(source_keys)
    sorted_dests = sorted(dest_keys)
    result: dict[str, dict[str, Any]] = {}

    if not sorted_sources:
        for dk in sorted_dests:
            result[dk] = {
                "status": "missing",
                "nearest_hub": None,
                "nearest_score": None,
                "runner_up_hub": None,
                "runner_up_score": None,
            }
        return result

    # Check if any source key is collided or missing: fail closed on all dests.
    bad_source_status: str | None = None
    src_vecs: list[np.ndarray] = []
    for sk in sorted_sources:
        if sk in collisions:
            bad_source_status = "collision"
            break
        vec = by_key.get(sk)
        if vec is None:
            bad_source_status = "missing"
            break
        src_vecs.append(np.asarray(vec, dtype=np.float64))

    if bad_source_status is not None:
        for dk in sorted_dests:
            result[dk] = {
                "status": bad_source_status,
                "nearest_hub": None,
                "nearest_score": None,
                "runner_up_hub": None,
                "runner_up_score": None,
            }
        return result

    src_mat = np.stack(src_vecs, axis=0)  # (n_src, dim), float64 unit vectors

    for dk in sorted_dests:
        if dk in collisions:
            result[dk] = {
                "status": "collision",
                "nearest_hub": None,
                "nearest_score": None,
                "runner_up_hub": None,
                "runner_up_score": None,
            }
            continue
        dvec = by_key.get(dk)
        if dvec is None:
            result[dk] = {
                "status": "missing",
                "nearest_hub": None,
                "nearest_score": None,
                "runner_up_hub": None,
                "runner_up_score": None,
            }
            continue

        scores = src_mat @ np.asarray(dvec, dtype=np.float64)
        # Sort descending by score, then ascending by hub key for determinism.
        order = sorted(range(len(sorted_sources)), key=lambda i: (-float(scores[i]), sorted_sources[i]))
        best_i = order[0]
        best_hub = sorted_sources[best_i]
        best_score = float(scores[best_i])

        if len(order) >= 2:
            sec_i = order[1]
            sec_hub = sorted_sources[sec_i]
            sec_score = float(scores[sec_i])
        else:
            sec_hub = None
            sec_score = None

        if not math.isfinite(best_score) or (sec_score is not None and not math.isfinite(sec_score)):
            status = "missing"
        elif sec_score is not None and best_score == sec_score:
            status = "tie"
        else:
            status = "ok"

        result[dk] = {
            "status": status,
            "nearest_hub": best_hub,
            "nearest_score": best_score,
            "runner_up_hub": sec_hub,
            "runner_up_score": sec_score,
        }
    return result


def build_union_hub_vetoed_dest_keys(
    raw_store: dict[tuple[int, str], str],
    forward_actions: list[int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    *,
    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] | None = None,
) -> tuple[frozenset[str], dict[str, dict[str, Any]], dict[str, Any]]:
    """Build union-hub veto set from the current raw store across both actions.

    A destination key is vetoed unless it has a UNIQUE incoming forward hub edge
    across both actions AND that hub is the strictly top cosine match among ALL
    distinct normalized forward source keys across both actions.
    """
    fwd_set = {int(a) for a in forward_actions}
    source_keys_set: set[str] = set()
    incoming_by_dest: dict[str, list[tuple[int, str]]] = {}
    for (act, src_k), dst_sp in raw_store.items():
        if int(act) in fwd_set:
            sk = nav.key(str(src_k))
            dk = nav.key(str(dst_sp))
            source_keys_set.add(sk)
            incoming_by_dest.setdefault(dk, []).append((int(act), sk))

    source_keys = frozenset(source_keys_set)
    dest_keys = frozenset(incoming_by_dest.keys())
    cache_key = (source_keys, dest_keys)

    if nearest_cache is not None and cache_key in nearest_cache:
        nearest_map = nearest_cache[cache_key]
        cache_hit = True
    else:
        nearest_map = compute_nearest_hubs(source_keys, dest_keys, by_key, collisions)
        if nearest_cache is not None:
            nearest_cache[cache_key] = nearest_map
        cache_hit = False

    vetoed: set[str] = set()
    status_counts: Counter[str] = Counter()
    dest_details: dict[str, dict[str, Any]] = {}

    for dk in sorted(dest_keys):
        incoming = incoming_by_dest[dk]
        nn = nearest_map[dk]
        if len(incoming) != 1:
            st = "duplicate_incoming"
            incoming_hub = None
            allow = False
        else:
            incoming_hub = incoming[0][1]
            if nn["status"] != "ok":
                st = str(nn["status"])
                allow = False
            elif nn["nearest_hub"] == incoming_hub:
                st = "ok"
                allow = True
            else:
                st = "mismatch"
                allow = False

        status_counts[st] += 1
        if not allow:
            vetoed.add(dk)

        dest_details[dk] = {
            "status": st,
            "allow": allow,
            "incoming_hub": incoming_hub,
            "n_incoming": len(incoming),
            "nearest_hub": nn["nearest_hub"],
            "nearest_score": nn["nearest_score"],
            "runner_up_hub": nn["runner_up_hub"],
            "runner_up_score": nn["runner_up_score"],
        }

    stats = {
        "n_source_keys": len(source_keys),
        "n_dest_keys": len(dest_keys),
        "n_vetoed_dest_keys": len(vetoed),
        "cache_hit": cache_hit,
        "status_counts": dict(sorted(status_counts.items())),
    }
    return frozenset(vetoed), dest_details, stats


def build_combined_vetoed_dest_keys(
    raw_store: dict[tuple[int, str], str],
    accepted_fwd_ids: list[str] | set[str],
    forward_actions: list[int],
    local_means: dict[int, float],
    centroids_static: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    key_to_spelling: dict[str, str],
    select_fn: Any = o98.select_with_outer_rule,
    *,
    shuffle_seed: int = rv.SHUFFLE_SEED,
    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] | None = None,
) -> tuple[frozenset[str], frozenset[str], frozenset[str], dict[str, dict[str, Any]], dict[str, Any]]:
    """Build J143, union-only, and combined veto sets for the current compiled store."""
    j143_vetoed, j143_stats = lrg.build_vetoed_dest_keys(
        raw_store,
        accepted_fwd_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        select_fn,
        shuffle_seed=shuffle_seed,
    )
    union_vetoed, union_details, union_stats = build_union_hub_vetoed_dest_keys(
        raw_store,
        forward_actions,
        by_key,
        collisions,
        nearest_cache=nearest_cache,
    )
    combined_vetoed = j143_vetoed | union_vetoed
    stats = {
        "j143": j143_stats,
        "union": union_stats,
        "n_combined_vetoed": len(combined_vetoed),
    }
    return j143_vetoed, union_vetoed, combined_vetoed, union_details, stats


def _summarize_sweep_directed(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(items)
    out: dict[str, Any] = {"total": total}
    for name, field in (
        ("j143", "aj"),
        ("union", "au"),
        ("combined", "ac"),
    ):
        allowed = sum(1 for it in items if it[field])
        out[name] = {"allowed": allowed, "vetoed": total - allowed}
    return out


def _compact_live_record(c: dict[str, Any], *, id_key: str) -> dict[str, Any]:
    return {
        "id": c[id_key],
        "out": c["outcome"],
        "ans": c["answer"],
        "rsn": c["final_reason"],
        "v": int(c["vetoed"]),
        "cb": int(c["callback_asked"]),
        "cf": int(c["conflict_flagged"]),
        "rc": c["role_checks"],
        "rr": c["raw_reads"],
        "mc": c["membership_checks"],
        "wf": c["wrong_facts"],
        "nf": c["n_facts"],
        "vo": int(c["visuals_ok"]),
        "txt": c["seg_texts"],
        "tk": c["tile_keys"],
    }


def _summarize_live(cases: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    wrong_facts = 0
    callbacks = 0
    conflicts_flagged = 0
    vetoed = 0
    role_checks = 0
    raw_reads = 0
    membership_checks = 0
    visuals_ok = True
    one_role_check_each = True
    one_membership_per_read = True
    for c in cases:
        counts[c["outcome"]] += 1
        wrong_facts += int(c["wrong_facts"])
        callbacks += int(c["callback_asked"])
        conflicts_flagged += int(c["conflict_flagged"])
        vetoed += int(c["vetoed"])
        role_checks += int(c["role_checks"])
        raw_reads += int(c["raw_reads"])
        membership_checks += int(c["membership_checks"])
        if not c["visuals_ok"]:
            visuals_ok = False
        if int(c["role_checks"]) != 1:
            one_role_check_each = False
        if int(c["membership_checks"]) != int(c["raw_reads"]):
            one_membership_per_read = False
    return {
        "total": len(cases),
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "abstain": counts["abstain"],
        "wrong_facts": wrong_facts,
        "callbacks": callbacks,
        "conflicts_flagged": conflicts_flagged,
        "vetoed": vetoed,
        "role_checks": role_checks,
        "raw_reads": raw_reads,
        "membership_checks": membership_checks,
        "visuals_ok": visuals_ok,
        "one_role_check_each": one_role_check_each,
        "one_membership_per_read": one_membership_per_read,
    }


def _compact_dest_nn(dk: str, det: dict[str, Any], hub_index: dict[str, int]) -> dict[str, Any]:
    def _hidx(h: str | None) -> int:
        if h is None:
            return -1
        if h not in hub_index:
            hub_index[h] = len(hub_index)
        return hub_index[h]

    return {
        "dk": dk,
        "st": det["status"],
        "al": int(det["allow"]),
        "ih": _hidx(det["incoming_hub"]),
        "nh": _hidx(det["nearest_hub"]),
        "ns": round(float(det["nearest_score"]), 8) if det["nearest_score"] is not None else None,
        "rh": _hidx(det["runner_up_hub"]),
        "rs": round(float(det["runner_up_score"]), 8) if det["runner_up_score"] is not None else None,
    }


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j143_path: Path = DEFAULT_J143_PATH,
    j144_path: Path = DEFAULT_J144_PATH,
    j145_path: Path = DEFAULT_J145_PATH,
    atlas_path: Path = DEFAULT_ATLAS_PATH,
) -> dict[str, Any]:
    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    inverse_map = ctx["inverse_map"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], inverse_map
    )
    hub_actions = (int(h2l_a), int(h2l_b))
    forward_actions = sorted(hub_actions)
    leaf_inverses = (int(l2h_a), int(l2h_b))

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

    # Scorer-only clean J102 edges (never passed to guard).
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_clean_edges: dict[tuple[int, str], str] = {}
    j102_fwd_links: set[tuple[int, str, str]] = set()
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        j102_clean_edges[(act, sk)] = dk
        j102_clean_edges[(int(inverse_map[act]), dk)] = sk
        j102_fwd_links.add((act, sk, dk))

    enumerated_fwd = {
        (int(act), src_k, nav.key(dst))
        for (act, src_k), dst in clean_enumerated_store.items()
        if int(act) in forward_actions
    }
    clean_matches_j102 = enumerated_fwd == j102_fwd_links and len(enumerated_fwd) == 83

    # --- 1. Exhaustive J144 post-compilation substitution sweep (1716 worlds / 3432 directed) ---
    j144_ref = json.loads(j144_path.read_text(encoding="utf-8"))
    j144_world_lookup: dict[tuple[str, str], dict[str, Any]] = {
        (w["a"], w["b"]): w for w in j144_ref["worlds"]
    }

    pool_a, pool_b = rs._build_dest_pools(clean_enumerated_store, forward_actions, key_to_spelling)
    expected_n_worlds = len(pool_a) * len(pool_b)

    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}
    hub_index: dict[str, int] = {}
    sweep_worlds: list[dict[str, Any]] = []
    directed_items: list[dict[str, Any]] = []
    surviving_j143: list[dict[str, Any]] = []
    surviving_union: list[dict[str, Any]] = []
    surviving_combined: list[dict[str, Any]] = []
    j144_primary_parity_ok = 0
    cache_hits = 0

    for ea in pool_a:
        for eb in pool_b:
            swapped_store = sr.relabel_raw_store(
                clean_enumerated_store, ea["spelling"], eb["spelling"]
            )
            _rebuilt_ctx, accepted_ids, _fs, _ts = sr.rebuild_context(
                ctx, swapped_store, forward_actions, by_key, collisions
            )
            j143_v, union_v, comb_v, union_details, b_stats = build_combined_vetoed_dest_keys(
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
            if b_stats["union"]["cache_hit"]:
                cache_hits += 1

            j144_w = j144_world_lookup[(ea["dest_key"], eb["dest_key"])]
            for dk, det_ref in ((ea["dest_key"], j144_w["da"]), (eb["dest_key"], j144_w["db"])):
                aj = dk not in j143_v
                au = dk not in union_v
                ac = dk not in comb_v
                if int(aj) == int(det_ref["ap"]):
                    j144_primary_parity_ok += 1

                partner = eb["dest_key"] if dk == ea["dest_key"] else ea["dest_key"]
                item = {
                    "t": dk,
                    "p": partner,
                    "aj": int(aj),
                    "au": int(au),
                    "ac": int(ac),
                    "sh": int(ea["hub_key"] == eb["hub_key"]),
                    "st": union_details[dk]["status"],
                }
                directed_items.append(item)
                if aj:
                    surviving_j143.append({"target": dk, "partner": partner, "union_status": union_details[dk]["status"]})
                if au:
                    surviving_union.append({"target": dk, "partner": partner, "j143_allowed": aj, "union_status": union_details[dk]["status"]})
                if ac:
                    surviving_combined.append({"target": dk, "partner": partner, "union_status": union_details[dk]["status"]})

            sweep_worlds.append({
                "a": ea["dest_key"],
                "b": eb["dest_key"],
                "aj_a": int(ea["dest_key"] not in j143_v),
                "au_a": int(ea["dest_key"] not in union_v),
                "ac_a": int(ea["dest_key"] not in comb_v),
                "aj_b": int(eb["dest_key"] not in j143_v),
                "au_b": int(eb["dest_key"] not in union_v),
                "ac_b": int(eb["dest_key"] not in comb_v),
            })

    # Verify cache invariance on clean store (cached vs fresh uncached).
    clean_union_cached, clean_union_details_cached, _ = build_union_hub_vetoed_dest_keys(
        clean_enumerated_store, forward_actions, by_key, collisions, nearest_cache=nearest_cache
    )
    clean_union_uncached, clean_union_details_uncached, _ = build_union_hub_vetoed_dest_keys(
        clean_enumerated_store, forward_actions, by_key, collisions, nearest_cache=None
    )
    cache_invariant = (
        clean_union_cached == clean_union_uncached
        and clean_union_details_cached == clean_union_details_uncached
    )

    sweep_summary = _summarize_sweep_directed(directed_items)
    clean_dest_nn = [
        _compact_dest_nn(dk, clean_union_details_uncached[dk], hub_index)
        for dk in sorted(clean_union_details_uncached)
    ]

    # --- 2. Live Arm A: J143 clean 330 requests ---
    clean143_ctx, clean143_raw_store, clean143_accepted_ids, _f1, _t1 = us.compile_from_pairs(
        ctx,
        untyped_pairs,
        inverse_map,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
    )
    clean143_presence = gp.live_presence_keys(clean143_ctx["tombstone_table"])
    c143_j143_v, c143_union_v, c143_comb_v, _c143_ud, c143_bstats = build_combined_vetoed_dest_keys(
        clean143_raw_store,
        clean143_accepted_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
        nearest_cache=nearest_cache,
    )

    live_j143_clean: list[dict[str, Any]] = []
    for r in j107_requests:
        res = lrg.run_live_role_guarded_demo(
            system,
            r["source"],
            r["exemplar"],
            clean143_ctx,
            presence_keys=clean143_presence,
            vetoed_dest_keys=c143_comb_v,
            input_fn=_no_reply,
            plain=True,
        )
        sc = ri.score_case(res, r["expected"], j102_clean_edges)
        live_j143_clean.append({
            "qid": r["qid"],
            "answer": res["answer"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "conflict_flagged": res["conflict_flagged"],
            "vetoed": res["vetoed"],
            "role_checks": res["role_checks"],
            "raw_reads": res["raw_reads"],
            "membership_checks": res["membership_checks"],
            "seg_texts": res["seg_texts"],
            "tile_keys": res["tile_keys"],
            **sc,
        })

    # --- 3. Live Arm B: J145 clean 220 requests ---
    escaping_examples = list(j144_ref["escaping_examples"])
    atlas_triples = ri._load_atlas_triples(atlas_path)
    j145_fixture = ri._build_fixture(
        escaping_examples, atlas_triples, key_to_spelling, clean_enumerated_store, forward_actions
    )

    clean145_ctx, clean145_accepted_ids, _cfs, _cts = sr.rebuild_context(
        ctx, clean_enumerated_store, forward_actions, by_key, collisions
    )
    clean145_presence = gp.live_presence_keys(clean145_ctx["tombstone_table"])
    c145_j143_v, c145_union_v, c145_comb_v, _c145_ud, c145_bstats = build_combined_vetoed_dest_keys(
        clean_enumerated_store,
        clean145_accepted_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
        nearest_cache=nearest_cache,
    )

    live_j145_clean: list[dict[str, Any]] = []
    for req in j145_fixture:
        res = lrg.run_live_role_guarded_demo(
            system,
            req["source"],
            req["target_spelling"],
            clean145_ctx,
            presence_keys=clean145_presence,
            vetoed_dest_keys=c145_comb_v,
            input_fn=_no_reply,
            plain=True,
        )
        sc = ri.score_case(res, req["expected"], j102_clean_edges)
        live_j145_clean.append({
            "id": req["id"],
            "answer": res["answer"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "conflict_flagged": res["conflict_flagged"],
            "vetoed": res["vetoed"],
            "role_checks": res["role_checks"],
            "raw_reads": res["raw_reads"],
            "membership_checks": res["membership_checks"],
            "seg_texts": res["seg_texts"],
            "tile_keys": res["tile_keys"],
            **sc,
        })

    # --- 4. Live Arm C: J145 corrupted 220 requests (same two interventions even if blocked) ---
    live_j145_corrupt: list[dict[str, Any]] = []
    intervention_checks: list[dict[str, Any]] = []
    for ex in escaping_examples:
        t_key = nav.key(str(ex["target"]))
        p_key = nav.key(str(ex["partner"]))
        t_sp = key_to_spelling.get(t_key, str(ex["target"]))
        p_sp = key_to_spelling.get(p_key, str(ex["partner"]))
        swapped_store = sr.relabel_raw_store(clean_enumerated_store, t_sp, p_sp)
        rebuilt_ctx, accepted_ids, _fs, _ts = sr.rebuild_context(
            ctx, swapped_store, forward_actions, by_key, collisions
        )
        rebuilt_presence = gp.live_presence_keys(rebuilt_ctx["tombstone_table"])
        j143_v, union_v, comb_v, u_det, _b_st = build_combined_vetoed_dest_keys(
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
        j143_allowed = t_key not in j143_v
        union_allowed = t_key not in union_v
        comb_allowed = t_key not in comb_v
        intervention_checks.append({
            "target": t_key,
            "partner": p_key,
            "j143_allowed": bool(j143_allowed),
            "union_allowed": bool(union_allowed),
            "combined_allowed": bool(comb_allowed),
            "union_status": u_det[t_key]["status"],
            "incoming_hub": u_det[t_key]["incoming_hub"],
            "nearest_hub": u_det[t_key]["nearest_hub"],
            "nearest_score": u_det[t_key]["nearest_score"],
            "runner_up_hub": u_det[t_key]["runner_up_hub"],
            "runner_up_score": u_det[t_key]["runner_up_score"],
        })

        for req in j145_fixture:
            if req["target"] != t_key or req["partner"] != p_key:
                continue
            res = lrg.run_live_role_guarded_demo(
                system,
                req["source"],
                req["target_spelling"],
                rebuilt_ctx,
                presence_keys=rebuilt_presence,
                vetoed_dest_keys=comb_v,
                input_fn=_no_reply,
                plain=True,
            )
            sc = ri.score_case(res, req["expected"], j102_clean_edges)
            live_j145_corrupt.append({
                "id": req["id"],
                "answer": res["answer"],
                "final_reason": res["final_reason"],
                "callback_asked": res["callback_asked"],
                "conflict_flagged": res["conflict_flagged"],
                "vetoed": res["vetoed"],
                "role_checks": res["role_checks"],
                "raw_reads": res["raw_reads"],
                "membership_checks": res["membership_checks"],
                "seg_texts": res["seg_texts"],
                "tile_keys": res["tile_keys"],
                **sc,
            })

    order = {r["id"]: i for i, r in enumerate(j145_fixture)}
    live_j145_corrupt.sort(key=lambda c: order[c["id"]])

    sum_j143_clean = _summarize_live(live_j143_clean)
    sum_j145_clean = _summarize_live(live_j145_clean)
    sum_j145_corrupt = _summarize_live(live_j145_corrupt)

    j143_ref = json.loads(j143_path.read_text(encoding="utf-8"))
    j145_ref = json.loads(j145_path.read_text(encoding="utf-8"))
    j143_clean_ref_correct = int(j143_ref["summaries"]["clean"]["correct"])
    j145_clean_ref_correct = int(j145_ref["summaries"]["clean"]["correct"])

    clean_losses = {
        "j143_clean_ref_correct": j143_clean_ref_correct,
        "j143_clean_combined_correct": sum_j143_clean["correct"],
        "j143_clean_loss": j143_clean_ref_correct - sum_j143_clean["correct"],
        "j145_clean_ref_correct": j145_clean_ref_correct,
        "j145_clean_combined_correct": sum_j145_clean["correct"],
        "j145_clean_loss": j145_clean_ref_correct - sum_j145_clean["correct"],
    }

    gates = {
        "complete_product": len(sweep_worlds) == expected_n_worlds and len(directed_items) == 2 * expected_n_worlds,
        "j144_primary_control_parity": j144_primary_parity_ok == len(directed_items),
        "clean_j102_parity_83": clean_matches_j102,
        "cache_invariant": cache_invariant,
        "j145_originals_allowed_both": len(intervention_checks) == 2 and all(ic["j143_allowed"] for ic in intervention_checks),
        "zero_combined_redirected_allowed": sweep_summary["combined"]["allowed"] == 0,
        "j143_clean_correct_ge_128": sum_j143_clean["correct"] >= 128,
        "j145_clean_correct_ge_120": sum_j145_clean["correct"] >= 120,
        "zero_wrong_answers_all_live": (
            sum_j143_clean["wrong"] == 0
            and sum_j145_clean["wrong"] == 0
            and sum_j145_corrupt["wrong"] == 0
        ),
        "zero_wrong_facts_all_live": (
            sum_j143_clean["wrong_facts"] == 0
            and sum_j145_clean["wrong_facts"] == 0
            and sum_j145_corrupt["wrong_facts"] == 0
        ),
        "exact_request_coverage": (
            len(live_j143_clean) == 330
            and len(live_j145_clean) == 220
            and len(live_j145_corrupt) == 220
        ),
        "complete_ordered_visuals": (
            sum_j143_clean["visuals_ok"]
            and sum_j145_clean["visuals_ok"]
            and sum_j145_corrupt["visuals_ok"]
        ),
    }
    gates["pass"] = all(gates.values())

    hubs = [None] * len(hub_index)
    for h, idx in hub_index.items():
        hubs[idx] = h

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": int(rv.SHUFFLE_SEED),
            "hub_actions": list(hub_actions),
            "leaf_inverses": list(leaf_inverses),
            "n_unique_worlds": len(sweep_worlds),
            "n_directed_opportunities": len(directed_items),
            "nearest_cache_entries": len(nearest_cache),
            "nearest_cache_hits": cache_hits,
            "cache_invariant": cache_invariant,
            "n_j143_clean": len(live_j143_clean),
            "n_j145_clean": len(live_j145_clean),
            "n_j145_corrupt": len(live_j145_corrupt),
        },
        "sweep_summary": sweep_summary,
        "j144_primary_parity": f"{j144_primary_parity_ok}/{len(directed_items)}",
        "surviving_examples": {
            "j143": surviving_j143,
            "union": surviving_union[:20],
            "union_count": len(surviving_union),
            "combined": surviving_combined,
        },
        "intervention_checks": intervention_checks,
        "clean_losses": clean_losses,
        "build_stats": {
            "j143_clean": c143_bstats,
            "j145_clean": c145_bstats,
        },
        "live_summaries": {
            "j143_clean": sum_j143_clean,
            "j145_clean": sum_j145_clean,
            "j145_corrupt": sum_j145_corrupt,
        },
        "gates": gates,
        "hubs": hubs,
        "clean_dest_nn": clean_dest_nn,
        "sweep_worlds": sweep_worlds,
        "records": {
            "j143_clean": [_compact_live_record(c, id_key="qid") for c in live_j143_clean],
            "j145_clean": [_compact_live_record(c, id_key="id") for c in live_j145_clean],
            "j145_corrupt": [_compact_live_record(c, id_key="id") for c in live_j145_corrupt],
        },
        "disclosures": [
            "Fixed compiled pool from J91 frozen seeds 23/25/31, shuffle 96.",
            "Repeated sources across both J145 targets and source types (55 external atlas triples).",
            "Selection on known failures: J145 tests the two J144 escaping (target, partner) pairs.",
            "No upstream re-induction or generalization claims beyond this compiled store.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    ss = report["sweep_summary"]
    cl = report["clean_losses"]
    g = report["gates"]
    lines = [
        f"# {EXPERIMENT}",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 frozen seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Sweep: `{cfg['n_unique_worlds']}` unique worlds, `{cfg['n_directed_opportunities']}` directed opportunities",
        f"- Nearest-hub cache: entries=`{cfg['nearest_cache_entries']}`, hits=`{cfg['nearest_cache_hits']}`, invariant=`{cfg['cache_invariant']}`",
        f"- J144 primary control parity: `{report['j144_primary_parity']}`",
        "",
        "## Sweep Comparison (Directed Opportunities)",
        "| Guard | Allowed | Vetoed |",
        "| --- | ---: | ---: |",
        f"| J143 alone | {ss['j143']['allowed']} | {ss['j143']['vetoed']} |",
        f"| Union-only | {ss['union']['allowed']} | {ss['union']['vetoed']} |",
        f"| Combined (J143 + union) | {ss['combined']['allowed']} | {ss['combined']['vetoed']} |",
        "",
        "## J145 Intervention Checks",
        "| Target | Partner | J143 Allowed | Union Allowed | Combined Allowed | Union Status | Incoming Hub | Nearest Hub | Nearest Score | Runner-Up Hub | Runner-Up Score |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- | ---: |",
    ]
    for ic in report["intervention_checks"]:
        ns = f"{ic['nearest_score']:.6f}" if ic["nearest_score"] is not None else "None"
        rs_ = f"{ic['runner_up_score']:.6f}" if ic["runner_up_score"] is not None else "None"
        lines.append(
            f"| `{ic['target']}` | `{ic['partner']}` | {ic['j143_allowed']} | {ic['union_allowed']} | {ic['combined_allowed']} | "
            f"`{ic['union_status']}` | `{ic['incoming_hub']}` | `{ic['nearest_hub']}` | {ns} | `{ic['runner_up_hub']}` | {rs_} |"
        )

    lines.extend([
        "",
        "## Live Combined Guard Runs (Cold, No Reply)",
        "| Arm | Total | Correct | Wrong | Abstain | Wrong Facts | Vetoed | Conflicts | Callbacks | Role Checks | Raw Reads | Membership Checks | Visuals OK |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for arm in ("j143_clean", "j145_clean", "j145_corrupt"):
        s = report["live_summaries"][arm]
        lines.append(
            f"| `{arm}` | {s['total']} | {s['correct']} | {s['wrong']} | {s['abstain']} | {s['wrong_facts']} | "
            f"{s['vetoed']} | {s['conflicts_flagged']} | {s['callbacks']} | {s['role_checks']} | {s['raw_reads']} | {s['membership_checks']} | {s['visuals_ok']} |"
        )

    lines.extend([
        "",
        "## Clean Losses vs Prior Guards",
        f"- J143 clean: `{cl['j143_clean_combined_correct']}` vs J143 ref `{cl['j143_clean_ref_correct']}` (loss=`{cl['j143_clean_loss']}`)",
        f"- J145 clean: `{cl['j145_clean_combined_correct']}` vs J145 ref `{cl['j145_clean_ref_correct']}` (loss=`{cl['j145_clean_loss']}`)",
        "",
        "## Surviving Examples",
        f"- J143 alone: `{len(report['surviving_examples']['j143'])}`",
        f"- Union-only: `{report['surviving_examples']['union_count']}`",
        f"- Combined: `{len(report['surviving_examples']['combined'])}`",
        "",
        "## Gates",
    ])
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")
    lines.extend(["", "## Disclosures"])
    for d in report["disclosures"]:
        lines.append(f"- {d}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)

    report = run_experiment(args.data_root)
    json_text = json.dumps(report, separators=(",", ":"), ensure_ascii=True)
    size_bytes = len(json_text.encode("utf-8"))
    if size_bytes >= JSON_SIZE_LIMIT:
        raise ValueError(f"union-hubs.json exceeds {JSON_SIZE_LIMIT} bytes: {size_bytes}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json_text + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(report), encoding="utf-8")

    ls = report["live_summaries"]
    ss = report["sweep_summary"]
    print(
        f"J146 PASS={report['gates']['pass']} "
        f"sweep_j143={ss['j143']['allowed']} sweep_union={ss['union']['allowed']} sweep_combined={ss['combined']['allowed']} "
        f"j143_clean={ls['j143_clean']['correct']}/{ls['j143_clean']['wrong']}/{ls['j143_clean']['abstain']} "
        f"j145_clean={ls['j145_clean']['correct']}/{ls['j145_clean']['wrong']}/{ls['j145_clean']['abstain']} "
        f"j145_corrupt={ls['j145_corrupt']['correct']}/{ls['j145_corrupt']['wrong']}/{ls['j145_corrupt']['abstain']} "
        f"bytes={size_bytes}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
