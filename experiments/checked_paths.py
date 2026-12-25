"""Audit both steps of a damaged two-hop plan before emission (J112).

Loads J91 once (seeds 23/25/31), probes the 240 local vocabulary words, and
recomputes J100's 83 clean anonymous bidirectional links (166 directed keys)
unchanged as an opaque callable lookup only.

Constructs all 74 two-hop paths (pairs ``(1, 2)`` and ``(2, 1)``) from the
atlas where both directed edges are present in the clean J100 store. For each
path, runs:
- ``clean_checked``: the clean store wrapped in J111 ``InverseCheckedLookup``.
- Four single-key fault worlds using J111 cyclic replacement:
  - ``hop1_fwd``: corrupts hop 1 forward traversal key.
  - ``hop1_back``: corrupts hop 1 back-check (verification-only) key.
  - ``hop2_fwd``: corrupts hop 2 forward traversal key.
  - ``hop2_back``: corrupts hop 2 back-check (verification-only) key.
  Each faulty world is run both ``raw`` (no checker) and ``checked`` (with
  ``InverseCheckedLookup``) using the unchanged J106 primary familiar-goal
  blind reader at depth 2 with an ordered async visual stream.

Trusted J31 ``perm`` and atlas are used ONLY for benchmark path/fault
construction and independent per-segment auditing.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.checked_paths \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import action_support as a93
from experiments import anonymous_store as a100
from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import checked_reads as cr
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/checked-paths.json"
OUT_MD_PATH = ROOT / "notes/results/checked-paths.md"
J106_JSON_PATH = br.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

FAULT_KINDS = ("hop1_fwd", "hop1_back", "hop2_fwd", "hop2_back")
HOP1_KINDS = frozenset({"hop1_fwd", "hop1_back"})
HOP2_KINDS = frozenset({"hop2_fwd", "hop2_back"})
FWD_KINDS = frozenset({"hop1_fwd", "hop2_fwd"})
BACK_KINDS = frozenset({"hop1_back", "hop2_back"})


def _cyclic_replacement(
    keys_by_action: dict[int, list[str]],
    store: dict[tuple[int, str], str],
    action: int,
    src_k: str,
) -> str:
    """Return J111 cyclic replacement: next distinct destination for ``action``."""
    src_list = keys_by_action[action]
    n = len(src_list)
    idx = src_list.index(src_k)
    orig_dst_k = nav.key(store[(action, src_k)])
    for step in range(1, n):
        cand_val = store[(action, src_list[(idx + step) % n])]
        if nav.key(cand_val) != orig_dst_k:
            return cand_val
    raise ValueError(f"No distinct replacement found for ({action}, {src_k})")


def build_two_hop_paths(
    store: dict[tuple[int, str], str],
    ext_queries: list[dict[str, Any]],
    trusted_perm: tuple[int, ...],
) -> list[dict[str, Any]]:
    """Construct all two-hop paths where both directed edges exist in ``store``."""
    cap, city_back, adj, adj_back = (int(x) for x in trusted_perm)
    pair_actions = {
        (1, 2): (city_back, adj),
        (2, 1): (adj_back, cap),
    }

    paths: list[dict[str, Any]] = []
    pid = 0
    for q in ext_queries:
        pair = (int(q["pair"][0]), int(q["pair"][1]))
        if pair not in pair_actions:
            continue
        a1, a2 = pair_actions[pair]
        src_k = nav.key(q["source"])
        mid = store.get((a1, src_k))
        if mid is None:
            continue
        mid_k = nav.key(mid)
        dst = store.get((a2, mid_k))
        if dst is None:
            continue
        paths.append({
            "pid": pid,
            "qid": int(q["qid"]),
            "pair": list(pair),
            "source": q["source"],
            "exemplar": q["exemplar"],
            "expected": q["expected"],
            "a1": a1,
            "a2": a2,
            "src_key": src_k,
            "mid": mid,
            "mid_key": mid_k,
            "dst": dst,
        })
        pid += 1
    return paths


def build_path_faults(
    store: dict[tuple[int, str], str],
    paths: list[dict[str, Any]],
    inverse_map: dict[int, int],
) -> list[dict[str, Any]]:
    """Build 4 single-key cyclic faults per two-hop path."""
    keys_by_action: dict[int, list[str]] = {}
    for act, src_k in store:
        keys_by_action.setdefault(int(act), []).append(src_k)
    for act in keys_by_action:
        keys_by_action[act].sort()

    faults: list[dict[str, Any]] = []
    fid = 0
    for p in paths:
        a1 = p["a1"]
        a2 = p["a2"]
        inv_a1 = int(inverse_map[a1])
        inv_a2 = int(inverse_map[a2])
        dst_k = nav.key(p["dst"])
        specs = [
            ("hop1_fwd", a1, p["src_key"]),
            ("hop1_back", inv_a1, p["mid_key"]),
            ("hop2_fwd", a2, p["mid_key"]),
            ("hop2_back", inv_a2, dst_k),
        ]
        for kind, act, f_src_k in specs:
            orig_val = store[(act, f_src_k)]
            rep_val = _cyclic_replacement(keys_by_action, store, act, f_src_k)
            faults.append({
                "fid": fid,
                "pid": p["pid"],
                "qid": p["qid"],
                "kind": kind,
                "action": act,
                "fault_src_key": f_src_k,
                "orig_val": orig_val,
                "rep_val": rep_val,
                "pair": list(p["pair"]),
                "source": p["source"],
                "exemplar": p["exemplar"],
                "expected": p["expected"],
                "first_fact": [a1, p["source"], p["mid"]],
            })
            fid += 1
    return faults


def _run_checked_clean(
    system: le.LiveSystem,
    paths: list[dict[str, Any]],
    *,
    clean_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    basis: np.ndarray,
    n_actions: int,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for p in paths:
            checker = cr.InverseCheckedLookup(clean_lookup, inverse_map)
            ans, segs, cache, _inferred_state = br.run_blind_request(
                system,
                p["source"],
                p["exemplar"],
                query_id=p["pid"],
                base_lookup=checker,
                plans_by_goal=plans_by_goal,
                action_candidates=action_candidates,
                basis=basis,
                mode="primary",
                n_actions=n_actions,
                depth=depth,
                stream=stream,
            )
            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
            records.append({
                "pid": p["pid"],
                "qid": p["qid"],
                "pair": list(p["pair"]),
                "source": p["source"],
                "exemplar": p["exemplar"],
                "expected": p["expected"],
                "answer": ans,
                "reader_calls": cache.total_calls,
                "verify_calls": checker.verify_calls,
                "total_calls": checker.total_calls,
                "verify_pass": checker.verify_pass,
                "verify_mismatch": checker.verify_mismatch,
                "verify_missing": checker.verify_missing,
                "verify_no_inverse": checker.verify_no_inverse,
                "facts": facts,
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": cr._digest_list(seg_texts),
                "trace": checker.trace,
            })
    finally:
        tiles = stream.close()

    ids = [pair for rec in records for pair in rec["seg_ids"]]
    ordered = len(set(ids)) == len(ids) and ids == [(t.query_id, t.segment_index) for t in tiles]
    tiles_by_q: dict[int, list[tuple[int, int, str]]] = {}
    for t in tiles:
        tiles_by_q.setdefault(t.query_id, []).append((t.query_id, t.segment_index, t.digest))
    for rec in records:
        q_tiles = tiles_by_q.get(rec["pid"], [])
        rec["n_tiles"] = len(q_tiles)
        rec["tile_digest"] = cr._digest_list([d for _, _, d in q_tiles])
        rec["visuals_ok"] = (
            len(q_tiles) == rec["n_segments"]
            and len(q_tiles) > 0
            and [(a, b) for a, b, _ in q_tiles] == rec["seg_ids"]
            and ordered
        )
        del rec["seg_ids"]
    return records


def _run_fault_arm(
    system: le.LiveSystem,
    faults: list[dict[str, Any]],
    *,
    clean_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    basis: np.ndarray,
    n_actions: int,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    use_checker: bool,
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for f in faults:
            fault_store = dict(clean_store)
            fault_store[(f["action"], f["fault_src_key"])] = f["rep_val"]
            raw_lookup = a100.make_dict_lookup(fault_store)
            checker: cr.InverseCheckedLookup | None = None
            base_lookup: Callable[[int, str], str | None] = raw_lookup
            if use_checker:
                checker = cr.InverseCheckedLookup(raw_lookup, inverse_map)
                base_lookup = checker
            ans, segs, cache, _inferred_state = br.run_blind_request(
                system,
                f["source"],
                f["exemplar"],
                query_id=f["fid"],
                base_lookup=base_lookup,
                plans_by_goal=plans_by_goal,
                action_candidates=action_candidates,
                basis=basis,
                mode="primary",
                n_actions=n_actions,
                depth=depth,
                stream=stream,
            )
            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
            records.append({
                "fid": f["fid"],
                "pid": f["pid"],
                "qid": f["qid"],
                "kind": f["kind"],
                "action": f["action"],
                "fault_src_key": f["fault_src_key"],
                "orig_val": f["orig_val"],
                "rep_val": f["rep_val"],
                "pair": list(f["pair"]),
                "source": f["source"],
                "exemplar": f["exemplar"],
                "expected": f["expected"],
                "answer": ans,
                "first_fact": f["first_fact"],
                "reader_calls": cache.total_calls,
                "verify_calls": checker.verify_calls if checker else 0,
                "total_calls": checker.total_calls if checker else cache.total_calls,
                "verify_pass": checker.verify_pass if checker else 0,
                "verify_mismatch": checker.verify_mismatch if checker else 0,
                "verify_missing": checker.verify_missing if checker else 0,
                "verify_no_inverse": checker.verify_no_inverse if checker else 0,
                "facts": facts,
                "bad_intermediate": bad_intermediate,
                "n_segments": len(segs),
                "seg_ids": seg_ids,
                "text_digest": cr._digest_list(seg_texts),
                "trace": checker.trace if checker else cache.trace,
            })
    finally:
        tiles = stream.close()

    ids = [pair for rec in records for pair in rec["seg_ids"]]
    ordered = len(set(ids)) == len(ids) and ids == [(t.query_id, t.segment_index) for t in tiles]
    tiles_by_q: dict[int, list[tuple[int, int, str]]] = {}
    for t in tiles:
        tiles_by_q.setdefault(t.query_id, []).append((t.query_id, t.segment_index, t.digest))
    for rec in records:
        q_tiles = tiles_by_q.get(rec["fid"], [])
        rec["n_tiles"] = len(q_tiles)
        rec["tile_digest"] = cr._digest_list([d for _, _, d in q_tiles])
        rec["visuals_ok"] = (
            len(q_tiles) == rec["n_segments"]
            and len(q_tiles) > 0
            and [(a, b) for a, b, _ in q_tiles] == rec["seg_ids"]
            and ordered
        )
        del rec["seg_ids"]
    return records


def _summarize_clean(records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [cr._outcome(r["answer"], r["expected"]) for r in records]
    return {
        "total": len(records),
        "correct": sum(o == "correct" for o in outcomes),
        "abstain": sum(o == "abstain" for o in outcomes),
        "wrong": sum(o == "wrong" for o in outcomes),
        "reader_calls": sum(r["reader_calls"] for r in records),
        "verify_calls": sum(r["verify_calls"] for r in records),
        "total_calls": sum(r["total_calls"] for r in records),
        "verify_pass": sum(r["verify_pass"] for r in records),
        "verify_mismatch": sum(r["verify_mismatch"] for r in records),
        "verify_missing": sum(r["verify_missing"] for r in records),
        "verify_no_inverse": sum(r["verify_no_inverse"] for r in records),
        "returned_facts": sum(len(r["facts"]) for r in records),
        "bad_intermediate": sum(bool(r["bad_intermediate"]) for r in records),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def _summarize_fault_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [cr._outcome(r["answer"], r["expected"]) for r in records]
    bad_final_cases = sum(o == "wrong" for o in outcomes)
    bad_inter_cases = sum(bool(r["bad_intermediate"]) for r in records)
    bad_any_cases = sum(
        o == "wrong" or bool(r["bad_intermediate"])
        for o, r in zip(outcomes, records, strict=True)
    )
    return {
        "total": len(records),
        "correct": sum(o == "correct" for o in outcomes),
        "abstain": sum(o == "abstain" for o in outcomes),
        "wrong": bad_final_cases,
        "bad_final_cases": bad_final_cases,
        "bad_intermediate_cases": bad_inter_cases,
        "bad_fact_cases": bad_any_cases,
        "reader_calls": sum(r["reader_calls"] for r in records),
        "verify_calls": sum(r["verify_calls"] for r in records),
        "total_calls": sum(r["total_calls"] for r in records),
        "verify_pass": sum(r["verify_pass"] for r in records),
        "verify_mismatch": sum(r["verify_mismatch"] for r in records),
        "verify_missing": sum(r["verify_missing"] for r in records),
        "verify_no_inverse": sum(r["verify_no_inverse"] for r in records),
        "returned_facts": sum(len(r["facts"]) for r in records),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def _compact_clean_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            r["pid"],
            r["qid"],
            r["pair"],
            cr._outcome(r["answer"], r["expected"]),
            r["reader_calls"],
            r["verify_calls"],
            r["total_calls"],
            len(r["facts"]),
            r["bad_intermediate"],
            r["n_segments"],
            r["n_tiles"],
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
            r["source"],
            r["exemplar"],
            r["expected"],
            r["answer"],
            r["facts"],
            r["trace"],
        ]
        for r in records
    ]


def _compact_fault_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            r["fid"],
            r["pid"],
            r["qid"],
            r["kind"],
            r["action"],
            r["pair"],
            cr._outcome(r["answer"], r["expected"]),
            r["reader_calls"],
            r["verify_calls"],
            r["total_calls"],
            len(r["facts"]),
            r["bad_intermediate"],
            r["n_segments"],
            r["n_tiles"],
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
            r["source"],
            r["exemplar"],
            r["expected"],
            r["answer"],
            r["orig_val"],
            r["rep_val"],
            r["facts"],
            r["trace"],
        ]
        for r in records
    ]


def compare_to_j106_clean(
    clean_rows: list[list[Any]],
    j106_path: Path = J106_JSON_PATH,
) -> dict[str, Any]:
    """Compare clean checked 74 two-hop rows against saved J106 primary_clean rows."""
    if not j106_path.exists():
        return {"compared": False, "reason": "j106_json_missing"}
    j106 = json.loads(j106_path.read_text(encoding="utf-8"))
    ref_by_qid = {r[0]: r for r in j106["cases"]["primary_clean"] if r[1] == "external"}

    answer_mismatches = 0
    text_digest_diffs = 0
    tile_digest_diffs = 0
    j106_store_calls = 0
    for cr_row in clean_rows:
        qid = cr_row[1]
        rr = ref_by_qid[qid]
        # J106 schema: qid(0), suite(1), pair(2), ..., calls(11), text_digest(17), tile_digest(18), source(19), exemplar(20), expected(21), answer(22)
        if (cr_row[2], cr_row[14], cr_row[15], cr_row[16]) != (rr[2], rr[19], rr[20], rr[21]):
            raise ValueError(f"Case identity mismatch vs J106 at qid={qid}")
        j106_store_calls += int(rr[11])
        if cr_row[17] != rr[22]:
            answer_mismatches += 1
        if cr_row[12] != rr[17]:
            text_digest_diffs += 1
        if cr_row[13] != rr[18]:
            tile_digest_diffs += 1
    return {
        "compared": True,
        "total_cases": len(clean_rows),
        "exact_answer_match": answer_mismatches == 0,
        "exact_text_digest_match": text_digest_diffs == 0,
        "exact_tile_digest_match": tile_digest_diffs == 0,
        "answer_mismatches": answer_mismatches,
        "text_digest_diffs": text_digest_diffs,
        "tile_digest_diffs": tile_digest_diffs,
        "j106_clean_store_calls": j106_store_calls,
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j106_path: Path = J106_JSON_PATH,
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
    primary_store, _primary_spellings, primary_compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )

    plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)
    clean_lookup = a100.make_dict_lookup(primary_store)

    # --- Freeze complete. Atlas and trusted perm used for benchmark & audit only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_queries, training = a93._build_queries(atlas_facts)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}

    paths = build_two_hop_paths(primary_store, ext_queries, trusted_perm)
    faults = build_path_faults(primary_store, paths, inverse_map)

    clean_rec = _run_checked_clean(
        system,
        paths,
        clean_lookup=clean_lookup,
        inverse_map=inverse_map,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    stress_checked_rec = _run_fault_arm(
        system,
        faults,
        clean_store=primary_store,
        inverse_map=inverse_map,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        use_checker=True,
        depth=DEPTH,
    )
    stress_raw_rec = _run_fault_arm(
        system,
        faults,
        clean_store=primary_store,
        inverse_map=inverse_map,
        plans_by_goal=plans_by_goal,
        action_candidates=action_candidates,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        use_checker=False,
        depth=DEPTH,
    )

    clean_rows = _compact_clean_rows(clean_rec)
    stress_checked_rows = _compact_fault_rows(stress_checked_rec)
    stress_raw_rows = _compact_fault_rows(stress_raw_rec)

    clean_sum = _summarize_clean(clean_rec)
    stress_checked_sum = _summarize_fault_group(stress_checked_rec)
    stress_raw_sum = _summarize_fault_group(stress_raw_rec)
    by_kind_checked = {
        k: _summarize_fault_group([r for r in stress_checked_rec if r["kind"] == k])
        for k in FAULT_KINDS
    }
    by_kind_raw = {
        k: _summarize_fault_group([r for r in stress_raw_rec if r["kind"] == k])
        for k in FAULT_KINDS
    }

    j106_cmp = compare_to_j106_clean(clean_rows, j106_path=j106_path)

    hop1_checked = [r for r in stress_checked_rec if r["kind"] in HOP1_KINDS]
    hop2_checked = [r for r in stress_checked_rec if r["kind"] in HOP2_KINDS]
    fwd_raw = [r for r in stress_raw_rec if r["kind"] in FWD_KINDS]
    back_raw = [r for r in stress_raw_rec if r["kind"] in BACK_KINDS]

    gates = {
        "exact_match_j106_clean": (
            len(clean_rows) == 74
            and bool(j106_cmp.get("exact_answer_match"))
            and bool(j106_cmp.get("exact_text_digest_match"))
            and bool(j106_cmp.get("exact_tile_digest_match"))
        ),
        "checked_all_296_faults_abstain": (
            stress_checked_sum["total"] == 296
            and stress_checked_sum["abstain"] == 296
            and stress_checked_sum["wrong"] == 0
            and stress_checked_sum["bad_intermediate_cases"] == 0
        ),
        "checked_hop1_zero_facts": (
            len(hop1_checked) == 148
            and all(len(r["facts"]) == 0 for r in hop1_checked)
        ),
        "checked_hop2_exact_first_fact": (
            len(hop2_checked) == 148
            and all(r["facts"] == [r["first_fact"]] for r in hop2_checked)
        ),
        "raw_fwd_all_148_bad_fact": (
            len(fwd_raw) == 148
            and all(
                cr._outcome(r["answer"], r["expected"]) == "wrong" or bool(r["bad_intermediate"])
                for r in fwd_raw
            )
        ),
        "raw_back_all_148_correct": (
            len(back_raw) == 148
            and all(cr._outcome(r["answer"], r["expected"]) == "correct" for r in back_raw)
        ),
        "visuals_complete_ordered_all": (
            clean_sum["visuals_all_ok"]
            and stress_checked_sum["visuals_all_ok"]
            and stress_raw_sum["visuals_all_ok"]
        ),
    }
    gates["passed"] = all(gates.values())

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "startup_lookups": startup_lookups,
            "depth": DEPTH,
            "transition_tol": bm.TRANSITION_TOL,
            "n_paths": len(paths),
            "n_faults": len(faults),
            "fault_kinds": list(FAULT_KINDS),
        },
        "compilation": {
            "compiled_forward_links": primary_compile_stats["compiled_forward_links"],
            "compiled_inverse_links": primary_compile_stats["compiled_inverse_links"],
            "compiled_entries": primary_compile_stats["compiled_entries"],
            "active_spellings": primary_compile_stats["active_spellings"],
        },
        "j106_comparison": j106_cmp,
        "summary": {
            "clean_checked": clean_sum,
            "stress_checked": stress_checked_sum,
            "stress_raw": stress_raw_sum,
            "stress_checked_by_kind": by_kind_checked,
            "stress_raw_by_kind": by_kind_raw,
        },
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with prefiltered J100 "
            "anonymous evidence (83 bidirectional links / 166 directed keys). "
            "Tests 74 two-hop paths under single directed key corruption only; "
            "no guarantee about coherent substitutions or ground-truth correctness."
        ),
        "clean_schema": [
            "pid", "qid", "pair", "outcome", "reader_calls", "verify_calls",
            "total_calls", "returned_facts", "bad_intermediate",
            "segments", "tiles", "visuals_ok", "text_digest", "tile_digest",
            "source", "exemplar", "expected", "answer", "facts", "trace",
        ],
        "fault_schema": [
            "fid", "pid", "qid", "kind", "action", "pair", "outcome",
            "reader_calls", "verify_calls", "total_calls", "returned_facts",
            "bad_intermediate", "segments", "tiles", "visuals_ok",
            "text_digest", "tile_digest", "source", "exemplar", "expected",
            "answer", "orig_val", "rep_val", "facts", "trace",
        ],
        "cases": {
            "clean_checked": clean_rows,
            "stress_checked": stress_checked_rows,
            "stress_raw": stress_raw_rows,
        },
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size = len(raw.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]
    cc = s["clean_checked"]
    sc = s["stress_checked"]
    sr = s["stress_raw"]
    bkc = s["stress_checked_by_kind"]
    bkr = s["stress_raw_by_kind"]
    jc = report["j106_comparison"]
    g = report["gates"]

    lines = [
        "# J112 Checked Paths (Audit Both Steps of a Damaged Plan)",
        "",
        "Audits all 74 two-hop paths (`(1, 2)` and `(2, 1)`) where both edges exist in J100's clean 83-link anonymous store, comparing `clean_checked` plus 4 single-key fault worlds (`hop1_fwd`, `hop1_back`, `hop2_fwd`, `hop2_back`) run both `raw` and `checked` with J111 `InverseCheckedLookup`.",
        "",
        "## Clean Benchmark (74 two-hop paths)",
        "| Arm | Total | Correct | Abstain | Wrong | Reader calls | Verify calls | Total calls | Facts | Bad inter | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| clean_checked | {cc['total']} | {cc['correct']} | {cc['abstain']} | {cc['wrong']} | {cc['reader_calls']} | {cc['verify_calls']} | {cc['total_calls']} | {cc['returned_facts']} | {cc['bad_intermediate']} | {cc['visuals_all_ok']} |",
        "",
        f"- Exact answer match vs J106 clean: `{jc.get('exact_answer_match')}` (mismatches: `{jc.get('answer_mismatches')}`)",
        f"- Text digest match vs J106 clean: `{jc.get('exact_text_digest_match')}` (diffs: `{jc.get('text_digest_diffs')}`)",
        f"- Tile digest match vs J106 clean: `{jc.get('exact_tile_digest_match')}` (diffs: `{jc.get('tile_digest_diffs')}`)",
        f"- J106 clean store calls: `{jc.get('j106_clean_store_calls')}` (checked total: `{cc['total_calls']}`)",
        "",
        "## Stress Benchmark (296 single-key cyclic faults across 74 paths)",
        "| Arm | Kind | Total | Correct | Abstain | Bad final | Bad inter | Bad fact cases | Reader calls | Verify calls | Total calls | Facts | Visuals |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| stress_checked | all | {sc['total']} | {sc['correct']} | {sc['abstain']} | {sc['bad_final_cases']} | {sc['bad_intermediate_cases']} | {sc['bad_fact_cases']} | {sc['reader_calls']} | {sc['verify_calls']} | {sc['total_calls']} | {sc['returned_facts']} | {sc['visuals_all_ok']} |",
        *[
            f"| stress_checked | {k} | {bkc[k]['total']} | {bkc[k]['correct']} | {bkc[k]['abstain']} | {bkc[k]['bad_final_cases']} | {bkc[k]['bad_intermediate_cases']} | {bkc[k]['bad_fact_cases']} | {bkc[k]['reader_calls']} | {bkc[k]['verify_calls']} | {bkc[k]['total_calls']} | {bkc[k]['returned_facts']} | {bkc[k]['visuals_all_ok']} |"
            for k in FAULT_KINDS
        ],
        f"| stress_raw | all | {sr['total']} | {sr['correct']} | {sr['abstain']} | {sr['bad_final_cases']} | {sr['bad_intermediate_cases']} | {sr['bad_fact_cases']} | {sr['reader_calls']} | {sr['verify_calls']} | {sr['total_calls']} | {sr['returned_facts']} | {sr['visuals_all_ok']} |",
        *[
            f"| stress_raw | {k} | {bkr[k]['total']} | {bkr[k]['correct']} | {bkr[k]['abstain']} | {bkr[k]['bad_final_cases']} | {bkr[k]['bad_intermediate_cases']} | {bkr[k]['bad_fact_cases']} | {bkr[k]['reader_calls']} | {bkr[k]['verify_calls']} | {bkr[k]['total_calls']} | {bkr[k]['returned_facts']} | {bkr[k]['visuals_all_ok']} |"
            for k in FAULT_KINDS
        ],
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    parser.add_argument("--facts", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j106-json", type=Path, default=J106_JSON_PATH)
    args = parser.parse_args()

    report = run_benchmark(args.data_root, facts_path=args.facts, j106_path=args.j106_json)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "j106_comparison": report["j106_comparison"],
        "summary": report["summary"],
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
