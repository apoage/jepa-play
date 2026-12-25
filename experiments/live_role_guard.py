"""J143-live-role-guard: Live request-start role guard before J139 guarded demo.

Replaces J142's retrospective offline masks with a live check at the start of
each connected request. At store build time, derives raw forward links from
the current compiled raw store, strips actions, re-runs J98 outer veto via
J142 helpers using current spellings and local calibration, and precomputes
the frozenset of vetoed normalized destination keys.

At request time, performs one normalized key membership check BEFORE calling
J139's guarded demo. If vetoed, flushes one explicit unverified-goal abstention
text before rendering and displaying one missing-code tile through
ExpressionStream with orderly cleanup (zero goal/factual probes, zero callbacks).
Otherwise runs J139's guarded demo unchanged (cold, no reply).

Scorer compares against J140, J141, and J142 only AFTER execution.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.live_role_guard \
    --data-root .data
"""
from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from typing import AbstractSet, Any, Callable

import numpy as np

from experiments import goal_presence as gp
from experiments import goal_role_veto as rv
from experiments import goal_swap as gs
from experiments import lexical_alignment as l95
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import upstream_swap as us
from jepa_play import expression as expr
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J143-live-role-guard"
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J138_PATH = REPO_ROOT / "notes" / "results" / "goal-swap.json"
DEFAULT_J140_PATH = REPO_ROOT / "notes" / "results" / "shared-rebuild.json"
DEFAULT_J141_PATH = REPO_ROOT / "notes" / "results" / "upstream-swap.json"
DEFAULT_J142_PATH = REPO_ROOT / "notes" / "results" / "goal-role-veto.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "live-role-guard.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "live-role-guard.md"
JSON_SIZE_LIMIT = 900_000
VETO_REASON = "unverified_goal_role"


def _no_reply(_prompt: str) -> str:
    return ""


def _state_label(answer: str | None, expected: str) -> str:
    if answer is None:
        return "abstain"
    return "correct" if nav.key(answer) == nav.key(expected) else "wrong"


def build_vetoed_dest_keys(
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
) -> tuple[frozenset[str], dict[str, Any]]:
    """Precompute vetoed normalized destination keys from current compiled store.

    Sees ONLY the current compiled raw store, current filtered accepted forward
    IDs, derived forward actions from learned topology, and current spellings /
    local calibration. No saved edge deltas, masks, pristine graph comparisons,
    or score data.
    """
    raw_fwd_ids = sorted(us._forward_link_ids(raw_store, forward_actions))
    reassigned = rv.run_j98_on_raw_world(
        raw_fwd_ids,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        select_fn,
        shuffle_seed=shuffle_seed,
    )
    accepted_set = set(accepted_fwd_ids)
    dest_keys = sorted({rv.parse_fwd_id(eid)[2] for eid in raw_fwd_ids})
    vetoed: set[str] = set()
    status_counts: Counter[str] = Counter()
    for dk in dest_keys:
        sp = key_to_spelling.get(dk, dk)
        dec = rv.decide_exemplar_veto(sp, raw_fwd_ids, accepted_set, reassigned)
        status_counts[dec["status"]] += 1
        if not dec["allow_primary"]:
            vetoed.add(dk)

    stats = {
        "n_raw_fwd": len(raw_fwd_ids),
        "n_accepted_fwd": len(accepted_set),
        "n_dest_keys": len(dest_keys),
        "n_vetoed_dest_keys": len(vetoed),
        "j98_calls": 1,
        "status_counts": dict(sorted(status_counts.items())),
    }
    return frozenset(vetoed), stats


def run_live_role_guarded_demo(
    system: Any,
    source_name: str,
    exemplar_name: str,
    connected_ctx: dict[str, Any],
    *,
    presence_keys: AbstractSet[tuple[int, str]],
    vetoed_dest_keys: AbstractSet[str],
    input_fn: Callable[[str], str] = _no_reply,
    plain: bool = True,
    render_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    out: io.StringIO | None = None,
) -> dict[str, Any]:
    """Run one normalized key check before J139 guarded menu demo."""
    out_buf = out if out is not None else io.StringIO()
    ex_key = nav.key(exemplar_name)
    if ex_key in vetoed_dest_keys:
        actual_render = render_fn if render_fn is not None else system.renderer.render
        veto_text = (
            f"abstained: unverified goal role for {md.ae.sanitize_text(exemplar_name)}"
        )
        stream = expr.ExpressionStream(actual_render, keep_tiles=True)
        try:
            out_buf.write(md.ae.sanitize_text(veto_text) + "\n")
            out_buf.flush()
            stream.submit(0, 0, connected_ctx["missing_code"])
            tiles = stream.drain()
            for tile in tiles:
                out_buf.write(md.ae.format_tile(tile, plain=plain) + "\n")
            out_buf.flush()
        finally:
            stream.close()
        return {
            "answer": None,
            "initial_reason": VETO_REASON,
            "final_reason": VETO_REASON,
            "callback_asked": False,
            "conflict_flagged": False,
            "vetoed": True,
            "role_checks": 1,
            "raw_reads": 0,
            "membership_checks": 0,
            "trace": [],
            "seg_ids": [[0, 0]],
            "seg_texts": [veto_text],
            "tile_keys": [[int(t.query_id), int(t.segment_index)] for t in tiles],
        }

    res = gp.run_guarded_menu_demo(
        system,
        source_name,
        exemplar_name,
        connected_ctx,
        presence_keys=presence_keys,
        input_fn=input_fn,
        plain=plain,
        render_fn=render_fn,
        out=out_buf,
    )
    res["vetoed"] = False
    res["role_checks"] = 1
    return res


def _summarize_arm(cases: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    wrong_facts = 0
    callbacks = 0
    conflicts = 0
    vetoed = 0
    role_checks = 0
    raw_reads = 0
    membership_checks = 0
    visuals_ok = True
    veto_clean_all = True
    for c in cases:
        st = _state_label(c["answer"], c["expected"])
        counts[st] += 1
        wrong_facts += int(c["wrong_facts"])
        callbacks += int(c["callback_asked"])
        conflicts += int(c["conflict_flagged"])
        vetoed += int(c["vetoed"])
        role_checks += int(c["role_checks"])
        raw_reads += int(c["raw_reads"])
        membership_checks += int(c["membership_checks"])
        if not c["visuals_ok"]:
            visuals_ok = False
        if c["vetoed"]:
            if not (
                c["answer"] is None
                and c["final_reason"] == VETO_REASON
                and c["raw_reads"] == 0
                and c["membership_checks"] == 0
                and not c["callback_asked"]
                and c["n_facts"] == 0
                and len(c["seg_texts"]) == 1
                and c["tile_keys"] == [[0, 0]]
            ):
                veto_clean_all = False
    return {
        "total": len(cases),
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "abstain": counts["abstain"],
        "wrong_facts": wrong_facts,
        "callbacks": callbacks,
        "conflicts_flagged": conflicts,
        "vetoed": vetoed,
        "role_checks": role_checks,
        "raw_reads": raw_reads,
        "membership_checks": membership_checks,
        "visuals_ok": visuals_ok,
        "veto_clean_all": veto_clean_all,
    }


def _compact_record(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "qid": c["qid"],
        "ans": c["answer"],
        "rsn": c["final_reason"],
        "cb": int(c["callback_asked"]),
        "cf": int(c["conflict_flagged"]),
        "v": int(c["vetoed"]),
        "rc": c["role_checks"],
        "rr": c["raw_reads"],
        "mc": c["membership_checks"],
        "wf": c["wrong_facts"],
        "nf": c["n_facts"],
        "vo": int(c["visuals_ok"]),
        "txt": c["seg_texts"],
        "tk": c["tile_keys"],
    }


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j138_path: Path = DEFAULT_J138_PATH,
    j140_path: Path = DEFAULT_J140_PATH,
    j141_path: Path = DEFAULT_J141_PATH,
    j142_path: Path = DEFAULT_J142_PATH,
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

    requests = us._load_external_requests(j107_path)
    j138 = json.loads(j138_path.read_text(encoding="utf-8"))
    j138_partner_by_qid = {int(c["qid"]): str(c["partner"]) for c in j138["fault_cases"]}

    # Scorer-only clean raw edges from J102 (never passed to guard).
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_clean_edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        j102_clean_edges[(act, sk)] = dk
        j102_clean_edges[(int(inverse_map[act]), dk)] = sk

    # Enumerate clean raw store for J140 post-compilation swaps (same as J140).
    vocab_set: set[str] = set()
    for a, b in untyped_pairs:
        vocab_set.add(a)
        vocab_set.add(b)
    for r in requests:
        vocab_set.add(r["source"])
        vocab_set.add(r["exemplar"])
    vocab_words = sorted(vocab_set, key=lambda w: nav.key(w))
    clean_enumerated_store = sr.enumerate_raw_store(ctx["goal_lookup_raw"], vocab_words, n_actions)

    # --- Arm 1: Clean (330 requests, fresh J141 upstream compile + live guard) ---
    clean_ctx, clean_raw_store, clean_accepted_ids, _f_stats, _t_stats = us.compile_from_pairs(
        ctx,
        untyped_pairs,
        inverse_map,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
    )
    clean_presence_keys = gp.live_presence_keys(clean_ctx["tombstone_table"])
    clean_vetoed_keys, clean_build_stats = build_vetoed_dest_keys(
        clean_raw_store,
        clean_accepted_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
    )

    clean_cases: list[dict[str, Any]] = []
    clean_by_qid: dict[int, dict[str, Any]] = {}
    for r in requests:
        res = run_live_role_guarded_demo(
            system,
            r["source"],
            r["exemplar"],
            clean_ctx,
            presence_keys=clean_presence_keys,
            vetoed_dest_keys=clean_vetoed_keys,
            input_fn=_no_reply,
            plain=True,
        )
        facts = gs.parse_emitted_facts(res["seg_texts"])
        entry = {
            "qid": r["qid"],
            "expected": r["expected"],
            "answer": res["answer"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "conflict_flagged": res["conflict_flagged"],
            "vetoed": res["vetoed"],
            "role_checks": res["role_checks"],
            "raw_reads": res["raw_reads"],
            "membership_checks": res["membership_checks"],
            "wrong_facts": gs.count_wrong_facts(facts, j102_clean_edges),
            "n_facts": len(facts),
            "visuals_ok": gs.visuals_complete_ordered(res),
            "seg_texts": res["seg_texts"],
            "tile_keys": res["tile_keys"],
        }
        clean_cases.append(entry)
        clean_by_qid[r["qid"]] = entry

    # --- Arm 2: J140 post-compilation swaps (166 requests, live guard) ---
    j140_cases: list[dict[str, Any]] = []
    j140_build_j98_calls = 0
    for qid in sorted(j138_partner_by_qid):
        r = next(req for req in requests if req["qid"] == qid)
        partner = j138_partner_by_qid[qid]
        swapped_store = sr.relabel_raw_store(clean_enumerated_store, r["exemplar"], partner)
        rebuilt_ctx, accepted_ids, _fs, _ts = sr.rebuild_context(
            ctx, swapped_store, forward_actions, by_key, collisions
        )
        rebuilt_presence = gp.live_presence_keys(rebuilt_ctx["tombstone_table"])
        vetoed_keys, b_stats = build_vetoed_dest_keys(
            swapped_store,
            accepted_ids,
            forward_actions,
            local_means,
            centroids_static,
            by_key,
            collisions,
            key_to_spelling,
            o98.select_with_outer_rule,
        )
        j140_build_j98_calls += b_stats["j98_calls"]
        res = run_live_role_guarded_demo(
            system,
            r["source"],
            r["exemplar"],
            rebuilt_ctx,
            presence_keys=rebuilt_presence,
            vetoed_dest_keys=vetoed_keys,
            input_fn=_no_reply,
            plain=True,
        )
        facts = gs.parse_emitted_facts(res["seg_texts"])
        j140_cases.append({
            "qid": qid,
            "expected": r["expected"],
            "answer": res["answer"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "conflict_flagged": res["conflict_flagged"],
            "vetoed": res["vetoed"],
            "role_checks": res["role_checks"],
            "raw_reads": res["raw_reads"],
            "membership_checks": res["membership_checks"],
            "wrong_facts": gs.count_wrong_facts(facts, j102_clean_edges),
            "n_facts": len(facts),
            "visuals_ok": gs.visuals_complete_ordered(res),
            "seg_texts": res["seg_texts"],
            "tile_keys": res["tile_keys"],
        })

    # --- Arm 3: J141 upstream swaps (166 requests, live guard) ---
    j141_cases: list[dict[str, Any]] = []
    j141_build_j98_calls = 0
    for qid in sorted(j138_partner_by_qid):
        r = next(req for req in requests if req["qid"] == qid)
        partner = j138_partner_by_qid[qid]
        swapped_pairs = us.swap_pair_destinations(untyped_pairs, r["exemplar"], partner)
        is_noop = us.is_noop_pair_swap(untyped_pairs, swapped_pairs)
        rebuilt_ctx, swp_raw_store, accepted_ids, _fs, _ts = us.compile_from_pairs(
            ctx,
            swapped_pairs,
            inverse_map,
            forward_actions,
            local_means,
            centroids_static,
            by_key,
            collisions,
        )
        rebuilt_presence = gp.live_presence_keys(rebuilt_ctx["tombstone_table"])
        vetoed_keys, b_stats = build_vetoed_dest_keys(
            swp_raw_store,
            accepted_ids,
            forward_actions,
            local_means,
            centroids_static,
            by_key,
            collisions,
            key_to_spelling,
            o98.select_with_outer_rule,
        )
        j141_build_j98_calls += b_stats["j98_calls"]
        res = run_live_role_guarded_demo(
            system,
            r["source"],
            r["exemplar"],
            rebuilt_ctx,
            presence_keys=rebuilt_presence,
            vetoed_dest_keys=vetoed_keys,
            input_fn=_no_reply,
            plain=True,
        )
        facts = gs.parse_emitted_facts(res["seg_texts"])
        j141_cases.append({
            "qid": qid,
            "expected": r["expected"],
            "is_noop": is_noop,
            "answer": res["answer"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "conflict_flagged": res["conflict_flagged"],
            "vetoed": res["vetoed"],
            "role_checks": res["role_checks"],
            "raw_reads": res["raw_reads"],
            "membership_checks": res["membership_checks"],
            "wrong_facts": gs.count_wrong_facts(facts, j102_clean_edges),
            "n_facts": len(facts),
            "visuals_ok": gs.visuals_complete_ordered(res),
            "seg_texts": res["seg_texts"],
            "tile_keys": res["tile_keys"],
        })

    # --- Post-execution scoring against J140, J141, and J142 ---
    j140_ref = json.loads(j140_path.read_text(encoding="utf-8"))
    j141_ref = json.loads(j141_path.read_text(encoding="utf-8"))
    j142_ref = json.loads(j142_path.read_text(encoding="utf-8"))

    j140_ref_by_qid = {int(c["qid"]): c for c in j140_ref["fault_cases"]}
    j141_clean_ref_by_qid = {int(c["qid"]): c for c in j141_ref["clean_cases"]}
    j141_fault_ref_by_qid = {int(c["qid"]): c for c in j141_ref["fault_cases"]}

    def _check_j142_parity(
        cases: list[dict[str, Any]],
        j142_recs: list[dict[str, Any]],
        orig_by_qid: dict[int, dict[str, Any]],
    ) -> tuple[int, int, int, int]:
        mask_ok = 0
        ans_ok = 0
        allow_exact_ok = 0
        allow_total = 0
        for c, rec in zip(cases, j142_recs, strict=True):
            assert c["qid"] == rec["qid"]
            allow = not c["vetoed"]
            if int(allow) == int(rec["ap"]):
                mask_ok += 1
            ref = orig_by_qid[c["qid"]]
            expected_ans = ref["answer"] if allow else None
            if c["answer"] == expected_ans:
                ans_ok += 1
            if allow:
                allow_total += 1
                if (
                    c["answer"] == ref["answer"]
                    and c["final_reason"] == ref["final_reason"]
                    and c["seg_texts"] == ref["seg_texts"]
                    and c["tile_keys"] == ref["tile_keys"]
                    and c["callback_asked"] == ref["callback_asked"]
                ):
                    allow_exact_ok += 1
        return mask_ok, ans_ok, allow_exact_ok, allow_total

    c_mask, c_ans, c_allow_ok, c_allow_tot = _check_j142_parity(
        clean_cases, j142_ref["records"]["clean"], j141_clean_ref_by_qid
    )
    j140_mask, j140_ans, j140_allow_ok, j140_allow_tot = _check_j142_parity(
        j140_cases, j142_ref["records"]["j140"], j140_ref_by_qid
    )
    j141_mask, j141_ans, j141_allow_ok, j141_allow_tot = _check_j142_parity(
        j141_cases, j142_ref["records"]["j141"], j141_fault_ref_by_qid
    )

    j141_noop_cases = [c for c in j141_cases if c["is_noop"]]
    j141_chg_cases = [c for c in j141_cases if not c["is_noop"]]
    noop_parity = sum(
        1
        for c in j141_noop_cases
        if c["qid"] in clean_by_qid
        and c["answer"] == clean_by_qid[c["qid"]]["answer"]
        and c["final_reason"] == clean_by_qid[c["qid"]]["final_reason"]
        and c["seg_texts"] == clean_by_qid[c["qid"]]["seg_texts"]
        and c["tile_keys"] == clean_by_qid[c["qid"]]["tile_keys"]
        and c["callback_asked"] == clean_by_qid[c["qid"]]["callback_asked"]
    )

    summaries = {
        "clean": _summarize_arm(clean_cases),
        "j140": _summarize_arm(j140_cases),
        "j141_changed": _summarize_arm(j141_chg_cases),
        "j141_noop": _summarize_arm(j141_noop_cases),
    }

    unguarded = {
        "clean": {
            "correct": j141_ref["clean_summary"]["correct"],
            "wrong": j141_ref["clean_summary"]["wrong_answers"],
            "abstain": j141_ref["clean_summary"]["abstentions"],
            "wrong_facts": j141_ref["clean_summary"]["wrong_facts"],
            "raw_reads": j141_ref["clean_summary"]["raw_reads"],
            "membership_checks": j141_ref["clean_summary"]["membership_checks"],
        },
        "j140": {
            "correct": j140_ref["fault_summary"]["correct"],
            "wrong": j140_ref["fault_summary"]["wrong_answers"],
            "abstain": j140_ref["fault_summary"]["abstentions"],
            "wrong_facts": j140_ref["fault_summary"]["wrong_facts"],
            "raw_reads": j140_ref["fault_summary"]["raw_reads"],
            "membership_checks": j140_ref["fault_summary"]["membership_checks"],
        },
        "j141_changed": {
            "correct": j141_ref["fault_summary"]["changed"]["correct"],
            "wrong": j141_ref["fault_summary"]["changed"]["wrong_answers"],
            "abstain": j141_ref["fault_summary"]["changed"]["abstentions"],
            "wrong_facts": j141_ref["fault_summary"]["changed"]["wrong_facts"],
            "raw_reads": j141_ref["fault_summary"]["changed"]["raw_reads"],
            "membership_checks": j141_ref["fault_summary"]["changed"]["membership_checks"],
        },
        "j141_noop": {
            "correct": j141_ref["fault_summary"]["noop"]["correct"],
            "wrong": j141_ref["fault_summary"]["noop"]["wrong_answers"],
            "abstain": j141_ref["fault_summary"]["noop"]["abstentions"],
            "wrong_facts": j141_ref["fault_summary"]["noop"]["wrong_facts"],
            "raw_reads": j141_ref["fault_summary"]["noop"]["raw_reads"],
            "membership_checks": j141_ref["fault_summary"]["noop"]["membership_checks"],
        },
    }

    gates = {
        "j142_mask_parity_662": (c_mask + j140_mask + j141_mask) == 662,
        "j142_answer_parity_662": (c_ans + j140_ans + j141_ans) == 662,
        "clean_correct_130": summaries["clean"]["correct"] == 130,
        "clean_zero_wrong": summaries["clean"]["wrong"] == 0,
        "clean_zero_wrong_facts": summaries["clean"]["wrong_facts"] == 0,
        "j140_zero_wrong": summaries["j140"]["wrong"] == 0,
        "j140_zero_wrong_facts": summaries["j140"]["wrong_facts"] == 0,
        "j141_changed_zero_wrong": summaries["j141_changed"]["wrong"] == 0,
        "j141_changed_zero_wrong_facts": summaries["j141_changed"]["wrong_facts"] == 0,
        "noop_parity_exact_6": noop_parity == 6,
        "visuals_complete_ordered_all": all(s["visuals_ok"] for s in summaries.values()),
        "veto_clean_all": all(s["veto_clean_all"] for s in summaries.values()),
        "allowed_exact_parity": (
            c_allow_ok == c_allow_tot
            and j140_allow_ok == j140_allow_tot
            and j141_allow_ok == j141_allow_tot
        ),
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": rv.SHUFFLE_SEED,
            "hub_actions": list(hub_actions),
            "leaf_inverses": list(leaf_inverses),
            "n_clean": len(clean_cases),
            "n_j140": len(j140_cases),
            "n_j141_changed": len(j141_chg_cases),
            "n_j141_noop": len(j141_noop_cases),
            "policy": "precomputed vetoed_dest_keys at build time -> 1 normalized key check before J139 guarded demo, cold no_reply",
        },
        "compilation_cost": {
            "clean_builds": 1,
            "clean_j98_calls": clean_build_stats["j98_calls"],
            "clean_vetoed_dest_keys": clean_build_stats["n_vetoed_dest_keys"],
            "clean_dest_keys": clean_build_stats["n_dest_keys"],
            "j140_builds": len(j140_cases),
            "j140_j98_calls": j140_build_j98_calls,
            "j141_builds": len(j141_cases),
            "j141_j98_calls": j141_build_j98_calls,
        },
        "summaries": summaries,
        "unguarded_reference": unguarded,
        "parity": {
            "clean_mask": c_mask,
            "clean_answer": c_ans,
            "clean_allowed_exact": f"{c_allow_ok}/{c_allow_tot}",
            "j140_mask": j140_mask,
            "j140_answer": j140_ans,
            "j140_allowed_exact": f"{j140_allow_ok}/{j140_allow_tot}",
            "j141_mask": j141_mask,
            "j141_answer": j141_ans,
            "j141_allowed_exact": f"{j141_allow_ok}/{j141_allow_tot}",
            "noop_parity_vs_clean": noop_parity,
        },
        "gates": gates,
        "records": {
            "clean": [_compact_record(c) for c in clean_cases],
            "j140": [_compact_record(c) for c in j140_cases],
            "j141": [
                {**_compact_record(c), "noop": int(c["is_noop"])}
                for c in j141_cases
            ],
        },
        "limitations": [
            "Fixed repeated development fixture (J91 seeds 23/25/31, shuffle 96).",
            "No live user replies (cold no_reply only).",
            "No independent test split or generalization claims.",
            "No deployment edits yet.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    g = report["gates"]
    cc = report["compilation_cost"]
    par = report["parity"]
    lines = [
        "# J143 Live Role Guard",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 frozen seeds: `{cfg['j91_seeds']}`",
        f"- Shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Cases: clean={cfg['n_clean']}, J140={cfg['n_j140']}, J141 changed={cfg['n_j141_changed']}, J141 no-op={cfg['n_j141_noop']}",
        "",
        "## Compilation Cost (Build-Time Guard)",
        f"- Clean: builds={cc['clean_builds']}, j98_calls={cc['clean_j98_calls']}, vetoed_dest_keys={cc['clean_vetoed_dest_keys']}/{cc['clean_dest_keys']}",
        f"- J140: builds={cc['j140_builds']}, j98_calls={cc['j140_j98_calls']}",
        f"- J141: builds={cc['j141_builds']}, j98_calls={cc['j141_j98_calls']}",
        "",
        "## Summary (Live Guarded vs Unguarded J140/J141)",
        "",
        "| Arm | Guarded C/W/A | WF | Vetoes | Raw Reads | Checks | Unguarded C/W/A | Unguarded WF |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for arm in ("clean", "j140", "j141_changed", "j141_noop"):
        s = report["summaries"][arm]
        u = report["unguarded_reference"][arm]
        lines.append(
            f"| `{arm}` | {s['correct']}/{s['wrong']}/{s['abstain']} | {s['wrong_facts']} | "
            f"{s['vetoed']} | {s['raw_reads']} | {s['membership_checks']} | "
            f"{u['correct']}/{u['wrong']}/{u['abstain']} | {u['wrong_facts']} |"
        )

    lines.extend([
        "",
        "## Parity vs J140 / J141 / J142",
        f"- Clean: mask={par['clean_mask']}/{cfg['n_clean']}, answer={par['clean_answer']}/{cfg['n_clean']}, allowed_exact={par['clean_allowed_exact']}",
        f"- J140: mask={par['j140_mask']}/{cfg['n_j140']}, answer={par['j140_answer']}/{cfg['n_j140']}, allowed_exact={par['j140_allowed_exact']}",
        f"- J141: mask={par['j141_mask']}/{cfg['n_j141_changed'] + cfg['n_j141_noop']}, answer={par['j141_answer']}/{cfg['n_j141_changed'] + cfg['n_j141_noop']}, allowed_exact={par['j141_allowed_exact']}",
        f"- J141 no-op parity vs clean: {par['noop_parity_vs_clean']}/{cfg['n_j141_noop']}",
        "",
        "## Gates",
    ])
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")
    lines.extend(["", "## Limitations"])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)

    report = run_experiment(args.data_root)
    json_text = json.dumps(report, separators=(",", ":"), sort_keys=False)
    size_bytes = len(json_text.encode("utf-8"))
    if size_bytes >= JSON_SIZE_LIMIT:
        raise ValueError(f"live-role-guard.json exceeds {JSON_SIZE_LIMIT} bytes: {size_bytes}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json_text + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(report), encoding="utf-8")

    s = report["summaries"]
    print(
        f"J143 PASS={report['gates']['pass']} "
        f"clean={s['clean']['correct']}/{s['clean']['wrong']}/{s['clean']['abstain']} "
        f"j140={s['j140']['correct']}/{s['j140']['wrong']}/{s['j140']['abstain']} "
        f"j141_chg={s['j141_changed']['correct']}/{s['j141_changed']['wrong']}/{s['j141_changed']['abstain']} "
        f"noop_parity={report['parity']['noop_parity_vs_clean']}/{report['config']['n_j141_noop']} "
        f"bytes={size_bytes}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
