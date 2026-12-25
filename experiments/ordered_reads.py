"""Combine suffix ordering with verified unfamiliar-goal retrieval (J117).

Loads J91 once (seeds 23/25/31, shuffle 96), runs 240 probes over 120 local
words, recomputes J100's 83 clean anonymous bidirectional links (166 directed
keys) unchanged as an opaque callable lookup only, and builds the J115 local
suffix index from the 120 familiar vocabulary words via
``system.estimate_local``.

Evaluates ALL 330 J107 external goal requests (+1 cyclic atlas, cold per
request) across a 2x2 factorial of ordering policies:
- ``both_fixed``:    goal order J107 ascending, source order J106 shortest-first
- ``goal_only``:     goal order J116 adaptive,  source order J106 shortest-first
- ``source_only``:   goal order J107 ascending, source order J115 adaptive
- ``both_adaptive``: goal order J116 adaptive,  source order J115 adaptive (primary)

Every arm uses J107's primary probe-until-first-hit protocol, infers unique
action owner via J85 ``action_candidates``, performs zero source probes on an
absent goal, wraps an opaque lookup in J111 ``InverseCheckedLookup`` inside
J107 ``GoalRequestLookupCache`` (always verifying every uncached hit including
goal), and runs unchanged ``live_expression.query_live`` with ordered async
visuals.

No source input enters goal ordering. No labels, global frequencies, query ID
based decisions, gold, prior query state, external membership/vector, or
candidate list enter the reader. Atlas and trusted perm are used only for
benchmark construction and independent segment audit.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.ordered_reads \\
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
from experiments import goal_order as go
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import live_expression as le
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/ordered-reads.json"
OUT_MD_PATH = ROOT / "notes/results/ordered-reads.md"
J107_JSON_PATH = bg.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_MAX_PRIMARY_CALLS = 1650
REQUIRED_MIN_SAVINGS_VS_BOTH_FIXED = 180

ARMS: tuple[tuple[str, str, str], ...] = (
    ("both_fixed", "ascending", "shortest_first"),
    ("goal_only", "adaptive", "shortest_first"),
    ("source_only", "ascending", "adaptive"),
    ("both_adaptive", "adaptive", "adaptive"),
)


def run_ordered_goal_request(
    system: le.LiveSystem,
    source_name: str,
    exemplar_name: str,
    *,
    query_id: int,
    base_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    suffix_index: dict[int, dict[str, Any]],
    basis: np.ndarray,
    n_actions: int,
    goal_policy: str,
    source_policy: str,
    depth: int = DEPTH,
    stream: expr.ExpressionStream | None = None,
    emit_text: Callable[[expr.TextSegment], None] | None = None,
) -> tuple[
    str | None,
    list[expr.TextSegment],
    bg.GoalRequestLookupCache,
    cr.InverseCheckedLookup,
    int | None,
    int | None,
    dict[str, Any],
]:
    """Run one cold external request with configurable goal and source ordering.

    Wraps ``base_lookup`` in ``InverseCheckedLookup`` inside
    ``GoalRequestLookupCache`` so every uncached hit (including goal probes) is
    verified once via its learned inverse and cached per request.
    """
    checker = cr.InverseCheckedLookup(base_lookup, inverse_map)
    cache = bg.GoalRequestLookupCache(checker)

    inferred_goal: int | None = None
    inferred_source: int | None = None

    # 1. Goal probing stage (no source input ever passed here).
    if goal_policy == "ascending":
        goal_order = list(range(n_actions))
    elif goal_policy == "adaptive":
        goal_order, _goal_scores = go.order_goal_actions(
            exemplar_name,
            action_candidates,
            suffix_index,
            n_actions=n_actions,
            use_scores=True,
        )
    else:
        raise ValueError(f"Unknown goal_policy: {goal_policy}")

    cache.phase = "goal"
    g_base0, g_ver0 = checker.base_calls, checker.verify_calls
    for act in goal_order:
        res = cache(act, exemplar_name)
        if res is not None:
            cands = action_candidates.get(int(act), frozenset())
            inferred_goal = int(next(iter(cands))) if len(cands) == 1 else None
            break
    goal_base_calls = checker.base_calls - g_base0
    goal_verify_calls = checker.verify_calls - g_ver0

    # 2. Source probing stage (zero source probes if goal is absent).
    source_action_order: list[int] = []
    cache.phase = "source"
    s_base0, s_ver0 = checker.base_calls, checker.verify_calls
    if inferred_goal is not None and inferred_goal in base_plans_by_goal:
        if source_policy == "shortest_first":
            active_plans = base_plans_by_goal[inferred_goal]
        elif source_policy == "adaptive":
            ordered_plans, _src_scores = so.order_plans_by_spelling(
                source_name,
                {inferred_goal: base_plans_by_goal[inferred_goal]},
                suffix_index,
            )
            active_plans = ordered_plans[inferred_goal]
        else:
            raise ValueError(f"Unknown source_policy: {source_policy}")

        probed_actions: set[int] = set()
        for _length, act_tup, _state_id in active_plans:
            first_act = int(act_tup[0])
            if first_act in probed_actions:
                continue
            probed_actions.add(first_act)
            source_action_order.append(first_act)
            res = cache(first_act, source_name)
            if res is not None:
                cands = action_candidates.get(first_act, frozenset())
                inferred_source = int(next(iter(cands))) if len(cands) == 1 else None
                break
    source_base_calls = checker.base_calls - s_base0
    source_verify_calls = checker.verify_calls - s_ver0

    # 3. Follow-up stage via unchanged live_expression.query_live.
    cache.phase = "followup"
    f_base0, f_ver0 = checker.base_calls, checker.verify_calls
    centered_vectors: dict[str, np.ndarray] = {}
    if inferred_goal is not None and 0 <= inferred_goal < basis.shape[0]:
        centered_vectors[exemplar_name] = basis[inferred_goal]
    if inferred_source is not None and 0 <= inferred_source < basis.shape[0]:
        centered_vectors[source_name] = basis[inferred_source]

    ans, segs = le.query_live(
        system,
        source_name,
        exemplar_name,
        query_id=query_id,
        external_lookup=cache,
        centered_vectors=centered_vectors,
        centroids=basis,
        depth=depth,
        stream=stream,
        emit_text=emit_text,
    )
    followup_base_calls = checker.base_calls - f_base0
    followup_verify_calls = checker.verify_calls - f_ver0

    stage_info = {
        "goal_order": goal_order,
        "source_order": source_action_order,
        "goal_base_calls": goal_base_calls,
        "goal_verify_calls": goal_verify_calls,
        "source_base_calls": source_base_calls,
        "source_verify_calls": source_verify_calls,
        "followup_base_calls": followup_base_calls,
        "followup_verify_calls": followup_verify_calls,
    }
    return ans, segs, cache, checker, inferred_source, inferred_goal, stage_info


def _run_arm(
    system: le.LiveSystem,
    ext_queries: list[dict[str, Any]],
    *,
    clean_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    action_candidates: dict[int, frozenset[int]],
    suffix_index: dict[int, dict[str, Any]],
    basis: np.ndarray,
    n_actions: int,
    goal_policy: str,
    source_policy: str,
    perm_inv: dict[int, int],
    true_edges: set[tuple[int, str, str]],
    depth: int = DEPTH,
) -> list[dict[str, Any]]:
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    records: list[dict[str, Any]] = []
    try:
        for q in ext_queries:
            ans, segs, cache, checker, inf_src, inf_goal, info = run_ordered_goal_request(
                system,
                q["source"],
                q["exemplar"],
                query_id=int(q["qid"]),
                base_lookup=clean_lookup,
                inverse_map=inverse_map,
                base_plans_by_goal=base_plans_by_goal,
                action_candidates=action_candidates,
                suffix_index=suffix_index,
                basis=basis,
                n_actions=n_actions,
                goal_policy=goal_policy,
                source_policy=source_policy,
                depth=depth,
                stream=stream,
            )
            facts, bad_intermediate = bm._audit_segments(segs, perm_inv, true_edges)
            seg_ids = [(s.query_id, s.segment_index) for s in segs]
            seg_texts = [s.text for s in segs]
            records.append({
                "qid": int(q["qid"]),
                "pair": list(q["pair"]),
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
                "answer": ans,
                "inferred_source": inf_src,
                "inferred_goal": inf_goal,
                "goal_order": info["goal_order"],
                "source_order": info["source_order"],
                "goal_base_calls": info["goal_base_calls"],
                "goal_verify_calls": info["goal_verify_calls"],
                "source_base_calls": info["source_base_calls"],
                "source_verify_calls": info["source_verify_calls"],
                "followup_base_calls": info["followup_base_calls"],
                "followup_verify_calls": info["followup_verify_calls"],
                "cache_hits": cache.cache_hits,
                "base_calls": checker.base_calls,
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
        q_tiles = tiles_by_q.get(rec["qid"], [])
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


def _summarize_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [cr._outcome(r["answer"], r["expected"]) for r in records]
    unsupported = [r for r in records if r["inferred_goal"] is None]
    goal_base = sum(r["goal_base_calls"] for r in records)
    goal_ver = sum(r["goal_verify_calls"] for r in records)
    src_base = sum(r["source_base_calls"] for r in records)
    src_ver = sum(r["source_verify_calls"] for r in records)
    fol_base = sum(r["followup_base_calls"] for r in records)
    fol_ver = sum(r["followup_verify_calls"] for r in records)
    return {
        "total": len(records),
        "correct": sum(o == "correct" for o in outcomes),
        "abstain": sum(o == "abstain" for o in outcomes),
        "wrong": sum(o == "wrong" for o in outcomes),
        "goal_supported": len(records) - len(unsupported),
        "goal_unsupported": len(unsupported),
        "unsupported_source_probes": sum(r["source_base_calls"] for r in unsupported),
        "goal_base_calls": goal_base,
        "goal_verify_calls": goal_ver,
        "goal_total_calls": goal_base + goal_ver,
        "source_base_calls": src_base,
        "source_verify_calls": src_ver,
        "source_total_calls": src_base + src_ver,
        "followup_base_calls": fol_base,
        "followup_verify_calls": fol_ver,
        "followup_total_calls": fol_base + fol_ver,
        "base_calls": sum(r["base_calls"] for r in records),
        "verify_calls": sum(r["verify_calls"] for r in records),
        "total_calls": sum(r["total_calls"] for r in records),
        "cache_hits": sum(r["cache_hits"] for r in records),
        "max_calls_per_request": max((r["total_calls"] for r in records), default=0),
        "verify_pass": sum(r["verify_pass"] for r in records),
        "verify_mismatch": sum(r["verify_mismatch"] for r in records),
        "verify_missing": sum(r["verify_missing"] for r in records),
        "verify_no_inverse": sum(r["verify_no_inverse"] for r in records),
        "returned_facts": sum(len(r["facts"]) for r in records),
        "bad_intermediate": sum(r["bad_intermediate"] for r in records),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def _compact_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            r["qid"],
            r["pair"],
            cr._outcome(r["answer"], r["expected"]),
            r["goal_base_calls"],
            r["goal_verify_calls"],
            r["source_base_calls"],
            r["source_verify_calls"],
            r["followup_base_calls"],
            r["followup_verify_calls"],
            r["total_calls"],
            r["inferred_goal"],
            r["inferred_source"],
            r["bad_intermediate"],
            r["visuals_ok"],
            r["text_digest"],
            r["tile_digest"],
            r["source"],
            r["exemplar"],
            r["expected"],
            r["answer"],
            r["goal_order"],
            r["source_order"],
            r["facts"],
            r["trace"],
        ]
        for r in records
    ]


def compare_to_j107(
    arm_rows: dict[str, list[list[Any]]],
    j107_path: Path = J107_JSON_PATH,
) -> dict[str, Any]:
    """Compare every arm's answers, text/tile digests, and inferred goals vs J107."""
    if not j107_path.exists():
        return {"compared": False, "reason": "j107_json_missing"}
    j107 = json.loads(j107_path.read_text(encoding="utf-8"))
    ref_ext = [row for row in j107["cases"]["primary_clean"] if row[1] == "external"]
    ref_summary = j107["summary"]["primary_clean"]

    per_arm: dict[str, dict[str, Any]] = {}
    all_exact = True
    for arm_name, rows in arm_rows.items():
        if len(rows) != len(ref_ext):
            all_exact = False
            per_arm[arm_name] = {"compared": False, "reason": "row_count_mismatch"}
            continue
        ans_mm = 0
        txt_mm = 0
        tile_mm = 0
        goal_mm = 0
        for row, ref in zip(rows, ref_ext, strict=True):
            # J107: [0:qid, 1:suite, 2:pair, ..., 20:text_d, 21:tile_d, 22:src, 23:ex, 24:exp, 25:ans, 26:inf_src, 27:inf_goal]
            ident = (row[0], row[1], row[16], row[17], row[18])
            if ident != (ref[0], ref[2], ref[22], ref[23], ref[24]):
                raise ValueError(f"Identity mismatch vs J107 in {arm_name} at qid={row[0]}")
            if row[19] != ref[25]:
                ans_mm += 1
            if row[14] != ref[20]:
                txt_mm += 1
            if row[15] != ref[21]:
                tile_mm += 1
            if row[10] != ref[27]:
                goal_mm += 1
        exact = (ans_mm == 0 and txt_mm == 0 and tile_mm == 0 and goal_mm == 0)
        if not exact:
            all_exact = False
        per_arm[arm_name] = {
            "exact": exact,
            "answer_mismatches": ans_mm,
            "text_digest_mismatches": txt_mm,
            "tile_digest_mismatches": tile_mm,
            "inferred_goal_mismatches": goal_mm,
        }

    return {
        "compared": True,
        "all_arms_exact": all_exact,
        "j107_unchecked_external_calls": ref_summary["store_calls"],
        "j107_unchecked_goal_calls": ref_summary["goal_calls"],
        "j107_unchecked_source_calls": ref_summary["source_calls"],
        "j107_unchecked_followup_calls": ref_summary["followup_calls"],
        "per_arm": per_arm,
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j107_path: Path = J107_JSON_PATH,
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

    suffix_index, local_estimate_calls = so.build_local_suffix_index(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    basis = np.eye(n_states, dtype=np.float32)
    clean_lookup = a100.make_dict_lookup(primary_store)

    # --- Freeze complete. Atlas and trusted perm used for benchmark & audit only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_queries, training = bg.build_unfamiliar_goal_queries(atlas_facts)
    true_edges = bm._build_true_edges(atlas_facts)
    true_edges.update(bm._build_true_edges(training))

    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    audit_inverse = {action: orig for orig, action in enumerate(trusted_perm)}

    summaries: dict[str, dict[str, Any]] = {}
    cases: dict[str, list[list[Any]]] = {}
    for arm_name, goal_policy, source_policy in ARMS:
        recs = _run_arm(
            system,
            ext_queries,
            clean_lookup=clean_lookup,
            inverse_map=inverse_map,
            base_plans_by_goal=base_plans_by_goal,
            action_candidates=action_candidates,
            suffix_index=suffix_index,
            basis=basis,
            n_actions=n_actions,
            goal_policy=goal_policy,
            source_policy=source_policy,
            perm_inv=audit_inverse,
            true_edges=true_edges,
            depth=DEPTH,
        )
        summaries[arm_name] = _summarize_arm(recs)
        cases[arm_name] = _compact_rows(recs)

    j107_cmp = compare_to_j107(cases, j107_path=j107_path)

    prim = summaries["both_adaptive"]
    fixed = summaries["both_fixed"]
    goal_only = summaries["goal_only"]
    src_only = summaries["source_only"]

    savings_vs_both_fixed = fixed["total_calls"] - prim["total_calls"]
    savings_vs_goal_only = goal_only["total_calls"] - prim["total_calls"]
    savings_vs_source_only = src_only["total_calls"] - prim["total_calls"]

    gates = {
        "exact_parity_all_arms_vs_j107": (
            all(s["total"] == 330 for s in summaries.values())
            and bool(j107_cmp.get("all_arms_exact"))
        ),
        "zero_wrong_or_bad_intermediate_all_arms": all(
            s["wrong"] == 0 and s["bad_intermediate"] == 0 for s in summaries.values()
        ),
        "zero_unsupported_source_probes_all_arms": all(
            s["unsupported_source_probes"] == 0 for s in summaries.values()
        ),
        "visuals_complete_ordered_all_arms": all(
            s["visuals_all_ok"] for s in summaries.values()
        ),
        "primary_le_1650_physical_calls": (
            prim["total_calls"] <= REQUIRED_MAX_PRIMARY_CALLS
        ),
        "primary_ge_180_fewer_than_both_fixed": (
            savings_vs_both_fixed >= REQUIRED_MIN_SAVINGS_VS_BOTH_FIXED
        ),
        "primary_strictly_fewer_than_single_adaptive": (
            prim["total_calls"] < goal_only["total_calls"]
            and prim["total_calls"] < src_only["total_calls"]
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
            "startup_local_estimate_calls": local_estimate_calls,
            "suffix_lengths": list(so.SUFFIX_LENGTHS),
            "depth": DEPTH,
            "transition_tol": bm.TRANSITION_TOL,
            "n_actions": n_actions,
            "n_external": len(ext_queries),
            "checker": "InverseCheckedLookup inside GoalRequestLookupCache (always verify every uncached hit incl goal)",
        },
        "startup_suffix_counts": {
            str(sid): entry["n_words"] for sid, entry in sorted(suffix_index.items())
        },
        "compilation": {
            "compiled_forward_links": primary_compile_stats["compiled_forward_links"],
            "compiled_inverse_links": primary_compile_stats["compiled_inverse_links"],
            "compiled_entries": primary_compile_stats["compiled_entries"],
            "active_spellings": primary_compile_stats["active_spellings"],
        },
        "j107_comparison": j107_cmp,
        "summary": summaries,
        "savings": {
            "primary_vs_both_fixed": savings_vs_both_fixed,
            "primary_vs_goal_only": savings_vs_goal_only,
            "primary_vs_source_only": savings_vs_source_only,
        },
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with prefiltered known J100 "
            "anonymous evidence (83 bidirectional links / 166 directed keys) and "
            "a local suffix spelling prior (lengths 1, 2, 3) fitted only on the "
            "120 familiar local vocabulary words. Evaluates 330 clean J107 "
            "external unfamiliar-goal requests; no unseen performance or "
            "corruption claim."
        ),
        "schema": [
            "qid", "pair", "outcome",
            "goal_base", "goal_verify",
            "source_base", "source_verify",
            "followup_base", "followup_verify",
            "total_calls",
            "inferred_goal", "inferred_source",
            "bad_intermediate", "visuals_ok",
            "text_digest", "tile_digest",
            "source", "exemplar", "expected", "answer",
            "goal_order", "source_order",
            "facts", "trace",
        ],
        "cases": cases,
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size = len(raw.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    cfg = report["config"]
    jc = report["j107_comparison"]
    sav = report["savings"]
    g = report["gates"]

    lines = [
        "# J117 Ordered Reads (Combined Suffix Ordering + Verified Unfamiliar-Goal Retrieval)",
        "",
        "2x2 factorial on all 330 J107 external unfamiliar-goal requests (+1 cyclic atlas, cold per request), with J111 `InverseCheckedLookup` verifying every uncached hit (including goal probes) inside J107 `GoalRequestLookupCache`.",
        "",
        "## Startup (Separate from Query Calls)",
        f"- `startup_lookups` (local hub bags): `{cfg['startup_lookups']}`",
        f"- `startup_local_estimate_calls` (local vocab suffix index): `{cfg['startup_local_estimate_calls']}`",
        f"- Familiar words per inferred state: `{report['startup_suffix_counts']}`",
        "",
        "## Factorial Results (Physical Calls Incl. Verification)",
        "| Arm | Goal (base+ver) | Source (base+ver) | Followup (base+ver) | Base | Verify | Total | Max/req | Correct | Abstain | Wrong | Bad inter | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm_name, _gp, _sp in ARMS:
        s = report["summary"][arm_name]
        lines.append(
            f"| {arm_name} | {s['goal_total_calls']} ({s['goal_base_calls']}+{s['goal_verify_calls']}) "
            f"| {s['source_total_calls']} ({s['source_base_calls']}+{s['source_verify_calls']}) "
            f"| {s['followup_total_calls']} ({s['followup_base_calls']}+{s['followup_verify_calls']}) "
            f"| {s['base_calls']} | {s['verify_calls']} | {s['total_calls']} | {s['max_calls_per_request']} "
            f"| {s['correct']} | {s['abstain']} | {s['wrong']} | {s['bad_intermediate']} | {s['visuals_all_ok']} |"
        )
    lines.extend([
        "",
        f"- Unchecked J107 external baseline: total `{jc.get('j107_unchecked_external_calls')}` (goal `{jc.get('j107_unchecked_goal_calls')}`, source `{jc.get('j107_unchecked_source_calls')}`, followup `{jc.get('j107_unchecked_followup_calls')}`)",
        f"- Savings (primary `both_adaptive`): vs `both_fixed` `{sav['primary_vs_both_fixed']}`, vs `goal_only` `{sav['primary_vs_goal_only']}`, vs `source_only` `{sav['primary_vs_source_only']}`",
        f"- All arms exact parity vs J107: `{jc.get('all_arms_exact')}`",
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ])
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="J117 ordered-reads benchmark.")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "passed": report["gates"]["passed"],
        "gates": report["gates"],
        "savings": report["savings"],
        "totals": {k: v["total_calls"] for k, v in report["summary"].items()},
        "json_bytes": OUT_JSON_PATH.stat().st_size,
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
