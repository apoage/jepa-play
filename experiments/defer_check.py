"""Deferred value verification: separate action availability from value verification (J87).

For each known source and exemplar word, the state estimator probes the raw
corrupted lookup in ascending opaque action ID using ONLY presence vs absence
(never inspecting the returned name):
- Intersects J85 map-derived candidate source sets on positive probes.
- Stops immediately on an empty intersection (contradiction early stop).
- Otherwise exhausts all actions.
- Abstains on no positives, ambiguity, or contradiction.

All value execution runs exclusively through the J84 latent inverse guard over
the same corrupted lookup, with no cache, no clean signatures, permutation, gold
or role labels. Uses unchanged J25 ``query_live`` and async expression stream
join after queries.

Runs the exact same policy (no mode input) on BOTH:
1. J85 1200 substitution/clean cases (paired against ``state-probes.json`` exhaustive)
2. J86 880 insertion/clean cases (paired against ``extra-links.json`` exhaustive)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax

from experiments import extra_links as el
from experiments import latent_inverse as li
from experiments import live_expression as le
from experiments import local_conflict as lc
from experiments import local_gap as lg
from experiments import state_probes as sp
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = lg.SEED
VISUAL_SEED = lg.VISUAL_SEED
DEPTH = lg.DEPTH
ADJ_EDGES = lg.ADJ_EDGES
PAIRS_6 = lg.PAIRS_6
DEFAULT_TOL = li.DEFAULT_TOL

J85_JSON_PATH = ROOT / "notes/results/state-probes.json"
J86_JSON_PATH = ROOT / "notes/results/extra-links.json"
OUT_JSON_PATH = ROOT / "notes/results/defer-check.json"
OUT_MD_PATH = ROOT / "notes/results/defer-check.md"

J85_EXHAUSTIVE_RAW_REF = 17280
J86_EXHAUSTIVE_RAW_REF = 10720
RAW_CALL_RATIO_MAX = 0.85


def make_deferred_state_estimator(
    raw_lookup: Any,
    action_candidates: dict[int, frozenset[int]],
    *,
    n_actions: int,
) -> tuple[Any, set[str], dict[str, int]]:
    """Build a name-blind presence-only state estimator over ``raw_lookup``.

    Uses ONLY ``raw_lookup.lookup(a, word) is not None``; never reads or stores
    the returned name string. Intersects ``action_candidates[a]`` on positives,
    stops immediately on an empty intersection, otherwise exhausts all actions.
    """
    vocab = set(raw_lookup.words)
    stats = {
        "calls": 0,
        "probes": 0,
        "successes": 0,
        "empty_intersection_early_stops": 0,
        "no_success_abstains": 0,
        "ambiguous_abstains": 0,
        "unknown_word_abstains": 0,
    }

    def estimate(word: str) -> int | None:
        stats["calls"] += 1
        if word not in vocab:
            stats["unknown_word_abstains"] += 1
            return None

        candidates: set[int] | None = None
        saw_success = False
        for a in range(n_actions):
            stats["probes"] += 1
            present = raw_lookup.lookup(a, word) is not None
            if not present:
                continue
            saw_success = True
            stats["successes"] += 1
            act_cands = action_candidates.get(a, frozenset())
            if candidates is None:
                candidates = set(act_cands)
            else:
                candidates &= act_cands

            if not candidates:
                stats["empty_intersection_early_stops"] += 1
                return None

        if not saw_success:
            stats["no_success_abstains"] += 1
            return None
        if len(candidates) == 1:
            return next(iter(candidates))
        stats["ambiguous_abstains"] += 1
        return None

    return estimate, vocab, stats


def make_deferred_system(
    base_system: le.LiveSystem,
    raw_lookup: Any,
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
) -> tuple[le.LiveSystem, li.LatentInverseGuardLookup, dict[str, int]]:
    """Build a LiveSystem with name-blind raw presence probes and J84 guarded execution."""
    n_actions = len(base_system.perm)
    guard = li.LatentInverseGuardLookup(raw_lookup, inverse_map)
    estimate_local, vocab, probe_stats = make_deferred_state_estimator(
        raw_lookup,
        action_candidates,
        n_actions=n_actions,
    )
    arm_sys = le.LiveSystem(
        navigator=base_system.navigator,
        missing_state=base_system.missing_state,
        local_familiar=guard,
        local_vocab=vocab,
        estimate_local=estimate_local,
        perm=base_system.perm,
        renderer=base_system.renderer,
    )
    return arm_sys, guard, probe_stats


def run_j85_suite(
    base_system: le.LiveSystem,
    training: list[list[str]],
    fact_map: dict[tuple[int, str], str],
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any]:
    """Run the deferred policy on J85's 1200 substitution/clean cases."""
    n_triples = len(training)
    n_actions = len(base_system.perm)
    stream = expr.ExpressionStream(base_system.renderer.render, keep_tiles=False)
    text_ids: list[tuple[int, int]] = []
    cases: list[list[Any]] = []
    summary = {k: sp._empty_bucket() for k in lc.CATEGORIES}

    totals = {
        "raw_read_calls_incl_probes": 0,
        "corrupted_hits": 0,
        "guard_calls": 0,
        "reciprocal_accepts": 0,
        "witness_accepts": 0,
        "guard_rejections": 0,
        "abstain_no_inverse": 0,
        "estimate_calls": 0,
        "probe_calls": 0,
        "probe_successes": 0,
        "empty_intersection_early_stops": 0,
        "incorrect_emitted_facts": 0,
    }
    qid = 0

    def _run_one(
        arm_sys: le.LiveSystem,
        t_idx: int,
        src: int,
        dst: int,
        c_edge: tuple[int, int] | None,
    ) -> None:
        nonlocal qid
        triple = training[t_idx]
        exemplar_triple = training[(t_idx + 1) % n_triples]
        source_name = triple[src]
        exemplar_name = exemplar_triple[dst]
        expected = triple[dst]
        cat = lc.gold_category(src, dst, c_edge)

        ans, segs = le.query_live(
            arm_sys,
            source_name,
            exemplar_name,
            query_id=qid,
            external_lookup=None,
            centered_vectors=None,
            centroids=None,
            depth=DEPTH,
            stream=stream,
        )
        for seg in segs:
            text_ids.append((seg.query_id, seg.segment_index))

        bad_facts = lc.check_emitted_facts_clean(segs, fact_map)
        totals["incorrect_emitted_facts"] += bad_facts

        if ans is None:
            outcome = "abstain"
        elif nav.key(ans) == nav.key(expected):
            outcome = "correct"
        else:
            outcome = "silent_wrong"

        sp._bump(summary[cat], outcome, bad_facts)
        e_code = -1 if c_edge is None else ADJ_EDGES.index(c_edge)
        cases.append([qid, t_idx, src, dst, e_code, cat, outcome, len(segs), bad_facts])
        qid += 1

    def _accum(raw: Any, guard: li.LatentInverseGuardLookup, stats: dict[str, int]) -> None:
        totals["raw_read_calls_incl_probes"] += raw.calls
        totals["corrupted_hits"] += getattr(raw, "corrupted_hits", 0)
        totals["guard_calls"] += guard.guard_calls
        totals["reciprocal_accepts"] += guard.reciprocal_accepts
        totals["witness_accepts"] += guard.witness_accepts
        totals["guard_rejections"] += guard.rejections
        totals["abstain_no_inverse"] += guard.abstain_no_inverse
        totals["estimate_calls"] += stats["calls"]
        totals["probe_calls"] += stats["probes"]
        totals["probe_successes"] += stats["successes"]
        totals["empty_intersection_early_stops"] += stats["empty_intersection_early_stops"]

    # 1. Clean control: 40 * 6 = 240
    clean_raw = lc.CountingLocalLookup(base_system.local_familiar)
    clean_sys, clean_guard, clean_stats = make_deferred_system(
        base_system, clean_raw, inverse_map, action_candidates
    )
    for t_idx in range(n_triples):
        for src, dst in PAIRS_6:
            _run_one(clean_sys, t_idx, src, dst, c_edge=None)
    _accum(clean_raw, clean_guard, clean_stats)

    # 2. Substitutions: 40 * 4 = 160 injections, 6 queries each = 960
    for t_idx in range(n_triples):
        triple = training[t_idx]
        other_triple = training[(t_idx + 2) % n_triples]
        for r, s in ADJ_EDGES:
            act_rs = lg.find_opaque_action(
                base_system.local_familiar, n_actions, triple[r], triple[s]
            )
            corrupted_pair = (act_rs, triple[r])
            replacement_word = other_triple[s]
            raw = lc.CorruptedLocalLookup(
                base_system.local_familiar, corrupted_pair, replacement_word
            )
            arm_sys, guard, stats = make_deferred_system(
                base_system, raw, inverse_map, action_candidates
            )
            for src, dst in PAIRS_6:
                _run_one(arm_sys, t_idx, src, dst, c_edge=(r, s))
            _accum(raw, guard, stats)

    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests = len({t.digest for t in tiles})
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    total_correct = sum(b["correct"] for b in summary.values())
    total_abstain = sum(b["abstain"] for b in summary.values())
    total_incorrect = sum(b["silent_wrong"] for b in summary.values())

    return {
        "total_queries": len(cases),
        "total_correct": total_correct,
        "total_abstain": total_abstain,
        "total_incorrect": total_incorrect,
        "segments_emitted": len(text_ids),
        "visuals_rendered": len(tiles),
        "distinct_tile_digests": distinct_digests,
        "visual_ids_match_text_ids": visual_ids_match,
        **totals,
        "summary": summary,
        "cases": cases,
    }


def run_j86_suite(
    base_system: le.LiveSystem,
    training: list[list[str]],
    fact_map: dict[tuple[int, str], str],
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any]:
    """Run the deferred policy on J86's 880 reciprocal extra-link/clean cases."""
    n_triples = len(training)
    n_actions = len(base_system.perm)
    stream = expr.ExpressionStream(base_system.renderer.render, keep_tiles=False)
    text_ids: list[tuple[int, int]] = []
    cases: list[list[Any]] = []
    summary = {k: el._empty_bucket() for k in el.CATEGORIES}

    totals = {
        "raw_read_calls_incl_probes": 0,
        "extra_hits": 0,
        "guard_calls": 0,
        "reciprocal_accepts": 0,
        "witness_accepts": 0,
        "guard_rejections": 0,
        "abstain_no_inverse": 0,
        "estimate_calls": 0,
        "probe_calls": 0,
        "probe_successes": 0,
        "empty_intersection_early_stops": 0,
        "incorrect_emitted_facts": 0,
    }
    qid = 0

    def _run_one(
        arm_sys: le.LiveSystem,
        inj_triple_idx: int,
        src_triple_idx: int,
        src_role: int,
        dst_role: int,
        e_code: int,
        endpoint_code: int,
        category: str,
    ) -> None:
        nonlocal qid
        src_triple = training[src_triple_idx]
        exemplar_triple = training[(inj_triple_idx + 1) % n_triples]
        source_name = src_triple[src_role]
        exemplar_name = exemplar_triple[dst_role]
        expected = src_triple[dst_role]

        ans, segs = le.query_live(
            arm_sys,
            source_name,
            exemplar_name,
            query_id=qid,
            external_lookup=None,
            centered_vectors=None,
            centroids=None,
            depth=DEPTH,
            stream=stream,
        )
        for seg in segs:
            text_ids.append((seg.query_id, seg.segment_index))

        bad_facts = lc.check_emitted_facts_clean(segs, fact_map)
        totals["incorrect_emitted_facts"] += bad_facts

        if ans is None:
            outcome = "abstain"
        elif nav.key(ans) == nav.key(expected):
            outcome = "correct_unflagged" if category == "conflict" else "correct"
        else:
            outcome = "incorrect"

        el._bump(
            summary[category],
            category,
            "correct" if outcome == "correct_unflagged" else outcome,
            bad_facts,
        )
        cases.append([
            qid,
            inj_triple_idx,
            src_triple_idx,
            src_role,
            dst_role,
            e_code,
            endpoint_code,
            category,
            outcome,
            len(segs),
            bad_facts,
        ])
        qid += 1

    def _accum(raw: Any, guard: li.LatentInverseGuardLookup, stats: dict[str, int]) -> None:
        totals["raw_read_calls_incl_probes"] += raw.calls
        totals["extra_hits"] += getattr(raw, "extra_hits", 0)
        totals["guard_calls"] += guard.guard_calls
        totals["reciprocal_accepts"] += guard.reciprocal_accepts
        totals["witness_accepts"] += guard.witness_accepts
        totals["guard_rejections"] += guard.rejections
        totals["abstain_no_inverse"] += guard.abstain_no_inverse
        totals["estimate_calls"] += stats["calls"]
        totals["probe_calls"] += stats["probes"]
        totals["probe_successes"] += stats["successes"]
        totals["empty_intersection_early_stops"] += stats["empty_intersection_early_stops"]

    # 1. Clean control: 40 * 6 = 240
    clean_raw = lc.CountingLocalLookup(base_system.local_familiar)
    clean_sys, clean_guard, clean_stats = make_deferred_system(
        base_system, clean_raw, inverse_map, action_candidates
    )
    for t_idx in range(n_triples):
        for src, dst in PAIRS_6:
            _run_one(
                clean_sys,
                inj_triple_idx=t_idx,
                src_triple_idx=t_idx,
                src_role=src,
                dst_role=dst,
                e_code=-1,
                endpoint_code=-1,
                category="clean",
            )
    _accum(clean_raw, clean_guard, clean_stats)

    # 2. Reciprocal extra-link injections: 40 * 4 = 160 injections, 4 queries each = 640
    for t_idx in range(n_triples):
        triple = training[t_idx]
        other_idx = (t_idx + 2) % n_triples
        other_triple = training[other_idx]
        for e_code, (r, s) in enumerate(ADJ_EDGES):
            x = triple[s]
            y = other_triple[r]
            act_rs = lg.find_opaque_action(
                base_system.local_familiar, n_actions, triple[r], triple[s]
            )
            act_sr = lg.find_opaque_action(
                base_system.local_familiar, n_actions, triple[s], triple[r]
            )
            additions = {
                (act_rs, x): y,
                (act_sr, y): x,
            }
            raw = el.ExtraLinksLocalLookup(base_system.local_familiar, additions)
            arm_sys, guard, stats = make_deferred_system(
                base_system, raw, inverse_map, action_candidates
            )
            for dst in (0, 1, 2):
                if dst != s:
                    _run_one(
                        arm_sys,
                        inj_triple_idx=t_idx,
                        src_triple_idx=t_idx,
                        src_role=s,
                        dst_role=dst,
                        e_code=e_code,
                        endpoint_code=0,
                        category="conflict",
                    )
            for dst in (0, 1, 2):
                if dst != r:
                    _run_one(
                        arm_sys,
                        inj_triple_idx=t_idx,
                        src_triple_idx=other_idx,
                        src_role=r,
                        dst_role=dst,
                        e_code=e_code,
                        endpoint_code=1,
                        category="conflict",
                    )
            _accum(raw, guard, stats)

    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests = len({t.digest for t in tiles})
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    total_correct_clean = summary["clean"]["correct"]
    total_correct_unflagged = summary["conflict"]["correct_unflagged"]
    total_abstain = summary["clean"]["abstain"] + summary["conflict"]["abstain"]
    total_incorrect = summary["clean"]["incorrect"] + summary["conflict"]["incorrect"]

    return {
        "total_queries": len(cases),
        "total_correct_clean": total_correct_clean,
        "total_correct_unflagged": total_correct_unflagged,
        "total_abstain": total_abstain,
        "total_incorrect": total_incorrect,
        "segments_emitted": len(text_ids),
        "visuals_rendered": len(tiles),
        "distinct_tile_digests": distinct_digests,
        "visual_ids_match_text_ids": visual_ids_match,
        **totals,
        "summary": summary,
        "cases": cases,
    }


def pair_j85_cases(
    deferred_cases: list[list[Any]],
    ref_cases: list[list[Any]],
) -> dict[str, Any]:
    """Paired comparison by (t_idx, src, dst, e_code)."""
    d_map = {(r[1], r[2], r[3], r[4]): r[6] for r in deferred_cases}
    r_map = {(r[1], r[2], r[3], r[4]): r[6] for r in ref_cases}
    if len(d_map) != len(deferred_cases) or len(r_map) != len(ref_cases):
        raise ValueError("Duplicate J85 case identity detected")
    if set(d_map.keys()) != set(r_map.keys()):
        raise ValueError("J85 case identity mismatch")
    transitions: dict[str, int] = {}
    matches = 0
    mismatches = 0
    for ident, d_out in d_map.items():
        r_out = r_map[ident]
        key = f"{d_out}_to_{r_out}"
        transitions[key] = transitions.get(key, 0) + 1
        if d_out == r_out:
            matches += 1
        else:
            mismatches += 1
    return {
        "paired_cases": len(d_map),
        "exact_outcome_matches": matches,
        "outcome_mismatches": mismatches,
        "transitions": transitions,
    }


def pair_j86_cases(
    deferred_cases: list[list[Any]],
    ref_cases: list[list[Any]],
) -> dict[str, Any]:
    """Paired comparison by (inj_triple_idx, src_triple_idx, src_role, dst_role, e_code, endpoint_code)."""
    d_map = {(r[1], r[2], r[3], r[4], r[5], r[6]): r[8] for r in deferred_cases}
    r_map = {(r[1], r[2], r[3], r[4], r[5], r[6]): r[8] for r in ref_cases}
    if len(d_map) != len(deferred_cases) or len(r_map) != len(ref_cases):
        raise ValueError("Duplicate J86 case identity detected")
    if set(d_map.keys()) != set(r_map.keys()):
        raise ValueError("J86 case identity mismatch")
    transitions: dict[str, int] = {}
    matches = 0
    mismatches = 0
    for ident, d_out in d_map.items():
        r_out = r_map[ident]
        key = f"{d_out}_to_{r_out}"
        transitions[key] = transitions.get(key, 0) + 1
        if d_out == r_out:
            matches += 1
        else:
            mismatches += 1
    return {
        "paired_cases": len(d_map),
        "exact_outcome_matches": matches,
        "outcome_mismatches": mismatches,
        "transitions": transitions,
    }


def check_gates(
    j85_res: dict[str, Any],
    j86_res: dict[str, Any],
    j85_vs_ex: dict[str, Any],
    j86_vs_ex: dict[str, Any],
) -> dict[str, bool]:
    j85_affected = j85_res["summary"]["affected"]
    j86_clean = j86_res["summary"]["clean"]
    j86_conflict = j86_res["summary"]["conflict"]
    gates = {
        "j85_reproduces_exhaustive_all_1200": (
            j85_vs_ex["paired_cases"] == 1200
            and j85_vs_ex["exact_outcome_matches"] == 1200
            and j85_vs_ex["outcome_mismatches"] == 0
        ),
        "j85_880_correct_320_affected_abstain": (
            j85_res["total_correct"] == 880
            and j85_res["total_abstain"] == 320
            and j85_affected["abstain"] == 320
            and j85_res["total_incorrect"] == 0
        ),
        "j86_reproduces_exhaustive_all_880": (
            j86_vs_ex["paired_cases"] == 880
            and j86_vs_ex["exact_outcome_matches"] == 880
            and j86_vs_ex["outcome_mismatches"] == 0
        ),
        "j86_240_clean_correct_640_conflict_abstain": (
            j86_clean["total"] == 240
            and j86_clean["correct"] == 240
            and j86_conflict["total"] == 640
            and j86_conflict["abstain"] == 640
            and j86_conflict["correct_unflagged"] == 0
            and j86_res["total_incorrect"] == 0
        ),
        "zero_wrong_finals_both": (
            j85_res["total_incorrect"] == 0 and j86_res["total_incorrect"] == 0
        ),
        "zero_incorrect_emitted_facts_both": (
            j85_res["incorrect_emitted_facts"] == 0
            and j86_res["incorrect_emitted_facts"] == 0
        ),
        "visual_coverage_complete_both": (
            bool(j85_res["visual_ids_match_text_ids"])
            and bool(j86_res["visual_ids_match_text_ids"])
        ),
        "j85_raw_calls_le_85pct_exhaustive": (
            j85_res["raw_read_calls_incl_probes"] <= J85_EXHAUSTIVE_RAW_REF * RAW_CALL_RATIO_MAX
        ),
        "j86_raw_calls_le_85pct_exhaustive": (
            j86_res["raw_read_calls_incl_probes"] <= J86_EXHAUSTIVE_RAW_REF * RAW_CALL_RATIO_MAX
        ),
    }
    gates["passed"] = all(gates.values())
    return gates


def run() -> dict[str, Any]:
    system, training, _unique_sigs = lg.fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    fact_map = lg.build_clean_fact_map(training, system.perm)

    inverse_map, _choice_records = li.select_latent_inverses(
        system.navigator.codes,
        system.navigator.maps,
        system.missing_state,
        tol=DEFAULT_TOL,
    )
    action_candidates, _cand_records = sp.derive_action_source_candidates(
        system.navigator.codes,
        system.navigator.maps,
        system.missing_state,
        tol=DEFAULT_TOL,
    )

    j85_res = run_j85_suite(system, training, fact_map, inverse_map, action_candidates)
    j86_res = run_j86_suite(system, training, fact_map, inverse_map, action_candidates)

    j85_ref = json.loads(J85_JSON_PATH.read_text())
    j86_ref = json.loads(J86_JSON_PATH.read_text())

    j85_vs_ex = pair_j85_cases(j85_res["cases"], j85_ref["exhaustive_cases"])
    j85_vs_early = pair_j85_cases(j85_res["cases"], j85_ref["primary_cases"])
    j86_vs_ex = pair_j86_cases(j86_res["cases"], j86_ref["exhaustive_cases"])
    j86_vs_early = pair_j86_cases(j86_res["cases"], j86_ref["primary_cases"])

    gates = check_gates(j85_res, j86_res, j85_vs_ex, j86_vs_ex)

    j85_early_raw = j85_ref["primary"]["raw_read_calls_incl_probes"]
    j85_ex_raw = j85_ref["exhaustive"]["raw_read_calls_incl_probes"]
    j86_early_raw = j86_ref["primary"]["raw_read_calls_incl_probes"]
    j86_ex_raw = j86_ref["exhaustive"]["raw_read_calls_incl_probes"]

    device_kind = jax.devices()[0].device_kind
    report = {
        "experiment": "J87-defer-check",
        "config": {
            "nav_seed": SEED,
            "visual_seed": VISUAL_SEED,
            "depth": DEPTH,
            "tile_size": le.TILE_SIZE,
            "tol": DEFAULT_TOL,
            "teacher": False,
            "external_store": False,
            "device_kind": device_kind,
            "j85_exhaustive_raw_ref": j85_ex_raw,
            "j85_early_raw_ref": j85_early_raw,
            "j86_exhaustive_raw_ref": j86_ex_raw,
            "j86_early_raw_ref": j86_early_raw,
            "raw_call_ratio_max": RAW_CALL_RATIO_MAX,
        },
        "j85_substitution": j85_res,
        "j86_extra_links": j86_res,
        "paired": {
            "j85_vs_exhaustive": j85_vs_ex,
            "j85_vs_early": j85_vs_early,
            "j86_vs_exhaustive": j86_vs_ex,
            "j86_vs_early": j86_vs_early,
        },
        "gates": gates,
    }
    return report


def write_markdown(report: dict[str, Any], path: Path) -> None:
    cfg = report["config"]
    j85 = report["j85_substitution"]
    j86 = report["j86_extra_links"]
    p = report["paired"]
    g = report["gates"]

    j85_raw = j85["raw_read_calls_incl_probes"]
    j86_raw = j86["raw_read_calls_incl_probes"]
    j85_ex_raw = cfg["j85_exhaustive_raw_ref"]
    j85_early_raw = cfg["j85_early_raw_ref"]
    j86_ex_raw = cfg["j86_exhaustive_raw_ref"]
    j86_early_raw = cfg["j86_early_raw_ref"]

    lines = [
        "# Deferred value verification: separate action availability from value verification (J87)",
        "",
        f"J25 system fitted once (`nav_seed={cfg['nav_seed']}`, `visual_seed={cfg['visual_seed']}`, `depth={cfg['depth']}`),",
        "teacher off, external store off, no data root.",
        "Same name-blind presence-only policy (no mode input) run on BOTH J85 1200",
        "substitution/clean cases and J86 880 reciprocal extra-link/clean cases.",
        "",
        f"- **Device:** {cfg['device_kind']}",
        f"- **All gates passed:** `{g['passed']}`",
        "",
        "## Results vs exhaustive and early arms",
        "",
        "| Suite | Deferred outcome | Incorrect facts | Raw calls (deferred) | vs Exhaustive | vs Early | Visual IDs match |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
        (
            f"| J85 (1200) | {j85['total_correct']} correct / {j85['total_abstain']} abstain / {j85['total_incorrect']} wrong "
            f"| {j85['incorrect_emitted_facts']} | {j85_raw} "
            f"| {j85_raw / j85_ex_raw:.1%} of {j85_ex_raw} ({p['j85_vs_exhaustive']['exact_outcome_matches']}/1200 match) "
            f"| {j85_raw / j85_early_raw:.1%} of {j85_early_raw} ({p['j85_vs_early']['exact_outcome_matches']}/1200 match) "
            f"| `{j85['visual_ids_match_text_ids']}` |"
        ),
        (
            f"| J86 (880) | {j86['total_correct_clean']} clean / {j86['summary']['conflict']['abstain']} conflict abstain / {j86['total_incorrect']} wrong "
            f"| {j86['incorrect_emitted_facts']} | {j86_raw} "
            f"| {j86_raw / j86_ex_raw:.1%} of {j86_ex_raw} ({p['j86_vs_exhaustive']['exact_outcome_matches']}/880 match) "
            f"| {j86_raw / j86_early_raw:.1%} of {j86_early_raw} ({p['j86_vs_early']['exact_outcome_matches']}/880 match) "
            f"| `{j86['visual_ids_match_text_ids']}` |"
        ),
        "",
        "## Probe and guard accounting",
        "",
        f"- **J85:** probes `{j85['probe_calls']}`, successes `{j85['probe_successes']}`, empty-intersection early stops `{j85['empty_intersection_early_stops']}`, guard calls `{j85['guard_calls']}` (reciprocal `{j85['reciprocal_accepts']}`, witness `{j85['witness_accepts']}`, reject `{j85['guard_rejections']}`).",
        f"- **J86:** probes `{j86['probe_calls']}`, successes `{j86['probe_successes']}`, empty-intersection early stops `{j86['empty_intersection_early_stops']}`, guard calls `{j86['guard_calls']}` (reciprocal `{j86['reciprocal_accepts']}`, witness `{j86['witness_accepts']}`, reject `{j86['guard_rejections']}`).",
        "",
        "## Paired transitions",
        "",
        f"- **J85 vs exhaustive:** `{p['j85_vs_exhaustive']['transitions']}`",
        f"- **J85 vs early:** `{p['j85_vs_early']['transitions']}`",
        f"- **J86 vs exhaustive:** `{p['j86_vs_exhaustive']['transitions']}`",
        f"- **J86 vs early:** `{p['j86_vs_early']['transitions']}`",
        "",
        "## Gates",
        "",
    ]
    for k, v in g.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Assumptions and limitations",
        "",
        "- **Known words and fixed triples:** Probing assumes vocab membership is known and evaluates on the 40 fixed training triples with fixed `(i+1)%40` exemplars.",
        "- **Attack families:** Covers J85 single-edge substitutions and J86 reciprocal extra-link insertions in empty slots only.",
        "- **No protection against coherent swaps:** Bidirectional coherent swaps of existing triples preserve action availability and inverse reciprocity, so this policy does not protect against them.",
        "- **No wall-time claims:** Comparisons count raw lookup calls only; no wall-clock latency claim is made.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.defer_check",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_defer_check.py tests/test_extra_links.py tests/test_state_probes.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> None:
    report = run()
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, separators=(",", ":")))
    write_markdown(report, OUT_MD_PATH)
    g = report["gates"]
    j85 = report["j85_substitution"]
    j86 = report["j86_extra_links"]
    print(
        f"J87 passed={g['passed']} "
        f"j85={j85['total_correct']}/{j85['total_abstain']}/{j85['total_incorrect']} raw={j85['raw_read_calls_incl_probes']} "
        f"j86={j86['total_correct_clean']}/{j86['summary']['conflict']['abstain']}/{j86['total_incorrect']} raw={j86['raw_read_calls_incl_probes']}"
    )


if __name__ == "__main__":
    main()
