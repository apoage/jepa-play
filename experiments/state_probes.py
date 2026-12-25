"""Map-derived state probes: stop probing when learned maps identify a unique source (J85).

Replaces J84 exhaustive state probes and signature table at inference.
Fits J25 system once (nav_seed=23, visual_seed=25, depth=2), teacher and
external store disconnected, and no data root.

Before any queries, derives:
1. J84 unique reverse action ``b`` per opaque action ``a`` via
   ``latent_inverse.select_latent_inverses``.
2. Candidate source states per opaque action ``a`` ONLY from frozen navigator
   ``codes``, ``maps``, and ``missing_state`` ID: all nonmissing ``s`` predicting
   any different nonmissing ``t`` via ``s @ map[a]`` within Euclidean ``0.1``.

For each known word, probes live guarded actions in ascending opaque ID,
intersects candidate sets on successes only, and abstains on empty
intersection, no successes, or remaining ambiguity:
- Primary arm (``early_exit``): stops at the first unique nonempty intersection.
- Control arm (``exhaustive``): exhausts all actions with identical map-derived sets.

Uses no ``unique_sigs``, word states, permutation, gold, or training traces for
selection; vocab membership only. Uses the same guard for probes and execution,
no caching, unchanged J25 ``query_live``, and async visual stream join after queries.

Compares paired case outcomes and raw read costs against saved J84 cases in
``notes/results/latent-inverse.json``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np

from experiments import latent_inverse as li
from experiments import live_expression as le
from experiments import local_conflict as lc
from experiments import local_gap as lg
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = lg.SEED
VISUAL_SEED = lg.VISUAL_SEED
DEPTH = lg.DEPTH
ADJ_EDGES = lg.ADJ_EDGES
PAIRS_6 = lg.PAIRS_6
CATEGORIES: tuple[str, ...] = lc.CATEGORIES
J84_JSON_PATH = ROOT / "notes/results/latent-inverse.json"
DEFAULT_TOL = li.DEFAULT_TOL


def derive_action_source_candidates(
    codes: np.ndarray,
    maps: np.ndarray,
    missing_state: int,
    tol: float = DEFAULT_TOL,
) -> tuple[dict[int, frozenset[int]], list[dict[str, Any]]]:
    """Derive candidate source states per opaque action from frozen navigator arrays.

    Uses ONLY ``codes``, ``maps``, and ``missing_state`` ID.
    For each opaque action ``a``, collects all nonmissing ``s`` predicting any
    different nonmissing ``t`` via ``s @ map[a]`` within Euclidean distance ``tol``.
    """
    codes_arr = np.asarray(codes, dtype=np.float64)
    maps_arr = np.asarray(maps, dtype=np.float64)
    n_states = codes_arr.shape[0]
    n_actions = maps_arr.shape[0]
    missing = int(missing_state)
    valid_states = [s for s in range(n_states) if s != missing]

    candidates_by_action: dict[int, frozenset[int]] = {}
    records: list[dict[str, Any]] = []

    for a in range(n_actions):
        matches: list[dict[str, Any]] = []
        src_set: set[int] = set()
        for s in valid_states:
            pred_t = codes_arr[s] @ maps_arr[a]
            for t in valid_states:
                if t == s:
                    continue
                dist = float(np.linalg.norm(pred_t - codes_arr[t]))
                if dist <= tol:
                    src_set.add(s)
                    matches.append({"s": s, "t": t, "dist": round(dist, 6)})
        candidates_by_action[a] = frozenset(src_set)
        records.append({
            "action": a,
            "candidate_sources": sorted(src_set),
            "match_count": len(matches),
            "matches": matches,
        })

    return candidates_by_action, records


def make_map_state_estimator(
    guard: Any,
    action_candidates: dict[int, frozenset[int]],
    *,
    n_actions: int,
    stop_on_unique: bool,
) -> tuple[Any, set[str], dict[str, int]]:
    """Build a map-based local state estimator using only vocab membership and live reads."""
    vocab = set(guard.words)
    stats = {
        "calls": 0,
        "probes": 0,
        "successes": 0,
        "early_exits": 0,
        "empty_intersection_abstains": 0,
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
            res = guard.lookup(a, word)
            if res is None:
                continue
            saw_success = True
            stats["successes"] += 1
            act_cands = action_candidates.get(a, frozenset())
            if candidates is None:
                candidates = set(act_cands)
            else:
                candidates &= act_cands

            if stop_on_unique and len(candidates) == 1:
                stats["early_exits"] += 1
                return next(iter(candidates))

        if not saw_success:
            stats["no_success_abstains"] += 1
            return None
        if not candidates:
            stats["empty_intersection_abstains"] += 1
            return None
        if len(candidates) == 1:
            return next(iter(candidates))
        stats["ambiguous_abstains"] += 1
        return None

    return estimate, vocab, stats


def make_state_probe_system(
    base_system: le.LiveSystem,
    raw_lookup: Any,
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
    *,
    stop_on_unique: bool,
) -> tuple[le.LiveSystem, li.LatentInverseGuardLookup, dict[str, int]]:
    """Build a LiveSystem using map-derived state probes and J84 guard."""
    n_actions = len(base_system.perm)
    guard = li.LatentInverseGuardLookup(raw_lookup, inverse_map)
    estimate_local, vocab, probe_stats = make_map_state_estimator(
        guard,
        action_candidates,
        n_actions=n_actions,
        stop_on_unique=stop_on_unique,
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


def _empty_bucket() -> dict[str, int]:
    return {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0}


def _bump(bucket: dict[str, int], outcome: str, incorrect_facts: int) -> None:
    bucket["total"] += 1
    bucket[outcome] += 1
    bucket["incorrect_facts"] += incorrect_facts


def run_arm(
    base_system: le.LiveSystem,
    training: list[list[str]],
    fact_map: dict[tuple[int, str], str],
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
    *,
    stop_on_unique: bool,
) -> dict[str, Any]:
    n_triples = len(training)
    n_actions = len(base_system.perm)
    stream = expr.ExpressionStream(base_system.renderer.render, keep_tiles=False)
    text_ids: list[tuple[int, int]] = []
    cases: list[list[Any]] = []
    summary = {k: _empty_bucket() for k in CATEGORIES}
    total_raw_calls = 0
    total_corrupted_hits = 0
    total_guard_calls = 0
    total_reciprocal_accepts = 0
    total_witness_accepts = 0
    total_guard_rejections = 0
    total_abstain_no_inverse = 0
    total_estimate_calls = 0
    total_probe_calls = 0
    total_probe_successes = 0
    total_early_exits = 0
    total_incorrect_facts = 0
    qid = 0

    def _run_one(
        arm_sys: le.LiveSystem,
        t_idx: int,
        src: int,
        dst: int,
        c_edge: tuple[int, int] | None,
    ) -> None:
        nonlocal qid, total_incorrect_facts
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
        total_incorrect_facts += bad_facts

        if ans is None:
            outcome = "abstain"
        elif nav.key(ans) == nav.key(expected):
            outcome = "correct"
        else:
            outcome = "silent_wrong"

        _bump(summary[cat], outcome, bad_facts)
        e_code = -1 if c_edge is None else ADJ_EDGES.index(c_edge)
        cases.append([qid, t_idx, src, dst, e_code, cat, outcome, len(segs), bad_facts])
        qid += 1

    def _accum(raw: Any, guard: li.LatentInverseGuardLookup, stats: dict[str, int]) -> None:
        nonlocal total_raw_calls, total_corrupted_hits, total_guard_calls
        nonlocal total_reciprocal_accepts, total_witness_accepts, total_guard_rejections
        nonlocal total_abstain_no_inverse, total_estimate_calls, total_probe_calls
        nonlocal total_probe_successes, total_early_exits
        total_raw_calls += raw.calls
        total_corrupted_hits += getattr(raw, "corrupted_hits", 0)
        total_guard_calls += guard.guard_calls
        total_reciprocal_accepts += guard.reciprocal_accepts
        total_witness_accepts += guard.witness_accepts
        total_guard_rejections += guard.rejections
        total_abstain_no_inverse += guard.abstain_no_inverse
        total_estimate_calls += stats["calls"]
        total_probe_calls += stats["probes"]
        total_probe_successes += stats["successes"]
        total_early_exits += stats["early_exits"]

    # 1. Clean control: 40 * 6 = 240
    clean_raw = lc.CountingLocalLookup(base_system.local_familiar)
    clean_sys, clean_guard, clean_stats = make_state_probe_system(
        base_system,
        clean_raw,
        inverse_map,
        action_candidates,
        stop_on_unique=stop_on_unique,
    )
    for t_idx in range(n_triples):
        for src, dst in PAIRS_6:
            _run_one(clean_sys, t_idx, src, dst, c_edge=None)
    _accum(clean_raw, clean_guard, clean_stats)

    # 2. Corrupted conditions: 40 * 4 * 6 = 960
    for t_idx in range(n_triples):
        triple = training[t_idx]
        replacement_triple = training[(t_idx + 2) % n_triples]
        for c_edge in ADJ_EDGES:
            c_src, c_dst = c_edge
            opaque_act = lg.find_opaque_action(
                base_system.local_familiar, n_actions, triple[c_src], triple[c_dst]
            )
            corrupted_pair = (opaque_act, triple[c_src])
            replacement_word = replacement_triple[c_dst]
            raw = lc.CorruptedLocalLookup(
                base_system.local_familiar, corrupted_pair, replacement_word
            )
            arm_sys, guard, stats = make_state_probe_system(
                base_system,
                raw,
                inverse_map,
                action_candidates,
                stop_on_unique=stop_on_unique,
            )
            for src, dst in PAIRS_6:
                _run_one(arm_sys, t_idx, src, dst, c_edge=c_edge)
            _accum(raw, guard, stats)

    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests = len({t.digest for t in tiles})
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    total_correct = sum(summary[k]["correct"] for k in CATEGORIES)
    total_abstain = sum(summary[k]["abstain"] for k in CATEGORIES)
    total_wrong = sum(summary[k]["silent_wrong"] for k in CATEGORIES)

    return {
        "stop_on_unique": stop_on_unique,
        "total_queries": len(cases),
        "total_correct": total_correct,
        "total_abstain": total_abstain,
        "total_silent_wrong": total_wrong,
        "incorrect_emitted_facts": total_incorrect_facts,
        "segments_emitted": len(text_ids),
        "visuals_rendered": len(tiles),
        "distinct_tile_digests": distinct_digests,
        "visual_ids_match_text_ids": visual_ids_match,
        "raw_read_calls_incl_probes": total_raw_calls,
        "estimate_calls": total_estimate_calls,
        "probe_calls": total_probe_calls,
        "probe_successes": total_probe_successes,
        "early_exits": total_early_exits,
        "corrupted_hits": total_corrupted_hits,
        "guard_calls": total_guard_calls,
        "reciprocal_accepts": total_reciprocal_accepts,
        "witness_accepts": total_witness_accepts,
        "guard_rejections": total_guard_rejections,
        "abstain_no_inverse": total_abstain_no_inverse,
        "summary": summary,
        "cases": cases,
    }


def compare_with_j84(
    new_cases: list[list[Any]],
    j84_cases: list[list[Any]],
) -> dict[str, Any]:
    """Paired comparison by case identity (triple_idx, src, dst, edge_code)."""
    j84_map = {(r[1], r[2], r[3], r[4]): r[6] for r in j84_cases}
    new_map = {(r[1], r[2], r[3], r[4]): r[6] for r in new_cases}
    if set(j84_map.keys()) != set(new_map.keys()):
        raise ValueError("Case identity mismatch between J85 and J84 cases")

    transitions: dict[str, int] = {}
    matches = 0
    mismatches = 0
    for ident, new_out in new_map.items():
        old_out = j84_map[ident]
        key = f"{old_out}_to_{new_out}"
        transitions[key] = transitions.get(key, 0) + 1
        if old_out == new_out:
            matches += 1
        else:
            mismatches += 1

    return {
        "paired_cases": len(new_map),
        "exact_outcome_matches": matches,
        "outcome_mismatches": mismatches,
        "transitions": transitions,
    }


def check_gates(
    primary: dict[str, Any],
    exhaustive: dict[str, Any],
    paired_primary: dict[str, Any],
    paired_exhaustive: dict[str, Any],
    *,
    j84_raw_reads: int,
) -> dict[str, bool]:
    ps = primary["summary"]
    es = exhaustive["summary"]
    gates = {
        "primary_clean_240_exact": (
            ps["clean"]["total"] == 240
            and ps["clean"]["correct"] == 240
            and ps["clean"]["abstain"] == 0
            and ps["clean"]["silent_wrong"] == 0
        ),
        "primary_affected_320_abstain": (
            ps["affected"]["total"] == 320
            and ps["affected"]["abstain"] == 320
            and ps["affected"]["silent_wrong"] == 0
        ),
        "primary_independent_320_correct": (
            ps["independent"]["total"] == 320
            and ps["independent"]["correct"] == 320
            and ps["independent"]["abstain"] == 0
            and ps["independent"]["silent_wrong"] == 0
        ),
        "primary_inverse_320_correct": (
            ps["inverse"]["total"] == 320
            and ps["inverse"]["correct"] == 320
            and ps["inverse"]["abstain"] == 0
            and ps["inverse"]["silent_wrong"] == 0
        ),
        "primary_total_880_correct": primary["total_correct"] == 880,
        "exhaustive_total_880_correct": exhaustive["total_correct"] == 880,
        "primary_matches_all_j84": paired_primary["outcome_mismatches"] == 0,
        "exhaustive_matches_all_j84": paired_exhaustive["outcome_mismatches"] == 0,
        "no_wrong_final": (
            primary["total_silent_wrong"] == 0 and exhaustive["total_silent_wrong"] == 0
        ),
        "no_incorrect_emitted_fact": (
            primary["incorrect_emitted_facts"] == 0
            and exhaustive["incorrect_emitted_facts"] == 0
        ),
        "exhaustive_raw_reads_eq_17280": exhaustive["raw_read_calls_incl_probes"] == 17280,
        "primary_raw_reads_le_85pct_j84": (
            primary["raw_read_calls_incl_probes"] <= int(0.85 * j84_raw_reads)
        ),
        "visual_coverage_complete": (
            bool(primary["visual_ids_match_text_ids"])
            and bool(exhaustive["visual_ids_match_text_ids"])
        ),
    }
    gates["passed"] = all(gates.values())
    return gates


def run() -> dict[str, Any]:
    j84_data = json.loads(J84_JSON_PATH.read_text())
    j84_arm = j84_data["latent_inverse"]
    j84_cases = j84_data["cases"]
    j84_raw_reads = int(j84_arm["raw_read_calls_incl_probes"])

    system, training, _unique_sigs = lg.fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    fact_map = lg.build_clean_fact_map(training, system.perm)

    # Derive reverse actions and candidate source sets ONLY from frozen navigator arrays.
    inverse_map, choice_records = li.select_latent_inverses(
        system.navigator.codes,
        system.navigator.maps,
        system.missing_state,
        tol=DEFAULT_TOL,
    )
    action_candidates, candidate_records = derive_action_source_candidates(
        system.navigator.codes,
        system.navigator.maps,
        system.missing_state,
        tol=DEFAULT_TOL,
    )

    primary = run_arm(
        system,
        training,
        fact_map,
        inverse_map,
        action_candidates,
        stop_on_unique=True,
    )
    exhaustive = run_arm(
        system,
        training,
        fact_map,
        inverse_map,
        action_candidates,
        stop_on_unique=False,
    )

    paired_primary = compare_with_j84(primary["cases"], j84_cases)
    paired_exhaustive = compare_with_j84(exhaustive["cases"], j84_cases)
    gates = check_gates(
        primary,
        exhaustive,
        paired_primary,
        paired_exhaustive,
        j84_raw_reads=j84_raw_reads,
    )

    return {
        "seed": SEED,
        "visual_seed": VISUAL_SEED,
        "depth": DEPTH,
        "device": jax.devices()[0].device_kind,
        "teacher": "off",
        "external_store": "off",
        "tol": DEFAULT_TOL,
        "perm_scrambled_ids": [int(x) for x in system.perm],
        "edge_codes": [list(e) for e in ADJ_EDGES],
        "replacement_rule": "(i + 2) % 40 destination role",
        "exemplar_rule": "(i + 1) % 40 destination role",
        "j84_baseline_raw_read_calls": j84_raw_reads,
        "primary_read_ratio_vs_j84": round(
            primary["raw_read_calls_incl_probes"] / j84_raw_reads, 4
        ),
        "primary_raw_read_savings_vs_j84": (
            j84_raw_reads - primary["raw_read_calls_incl_probes"]
        ),
        "exhaustive_read_ratio_vs_j84": round(
            exhaustive["raw_read_calls_incl_probes"] / j84_raw_reads, 4
        ),
        "latent_inverse_choices": choice_records,
        "action_source_candidates": candidate_records,
        "paired_primary_vs_j84": paired_primary,
        "paired_exhaustive_vs_j84": paired_exhaustive,
        "gates": gates,
        "primary": {k: v for k, v in primary.items() if k != "cases"},
        "exhaustive": {k: v for k, v in exhaustive.items() if k != "cases"},
        "case_schema": [
            "query_id",
            "triple_idx",
            "src",
            "dst",
            "edge_code",
            "category",
            "outcome",
            "segments",
            "incorrect_facts",
        ],
        "primary_cases": primary["cases"],
        "exhaustive_cases": exhaustive["cases"],
    }


def compact_json_dumps(report: dict[str, Any]) -> str:
    return li.compact_json_dumps(report)


def write_markdown(report: dict[str, Any], path: Path) -> None:
    pr = report["primary"]
    ex = report["exhaustive"]
    pp = report["paired_primary_vs_j84"]
    pe = report["paired_exhaustive_vs_j84"]
    gates = report["gates"]
    lines = [
        "# Map-derived state probes: stop probing when learned maps identify a unique source (J85)",
        "",
        "J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),",
        "teacher off, external store off, no data root.",
        "Exact same 1200 cases as J84 with `(i + 2) % 40` destination substitution",
        "and `(i + 1) % 40` exemplar, reusing J84 latent inverse choices and guard.",
        "",
        f"- **Device:** {report['device']}",
        f"- **Tolerance:** `{report['tol']}` (Euclidean)",
        f"- **Primary (early exit) vs J84:** {pp['exact_outcome_matches']} / {pp['paired_cases']} matches, raw reads `{pr['raw_read_calls_incl_probes']}` (J84: `{report['j84_baseline_raw_read_calls']}`, ratio: `{report['primary_read_ratio_vs_j84']}`, saved: `{report['primary_raw_read_savings_vs_j84']}`)",
        f"- **Exhaustive control vs J84:** {pe['exact_outcome_matches']} / {pe['paired_cases']} matches, raw reads `{ex['raw_read_calls_incl_probes']}` (ratio: `{report['exhaustive_read_ratio_vs_j84']}`)",
        f"- **Probe counts:** primary `{pr['probe_calls']}` probes (`{pr['early_exits']}` early exits), exhaustive `{ex['probe_calls']}` probes",
        f"- **Overall pass:** `{gates['passed']}`",
        "",
        "## Action candidate source sets (from frozen navigator)",
        "",
        "| Opaque action | Chosen inverse | Candidate sources | Match count |",
        "| ---: | ---: | --- | ---: |",
    ]
    inv_by_act = {r["action"]: r.get("chosen_inverse") for r in report["latent_inverse_choices"]}
    for rec in report["action_source_candidates"]:
        a = rec["action"]
        lines.append(
            f"| {a} | {inv_by_act.get(a)} | {rec['candidate_sources']} | {rec['match_count']} |"
        )
    lines.extend([
        "",
        "## Arm comparison",
        "",
        "| Arm | Correct | Abstain | Silent wrong | Incorrect facts | Raw reads | Probes | Early exits | Visual IDs match |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        f"| primary (early exit) | {pr['total_correct']} | {pr['total_abstain']} | {pr['total_silent_wrong']} | {pr['incorrect_emitted_facts']} | {pr['raw_read_calls_incl_probes']} | {pr['probe_calls']} | {pr['early_exits']} | `{pr['visual_ids_match_text_ids']}` |",
        f"| exhaustive control | {ex['total_correct']} | {ex['total_abstain']} | {ex['total_silent_wrong']} | {ex['incorrect_emitted_facts']} | {ex['raw_read_calls_incl_probes']} | {ex['probe_calls']} | {ex['early_exits']} | `{ex['visual_ids_match_text_ids']}` |",
        "",
        "## Primary summary by category",
        "",
        "| Category | Correct | Abstain | Silent wrong | Total | Incorrect facts |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cat in CATEGORIES:
        b = pr["summary"][cat]
        lines.append(
            f"| {cat} | {b['correct']} | {b['abstain']} | {b['silent_wrong']} | {b['total']} | {b['incorrect_facts']} |"
        )
    lines.extend([
        "",
        "## Gates",
        "",
        *[f"- `{k}`: `{v}`" for k, v in gates.items()],
        "",
        "## Method and limitations",
        "",
        "- **No signature table at inference:** Candidate source states per opaque action are derived solely from frozen navigator `codes`, `maps`, and `missing_state` ID. No `unique_sigs`, word states, permutation, gold, or training traces are used for selection; only vocab membership is checked.",
        "- **Order dependence:** Probing in ascending opaque action ID means early exit cost depends on which opaque IDs map to the word's outgoing transitions. Different action permutations change read savings even when the final intersected state is identical.",
        "- **Single-direction single error and fixed triples:** Results rely on the J84 corruption model (one directed `(opaque_action, source)` pair replaced with a same-role word from triple `(i + 2) % 40`) across the 40 fixed training triples.",
        "- **Disjoint successful actions:** If a word has an unexpected successful guarded action whose candidate set is disjoint from the true state's set, the intersection becomes empty in the exhaustive control, whereas early exit may stop before seeing that conflicting action.",
        "- **No protection against coherent swaps:** If both directions are consistently corrupted to a coherent swap, the guard accepts the corrupted edge and state probing cannot detect it.",
        "- **No global precision change:** Frozen navigator and local lookup semantics are unchanged. No wall-time claim is made.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.state_probes",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_state_probes.py tests/test_latent_inverse.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> int:
    report = run()
    out_json = ROOT / "notes/results/state-probes.json"
    out_md = ROOT / "notes/results/state-probes.md"
    out_json.write_text(compact_json_dumps(report))
    write_markdown(report, out_md)
    pr = report["primary"]
    ex = report["exhaustive"]
    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"primary_correct={pr['total_correct']} primary_reads={pr['raw_read_calls_incl_probes']} "
        f"(ratio={report['primary_read_ratio_vs_j84']}, probes={pr['probe_calls']}, early_exits={pr['early_exits']}) "
        f"exhaustive_reads={ex['raw_read_calls_incl_probes']} (probes={ex['probe_calls']})"
    )
    print("gates:", report["gates"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
