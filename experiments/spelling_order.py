"""Choose the first probe from local spelling evidence (J115).

Loads J91 once (seeds 23/25/31), runs 240 probes over 120 local words, and
recomputes J100's 83 clean anonymous bidirectional links (166 directed keys)
unchanged as an opaque callable lookup only.

Startup spelling index (local vocabulary only, no external fitting):
- Collects familiar words from ``sorted(system.local_vocab)`` grouped by their
  inferred non-missing state via ``system.estimate_local(word)``.
- For each normalized word ``nav.key(word)``, takes suffixes of length 1, 2, 3
  (up to the word's length).
- Scores a hypothetical source state for a query word by summing, across
  ``k in (1, 2, 3)`` with ``k <= len(key_word)``, the fraction of that state's
  familiar words sharing the same length-k suffix.

Per request:
- Sorts J106 precomputed viable depth-2 plans for the inferred goal by
  ``(-score(hypothesized_source_state), length, action_tuple, state_id)``.
- Passes them to unchanged J106 primary familiar-goal blind reader (depth 2)
  with ordered async visuals using J111 ``InverseCheckedLookup`` (always
  verify, no J114 skips).

Runs ALL 330 J111 external clean queries. Compares saved J111
``checked-reads.json`` and J114 ``long-first.json`` clean cases after scoring
only (using J114 clean emitted triples for fact-identity comparison since J111
JSON stores returned fact counts only).

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.spelling_order \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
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
from experiments import long_first as lf
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/spelling-order.json"
OUT_MD_PATH = ROOT / "notes/results/spelling-order.md"
J111_JSON_PATH = cr.OUT_JSON_PATH
J114_JSON_PATH = lf.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

SUFFIX_LENGTHS: tuple[int, ...] = (1, 2, 3)
REQUIRED_MAX_CLEAN_CALLS = 909
REQUIRED_MAX_CALLS_PER_REQUEST = 5


def word_suffixes(word: str, lengths: tuple[int, ...] = SUFFIX_LENGTHS) -> list[tuple[int, str]]:
    """Return ``(k, nav.key(word)[-k:])`` for each ``k`` in ``lengths`` with ``k <= len(key)``."""
    kw = nav.key(word)
    return [(int(k), kw[-k:]) for k in lengths if int(k) <= len(kw)]


def build_local_suffix_index(
    system: le.LiveSystem,
    missing_state: int,
    lengths: tuple[int, ...] = SUFFIX_LENGTHS,
) -> tuple[dict[int, dict[str, Any]], int]:
    """Collect familiar words by inferred non-missing state using ``system.estimate_local`` only.

    Iterates over ``sorted(system.local_vocab)`` once at startup. Returns
    ``(index_by_state, local_estimate_calls)``.
    """
    words_by_state: dict[int, list[str]] = {}
    calls = 0
    for word in sorted(system.local_vocab):
        calls += 1
        sid = system.estimate_local(word)
        if sid is None or int(sid) == int(missing_state):
            continue
        words_by_state.setdefault(int(sid), []).append(word)

    index: dict[int, dict[str, Any]] = {}
    for sid, words in sorted(words_by_state.items()):
        counts: dict[int, Counter[str]] = {int(k): Counter() for k in lengths}
        for w in words:
            for k, suf in word_suffixes(w, lengths):
                counts[k][suf] += 1
        index[sid] = {
            "n_words": len(words),
            "counts": {k: dict(c) for k, c in counts.items()},
        }
    return index, calls


def score_state_by_suffix(
    word: str,
    state_id: int,
    suffix_index: dict[int, dict[str, Any]],
    lengths: tuple[int, ...] = SUFFIX_LENGTHS,
) -> float:
    """Sum across suffix lengths of fraction of ``state_id``'s familiar words sharing length-k suffix."""
    entry = suffix_index.get(int(state_id))
    if not entry or entry["n_words"] <= 0:
        return 0.0
    n_words = float(entry["n_words"])
    counts = entry["counts"]
    total = 0.0
    for k, suf in word_suffixes(word, lengths):
        total += float(counts.get(k, {}).get(suf, 0)) / n_words
    return total


def order_plans_by_spelling(
    word: str,
    plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    suffix_index: dict[int, dict[str, Any]],
    lengths: tuple[int, ...] = SUFFIX_LENGTHS,
) -> tuple[dict[int, list[tuple[int, tuple[int, ...], int]]], dict[int, float]]:
    """Sort precomputed viable plans by ``(-score(state_id), length, action_tuple, state_id)``."""
    scores: dict[int, float] = {}
    for state_id in suffix_index:
        scores[int(state_id)] = score_state_by_suffix(word, state_id, suffix_index, lengths)

    ordered: dict[int, list[tuple[int, tuple[int, ...], int]]] = {}
    for goal, plans in plans_by_goal.items():
        for _length, _act_tup, sid in plans:
            si = int(sid)
            if si not in scores:
                scores[si] = score_state_by_suffix(word, si, suffix_index, lengths)
        ordered[int(goal)] = sorted(
            plans,
            key=lambda p: (-scores[int(p[2])], int(p[0]), tuple(p[1]), int(p[2])),
        )
    return ordered, scores


def _is_two_hop_pair(pair: list[int] | tuple[int, int]) -> bool:
    return tuple(pair) in ((1, 2), (2, 1))


def _run_clean(
    system: le.LiveSystem,
    ext_queries: list[dict[str, Any]],
    *,
    clean_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    suffix_index: dict[int, dict[str, Any]],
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
        for q in ext_queries:
            goal = system.estimate_local(q["exemplar"])
            ordered_plans, state_scores = order_plans_by_spelling(
                q["source"], base_plans_by_goal, suffix_index
            )
            goal_plan_order: list[list[Any]] = []
            has_score_tie = False
            if goal is not None and goal in ordered_plans:
                seen_scores: list[float] = []
                for length, act_tup, sid in ordered_plans[goal]:
                    sc = round(state_scores[int(sid)], 6)
                    seen_scores.append(sc)
                    goal_plan_order.append([int(length), list(act_tup), int(sid), sc])
                if len(seen_scores) > 1 and len(set(seen_scores)) < len(seen_scores):
                    has_score_tie = True

            checker = cr.InverseCheckedLookup(clean_lookup, inverse_map)
            ans, segs, cache, _inferred_state = br.run_blind_request(
                system,
                q["source"],
                q["exemplar"],
                query_id=q["qid"],
                base_lookup=checker,
                plans_by_goal=ordered_plans,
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
                "qid": q["qid"],
                "pair": list(q["pair"]),
                "source": q["source"],
                "exemplar": q["exemplar"],
                "expected": q["expected"],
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
                "plan_order": goal_plan_order,
                "has_score_tie": has_score_tie,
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


def _summarize_clean(records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [cr._outcome(r["answer"], r["expected"]) for r in records]
    direct_recs = [r for r in records if not _is_two_hop_pair(r["pair"])]
    two_hop_recs = [r for r in records if _is_two_hop_pair(r["pair"])]
    return {
        "total": len(records),
        "correct": sum(o == "correct" for o in outcomes),
        "abstain": sum(o == "abstain" for o in outcomes),
        "wrong": sum(o == "wrong" for o in outcomes),
        "reader_calls": sum(r["reader_calls"] for r in records),
        "verify_calls": sum(r["verify_calls"] for r in records),
        "total_calls": sum(r["total_calls"] for r in records),
        "max_calls_per_request": max((r["total_calls"] for r in records), default=0),
        "direct_count": len(direct_recs),
        "direct_calls": sum(r["total_calls"] for r in direct_recs),
        "two_hop_count": len(two_hop_recs),
        "two_hop_calls": sum(r["total_calls"] for r in two_hop_recs),
        "tie_count": sum(1 for r in records if r["has_score_tie"]),
        "verify_pass": sum(r["verify_pass"] for r in records),
        "verify_mismatch": sum(r["verify_mismatch"] for r in records),
        "verify_missing": sum(r["verify_missing"] for r in records),
        "verify_no_inverse": sum(r["verify_no_inverse"] for r in records),
        "returned_facts": sum(len(r["facts"]) for r in records),
        "bad_intermediate": sum(r["bad_intermediate"] for r in records),
        "visuals_all_ok": all(r["visuals_ok"] for r in records),
    }


def _compact_clean_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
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
            r["has_score_tie"],
            r["plan_order"],
            r["facts"],
            r["trace"],
        ]
        for r in records
    ]


def compare_to_j111_and_j114(
    clean_rows: list[list[Any]],
    j111_path: Path = J111_JSON_PATH,
    j114_path: Path = J114_JSON_PATH,
) -> dict[str, Any]:
    """Compare clean 330 rows against saved J111 and J114 clean cases.

    Uses J114 clean emitted triples for fact-identity comparison since J111 JSON
    stores returned fact counts only.
    """
    if not j111_path.exists() or not j114_path.exists():
        return {"compared": False, "reason": "j111_or_j114_json_missing"}
    j111 = json.loads(j111_path.read_text(encoding="utf-8"))
    j114 = json.loads(j114_path.read_text(encoding="utf-8"))
    j111_clean = j111["cases"]["clean_checked"]
    j114_clean = j114["cases"]["clean_long_first"]

    ans_mismatches_j111 = 0
    ans_mismatches_j114 = 0
    fact_mismatches_j114 = 0
    fact_count_mismatches_j111 = 0
    text_diffs_j111 = 0
    tile_diffs_j111 = 0

    total_j111 = 0
    total_j114 = 0
    total_j115 = 0

    direct_count = 0
    direct_j111 = 0
    direct_j114 = 0
    direct_j115 = 0
    direct_gains_vs_j111 = 0
    direct_regs_vs_j111 = 0
    direct_gains_vs_j114 = 0
    direct_regs_vs_j114 = 0

    two_hop_count = 0
    two_hop_j111 = 0
    two_hop_j114 = 0
    two_hop_j115 = 0
    two_hop_gains_vs_j111 = 0
    two_hop_regs_vs_j111 = 0
    two_hop_gains_vs_j114 = 0
    two_hop_regs_vs_j114 = 0

    for row, r111, r114 in zip(clean_rows, j111_clean, j114_clean, strict=True):
        # J115 clean: [0:qid, 1:pair, 2:out, 3:reader, 4:verify, 5:total, 6:n_facts, 7:bad,
        #              8:segs, 9:tiles, 10:vis, 11:text_d, 12:tile_d, 13:src, 14:ex, 15:exp,
        #              16:ans, 17:tie, 18:plan_order, 19:facts, 20:trace]
        # J111 clean: [0:qid, 1:pair, ..., 5:total, 6:n_facts, ..., 11:text_d, 12:tile_d, 13:src, 14:ex, 15:exp, 16:ans]
        # J114 clean: [0:qid, 1:pair, ..., 7:total, ..., 13:text_d, 14:tile_d, 15:src, 16:ex, 17:exp, 18:ans, 19:facts, 20:trace]
        ident = (row[0], row[1], row[13], row[14], row[15])
        if ident != (r111[0], r111[1], r111[13], r111[14], r111[15]):
            raise ValueError(f"Clean identity mismatch vs J111 at qid={row[0]}")
        if ident != (r114[0], r114[1], r114[15], r114[16], r114[17]):
            raise ValueError(f"Clean identity mismatch vs J114 at qid={row[0]}")

        if row[16] != r111[16]:
            ans_mismatches_j111 += 1
        if row[16] != r114[18]:
            ans_mismatches_j114 += 1
        if row[6] != r111[6]:
            fact_count_mismatches_j111 += 1
        if row[19] != r114[19]:
            fact_mismatches_j114 += 1
        if row[11] != r111[11]:
            text_diffs_j111 += 1
        if row[12] != r111[12]:
            tile_diffs_j111 += 1

        c115 = int(row[5])
        c111 = int(r111[5])
        c114 = int(r114[7])
        total_j115 += c115
        total_j111 += c111
        total_j114 += c114

        if _is_two_hop_pair(row[1]):
            two_hop_count += 1
            two_hop_j115 += c115
            two_hop_j111 += c111
            two_hop_j114 += c114
            if c115 < c111:
                two_hop_gains_vs_j111 += 1
            elif c115 > c111:
                two_hop_regs_vs_j111 += 1
            if c115 < c114:
                two_hop_gains_vs_j114 += 1
            elif c115 > c114:
                two_hop_regs_vs_j114 += 1
        else:
            direct_count += 1
            direct_j115 += c115
            direct_j111 += c111
            direct_j114 += c114
            if c115 < c111:
                direct_gains_vs_j111 += 1
            elif c115 > c111:
                direct_regs_vs_j111 += 1
            if c115 < c114:
                direct_gains_vs_j114 += 1
            elif c115 > c114:
                direct_regs_vs_j114 += 1

    return {
        "compared": True,
        "clean_total": len(clean_rows),
        "exact_answer_match_j111": ans_mismatches_j111 == 0,
        "exact_answer_match_j114": ans_mismatches_j114 == 0,
        "exact_fact_match_j114": fact_mismatches_j114 == 0,
        "exact_fact_count_match_j111": fact_count_mismatches_j111 == 0,
        "exact_text_digest_match_j111": text_diffs_j111 == 0,
        "exact_tile_digest_match_j111": tile_diffs_j111 == 0,
        "answer_mismatches_j111": ans_mismatches_j111,
        "answer_mismatches_j114": ans_mismatches_j114,
        "fact_mismatches_j114": fact_mismatches_j114,
        "fact_count_mismatches_j111": fact_count_mismatches_j111,
        "text_digest_diffs_j111": text_diffs_j111,
        "tile_digest_diffs_j111": tile_diffs_j111,
        "j111_total_calls": total_j111,
        "j114_total_calls": total_j114,
        "j115_total_calls": total_j115,
        "delta_vs_j111": total_j115 - total_j111,
        "delta_vs_j114": total_j115 - total_j114,
        "direct": {
            "count": direct_count,
            "j111_calls": direct_j111,
            "j114_calls": direct_j114,
            "j115_calls": direct_j115,
            "gains_vs_j111": direct_gains_vs_j111,
            "regressions_vs_j111": direct_regs_vs_j111,
            "gains_vs_j114": direct_gains_vs_j114,
            "regressions_vs_j114": direct_regs_vs_j114,
        },
        "two_hop": {
            "count": two_hop_count,
            "j111_calls": two_hop_j111,
            "j114_calls": two_hop_j114,
            "j115_calls": two_hop_j115,
            "gains_vs_j111": two_hop_gains_vs_j111,
            "regressions_vs_j111": two_hop_regs_vs_j111,
            "gains_vs_j114": two_hop_gains_vs_j114,
            "regressions_vs_j114": two_hop_regs_vs_j114,
        },
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j111_path: Path = J111_JSON_PATH,
    j114_path: Path = J114_JSON_PATH,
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

    suffix_index, local_estimate_calls = build_local_suffix_index(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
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

    clean_rec = _run_clean(
        system,
        ext_queries,
        clean_lookup=clean_lookup,
        inverse_map=inverse_map,
        base_plans_by_goal=base_plans_by_goal,
        suffix_index=suffix_index,
        action_candidates=action_candidates,
        basis=basis,
        n_actions=n_actions,
        perm_inv=audit_inverse,
        true_edges=true_edges,
        depth=DEPTH,
    )
    clean_rows = _compact_clean_rows(clean_rec)
    clean_sum = _summarize_clean(clean_rec)
    cmp = compare_to_j111_and_j114(
        clean_rows, j111_path=j111_path, j114_path=j114_path
    )

    gates = {
        "exact_match_j111_j114": (
            len(clean_rows) == 330
            and bool(cmp.get("exact_answer_match_j111"))
            and bool(cmp.get("exact_answer_match_j114"))
            and bool(cmp.get("exact_fact_match_j114"))
            and bool(cmp.get("exact_fact_count_match_j111"))
            and bool(cmp.get("exact_text_digest_match_j111"))
            and bool(cmp.get("exact_tile_digest_match_j111"))
        ),
        "no_bad_fact": (
            clean_sum["wrong"] == 0 and clean_sum["bad_intermediate"] == 0
        ),
        "visuals_complete_ordered": clean_sum["visuals_all_ok"],
        "total_calls_le_909": clean_sum["total_calls"] <= REQUIRED_MAX_CLEAN_CALLS,
        "max_calls_per_request_le_5": (
            clean_sum["max_calls_per_request"] <= REQUIRED_MAX_CALLS_PER_REQUEST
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
            "suffix_lengths": list(SUFFIX_LENGTHS),
            "depth": DEPTH,
            "transition_tol": bm.TRANSITION_TOL,
            "plan_order": "(-spelling_score, length, action_tuple, state_id)",
            "checker": "InverseCheckedLookup (always verify, no J114 skips)",
            "n_clean": len(ext_queries),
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
        "comparison": cmp,
        "summary": {
            "clean_spelling_order": clean_sum,
        },
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with reciprocal one-to-one "
            "prefiltered J100 anonymous evidence (83 bidirectional links / 166 "
            "directed keys) and a local suffix spelling prior (suffix lengths "
            "1, 2, 3) fitted only on the 120 familiar local vocabulary words. "
            "Tests 330 clean external queries only; no unseen performance or "
            "corruption claim."
        ),
        "clean_schema": [
            "qid", "pair", "outcome", "reader_calls", "verify_calls",
            "total_calls", "returned_facts", "bad_intermediate", "segments",
            "tiles", "visuals_ok", "text_digest", "tile_digest", "source",
            "exemplar", "expected", "answer", "has_score_tie", "plan_order",
            "facts", "trace",
        ],
        "cases": {
            "clean_spelling_order": clean_rows,
        },
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size = len(raw.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    s = report["summary"]["clean_spelling_order"]
    cmp = report["comparison"]
    g = report["gates"]
    cfg = report["config"]

    lines = [
        "# J115 Spelling Order (Choose First Probe from Local Spelling Evidence)",
        "",
        "Sorts J106 precomputed depth-2 latent plans per request by `(-spelling_score, length, action_tuple, state_id)` using suffix lengths 1, 2, 3 collected from the 120 local familiar vocabulary words only (`system.estimate_local`). Uses conservative J111 `InverseCheckedLookup` (always verify, no J114 skips).",
        "",
        "## Startup (Separate from Query Calls)",
        f"- `startup_lookups` (local hub bags): `{cfg['startup_lookups']}`",
        f"- `startup_local_estimate_calls` (local vocab suffix index): `{cfg['startup_local_estimate_calls']}`",
        f"- Familiar words per inferred state: `{report['startup_suffix_counts']}`",
        "",
        "## Clean Benchmark (330 J111 external queries)",
        "| Arm | Total | Correct | Abstain | Wrong | Reader | Verify | Total calls | Max/req | Ties | Facts | Bad inter | Visuals |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| clean_spelling_order | {s['total']} | {s['correct']} | {s['abstain']} | {s['wrong']} | {s['reader_calls']} | {s['verify_calls']} | {s['total_calls']} | {s['max_calls_per_request']} | {s['tie_count']} | {s['returned_facts']} | {s['bad_intermediate']} | {s['visuals_all_ok']} |",
        "",
        f"- Exact answer match vs J111 / J114: `{cmp.get('exact_answer_match_j111')}` / `{cmp.get('exact_answer_match_j114')}`",
        f"- Exact emitted fact match vs J114 (count vs J111): `{cmp.get('exact_fact_match_j114')}` (`{cmp.get('exact_fact_count_match_j111')}`)",
        f"- Text / tile digest match vs J111: `{cmp.get('exact_text_digest_match_j111')}` / `{cmp.get('exact_tile_digest_match_j111')}`",
        f"- Clean total calls: J115 `{cmp.get('j115_total_calls')}` vs J111 `{cmp.get('j111_total_calls')}` (delta `{cmp.get('delta_vs_j111')}`) vs J114 `{cmp.get('j114_total_calls')}` (delta `{cmp.get('delta_vs_j114')}`)",
        f"- Direct clean ({cmp['direct']['count']}): J115 `{cmp['direct']['j115_calls']}` vs J111 `{cmp['direct']['j111_calls']}` (gains/regs `{cmp['direct']['gains_vs_j111']}`/`{cmp['direct']['regressions_vs_j111']}`) vs J114 `{cmp['direct']['j114_calls']}` (gains/regs `{cmp['direct']['gains_vs_j114']}`/`{cmp['direct']['regressions_vs_j114']}`)",
        f"- Two-hop clean ({cmp['two_hop']['count']}): J115 `{cmp['two_hop']['j115_calls']}` vs J111 `{cmp['two_hop']['j111_calls']}` (gains/regs `{cmp['two_hop']['gains_vs_j111']}`/`{cmp['two_hop']['regressions_vs_j111']}`) vs J114 `{cmp['two_hop']['j114_calls']}` (gains/regs `{cmp['two_hop']['gains_vs_j114']}`/`{cmp['two_hop']['regressions_vs_j114']}`)",
        "",
        "## Gates",
    ]
    for k, v in g.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ])
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="J115 spelling-order benchmark.")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "passed": report["gates"]["passed"],
        "gates": report["gates"],
        "clean_total_calls": report["summary"]["clean_spelling_order"]["total_calls"],
        "direct_calls": report["summary"]["clean_spelling_order"]["direct_calls"],
        "two_hop_calls": report["summary"]["clean_spelling_order"]["two_hop_calls"],
        "tie_count": report["summary"]["clean_spelling_order"]["tie_count"],
        "max_calls_per_request": report["summary"]["clean_spelling_order"]["max_calls_per_request"],
        "json_bytes": OUT_JSON_PATH.stat().st_size,
    }, indent=2))


if __name__ == "__main__":
    main()
