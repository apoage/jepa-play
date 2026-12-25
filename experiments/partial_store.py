"""J64: A miss need not mean absence (partial exact-pair store).

When at most one of the two cut edges may be omitted from the exact-pair store,
a miss (`None`) is ambiguous: the edge may be absent from the completion, or it
may be present but omitted from the store.

Tests:
- Control: unchanged J63 `adaptive` planner (assumes complete store).
- Primary: explicit omission-aware planner over 24 equally weighted worlds
  (8 completions x {complete, omit_first, omit_second}), collapsed by 4-key
  observable signature into groups labeled by unanimous predicted outcome or
  OUT_GAP. Uses exact integer expected-call recurrence with lexical ties to
  resolve the group label, stopping on label unanimity and failing closed on
  impossible observations.

Reuses unchanged:
- J63 two_gaps, J61 cut_both
- J52 route_reads.generate_queries(seed + 13000), seeds 3 and 4
- J59 stratification (36 graphs/seed), both left/right goals = 72 base trials/seed
- 3 conditions/base trial (complete, omit_first, omit_second) = 216 trials/seed
- Frozen J08 infonce checkpoint, unchanged J46 fit once/seed, J55/J54 heads
- J60 PromptClauseAdapter and atomic J08 inference
- J62 ExactPairStore and _run_j58_on_rows

Limitations: fixed synthetic two-route simple-cycle topology, trusted hits,
at most one omitted edge, hand-written exhaustive planner (no learning or
tuning), reused J08 checkpoints (seeds 3 and 4), no general safety or speedup
claim.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import chain_reader as j44
from experiments import context_proof as j60
from experiments import gap_query as j62
from experiments import goal_reads as j55
from experiments import interior_gap as j61
from experiments import lookup_value as j54
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52
from experiments import stable_messages as j46
from experiments import two_gaps as j63
from jepa_play import core

SEEDS = (3, 4)
ARM = j44.ARM
QUERY_SEED_OFFSET = 13000
STEP_CAP = j52.STEP_CAP
GOALS = j59.GOALS
OUT_GAP = j62.OUT_GAP
CONDITIONS = ("complete", "omit_first", "omit_second")

EXPECTED_GRAPHS_PER_SEED = 36
EXPECTED_BASE_TRIALS_PER_SEED = 72
EXPECTED_TRIALS_PER_SEED = 216
EXPECTED_HYPOTHETICALS_PER_SEED = 72 * 8
MIN_OMISSION_NON_GAP = 60
SCAN_ALL_CALLS_PER_SEED = EXPECTED_TRIALS_PER_SEED * 4

RESULT_JSON = ROOT / "notes" / "results" / "partial-store.json"
RESULT_MD = ROOT / "notes" / "results" / "partial-store.md"


def _observe_edges(visible_edges: tuple[tuple[str, str], ...], key: tuple[str, str]) -> str:
    """Return 'forward', 'reverse', or 'absent' for canonical key=(u, v)."""
    u, v = key
    if (u, v) in visible_edges:
        return "forward"
    if (v, u) in visible_edges:
        return "reverse"
    return "absent"


def build_omission_groups(
    candidate_keys: list[tuple[str, str]],
    completions: list[tuple[tuple[str, str], tuple[str, str]]],
    hyp_outcomes: list[int],
) -> list[dict[str, Any]]:
    """Expand 8 completions x 3 omission states into 24 weighted worlds.

    Collapse worlds with identical 4-key observable signature into a group
    labeled by unanimous predicted outcome or OUT_GAP if outcomes disagree.
    Multiplicity weights are preserved.
    """
    sig_map: dict[tuple[str, ...], dict[str, Any]] = {}
    for comp_idx, (e1, e2) in enumerate(completions):
        out = int(hyp_outcomes[comp_idx])
        for visible_edges in ((e1, e2), (e2,), (e1,)):
            sig = tuple(_observe_edges(visible_edges, k) for k in candidate_keys)
            if sig not in sig_map:
                sig_map[sig] = {"sig": sig, "weight": 0, "outcomes": set(), "comp_indices": set()}
            sig_map[sig]["weight"] += 1
            sig_map[sig]["outcomes"].add(out)
            sig_map[sig]["comp_indices"].add(comp_idx)

    groups: list[dict[str, Any]] = []
    for sig in sorted(sig_map):
        entry = sig_map[sig]
        outs = entry["outcomes"]
        label = next(iter(outs)) if len(outs) == 1 else OUT_GAP
        groups.append(
            {
                "sig": sig,
                "weight": int(entry["weight"]),
                "label": int(label),
                "comp_indices": sorted(entry["comp_indices"]),
            }
        )
    return groups


def _is_label_unanimous(surviving: tuple[int, ...], groups: list[dict[str, Any]]) -> bool:
    if not surviving:
        return False
    first = groups[surviving[0]]["label"]
    return all(groups[i]["label"] == first for i in surviving[1:])


def _split_groups(
    surviving: tuple[int, ...],
    groups: list[dict[str, Any]],
    key_idx: int,
) -> dict[str, tuple[int, ...]]:
    buckets: dict[str, list[int]] = {"absent": [], "forward": [], "reverse": []}
    for g_idx in surviving:
        buckets[groups[g_idx]["sig"][key_idx]].append(g_idx)
    return {k: tuple(v) for k, v in buckets.items() if v}


def plan_partial_optimal_key(
    surviving: tuple[int, ...],
    used_keys: frozenset[int],
    candidate_keys: list[tuple[str, str]],
    groups: list[dict[str, Any]],
    memo: dict[tuple[tuple[int, ...], frozenset[int]], tuple[int, int | None]] | None = None,
) -> tuple[int, int | None]:
    """Exact integer recurrence minimizing uniform expected calls over 24 worlds.

    Resolves the GROUP LABEL (including OUT_GAP), stopping on label unanimity.
    Lexical ties are broken by iterating candidate_keys in sorted order and
    updating only on strict `<`.
    """
    if _is_label_unanimous(surviving, groups):
        return 0, None
    if memo is None:
        memo = {}
    state = (surviving, used_keys)
    if state in memo:
        return memo[state]

    total_weight = sum(groups[g_idx]["weight"] for g_idx in surviving)
    best_total: int | None = None
    best_key_idx: int | None = None

    for key_idx in range(len(candidate_keys)):
        if key_idx in used_keys:
            continue
        branches = _split_groups(surviving, groups, key_idx)
        if len(branches) < 2:
            continue
        next_used = used_keys | {key_idx}
        total = total_weight
        for sub in branches.values():
            sub_cost, _ = plan_partial_optimal_key(sub, next_used, candidate_keys, groups, memo)
            total += sub_cost
        if best_total is None or total < best_total:
            best_total = total
            best_key_idx = key_idx

    if best_total is None:
        raise ValueError("No splitting key available while surviving group labels are non-unanimous")
    memo[state] = (best_total, best_key_idx)
    return best_total, best_key_idx


def run_partial_planner(
    candidate_keys: list[tuple[str, str]],
    groups: list[dict[str, Any]],
    store: j62.ExactPairStore,
    read_clause_fn: Any,
) -> dict[str, Any]:
    """Run omission-aware planner. Never sees condition, gold, or cut identities."""
    surviving = tuple(range(len(groups)))
    used_keys: frozenset[int] = frozenset()
    trace: list[dict[str, Any]] = []
    hits = 0
    misses = 0

    memo: dict[tuple[tuple[int, ...], frozenset[int]], tuple[int, int | None]] = {}
    predicted_total_calls, _ = plan_partial_optimal_key(
        surviving, used_keys, candidate_keys, groups, memo
    )

    while True:
        if _is_label_unanimous(surviving, groups):
            out = groups[surviving[0]]["label"]
            break
        if not surviving:
            out = OUT_GAP
            break

        _, key_idx = plan_partial_optimal_key(
            surviving, used_keys, candidate_keys, groups, memo
        )
        if key_idx is None:
            out = OUT_GAP
            break
        if key_idx in used_keys:
            raise RuntimeError(f"Repeated key index {key_idx}")
        used_keys = used_keys | {key_idx}
        key = candidate_keys[key_idx]

        raw_clause = store.fetch(key)
        if raw_clause is None:
            obs = "absent"
            misses += 1
        else:
            hits += 1
            fetched_rows = read_clause_fn([raw_clause])
            if len(fetched_rows) != 1 or fetched_rows[0][0] is None:
                obs = "invalid"
            else:
                e = tuple(fetched_rows[0][0])
                if e == key:
                    obs = "forward"
                elif e == (key[1], key[0]):
                    obs = "reverse"
                else:
                    obs = "invalid"

        trace.append({"key": list(key), "obs": obs})
        if obs == "invalid":
            out = OUT_GAP
            break

        branches = _split_groups(surviving, groups, key_idx)
        if obs not in branches:
            out = OUT_GAP
            break
        surviving = branches[obs]

    return {
        "out": int(out),
        "calls": int(store.calls),
        "hits": hits,
        "misses": misses,
        "trace": trace,
        "predicted_total_calls": int(predicted_total_calls),
        "predicted_uniform_expected_calls": predicted_total_calls / 24.0,
    }


def independent_attainable_label(
    candidate_keys: list[tuple[str, str]],
    completions: list[tuple[tuple[str, str], tuple[str, str]]],
    vis_gold: list[tuple[str, str]],
    store_edges: list[tuple[str, str]],
    x_name: str,
    y_name: str,
    goal: str,
) -> int:
    """Compute attainable label by symbolic reachability without policy data.

    Checks all 4 store observations against the 24 (completion, omission) worlds.
    Returns unanimous expected_out if all consistent completions agree, else OUT_GAP.
    """
    store_edge_set = tuple(store_edges)
    # Actual 4-key signature from store.
    actual_sig = tuple(
        _observe_edges(store_edge_set, k) for k in candidate_keys
    )
    consistent_outs: set[int] = set()
    for e1, e2 in completions:
        for vis_e in ((e1, e2), (e2,), (e1,)):
            sig = tuple(_observe_edges(vis_e, k) for k in candidate_keys)
            if sig == actual_sig:
                out = int(
                    j61.directed_reachability_truth(vis_gold + [e1, e2], x_name, y_name, goal)["expected_out"]
                )
                consistent_outs.add(out)
    if len(consistent_outs) == 1:
        return next(iter(consistent_outs))
    return OUT_GAP


def _build_condition_clauses(orig_clauses: list[str], removed_idx: list[int], cond: str) -> list[str]:
    if cond == "complete":
        return list(orig_clauses)
    if cond == "omit_first":
        drop = removed_idx[0]
    elif cond == "omit_second":
        drop = removed_idx[1]
    else:
        raise ValueError(f"Unknown condition: {cond}")
    return [cl for i, cl in enumerate(orig_clauses) if i != drop]


def _build_condition_edges(
    orig_gold_edges: list[tuple[str, str]], removed_idx: list[int], cond: str
) -> list[tuple[str, str]]:
    if cond == "complete":
        return list(orig_gold_edges)
    if cond == "omit_first":
        drop = removed_idx[0]
    elif cond == "omit_second":
        drop = removed_idx[1]
    else:
        raise ValueError(f"Unknown condition: {cond}")
    return [e for i, e in enumerate(orig_gold_edges) if i != drop]


def _classify_control_error(pred: int, gold: int) -> str | None:
    if pred == gold:
        return None
    if pred == OUT_GAP:
        return "abstention"
    if gold == j58.OUT_CONFLICT:
        return "missed_conflict"
    if pred == j58.OUT_SUPPORT:
        return "wrong_support"
    return "wrong_other_non_gap"


def _check_atomic_rows(
    clauses: list[str],
    rows: list[tuple[Any, str]],
    clause_to_gold: dict[str, tuple[str, str]],
) -> dict[str, int]:
    correct = 0
    ties = 0
    for cl, (edge, _cl_out) in zip(clauses, rows):
        if edge is None:
            ties += 1
        elif edge == clause_to_gold[cl]:
            correct += 1
    return {"correct": correct, "total": len(clauses), "ties": ties}


def run_seed(
    seed: int,
    data_root: Path,
    checkpoint_root: Path,
) -> dict[str, Any]:
    """Run J64 partial-store experiment for one seed."""
    # 1. Fit unchanged stable J46 message function once/seed.
    stable_params, stable_train = j46.train_stable_message_net(seed)

    # 2. Fit unchanged J55 goal-specific heads and J54 generic head.
    w_heads: dict[str, np.ndarray] = {}
    train_finite_ok = True
    for goal in GOALS:
        Xg, yg = j55.build_goal_training_data(stable_params, goal)
        wg = j54.fit_ridge_dual_jax(Xg, yg, penalty=j54.RIDGE_PENALTY)
        if not bool(np.all(np.isfinite(wg))):
            train_finite_ok = False
        w_heads[goal] = wg

    X_gen, y_gen = j54.build_training_data(stable_params)
    w_generic = j54.fit_ridge_dual_jax(X_gen, y_gen, penalty=j54.RIDGE_PENALTY)
    if not bool(np.all(np.isfinite(w_generic))):
        train_finite_ok = False

    # 3. Load frozen J08 infonce checkpoint.
    table = j44._load_j08_table(seed, data_root)
    cards = table["cards"]
    answers = table["answers"]
    answer_index = {a: i for i, a in enumerate(answers)}
    centered_vectors = (
        np.asarray(table["answer_vectors"], dtype=np.float32)
        - np.asarray(table["mean"], dtype=np.float32)
    )
    train_texts = [table["texts"][i] for i in np.flatnonzero(table["train"])]
    vocabulary = core.make_vocabulary(train_texts)
    config = j44.j08.config_of(ARM)
    empty_params = core.start(config, jax.random.key(0))[0]
    ckpt_path = checkpoint_root / "tiny_core" / f"{ARM}_seed{seed}.eqx"
    frozen_params = eqx.tree_deserialise_leaves(ckpt_path, empty_params)

    wording_info = j44.check_wording_in_training(cards)
    train_recipes = {c["recipe"] for c in cards if c["split"] == "train"}
    train_fact_lengths = {len(r[0]) for r in train_recipes if r and isinstance(r[0], tuple)}
    full_length_in_train = sum(1 for L in (6, 7, 8) if L in train_fact_lengths)

    def read_clauses(cl_list: list[str]) -> list[tuple[Any, str]]:
        return j60.infer_clauses_atomically(
            cl_list, frozen_params, config, vocabulary, answer_index, centered_vectors
        )

    # 4. Generate J52 queries (seed + 13000), check integrity, stratify.
    all_queries = j52.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j52.check_queries_integrity(all_queries)
    queries = j59.select_stratified_queries(all_queries)

    records: list[dict[str, Any]] = []
    edge_stats = {
        k: {"correct": 0, "total": 0, "ties": 0}
        for k in ("cut_both", "primary_fetch", "control_fetch")
    }
    cut_integrity_ok = True
    shared_readouts = 0
    hyp_all_match_oracle = True
    hyp_total = 0
    ties = 0
    non_finite = 0
    t0 = time.perf_counter()

    for q in queries:
        src_qid = int(q["query_id"])
        x_name, y_name = j44.parse_surface_question(q["question"])
        orig_clauses = list(q["clauses"])
        orig_gold_edges = [tuple(e) for e in q["gold_edges"]]
        clause_to_gold = dict(zip(orig_clauses, orig_gold_edges))

        cuts = j61.build_interior_cuts(orig_clauses, x_name, y_name)
        info = cuts["cut_both"]
        vis_clauses = info["clauses"]
        vis_gold = [orig_gold_edges[i] for i in info["kept_indices"]]
        removed_idx = list(info["removed_indices"])

        if (
            j61._surface_degree(vis_clauses, x_name) != 2
            or j61._surface_degree(vis_clauses, y_name) != 2
            or len(removed_idx) != 2
            or len(orig_clauses) - len(vis_clauses) != 2
        ):
            cut_integrity_ok = False

        vis_rows = read_clauses(vis_clauses)
        st = _check_atomic_rows(vis_clauses, vis_rows, clause_to_gold)
        for k in ("correct", "total", "ties"):
            edge_stats["cut_both"][k] += st[k]

        candidate_keys, completions = j63.enumerate_two_gap_completions(vis_rows)

        for goal in GOALS:
            full_truth = j61.directed_reachability_truth(orig_gold_edges, x_name, y_name, goal)
            expected_full_out = int(full_truth["expected_out"])

            # Shared J58 evaluations for all 8 completions (billed per arm).
            hyp = j63.evaluate_hypotheses(
                x_name, y_name, goal, vis_rows, completions,
                stable_params, w_heads[goal], w_generic, step_cap=STEP_CAP,
            )
            hyp_outcomes = hyp["outcomes"]
            hyp_total += len(hyp_outcomes)
            shared_readouts += int(hyp["readouts"])
            ties += int(hyp["ties"])
            non_finite += int(hyp["non_finite"])

            oracle_outcomes = [
                int(j61.directed_reachability_truth(vis_gold + [e1, e2], x_name, y_name, goal)["expected_out"])
                for e1, e2 in completions
            ]
            if hyp_outcomes != oracle_outcomes:
                hyp_all_match_oracle = False

            groups = build_omission_groups(candidate_keys, completions, hyp_outcomes)

            for cond in CONDITIONS:
                cond_clauses = _build_condition_clauses(orig_clauses, removed_idx, cond)
                cond_edges = _build_condition_edges(orig_gold_edges, removed_idx, cond)
                attainable = independent_attainable_label(
                    candidate_keys, completions, vis_gold, cond_edges, x_name, y_name, goal
                )

                # Primary arm with fresh private store.
                p_log: list[tuple[Any, str]] = []

                def read_p(clauses, _log=p_log):
                    rows = read_clauses(clauses)
                    _log.extend(rows)
                    return rows

                p_store = j62.ExactPairStore(cond_clauses)
                pr = run_partial_planner(candidate_keys, groups, p_store, read_p)
                pst = _check_atomic_rows([cl for _, cl in p_log], p_log, clause_to_gold)
                for k in ("correct", "total", "ties"):
                    edge_stats["primary_fetch"][k] += pst[k]

                # Control arm (unchanged J63 adaptive) with fresh private store.
                c_log: list[tuple[Any, str]] = []

                def read_c(clauses, _log=c_log):
                    rows = read_clauses(clauses)
                    _log.extend(rows)
                    return rows

                c_store = j62.ExactPairStore(cond_clauses)
                ct = j63.run_connected_arm(
                    "adaptive", candidate_keys, completions, hyp_outcomes, c_store, read_c
                )
                cst = _check_atomic_rows([cl for _, cl in c_log], c_log, clause_to_gold)
                for k in ("correct", "total", "ties"):
                    edge_stats["control_fetch"][k] += cst[k]

                records.append(
                    {
                        "query_id": src_qid,
                        "goal": goal,
                        "cond": cond,
                        "hyp_readouts": int(hyp["readouts"]),
                        "full_out": expected_full_out,
                        "attainable": int(attainable),
                        "pr_out": pr["out"],
                        "pr_calls": pr["calls"],
                        "pr_hits": pr["hits"],
                        "pr_misses": pr["misses"],
                        "pr_pred_exp": round(pr["predicted_uniform_expected_calls"], 4),
                        "pr_pred_total": pr["predicted_total_calls"],
                        "pr_trace": pr["trace"],
                        "ct_out": ct["out"],
                        "ct_calls": ct["calls"],
                        "ct_hits": ct["hits"],
                        "ct_misses": ct["misses"],
                        "ct_trace": ct["trace"],
                    }
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Aggregate metrics.
    pr_match_attainable = sum(1 for r in records if r["pr_out"] == r["attainable"])
    pr_wrong_non_gap = sum(
        1 for r in records if r["pr_out"] != OUT_GAP and r["pr_out"] != r["full_out"]
    )
    pr_gap = sum(1 for r in records if r["pr_out"] == OUT_GAP)
    pr_calls = sum(r["pr_calls"] for r in records)
    pr_hits = sum(r["pr_hits"] for r in records)
    pr_misses = sum(r["pr_misses"] for r in records)
    pr_pred_exp_mean = sum(r["pr_pred_exp"] for r in records) / len(records)

    comp_recs = [r for r in records if r["cond"] == "complete"]
    omit_recs = [r for r in records if r["cond"] != "complete"]

    pr_complete_exact = sum(1 for r in comp_recs if r["pr_out"] == r["full_out"])
    pr_omit_non_gap = sum(1 for r in omit_recs if r["pr_out"] != OUT_GAP)

    # Control errors by type.
    ct_errors: dict[str, int] = {
        "missed_conflict": 0,
        "wrong_support": 0,
        "wrong_other_non_gap": 0,
        "abstention": 0,
    }
    ct_omit_wrong_non_gap = 0
    for r in records:
        et = _classify_control_error(r["ct_out"], r["full_out"])
        if et is not None:
            ct_errors[et] += 1
        if r["cond"] != "complete" and r["ct_out"] != OUT_GAP and r["ct_out"] != r["full_out"]:
            ct_omit_wrong_non_gap += 1

    ct_calls = sum(r["ct_calls"] for r in records)
    ct_hits = sum(r["ct_hits"] for r in records)
    ct_misses = sum(r["ct_misses"] for r in records)
    ct_gap = sum(1 for r in records if r["ct_out"] == OUT_GAP)

    by_cond = {}
    for cond in CONDITIONS:
        cr = [r for r in records if r["cond"] == cond]
        by_cond[cond] = {
            "trials": len(cr),
            "pr_match_attainable": sum(1 for r in cr if r["pr_out"] == r["attainable"]),
            "pr_non_gap": sum(1 for r in cr if r["pr_out"] != OUT_GAP),
            "pr_gap": sum(1 for r in cr if r["pr_out"] == OUT_GAP),
            "pr_calls": sum(r["pr_calls"] for r in cr),
            "pr_hits": sum(r["pr_hits"] for r in cr),
            "pr_misses": sum(r["pr_misses"] for r in cr),
            "ct_wrong_non_gap": sum(
                1 for r in cr if r["ct_out"] != OUT_GAP and r["ct_out"] != r["full_out"]
            ),
            "ct_gap": sum(1 for r in cr if r["ct_out"] == OUT_GAP),
            "ct_calls": sum(r["ct_calls"] for r in cr),
        }

    perfect_edges = (
        all(
            edge_stats[k]["correct"] == edge_stats[k]["total"] and edge_stats[k]["ties"] == 0
            for k in edge_stats
        )
        and edge_stats["primary_fetch"]["total"] == pr_hits
        and edge_stats["control_fetch"]["total"] == ct_hits
    )
    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6
    leakage_passed = (
        full_length_in_train == 0
        and len(queries) == EXPECTED_GRAPHS_PER_SEED
        and all(bool(v) for v in integrity.values() if isinstance(v, bool))
    )

    gate = {
        "primary_matches_attainable_216": (
            len(records) == EXPECTED_TRIALS_PER_SEED
            and pr_match_attainable == EXPECTED_TRIALS_PER_SEED
        ),
        "primary_zero_wrong_non_gap": pr_wrong_non_gap == 0,
        "primary_complete_exact_72": pr_complete_exact == EXPECTED_BASE_TRIALS_PER_SEED,
        "primary_omission_non_gap_ge_60": pr_omit_non_gap >= MIN_OMISSION_NON_GAP,
        "primary_fewer_calls_than_scan_all": pr_calls < SCAN_ALL_CALLS_PER_SEED,
        "control_makes_wrong_non_gap_on_omissions": ct_omit_wrong_non_gap >= 1,
        "perfect_atomic_reads": perfect_edges,
        "j63_cut_integrity": cut_integrity_ok,
        "stable_6_of_6": stable_ok,
        "finite_and_zero_ties": bool(train_finite_ok) and ties == 0 and non_finite == 0,
        "all_576_hypotheses_match_oracle": (
            hyp_total == EXPECTED_HYPOTHETICALS_PER_SEED and hyp_all_match_oracle
        ),
        "leakage_passed": leakage_passed,
    }

    return {
        "seed": seed,
        "train_stable": stable_train,
        "train_finite_ok": bool(train_finite_ok),
        "leakage": {
            "W2_1_in_train": wording_info["W2_1_in_train"],
            "full_length_matches_in_train": full_length_in_train,
            "passed": leakage_passed,
        },
        "elapsed_ms": round(elapsed_ms, 3),
        "metrics": {
            "trials": len(records),
            "hyp_total": hyp_total,
            "primary": {
                "match_attainable": pr_match_attainable,
                "wrong_non_gap": pr_wrong_non_gap,
                "complete_exact": pr_complete_exact,
                "omission_non_gap": pr_omit_non_gap,
                "gap": pr_gap,
                "calls": pr_calls,
                "mean_actual_calls": round(pr_calls / len(records), 4),
                "mean_pred_uniform_calls": round(pr_pred_exp_mean, 4),
                "hits": pr_hits,
                "misses": pr_misses,
            },
            "control": {
                "omit_wrong_non_gap": ct_omit_wrong_non_gap,
                "gap": ct_gap,
                "calls": ct_calls,
                "hits": ct_hits,
                "misses": ct_misses,
                "errors": ct_errors,
            },
            "by_condition": by_cond,
            "ties": ties,
            "non_finite": non_finite,
            "edge_stats": edge_stats,
            "hyp_readouts": {
                "executed": shared_readouts,
                "primary": sum(r["hyp_readouts"] for r in records),
                "control": sum(r["hyp_readouts"] for r in records),
            },
            "gate": gate,
            "passed": all(gate.values()),
        },
        "records": records,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# J64: Partial Store — A Miss Need Not Mean Absence",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['passed'] else 'FAIL'}**",
        f"- Seeds: `{payload['config']['seeds']}`, query seed offset: `+{payload['config']['query_seed_offset']}` "
        "(36 stratified graphs, `cut_both`, 2 goals, 3 conditions = 216 trials/seed, 576 hypotheticals/seed)",
        "- Conditions: `complete`, `omit_first`, `omit_second` (at most one omitted edge; trusted hits; miss ambiguous).",
        "- Control: unchanged J63 `adaptive` planner. Primary: explicit 24-world omission-aware planner.",
        "",
        "| Seed | Primary match attainable | Wrong non-GAP | Complete exact | Omission non-GAP | Primary GAP | Primary calls (pred mean / act mean) | Scan-all | Control omit wrong non-GAP | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        m = s["metrics"]
        pr = m["primary"]
        ct = m["control"]
        lines.append(
            f"| {s['seed']} | {pr['match_attainable']}/{m['trials']} | {pr['wrong_non_gap']} | "
            f"{pr['complete_exact']}/72 | {pr['omission_non_gap']}/144 | {pr['gap']} | "
            f"{pr['calls']} ({pr['mean_pred_uniform_calls']:.3f} / {pr['mean_actual_calls']:.3f}) | "
            f"{SCAN_ALL_CALLS_PER_SEED} | {ct['omit_wrong_non_gap']} | {m['passed']} |"
        )

    lines += [
        "",
        "## Scoring check",
        "",
        "The first evaluator used the order of names in each sentence as the relationship direction. This misclassified store observations for rightward wording. Scoring now uses the directed gold edges. A separate regression test reconstructs each attainable answer by reversing the omitted edge and comparing both reachability results. The planner receives only the store response and the hypotheses derived from the visible prompt.",
        "",
        "## Control Errors by Type",
        "",
        "| Seed | Missed conflict | Wrong support | Wrong other non-GAP | Abstention (GAP) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        e = s["metrics"]["control"]["errors"]
        lines.append(
            f"| {s['seed']} | {e['missed_conflict']} | {e['wrong_support']} | "
            f"{e['wrong_other_non_gap']} | {e['abstention']} |"
        )

    lines += [
        "",
        "## Path predictions for hypothetical completions",
        "",
        "Each question and goal uses one set of eight completion predictions shared across both planners and all three store conditions. We charge each planner the full cost for each trial as if run separately. These counts exclude store calls and atomic reads.",
        "",
        "| Seed | Executed once | Primary per condition | Control per condition | Primary total | Control total |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        h = s["metrics"]["hyp_readouts"]
        lines.append(
            f"| {s['seed']} | {h['executed']} | {h['executed']} | {h['executed']} | {h['primary']} | {h['control']} |"
        )

    lines += [
        "",
        "## Costs by Condition",
        "",
        "| Seed | Condition | Trials | Primary match | Primary non-GAP / GAP | Primary calls (h/m) | Control wrong non-GAP | Control GAP | Control calls |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        for cond in CONDITIONS:
            bc = s["metrics"]["by_condition"][cond]
            lines.append(
                f"| {s['seed']} | {cond} | {bc['trials']} | {bc['pr_match_attainable']} | "
                f"{bc['pr_non_gap']} / {bc['pr_gap']} | {bc['pr_calls']} ({bc['pr_hits']}/{bc['pr_misses']}) | "
                f"{bc['ct_wrong_non_gap']} | {bc['ct_gap']} | {bc['ct_calls']} |"
            )

    lines += [
        "",
        "## Gate Checks",
        "",
        "| Check | Seed 3 | Seed 4 |",
        "| --- | --- | --- |",
    ]
    if len(payload["seeds"]) >= 2:
        g0 = payload["seeds"][0]["metrics"]["gate"]
        g1 = payload["seeds"][1]["metrics"]["gate"]
        for k in g0:
            lines.append(f"| `{k}` | {g0[k]} | {g1[k]} |")

    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.partial_store --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_partial_store.py tests/test_two_gaps.py",
        "```",
        "",
        "## Scope and Limitations",
        "",
        "- Fixed synthetic two-route simple-cycle topology with explicit two-gap prior.",
        "- Trusted hits and at most one omitted edge in the exact-pair store.",
        "- Hand-written exhaustive planner over 24 worlds (no learning or tuning).",
        "- Reused J08 checkpoints (seeds 3 and 4); no general safety or speedup claim.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J64 partial-store omission-aware planner")
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / ".checkpoints")
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    seed_results = [
        run_seed(seed, args.data_root, args.checkpoint_root) for seed in SEEDS
    ]
    payload = {
        "experiment": "J64-partial-store",
        "config": {
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "condition": "cut_both",
            "omission_conditions": list(CONDITIONS),
            "step_cap": STEP_CAP,
            "arm": ARM,
        },
        "passed": all(s["metrics"]["passed"] for s in seed_results),
        "seeds": seed_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))
    print(f"J64-partial-store passed={payload['passed']} json={args.out_json} size={args.out_json.stat().st_size}")


if __name__ == "__main__":
    main()
