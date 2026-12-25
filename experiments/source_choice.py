"""J66: Source choice — choosing between a fallible store and costly verification.

Extends J65 (flipped exact-pair store) by giving the planner access to two stores:
- `standard`: fallible store (cost 1/call including misses); at most one cut edge
  direction may be reversed (`intact`, `flip_first`, `flip_second`). Misses are reliable.
- `trusted`: always-original store (cost 5/call including misses).

Arms (fresh private stores per arm/condition):
- `primary`: exact integer decision-tree planner over 24 equally weighted worlds
  (8 completions x {unchanged, first_reversed, second_reversed}). At each step
  chooses `(source, unordered pair)` minimizing expected remaining total cost,
  ties `standard` first then lexicographic pair, excluding non-splits.
- `trusted_only`: unchanged J63 `adaptive` planner on the `trusted` store.
- `standard_only`: unchanged J65 flip-aware planner on the `standard` store (GAP allowed).

Reuses unchanged:
- J65 flipped_store (`build_flip_groups`, `_build_condition_clauses`, `_build_condition_edges`)
- J64 partial_store (`_observe_edges`, `run_partial_planner`)
- J63 two_gaps, J61 cut_both
- J52 route_reads.generate_queries(seed + 15000), seeds 3 and 4
- J59 stratification (36 graphs/seed), both left/right goals = 72 base trials/seed
- 3 conditions/base trial = 216 trials/seed, 576 hypotheticals/seed
- Frozen J08 infonce checkpoint, unchanged J46 fit once/seed, J55/J54 heads
- J60 PromptClauseAdapter and atomic J08 inference
- J62 ExactPairStore

Limitations: fixed synthetic two-route simple-cycle topology, trusted verification
assumed, hand-written exhaustive planner (no learning or tuning), reused J08
checkpoints (seeds 3 and 4), assumed unit costs (1 vs 5) with uniform prior,
no general safety or speedup claim.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import equinox as eqx
import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import chain_reader as j44
from experiments import context_proof as j60
from experiments import flipped_store as j65
from experiments import gap_query as j62
from experiments import goal_reads as j55
from experiments import interior_gap as j61
from experiments import lookup_value as j54
from experiments import partial_store as j64
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52
from experiments import stable_messages as j46
from experiments import two_gaps as j63
from jepa_play import core

SEEDS = (3, 4)
ARM = j44.ARM
QUERY_SEED_OFFSET = 15000
STEP_CAP = j52.STEP_CAP
GOALS = j59.GOALS
OUT_GAP = j62.OUT_GAP
CONDITIONS = j65.CONDITIONS
SOURCES = ("standard", "trusted")

COST_STANDARD = 1
COST_TRUSTED = 5
SOURCE_COST = {"standard": COST_STANDARD, "trusted": COST_TRUSTED}

EXPECTED_GRAPHS_PER_SEED = 36
EXPECTED_BASE_TRIALS_PER_SEED = 72
EXPECTED_TRIALS_PER_SEED = 216
EXPECTED_HYPOTHETICALS_PER_SEED = 72 * 8
EXPECTED_CONFLICTS_PER_SEED = 48
EXPECTED_SUPPORTS_PER_SEED = 72

RESULT_JSON = ROOT / "notes" / "results" / "source-choice.json"
RESULT_MD = ROOT / "notes" / "results" / "source-choice.md"


def build_source_choice_worlds(
    candidate_keys: list[tuple[str, str]],
    completions: list[tuple[tuple[str, str], tuple[str, str]]],
    hyp_outcomes: list[int],
) -> list[dict[str, Any]]:
    """Build 24 equally weighted worlds (8 completions x 3 standard flip states).

    In each world, `standard` observations reflect the flip state (unchanged,
    first reversed, second reversed) while `trusted` observations always reflect
    the underlying completion.
    """
    worlds: list[dict[str, Any]] = []
    for comp_idx, (e1, e2) in enumerate(completions):
        outcome = int(hyp_outcomes[comp_idx])
        tr_obs = {k: j64._observe_edges((e1, e2), k) for k in candidate_keys}
        std_variants = (
            (e1, e2),
            ((e1[1], e1[0]), e2),
            (e1, (e2[1], e2[0])),
        )
        for flip_state, std_edges in enumerate(std_variants):
            std_obs = {k: j64._observe_edges(std_edges, k) for k in candidate_keys}
            worlds.append(
                {
                    "comp_idx": comp_idx,
                    "flip_state": flip_state,
                    "outcome": outcome,
                    "obs": {"standard": std_obs, "trusted": tr_obs},
                }
            )
    return worlds


def _make_action_table(
    candidate_keys: list[tuple[str, str]],
    worlds: list[dict[str, Any]],
) -> tuple[list[tuple[str, int, tuple[str, str]]], list[tuple[str, ...]], list[int]]:
    """Build indexed actions sorted by (source priority: standard<trusted, lex pair)."""
    sorted_keys = sorted(candidate_keys)
    actions: list[tuple[str, int, tuple[str, str]]] = []
    obs_matrix: list[tuple[str, ...]] = []
    for src in SOURCES:
        cost = SOURCE_COST[src]
        for key in sorted_keys:
            actions.append((src, cost, key))
            obs_matrix.append(tuple(w["obs"][src][key] for w in worlds))
    outcomes = [int(w["outcome"]) for w in worlds]
    return actions, obs_matrix, outcomes


def plan_source_choice_optimal(
    candidate_keys: list[tuple[str, str]],
    worlds: list[dict[str, Any]],
    surviving_mask: int,
    used_mask: int,
) -> tuple[int, tuple[str, tuple[str, str]] | None]:
    """Exact integer decision tree over surviving worlds minimizing total cost.

    Returns (min_total_cost_sum_across_surviving_worlds, best_action) where
    best_action is (source, key) or None if all surviving worlds already agree.
    """
    actions, obs_matrix, outcomes = _make_action_table(candidate_keys, worlds)
    n_worlds = len(worlds)
    n_actions = len(actions)

    @lru_cache(maxsize=None)
    def solve(mask: int, used: int) -> tuple[int, int]:
        # Check if all surviving worlds agree on outcome.
        first_out: int | None = None
        count = 0
        agree = True
        m = mask
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            count += 1
            o = outcomes[idx]
            if first_out is None:
                first_out = o
            elif o != first_out:
                agree = False
            m ^= lsb
        if count <= 1 or agree:
            return 0, -1

        best_cost: int | None = None
        best_action_idx = -1
        for a_idx in range(n_actions):
            if (used >> a_idx) & 1:
                continue
            obs_row = obs_matrix[a_idx]
            # Partition surviving worlds by observation.
            buckets: dict[str, int] = {}
            mm = mask
            while mm:
                lsb = mm & -mm
                w_idx = lsb.bit_length() - 1
                ob = obs_row[w_idx]
                buckets[ob] = buckets.get(ob, 0) | lsb
                mm ^= lsb
            # Exclude non-splits.
            if len(buckets) < 2:
                continue
            action_cost = actions[a_idx][1]
            total = action_cost * count
            new_used = used | (1 << a_idx)
            for b_mask in buckets.values():
                sub_cost, _ = solve(b_mask, new_used)
                total += sub_cost
            if best_cost is None or total < best_cost:
                best_cost = total
                best_action_idx = a_idx

        if best_action_idx == -1:
            return 0, -1
        return best_cost, best_action_idx  # type: ignore[return-value]

    total_cost, act_idx = solve(surviving_mask, used_mask)
    if act_idx == -1:
        return total_cost, None
    src, _c, key = actions[act_idx]
    return total_cost, (src, key)


def run_source_choice_planner(
    candidate_keys: list[tuple[str, str]],
    worlds: list[dict[str, Any]],
    stores: dict[str, j62.ExactPairStore],
    read_fns: dict[str, Callable[[list[str]], list[tuple[Any, str]]]],
) -> dict[str, Any]:
    """Execute the primary source-choice planner against private stores."""
    actions, obs_matrix, outcomes = _make_action_table(candidate_keys, worlds)
    action_lookup = {(src, key): idx for idx, (src, _c, key) in enumerate(actions)}

    n_worlds = len(worlds)
    surviving_mask = (1 << n_worlds) - 1
    used_mask = 0
    pred_total_cost, _ = plan_source_choice_optimal(
        candidate_keys, worlds, surviving_mask, used_mask
    )

    trace: list[dict[str, Any]] = []
    calls_by_source = {"standard": 0, "trusted": 0}
    hits_by_source = {"standard": 0, "trusted": 0}
    misses_by_source = {"standard": 0, "trusted": 0}
    used_actions: set[tuple[str, tuple[str, str]]] = set()

    while True:
        # Check agreement among surviving worlds.
        surviving_outcomes = {
            outcomes[i] for i in range(n_worlds) if (surviving_mask >> i) & 1
        }
        if len(surviving_outcomes) == 0:
            final_out = OUT_GAP
            break
        if len(surviving_outcomes) == 1:
            final_out = next(iter(surviving_outcomes))
            break

        _, next_action = plan_source_choice_optimal(
            candidate_keys, worlds, surviving_mask, used_mask
        )
        if next_action is None:
            final_out = OUT_GAP
            break

        src, key = next_action
        if (src, key) in used_actions:
            raise RuntimeError(f"Repeated action {(src, key)}")
        used_actions.add((src, key))
        a_idx = action_lookup[(src, key)]
        used_mask |= 1 << a_idx

        calls_by_source[src] += 1
        raw = stores[src].fetch(key)
        if raw is None:
            misses_by_source[src] += 1
            obs = "absent"
        else:
            hits_by_source[src] += 1
            rows = read_fns[src]([raw])
            if not rows or rows[0][0] is None:
                obs = "invalid"
            else:
                edge = rows[0][0]
                if edge == key:
                    obs = "forward"
                elif edge == (key[1], key[0]):
                    obs = "reverse"
                else:
                    obs = "invalid"

        trace.append({"source": src, "key": list(key), "obs": obs})
        if obs == "invalid":
            final_out = OUT_GAP
            break

        obs_row = obs_matrix[a_idx]
        new_mask = 0
        for i in range(n_worlds):
            if ((surviving_mask >> i) & 1) and obs_row[i] == obs:
                new_mask |= 1 << i
        surviving_mask = new_mask
        if surviving_mask == 0:
            final_out = OUT_GAP
            break

    total_cost = (
        calls_by_source["standard"] * COST_STANDARD
        + calls_by_source["trusted"] * COST_TRUSTED
    )
    return {
        "out": int(final_out),
        "cost": int(total_cost),
        "calls_by_source": calls_by_source,
        "hits_by_source": hits_by_source,
        "misses_by_source": misses_by_source,
        "calls": sum(calls_by_source.values()),
        "hits": sum(hits_by_source.values()),
        "misses": sum(misses_by_source.values()),
        "predicted_total_cost": int(pred_total_cost),
        "predicted_uniform_expected_cost": float(pred_total_cost) / n_worlds,
        "trace": trace,
    }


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
    """Run J66 source-choice experiment for one seed."""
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

    # 4. Generate J52 queries (seed + 15000), check integrity, stratify.
    all_queries = j52.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j52.check_queries_integrity(all_queries)
    queries = j59.select_stratified_queries(all_queries)

    records: list[dict[str, Any]] = []
    edge_stats = {
        k: {"correct": 0, "total": 0, "ties": 0}
        for k in ("cut_both", "pr_std_fetch", "pr_tr_fetch", "to_fetch", "so_fetch")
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
        orig_clause_to_gold = dict(zip(orig_clauses, orig_gold_edges))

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
        st = _check_atomic_rows(vis_clauses, vis_rows, orig_clause_to_gold)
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

            worlds = build_source_choice_worlds(candidate_keys, completions, hyp_outcomes)
            so_groups = j65.build_flip_groups(candidate_keys, completions, hyp_outcomes)

            for cond in CONDITIONS:
                cond_clauses = j65._build_condition_clauses(orig_clauses, removed_idx, cond)
                cond_edges = j65._build_condition_edges(orig_gold_edges, removed_idx, cond)
                stored_clause_to_gold = dict(zip(cond_clauses, cond_edges))

                # Primary arm: fresh standard + trusted stores.
                pr_std_log: list[tuple[Any, str]] = []
                pr_tr_log: list[tuple[Any, str]] = []

                def read_pr_std(clauses, _log=pr_std_log):
                    rows = read_clauses(clauses)
                    _log.extend(rows)
                    return rows

                def read_pr_tr(clauses, _log=pr_tr_log):
                    rows = read_clauses(clauses)
                    _log.extend(rows)
                    return rows

                pr = run_source_choice_planner(
                    candidate_keys,
                    worlds,
                    {
                        "standard": j62.ExactPairStore(cond_clauses),
                        "trusted": j62.ExactPairStore(orig_clauses),
                    },
                    {"standard": read_pr_std, "trusted": read_pr_tr},
                )
                pst_s = _check_atomic_rows([cl for _, cl in pr_std_log], pr_std_log, stored_clause_to_gold)
                pst_t = _check_atomic_rows([cl for _, cl in pr_tr_log], pr_tr_log, orig_clause_to_gold)
                for k in ("correct", "total", "ties"):
                    edge_stats["pr_std_fetch"][k] += pst_s[k]
                    edge_stats["pr_tr_fetch"][k] += pst_t[k]

                # Control 1: trusted_only (J63 adaptive on trusted store).
                to_log: list[tuple[Any, str]] = []

                def read_to(clauses, _log=to_log):
                    rows = read_clauses(clauses)
                    _log.extend(rows)
                    return rows

                to = j63.run_connected_arm(
                    "adaptive", candidate_keys, completions, hyp_outcomes,
                    j62.ExactPairStore(orig_clauses), read_to,
                )
                tost = _check_atomic_rows([cl for _, cl in to_log], to_log, orig_clause_to_gold)
                for k in ("correct", "total", "ties"):
                    edge_stats["to_fetch"][k] += tost[k]

                # Control 2: standard_only (J65 flip-aware on standard store).
                so_log: list[tuple[Any, str]] = []

                def read_so(clauses, _log=so_log):
                    rows = read_clauses(clauses)
                    _log.extend(rows)
                    return rows

                so = j64.run_partial_planner(
                    candidate_keys, so_groups, j62.ExactPairStore(cond_clauses), read_so
                )
                sost = _check_atomic_rows([cl for _, cl in so_log], so_log, stored_clause_to_gold)
                for k in ("correct", "total", "ties"):
                    edge_stats["so_fetch"][k] += sost[k]

                records.append(
                    {
                        "query_id": src_qid,
                        "goal": goal,
                        "cond": cond,
                        "hyp_readouts": int(hyp["readouts"]),
                        "hyp_outcomes": [int(o) for o in hyp_outcomes],
                        "full_out": expected_full_out,
                        "pr_out": pr["out"],
                        "pr_cost": pr["cost"],
                        "pr_pred_cost": round(pr["predicted_uniform_expected_cost"], 4),
                        "pr_std_calls": pr["calls_by_source"]["standard"],
                        "pr_std_misses": pr["misses_by_source"]["standard"],
                        "pr_tr_calls": pr["calls_by_source"]["trusted"],
                        "pr_tr_misses": pr["misses_by_source"]["trusted"],
                        "pr_trace": pr["trace"],
                        "to_out": to["out"],
                        "to_cost": int(to["calls"]) * COST_TRUSTED,
                        "to_tr_calls": int(to["calls"]),
                        "to_tr_misses": int(to["misses"]),
                        "to_trace": to["trace"],
                        "so_out": so["out"],
                        "so_cost": int(so["calls"]) * COST_STANDARD,
                        "so_std_calls": int(so["calls"]),
                        "so_std_misses": int(so["misses"]),
                        "so_trace": so["trace"],
                    }
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Aggregate metrics.
    pr_exact = sum(1 for r in records if r["pr_out"] == r["full_out"])
    to_exact = sum(1 for r in records if r["to_out"] == r["full_out"])
    so_exact = sum(1 for r in records if r["so_out"] == r["full_out"])
    so_gaps = sum(1 for r in records if r["so_out"] == OUT_GAP)
    pr_resolves_so_gaps = all(
        r["pr_out"] == r["full_out"] for r in records if r["so_out"] == OUT_GAP
    )
    n_conflicts = sum(1 for r in records if r["full_out"] == j58.OUT_CONFLICT)
    n_supports = sum(1 for r in records if r["full_out"] == j58.OUT_SUPPORT)

    pr_cost = sum(r["pr_cost"] for r in records)
    pr_pred_cost_mean = sum(r["pr_pred_cost"] for r in records) / len(records)
    pr_std_calls = sum(r["pr_std_calls"] for r in records)
    pr_std_misses = sum(r["pr_std_misses"] for r in records)
    pr_tr_calls = sum(r["pr_tr_calls"] for r in records)
    pr_tr_misses = sum(r["pr_tr_misses"] for r in records)

    to_cost = sum(r["to_cost"] for r in records)
    to_tr_calls = sum(r["to_tr_calls"] for r in records)
    to_tr_misses = sum(r["to_tr_misses"] for r in records)

    so_cost = sum(r["so_cost"] for r in records)
    so_std_calls = sum(r["so_std_calls"] for r in records)
    so_std_misses = sum(r["so_std_misses"] for r in records)

    delta_tr = to_tr_calls - pr_tr_calls
    breakeven_trusted_price = (pr_std_calls / delta_tr) if delta_tr > 0 else None

    by_cond = {}
    for cond in CONDITIONS:
        cr = [r for r in records if r["cond"] == cond]
        by_cond[cond] = {
            "trials": len(cr),
            "pr_exact": sum(1 for r in cr if r["pr_out"] == r["full_out"]),
            "pr_cost": sum(r["pr_cost"] for r in cr),
            "pr_std_calls": sum(r["pr_std_calls"] for r in cr),
            "pr_std_misses": sum(r["pr_std_misses"] for r in cr),
            "pr_tr_calls": sum(r["pr_tr_calls"] for r in cr),
            "pr_tr_misses": sum(r["pr_tr_misses"] for r in cr),
            "to_exact": sum(1 for r in cr if r["to_out"] == r["full_out"]),
            "to_cost": sum(r["to_cost"] for r in cr),
            "to_tr_calls": sum(r["to_tr_calls"] for r in cr),
            "to_tr_misses": sum(r["to_tr_misses"] for r in cr),
            "so_exact": sum(1 for r in cr if r["so_out"] == r["full_out"]),
            "so_gaps": sum(1 for r in cr if r["so_out"] == OUT_GAP),
            "so_std_calls": sum(r["so_std_calls"] for r in cr),
            "so_std_misses": sum(r["so_std_misses"] for r in cr),
        }

    perfect_edges = all(
        edge_stats[k]["correct"] == edge_stats[k]["total"] and edge_stats[k]["ties"] == 0
        for k in edge_stats
    )
    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6
    leakage_passed = (
        full_length_in_train == 0
        and len(queries) == EXPECTED_GRAPHS_PER_SEED
        and all(bool(v) for v in integrity.values() if isinstance(v, bool))
    )

    gate = {
        "primary_exact_216": (
            len(records) == EXPECTED_TRIALS_PER_SEED
            and pr_exact == EXPECTED_TRIALS_PER_SEED
            and n_conflicts == EXPECTED_CONFLICTS_PER_SEED
            and n_supports == EXPECTED_SUPPORTS_PER_SEED
        ),
        "trusted_only_exact_216": to_exact == EXPECTED_TRIALS_PER_SEED,
        "primary_resolves_every_standard_gap": pr_resolves_so_gaps and so_gaps > 0,
        "primary_lower_cost_than_trusted_only": pr_cost < to_cost,
        "primary_fewer_trusted_calls_than_trusted_only": pr_tr_calls < to_tr_calls,
        "both_sources_used_overall": pr_std_calls > 0 and pr_tr_calls > 0,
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
            "conflicts": n_conflicts,
            "supports": n_supports,
            "primary": {
                "exact": pr_exact,
                "cost": pr_cost,
                "mean_actual_cost": round(pr_cost / len(records), 4),
                "mean_pred_uniform_cost": round(pr_pred_cost_mean, 4),
                "std_calls": pr_std_calls,
                "std_misses": pr_std_misses,
                "tr_calls": pr_tr_calls,
                "tr_misses": pr_tr_misses,
            },
            "trusted_only": {
                "exact": to_exact,
                "cost": to_cost,
                "mean_actual_cost": round(to_cost / len(records), 4),
                "tr_calls": to_tr_calls,
                "tr_misses": to_tr_misses,
            },
            "standard_only": {
                "exact": so_exact,
                "gaps": so_gaps,
                "cost": so_cost,
                "std_calls": so_std_calls,
                "std_misses": so_std_misses,
            },
            "breakeven_trusted_price": (
                round(breakeven_trusted_price, 4) if breakeven_trusted_price is not None else None
            ),
            "by_condition": by_cond,
            "ties": ties,
            "non_finite": non_finite,
            "edge_stats": edge_stats,
            "hyp_readouts": {
                "executed": shared_readouts,
                "primary": sum(r["hyp_readouts"] for r in records),
                "trusted_only": sum(r["hyp_readouts"] for r in records),
                "standard_only": sum(r["hyp_readouts"] for r in records),
            },
            "gate": gate,
            "passed": all(gate.values()),
        },
        "records": records,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# J66: Source Choice — Fallible Store vs Costly Verification",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['passed'] else 'FAIL'}**",
        f"- Seeds: `{payload['config']['seeds']}`, query seed offset: `+{payload['config']['query_seed_offset']}` "
        "(36 stratified graphs, `cut_both`, 2 goals, 3 conditions = 216 trials/seed, 576 hypotheticals/seed)",
        f"- Assumed unit costs: `standard = {COST_STANDARD}`, `trusted = {COST_TRUSTED}` (including misses). Uniform prior over 24 worlds.",
        "",
        "| Seed | Primary exact | Trusted-only exact | Standard-only exact (GAPs) | Primary cost (pred / act mean) | Trusted-only cost (mean) | Primary std/tr calls | Trusted-only tr calls | Break-even P | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        m = s["metrics"]
        pr, to, so = m["primary"], m["trusted_only"], m["standard_only"]
        lines.append(
            f"| {s['seed']} | {pr['exact']}/{m['trials']} | {to['exact']}/{m['trials']} | "
            f"{so['exact']}/{m['trials']} ({so['gaps']} GAP) | "
            f"{pr['cost']} ({pr['mean_pred_uniform_cost']:.3f} / {pr['mean_actual_cost']:.3f}) | "
            f"{to['cost']} ({to['mean_actual_cost']:.3f}) | "
            f"{pr['std_calls']} / {pr['tr_calls']} | {to['tr_calls']} | "
            f"{m['breakeven_trusted_price']} | {m['passed']} |"
        )

    lines += [
        "",
        "## Raw Calls by Source and Condition (incl. misses)",
        "",
        "| Seed | Condition | Primary std (miss) | Primary tr (miss) | Primary cost | Trusted-only tr (miss) | Trusted-only cost | Standard-only std (miss) | Standard-only GAP |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        for cond in CONDITIONS:
            bc = s["metrics"]["by_condition"][cond]
            lines.append(
                f"| {s['seed']} | {cond} | {bc['pr_std_calls']} ({bc['pr_std_misses']}) | "
                f"{bc['pr_tr_calls']} ({bc['pr_tr_misses']}) | {bc['pr_cost']} | "
                f"{bc['to_tr_calls']} ({bc['to_tr_misses']}) | {bc['to_cost']} | "
                f"{bc['so_std_calls']} ({bc['so_std_misses']}) | {bc['so_gaps']} |"
            )

    lines += [
        "",
        "## Path Predictions for Hypothetical Completions",
        "",
        "One set of eight completion predictions per (graph, goal), billed per arm and condition.",
        "",
        "| Seed | Executed once | Primary total | Trusted-only total | Standard-only total |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        h = s["metrics"]["hyp_readouts"]
        lines.append(
            f"| {s['seed']} | {h['executed']} | {h['primary']} | {h['trusted_only']} | {h['standard_only']} |"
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
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.source_choice --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_source_choice.py tests/test_flipped_store.py",
        "```",
        "",
        "## Scope and Limitations",
        "",
        "- Fixed synthetic two-route simple-cycle topology with explicit two-gap prior.",
        "- Trusted verification assumed; at most one reversed cross link in the standard store; misses reliable.",
        "- Hand-written exhaustive planner over 24 worlds with uniform prior and assumed unit costs (1 vs 5).",
        "- Break-even trusted price is computed for the fixed observed traces only (changing prices would change the optimal policy).",
        "- Reused J08 checkpoints (seeds 3 and 4); no general safety or speedup claim.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J66 source-choice planner")
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / ".checkpoints")
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    seed_results = [
        run_seed(seed, args.data_root, args.checkpoint_root) for seed in SEEDS
    ]
    payload = {
        "experiment": "J66-source-choice",
        "config": {
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "condition": "cut_both",
            "flip_conditions": list(CONDITIONS),
            "cost_standard": COST_STANDARD,
            "cost_trusted": COST_TRUSTED,
            "step_cap": STEP_CAP,
            "arm": ARM,
        },
        "passed": all(sr["metrics"]["passed"] for sr in seed_results),
        "seeds": seed_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))
    print(f"J66 passed={payload['passed']} json={args.out_json} ({args.out_json.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
