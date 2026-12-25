"""J63: Choose the next question under ambiguous connectivity (two interior gaps).

With two nonadjacent missing interior edges, a simple-cycle prior leaves two
connected components and four degree-one nodes: two cross-component perfect
matchings x four orientations = eight possible completions. Tests whether an
exact exhaustive decision-tree planner minimizing uniform expected remaining
exact-pair calls beats a fixed lexical order (with identical unanimity stopping)
and full reconstruction.

Reuses unchanged:
- J61 cut_both only
- J52 route_reads.generate_queries(seed + 12000), seeds 3 and 4
- J59 stratification (36 graphs/seed), both left/right goals = 72 trials/seed
- Frozen J08 infonce checkpoint, unchanged J46 fit once/seed, J55/J54 heads
- J60 PromptClauseAdapter and atomic J08 inference
- J62 ExactPairStore and _run_j58_on_rows

Limitations: fixed synthetic two-route simple-cycle topology with explicit
prior (two nonadjacent missing interior edges), COMPLETE trusted exact-pair
store assumption, hand-written exhaustive planner (no learning or tuning),
reused J08 checkpoints (seeds 3 and 4), no speedup claim. Scored policy
experiment only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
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
from jepa_play import core

SEEDS = (3, 4)
ARM = j44.ARM
QUERY_SEED_OFFSET = 12000
STEP_CAP = j52.STEP_CAP
GOALS = j59.GOALS
OUT_GAP = j62.OUT_GAP

EXPECTED_GRAPHS_PER_SEED = 36
EXPECTED_TRIALS_PER_SEED = 72
EXPECTED_HYPOTHETICALS_PER_SEED = 72 * 8
EXPECTED_CONFLICTS = 16
EXPECTED_SUPPORTS = 24
MAX_CALLS_PER_TRIAL = 3
MAX_RATIO_VS_FULL_RECON = 0.85

RESULT_JSON = ROOT / "notes" / "results" / "two-gaps.json"
RESULT_MD = ROOT / "notes" / "results" / "two-gaps.md"


def _canon_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def enumerate_two_gap_completions(
    visible_rows: list[tuple[Any, str]],
) -> tuple[list[tuple[str, str]], list[tuple[tuple[str, str], tuple[str, str]]]]:
    """Infer four degree-one nodes, two components, and all 8 cross-component completions.

    Uses only visible predicted surface edges (explicit cycle prior: one simple
    cycle missing two nonadjacent interior edges leaving two components).
    Returns:
      - candidate_keys: sorted list of the 4 unordered cross-component pairs
      - completions: deterministic list of 8 directed edge-pairs
        (2 cross-component perfect matchings x 4 orientations)
    """
    adj: dict[str, set[str]] = {}
    deg: dict[str, int] = {}
    for _edge, cl in visible_rows:
        a, b = j44.extract_surface_names(cl)
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1

    deg_one = sorted(name for name, d in deg.items() if d == 1)
    if len(deg_one) != 4:
        raise ValueError(f"Expected 4 degree-one nodes for two-gap prior, got {len(deg_one)}: {deg_one}")

    # Find connected components among visible nodes.
    seen: set[str] = set()
    comps: list[list[str]] = []
    for node in sorted(adj):
        if node in seen:
            continue
        comp_d1: list[str] = []
        q = deque([node])
        seen.add(node)
        while q:
            curr = q.popleft()
            if deg[curr] == 1:
                comp_d1.append(curr)
            for nb in adj[curr]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        comps.append(sorted(comp_d1))

    if len(comps) != 2 or len(comps[0]) != 2 or len(comps[1]) != 2:
        raise ValueError(f"Expected 2 components with 2 degree-one nodes each, got {comps}")

    # Order components lexically by their smallest degree-one node.
    comps.sort(key=lambda c: c[0])
    (a1, a2), (b1, b2) = comps

    # Two cross-component perfect matchings.
    m0 = (_canon_key(a1, b1), _canon_key(a2, b2))
    m1 = (_canon_key(a1, b2), _canon_key(a2, b1))
    matchings = [tuple(sorted(m0)), tuple(sorted(m1))]
    matchings.sort()

    candidate_keys = sorted({m0[0], m0[1], m1[0], m1[1]})
    completions: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for (u1, v1), (u2, v2) in matchings:
        for e1 in ((u1, v1), (v1, u1)):
            for e2 in ((u2, v2), (v2, u2)):
                completions.append((e1, e2))

    return candidate_keys, completions


def _branch_for_completion(
    completion: tuple[tuple[str, str], tuple[str, str]],
    key: tuple[str, str],
) -> str:
    """Return 'forward', 'reverse', or 'absent' for canonical key=(u, v) in completion."""
    u, v = key
    if (u, v) in completion:
        return "forward"
    if (v, u) in completion:
        return "reverse"
    return "absent"


def _split_indices(
    surviving: tuple[int, ...],
    completions: list[tuple[tuple[str, str], tuple[str, str]]],
    key: tuple[str, str],
) -> dict[str, tuple[int, ...]]:
    buckets: dict[str, list[int]] = {"absent": [], "forward": [], "reverse": []}
    for idx in surviving:
        buckets[_branch_for_completion(completions[idx], key)].append(idx)
    return {k: tuple(v) for k, v in buckets.items() if v}


def _is_unanimous(surviving: tuple[int, ...], hyp_outcomes: list[int]) -> bool:
    if not surviving:
        return False
    first = hyp_outcomes[surviving[0]]
    return all(hyp_outcomes[i] == first for i in surviving[1:])


def plan_optimal_key(
    surviving: tuple[int, ...],
    used_keys: frozenset[tuple[str, str]],
    candidate_keys: list[tuple[str, str]],
    completions: list[tuple[tuple[str, str], tuple[str, str]]],
    hyp_outcomes: list[int],
    memo: dict[tuple[tuple[int, ...], frozenset[tuple[str, str]]], tuple[int, tuple[str, str] | None]] | None = None,
) -> tuple[int, tuple[str, str] | None]:
    """Exhaustive decision tree minimizing exact integer total calls across leaves.

    For a state with `surviving` completions, returns `(min_total_calls, best_key)`.
    Since |surviving| is fixed at any state, minimizing `sum_{leaf} depth(leaf)`
    is identical to minimizing uniform expected remaining exact-pair calls.
    Lexical ties are broken by iterating candidate_keys in sorted order and
    updating only on strict `<`.
    """
    if _is_unanimous(surviving, hyp_outcomes):
        return 0, None
    if memo is None:
        memo = {}
    state = (surviving, used_keys)
    if state in memo:
        return memo[state]

    best_total: int | None = None
    best_key: tuple[str, str] | None = None
    n = len(surviving)
    for key in candidate_keys:
        if key in used_keys:
            continue
        branches = _split_indices(surviving, completions, key)
        if len(branches) < 2:
            continue
        next_used = used_keys | {key}
        total = n
        for sub in branches.values():
            sub_cost, _ = plan_optimal_key(sub, next_used, candidate_keys, completions, hyp_outcomes, memo)
            total += sub_cost
        if best_total is None or total < best_total:
            best_total = total
            best_key = key

    if best_total is None:
        raise ValueError("No splitting key available while surviving outcomes are non-unanimous")
    memo[state] = (best_total, best_key)
    return best_total, best_key


def _pick_lexical_key(
    surviving: tuple[int, ...],
    used_keys: frozenset[tuple[str, str]],
    candidate_keys: list[tuple[str, str]],
    completions: list[tuple[tuple[str, str], tuple[str, str]]],
) -> tuple[str, str] | None:
    for key in candidate_keys:
        if key in used_keys:
            continue
        branches = _split_indices(surviving, completions, key)
        if len(branches) >= 2:
            return key
    return None


def evaluate_hypotheses(
    x_name: str,
    y_name: str,
    goal: str,
    visible_rows: list[tuple[Any, str]],
    completions: list[tuple[tuple[str, str], tuple[str, str]]],
    stable_params: dict[str, Any],
    w_goal: np.ndarray,
    w_generic: np.ndarray,
    step_cap: int = STEP_CAP,
) -> dict[str, Any]:
    """Evaluate all 8 completions with J58 using synthetic rows + visible rows."""
    hyp_outcomes: list[int] = []
    hyp_readouts = 0
    ties = 0
    non_finite = 0
    for e1, e2 in completions:
        synth_rows = [
            (e1, j44.format_clause(e1[0], "left", e1[1])),
            (e2, j44.format_clause(e2[0], "left", e2[1])),
        ]
        res = j62._run_j58_on_rows(
            x_name, y_name, goal, visible_rows + synth_rows,
            stable_params, w_goal, w_generic, step_cap=step_cap,
        )
        hyp_outcomes.append(int(res["out"]))
        hyp_readouts += int(res["readouts"])
        ties += int(res["ties"])
        non_finite += int(res["non_finite"])
    return {
        "outcomes": hyp_outcomes,
        "readouts": hyp_readouts,
        "ties": ties,
        "non_finite": non_finite,
    }


def run_connected_arm(
    arm: str,
    candidate_keys: list[tuple[str, str]],
    completions: list[tuple[tuple[str, str], tuple[str, str]]],
    hyp_outcomes: list[int],
    store: j62.ExactPairStore,
    read_clause_fn: Any,
) -> dict[str, Any]:
    """Run one connected arm ('adaptive', 'lexical', or 'full_recon').

    Never sees gold, cuts, or route metadata. Uses only surviving completions,
    hyp_outcomes, ExactPairStore, and independent J08 inference on fetched clauses.
    """
    if arm not in ("adaptive", "lexical", "full_recon"):
        raise ValueError(f"Unknown connected arm: {arm}")

    surviving = tuple(range(len(completions)))
    used_keys: frozenset[tuple[str, str]] = frozenset()
    trace: list[dict[str, Any]] = []
    misses = 0
    hits = 0
    predicted_total_calls = 0

    if arm == "adaptive":
        predicted_total_calls, _ = plan_optimal_key(
            surviving, used_keys, candidate_keys, completions, hyp_outcomes
        )

    while True:
        if arm == "full_recon":
            if len(surviving) == 1:
                out = hyp_outcomes[surviving[0]]
                break
        else:
            if _is_unanimous(surviving, hyp_outcomes):
                out = hyp_outcomes[surviving[0]]
                break

        if not surviving:
            out = OUT_GAP
            break

        if arm == "adaptive":
            _, key = plan_optimal_key(
                surviving, used_keys, candidate_keys, completions, hyp_outcomes
            )
        else:
            key = _pick_lexical_key(surviving, used_keys, candidate_keys, completions)

        if key is None:
            out = OUT_GAP
            break

        if key in used_keys:
            raise RuntimeError(f"Repeated key {key}")
        used_keys = used_keys | {key}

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

        branches = _split_indices(surviving, completions, key)
        if obs not in branches:
            # Impossible observation under explicit prior: fail closed to GAP.
            out = OUT_GAP
            break
        surviving = branches[obs]

    return {
        "out": int(out),
        "calls": int(store.calls),
        "hits": hits,
        "misses": misses,
        "trace": trace,
        "predicted_uniform_expected_calls": (
            predicted_total_calls / len(completions) if arm == "adaptive" else None
        ),
        "predicted_total_calls": predicted_total_calls if arm == "adaptive" else None,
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
    """Run J63 two-gap sequential query planning experiment for one seed."""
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

    # 4. Generate J52 queries (seed + 12000), check integrity, stratify.
    all_queries = j52.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j52.check_queries_integrity(all_queries)
    queries = j59.select_stratified_queries(all_queries)

    records: list[dict[str, Any]] = []
    edge_stats = {
        k: {"correct": 0, "total": 0, "ties": 0}
        for k in ("cut_both", "adaptive_fetch", "lexical_fetch", "full_recon_fetch")
    }
    cut_integrity_ok = True
    hyp_all_match_oracle = True
    hyp_total = 0
    t0 = time.perf_counter()

    for q in queries:
        src_qid = int(q["query_id"])
        x_name, y_name = j44.parse_surface_question(q["question"])
        orig_clauses = list(q["clauses"])
        orig_gold_edges = [tuple(e) for e in q["gold_edges"]]
        clause_to_gold = dict(zip(orig_clauses, orig_gold_edges))
        orig_truth_name = j52.CLASSES[int(q["truth"])]

        cuts = j61.build_interior_cuts(orig_clauses, x_name, y_name)
        info = cuts["cut_both"]
        vis_clauses = info["clauses"]
        vis_gold = [orig_gold_edges[i] for i in info["kept_indices"]]

        if (
            j61._surface_degree(vis_clauses, x_name) != 2
            or j61._surface_degree(vis_clauses, y_name) != 2
            or len(info["removed_indices"]) != 2
            or len(orig_clauses) - len(vis_clauses) != 2
        ):
            cut_integrity_ok = False

        vis_rows = read_clauses(vis_clauses)
        st = _check_atomic_rows(vis_clauses, vis_rows, clause_to_gold)
        for k in ("correct", "total", "ties"):
            edge_stats["cut_both"][k] += st[k]

        candidate_keys, completions = enumerate_two_gap_completions(vis_rows)

        for goal in GOALS:
            full_truth = j61.directed_reachability_truth(orig_gold_edges, x_name, y_name, goal)
            expected_full_out = int(full_truth["expected_out"])

            # Evaluate all 8 completions (shared across arms, billed per arm).
            hyp = evaluate_hypotheses(
                x_name, y_name, goal, vis_rows, completions,
                stable_params, w_heads[goal], w_generic, step_cap=STEP_CAP,
            )
            hyp_outcomes = hyp["outcomes"]
            hyp_total += len(hyp_outcomes)

            # Independent symbolic reachability check for all 8 completions.
            oracle_outcomes = [
                int(j61.directed_reachability_truth(vis_gold + [e1, e2], x_name, y_name, goal)["expected_out"])
                for e1, e2 in completions
            ]
            if hyp_outcomes != oracle_outcomes:
                hyp_all_match_oracle = False

            # Offline arm: answer iff all 8 agree, else GAP.
            if _is_unanimous(tuple(range(len(completions))), hyp_outcomes):
                off_out = hyp_outcomes[0]
            else:
                off_out = OUT_GAP

            # Connected arms with fresh private stores.
            arm_results: dict[str, dict[str, Any]] = {}
            for arm_name, fetch_key in (
                ("adaptive", "adaptive_fetch"),
                ("lexical", "lexical_fetch"),
                ("full_recon", "full_recon_fetch"),
            ):
                fetched_log: list[tuple[Any, str]] = []

                def read_returned(clauses, _log=fetched_log):
                    rows = read_clauses(clauses)
                    _log.extend(rows)
                    return rows

                store = j62.ExactPairStore(orig_clauses)
                res = run_connected_arm(
                    arm_name, candidate_keys, completions, hyp_outcomes, store, read_returned
                )
                arm_results[arm_name] = res
                fst = _check_atomic_rows([cl for _, cl in fetched_log], fetched_log, clause_to_gold)
                for k in ("correct", "total", "ties"):
                    edge_stats[fetch_key][k] += fst[k]

            ad = arm_results["adaptive"]
            lx = arm_results["lexical"]
            fr = arm_results["full_recon"]

            records.append(
                {
                    "query_id": src_qid,
                    "goal": goal,
                    "orig_truth": orig_truth_name,
                    "full_expected_out": expected_full_out,
                    "removed_idx": info["removed_indices"],
                    "candidate_keys": [list(k) for k in candidate_keys],
                    "hyp_outcomes": hyp_outcomes,
                    "oracle_outcomes": oracle_outcomes,
                    "hyp_readouts": hyp["readouts"],
                    "off_out": int(off_out),
                    "ad_out": ad["out"],
                    "ad_calls": ad["calls"],
                    "ad_hits": ad["hits"],
                    "ad_misses": ad["misses"],
                    "ad_pred_exp": round(ad["predicted_uniform_expected_calls"], 4),
                    "ad_pred_total": ad["predicted_total_calls"],
                    "ad_trace": ad["trace"],
                    "lx_out": lx["out"],
                    "lx_calls": lx["calls"],
                    "lx_hits": lx["hits"],
                    "lx_misses": lx["misses"],
                    "lx_trace": lx["trace"],
                    "fr_out": fr["out"],
                    "fr_calls": fr["calls"],
                    "fr_hits": fr["hits"],
                    "fr_misses": fr["misses"],
                    "fr_trace": fr["trace"],
                    "ties": int(hyp["ties"]),
                    "non_finite": int(hyp["non_finite"]),
                }
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Aggregate metrics.
    ad_exact = sum(1 for r in records if r["ad_out"] == r["full_expected_out"])
    ad_conflicts = sum(1 for r in records if r["ad_out"] == j58.OUT_CONFLICT)
    ad_supports = sum(1 for r in records if r["ad_out"] == j58.OUT_SUPPORT)
    ad_unproven = sum(1 for r in records if r["ad_out"] not in (j58.OUT_CONFLICT, j58.OUT_SUPPORT))
    ad_calls = sum(r["ad_calls"] for r in records)
    ad_hits = sum(r["ad_hits"] for r in records)
    ad_misses = sum(r["ad_misses"] for r in records)
    ad_max_calls = max(r["ad_calls"] for r in records)
    ad_pred_exp_mean = sum(r["ad_pred_exp"] for r in records) / len(records)

    lx_exact = sum(1 for r in records if r["lx_out"] == r["full_expected_out"])
    lx_conflicts = sum(1 for r in records if r["lx_out"] == j58.OUT_CONFLICT)
    lx_supports = sum(1 for r in records if r["lx_out"] == j58.OUT_SUPPORT)
    lx_calls = sum(r["lx_calls"] for r in records)
    lx_hits = sum(r["lx_hits"] for r in records)
    lx_misses = sum(r["lx_misses"] for r in records)
    lx_max_calls = max(r["lx_calls"] for r in records)

    fr_exact = sum(1 for r in records if r["fr_out"] == r["full_expected_out"])
    fr_calls = sum(r["fr_calls"] for r in records)
    fr_hits = sum(r["fr_hits"] for r in records)
    fr_misses = sum(r["fr_misses"] for r in records)
    fr_max_calls = max(r["fr_calls"] for r in records)

    off_gap = sum(1 for r in records if r["off_out"] == OUT_GAP)
    off_non_gap = len(records) - off_gap
    off_non_gap_mistakes = sum(
        1 for r in records if r["off_out"] != OUT_GAP and r["off_out"] != r["full_expected_out"]
    )

    hyp_readouts_total = sum(r["hyp_readouts"] for r in records)
    ties = sum(r["ties"] for r in records)
    non_finite = sum(r["non_finite"] for r in records)

    goal_splits = {}
    for g in GOALS:
        gr = [r for r in records if r["goal"] == g]
        goal_splits[g] = {
            "trials": len(gr),
            "ad_exact": sum(1 for r in gr if r["ad_out"] == r["full_expected_out"]),
            "ad_calls": sum(r["ad_calls"] for r in gr),
            "lx_calls": sum(r["lx_calls"] for r in gr),
            "fr_calls": sum(r["fr_calls"] for r in gr),
            "off_gap": sum(1 for r in gr if r["off_out"] == OUT_GAP),
            "off_non_gap": sum(1 for r in gr if r["off_out"] != OUT_GAP),
            "ad_pred_exp_mean": round(sum(r["ad_pred_exp"] for r in gr) / len(gr), 4),
        }

    perfect_edges = all(
        edge_stats[k]["correct"] == edge_stats[k]["total"] and edge_stats[k]["ties"] == 0
        for k in edge_stats
    ) and edge_stats["adaptive_fetch"]["total"] == ad_hits and (
        edge_stats["lexical_fetch"]["total"] == lx_hits
    ) and edge_stats["full_recon_fetch"]["total"] == fr_hits

    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6
    leakage_passed = (
        full_length_in_train == 0
        and len(queries) == EXPECTED_GRAPHS_PER_SEED
        and all(bool(v) for v in integrity.values() if isinstance(v, bool))
    )
    ratio_vs_fr = ad_calls / fr_calls if fr_calls > 0 else 1.0

    gate = {
        "adaptive_exact_72_of_72": (
            len(records) == EXPECTED_TRIALS_PER_SEED
            and ad_exact == EXPECTED_TRIALS_PER_SEED
            and ad_conflicts == EXPECTED_CONFLICTS
            and ad_supports == EXPECTED_SUPPORTS
        ),
        "lexical_exact_72_of_72": (
            lx_exact == EXPECTED_TRIALS_PER_SEED
            and lx_conflicts == EXPECTED_CONFLICTS
            and lx_supports == EXPECTED_SUPPORTS
        ),
        "all_576_hypotheses_match_oracle": (
            hyp_total == EXPECTED_HYPOTHETICALS_PER_SEED and hyp_all_match_oracle
        ),
        "zero_offline_non_gap_mistakes": off_non_gap_mistakes == 0 and off_non_gap > 0,
        "adaptive_strictly_below_lexical": ad_calls < lx_calls,
        "adaptive_le_85pct_full_recon": ratio_vs_fr <= MAX_RATIO_VS_FULL_RECON,
        "max_3_calls_per_trial": (
            ad_max_calls <= MAX_CALLS_PER_TRIAL
            and lx_max_calls <= MAX_CALLS_PER_TRIAL
            and fr_max_calls <= MAX_CALLS_PER_TRIAL
        ),
        "perfect_atomic_reads": perfect_edges,
        "j61_integrity_adapted": cut_integrity_ok,
        "stable_6_of_6": stable_ok,
        "finite_and_zero_ties": bool(train_finite_ok) and ties == 0 and non_finite == 0,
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
            "hyp_readouts_total": hyp_readouts_total,
            "adaptive": {
                "exact": ad_exact,
                "supports": ad_supports,
                "conflicts": ad_conflicts,
                "unproven": ad_unproven,
                "calls": ad_calls,
                "mean_actual_calls": round(ad_calls / len(records), 4),
                "mean_pred_uniform_calls": round(ad_pred_exp_mean, 4),
                "hits": ad_hits,
                "misses": ad_misses,
                "max_calls": ad_max_calls,
            },
            "lexical": {
                "exact": lx_exact,
                "supports": lx_supports,
                "conflicts": lx_conflicts,
                "calls": lx_calls,
                "mean_actual_calls": round(lx_calls / len(records), 4),
                "hits": lx_hits,
                "misses": lx_misses,
                "max_calls": lx_max_calls,
            },
            "full_recon": {
                "exact": fr_exact,
                "calls": fr_calls,
                "mean_actual_calls": round(fr_calls / len(records), 4),
                "hits": fr_hits,
                "misses": fr_misses,
                "max_calls": fr_max_calls,
            },
            "offline": {
                "gap": off_gap,
                "non_gap": off_non_gap,
                "non_gap_mistakes": off_non_gap_mistakes,
                "coverage": round(off_non_gap / len(records), 4),
            },
            "ratio_adaptive_vs_full_recon": round(ratio_vs_fr, 4),
            "goal_splits": goal_splits,
            "ties": ties,
            "non_finite": non_finite,
            "edge_stats": edge_stats,
            "gate": gate,
            "passed": all(gate.values()),
        },
        "records": records,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# J63: Sequential Query Planning Under Two Interior Gaps",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['passed'] else 'FAIL'}**",
        f"- Seeds: `{payload['config']['seeds']}`, query seed offset: `+{payload['config']['query_seed_offset']}` "
        "(36 stratified graphs, `cut_both` only, 2 goals = 72 trials/seed, 576 hypotheticals/seed)",
        "- Explicit prior: one simple cycle missing two nonadjacent interior edges leaving two components.",
        "- Store assumption: COMPLETE trusted exact-pair store (`None` means edge is absent).",
        "- Truth scored against COMPLETE original directed reachability only after policy runs.",
        "",
        "| Seed | Adaptive exact (S/C/U) | Adaptive calls (hit/miss) | Pred uniform mean | Lexical calls (hit/miss) | Full-recon calls | Ratio vs FR | Off GAP / non-GAP (err) | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        m = s["metrics"]
        ad = m["adaptive"]
        lx = m["lexical"]
        fr = m["full_recon"]
        off = m["offline"]
        lines.append(
            f"| {s['seed']} | {ad['exact']}/{m['trials']} ({ad['supports']}/{ad['conflicts']}/{ad['unproven']}) | "
            f"{ad['calls']} ({ad['hits']}/{ad['misses']}, max {ad['max_calls']}) | "
            f"{ad['mean_pred_uniform_calls']:.3f} (act {ad['mean_actual_calls']:.3f}) | "
            f"{lx['calls']} ({lx['hits']}/{lx['misses']}, max {lx['max_calls']}) | "
            f"{fr['calls']} (max {fr['max_calls']}) | "
            f"{m['ratio_adaptive_vs_full_recon']:.3f} | "
            f"{off['gap']} / {off['non_gap']} ({off['non_gap_mistakes']}) | "
            f"{m['passed']} |"
        )

    lines += [
        "",
        "## Goal Splits",
        "",
        "| Seed | Goal | Trials | Ad exact | Ad calls | Lx calls | FR calls | Off GAP | Off non-GAP | Ad pred mean |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        for g in GOALS:
            gs = s["metrics"]["goal_splits"][g]
            lines.append(
                f"| {s['seed']} | {g} | {gs['trials']} | {gs['ad_exact']} | {gs['ad_calls']} | "
                f"{gs['lx_calls']} | {gs['fr_calls']} | {gs['off_gap']} | {gs['off_non_gap']} | "
                f"{gs['ad_pred_exp_mean']:.3f} |"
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
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.two_gaps --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_two_gaps.py tests/test_gap_query.py",
        "```",
        "",
        "## Limitations",
        "",
        "- Fixed synthetic two-route simple-cycle topology with explicit two-gap cycle prior.",
        "- COMPLETE trusted exact-pair store assumption (`None` interpreted as absent edge).",
        "- Hand-written exhaustive decision-tree planner (no learning or tuning), reused J08 checkpoints (seeds 3 and 4).",
        "- No learned query policy claim, no speedup claim, scored policy experiment only.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J63 two-gap sequential query planning.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    seed_results = [run_seed(s, args.data_root, args.checkpoint_root) for s in SEEDS]
    overall_passed = all(sr["metrics"]["passed"] for sr in seed_results)

    payload = {
        "experiment": "J63-two-gaps",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "step_cap": STEP_CAP,
            "condition": "cut_both",
        },
        "passed": overall_passed,
        "seeds": seed_results,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))

    for sr in seed_results:
        m = sr["metrics"]
        ad = m["adaptive"]
        lx = m["lexical"]
        fr = m["full_recon"]
        off = m["offline"]
        print(
            f"J63 seed={sr['seed']} passed={m['passed']} "
            f"ad={ad['exact']}/{m['trials']} ad_calls={ad['calls']} (pred {ad['mean_pred_uniform_calls']:.3f}) "
            f"lx_calls={lx['calls']} fr_calls={fr['calls']} "
            f"ratio={m['ratio_adaptive_vs_full_recon']:.3f} off_gap={off['gap']} off_err={off['non_gap_mistakes']}"
        )
    print(f"J63 overall_passed={overall_passed} json_bytes={args.out_json.stat().st_size}")


if __name__ == "__main__":
    main()
