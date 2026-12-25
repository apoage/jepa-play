"""J67: Query ranker — learn source and pair choice without online tree search.

Replaces J66's exact online decision-tree planner with a tiny supervised JAX
float32 ridge ranker trained solely on abstract synthetic 24-world schemas
(two pairings, four orientations each, three corruption states) over all 254
nonconstant binary 8-outcome vectors at trusted prices 2 and 8 (price 5 held
out). Evaluation replays J66 seeds 3 and 4 on frozen saved hypotheses using
independent simulation of pair responses from regenerated directed edges
(assuming perfect atomic reads).

Limitations:
- Simulation assumes perfect atomic reads of stored directed edges.
- Potential binary pattern overlap between synthetic 2-class training vectors
  and held-out 3-class evaluation hypotheses is acknowledged.
- Fixed synthetic 24-world schema and unit costs (standard=1, trusted=5).
- No learned stopping, generality, or speedup claim.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import chain_reader as j44
from experiments import interior_gap as j61
from experiments import proof_stream as j59
from experiments import route_reads as j52
from experiments import source_choice as j66

RIDGE_PENALTY = 0.1
TRAIN_TRUSTED_PRICES = (2, 8)
EVAL_TRUSTED_PRICE = j66.COST_TRUSTED  # 5
STANDARD_PRICE = j66.COST_STANDARD  # 1
EXPECTED_BINARY_VECTORS = 254
EXPECTED_TRIALS_PER_SEED = j66.EXPECTED_TRIALS_PER_SEED
SOURCES = j66.SOURCES
OUT_GAP = j66.OUT_GAP

RESULT_JSON = ROOT / "notes" / "results" / "query-ranker.json"
RESULT_MD = ROOT / "notes" / "results" / "query-ranker.md"

NON_INTERCEPT_NAMES = (
    "source_bit",
    "action_price",
    "trusted_price",
    "surviving_frac",
    "parent_gini",
    "b0_frac",
    "b0_gini",
    "b0_unanimous",
    "b1_frac",
    "b1_gini",
    "b1_unanimous",
    "b2_frac",
    "b2_gini",
    "b2_unanimous",
    "expected_child_gini",
    "p_immediate_resolution",
)
N_BASE = len(NON_INTERCEPT_NAMES)  # 16
N_QUAD = N_BASE * (N_BASE + 1) // 2  # 136
N_FEATURES = 1 + N_BASE + N_QUAD  # 153


def build_abstract_schema() -> tuple[
    list[tuple[str, str]],
    list[tuple[tuple[str, str], tuple[str, str]]],
]:
    """Abstract J66 24-world schema: 2 pairings x 4 orientations = 8 completions.

    Uses abstract node labels n0..n3 only (no real names or graph data).
    Pairing 0: {n0,n1}, {n2,n3}. Pairing 1: {n0,n2}, {n1,n3}.
    """
    pairings = (
        (("n0", "n1"), ("n2", "n3")),
        (("n0", "n2"), ("n1", "n3")),
    )
    candidate_keys: list[tuple[str, str]] = sorted(
        {tuple(sorted(p)) for pairing in pairings for p in pairing}
    )
    completions: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for p1, p2 in pairings:
        for e1 in (p1, (p1[1], p1[0])):
            for e2 in (p2, (p2[1], p2[0])):
                completions.append((e1, e2))
    return candidate_keys, completions


def _make_action_table_with_cost(
    candidate_keys: list[tuple[str, str]],
    worlds: list[dict[str, Any]],
    trusted_price: int,
) -> tuple[list[tuple[str, int, tuple[str, str]]], list[tuple[str, ...]], list[int]]:
    """Build indexed actions sorted by (source: standard<trusted, lex pair)."""
    sorted_keys = sorted(candidate_keys)
    cost_map = {"standard": STANDARD_PRICE, "trusted": int(trusted_price)}
    actions: list[tuple[str, int, tuple[str, str]]] = []
    obs_matrix: list[tuple[str, ...]] = []
    for src in SOURCES:
        cost = cost_map[src]
        for key in sorted_keys:
            actions.append((src, cost, key))
            obs_matrix.append(tuple(w["obs"][src][key] for w in worlds))
    outcomes = [int(w["outcome"]) for w in worlds]
    return actions, obs_matrix, outcomes


def _gini_from_counts(counts: dict[int, int], total: int) -> float:
    if total <= 0:
        return 0.0
    inv = 1.0 / total
    return 1.0 - sum((c * inv) ** 2 for c in counts.values())


def _mask_stats(mask: int, outcomes: list[int]) -> tuple[int, dict[int, int], float, bool]:
    counts: dict[int, int] = {}
    total = 0
    m = mask
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        o = outcomes[idx]
        counts[o] = counts.get(o, 0) + 1
        total += 1
        m ^= lsb
    gini = _gini_from_counts(counts, total)
    unanimous = len(counts) <= 1
    return total, counts, gini, unanimous


def extract_candidate_features(
    source_bit: float,
    action_price: float,
    trusted_price: float,
    surviving_count: int,
    parent_gini: float,
    branch_masks: list[int],
    outcomes: list[int],
) -> np.ndarray:
    """Compute 153-dim raw feature vector (intercept + 16 base + 136 upper-tri quad).

    Branch triples (fraction, gini, unanimity) are sorted lexicographically and
    zero-padded to length 3, guaranteeing permutation invariance over branch labels.
    """
    triples: list[tuple[float, float, float]] = []
    expected_child_gini = 0.0
    p_immediate = 0.0
    inv_n = 1.0 / surviving_count
    for b_mask in branch_masks:
        b_count, _b_counts, b_gini, b_unan = _mask_stats(b_mask, outcomes)
        frac = b_count * inv_n
        unan_f = 1.0 if b_unan else 0.0
        triples.append((frac, b_gini, unan_f))
        expected_child_gini += frac * b_gini
        if b_unan:
            p_immediate += frac

    triples.sort()
    while len(triples) < 3:
        triples.append((0.0, 0.0, 0.0))
    triples = triples[:3]

    base = np.array(
        [
            source_bit,
            action_price,
            trusted_price,
            surviving_count / 24.0,
            parent_gini,
            triples[0][0],
            triples[0][1],
            triples[0][2],
            triples[1][0],
            triples[1][1],
            triples[1][2],
            triples[2][0],
            triples[2][1],
            triples[2][2],
            expected_child_gini,
            p_immediate,
        ],
        dtype=np.float32,
    )
    quad = [base[i] * base[j] for i in range(N_BASE) for j in range(i, N_BASE)]
    feat = np.empty(N_FEATURES, dtype=np.float32)
    feat[0] = 1.0
    feat[1 : 1 + N_BASE] = base
    feat[1 + N_BASE :] = np.asarray(quad, dtype=np.float32)
    return feat


def _partition_mask(mask: int, obs_row: tuple[str, ...]) -> dict[str, int]:
    buckets: dict[str, int] = {}
    mm = mask
    while mm:
        lsb = mm & -mm
        w_idx = lsb.bit_length() - 1
        ob = obs_row[w_idx]
        buckets[ob] = buckets.get(ob, 0) | lsb
        mm ^= lsb
    return buckets


def collect_exact_training_examples(
    candidate_keys: list[tuple[str, str]],
    completions: list[tuple[tuple[str, str], tuple[str, str]]],
    hyp_outcomes: list[int],
    trusted_price: int,
    *,
    group_counts: list[int] | None = None,
) -> tuple[list[np.ndarray], list[float], int]:
    """Enumerate distinct reachable nonunanimous subsets and supervise every split.

    Target per splitting action = exact expected remaining cost if that action is
    chosen first, then optimal DP (integer DP total / surviving count).
    """
    worlds = j66.build_source_choice_worlds(candidate_keys, completions, hyp_outcomes)
    actions, obs_matrix, outcomes = _make_action_table_with_cost(
        candidate_keys, worlds, trusted_price
    )
    n_worlds = len(worlds)
    n_actions = len(actions)

    @lru_cache(maxsize=None)
    def solve(mask: int, used: int) -> int:
        count, _counts, _gini, unanimous = _mask_stats(mask, outcomes)
        if count <= 1 or unanimous:
            return 0
        best_cost: int | None = None
        for a_idx in range(n_actions):
            if (used >> a_idx) & 1:
                continue
            buckets = _partition_mask(mask, obs_matrix[a_idx])
            if len(buckets) < 2:
                continue
            total = actions[a_idx][1] * count
            new_used = used | (1 << a_idx)
            for b_mask in buckets.values():
                total += solve(b_mask, new_used)
            if best_cost is None or total < best_cost:
                best_cost = total
        return 0 if best_cost is None else best_cost

    root_mask = (1 << n_worlds) - 1
    visited_masks: set[int] = set()
    stack: list[tuple[int, int]] = [(root_mask, 0)]
    seen_states: set[tuple[int, int]] = set()
    xs: list[np.ndarray] = []
    ys: list[float] = []

    while stack:
        mask, used = stack.pop()
        if (mask, used) in seen_states:
            continue
        seen_states.add((mask, used))
        count, _counts, parent_gini, unanimous = _mask_stats(mask, outcomes)
        if count <= 1 or unanimous:
            continue
        record_this_mask = mask not in visited_masks
        if record_this_mask:
            visited_masks.add(mask)
        mask_action_count = 0

        for a_idx in range(n_actions):
            if (used >> a_idx) & 1:
                continue
            buckets = _partition_mask(mask, obs_matrix[a_idx])
            if len(buckets) < 2:
                continue
            new_used = used | (1 << a_idx)
            if record_this_mask:
                src, action_cost, _key = actions[a_idx]
                src_bit = 0.0 if src == "standard" else 1.0
                total_cost = action_cost * count
                for b_mask in buckets.values():
                    total_cost += solve(b_mask, new_used)
                target = float(total_cost) / float(count)
                feat = extract_candidate_features(
                    source_bit=src_bit,
                    action_price=float(action_cost),
                    trusted_price=float(trusted_price),
                    surviving_count=count,
                    parent_gini=parent_gini,
                    branch_masks=list(buckets.values()),
                    outcomes=outcomes,
                )
                xs.append(feat)
                ys.append(target)
                mask_action_count += 1
            for b_mask in buckets.values():
                if (b_mask, new_used) not in seen_states:
                    stack.append((b_mask, new_used))

        if record_this_mask and group_counts is not None:
            group_counts.append(mask_action_count)

    return xs, ys, len(visited_masks)


def build_synthetic_training_set(
    trusted_prices: tuple[int, ...] = TRAIN_TRUSTED_PRICES,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build full synthetic training set over all 254 nonconstant binary 8-vectors."""
    candidate_keys, completions = build_abstract_schema()
    all_xs: list[np.ndarray] = []
    all_ys: list[float] = []
    total_subsets = 0
    n_vectors = 0
    for code in range(1, 255):
        vec = [(code >> bit) & 1 for bit in range(8)]
        n_vectors += 1
        for tp in trusted_prices:
            xs, ys, n_sub = collect_exact_training_examples(
                candidate_keys, completions, vec, trusted_price=tp
            )
            all_xs.extend(xs)
            all_ys.extend(ys)
            total_subsets += n_sub

    X = np.stack(all_xs, axis=0).astype(np.float32)
    y = np.asarray(all_ys, dtype=np.float32)
    stats = {
        "n_binary_vectors": n_vectors,
        "trusted_prices": list(trusted_prices),
        "n_distinct_subsets_sum": total_subsets,
        "n_examples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
    }
    return X, y, stats


def fit_ridge_jax(
    X: np.ndarray,
    y: np.ndarray,
    penalty: float = RIDGE_PENALTY,
) -> np.ndarray:
    """Fit unstandardized float32 ridge regression in JAX (penalty includes bias)."""
    Xj = jnp.asarray(X, dtype=jnp.float32)
    yj = jnp.asarray(y, dtype=jnp.float32)
    gram = Xj.T @ Xj + jnp.float32(penalty) * jnp.eye(Xj.shape[1], dtype=jnp.float32)
    rhs = Xj.T @ yj
    w = jnp.linalg.solve(gram, rhs)
    return np.asarray(w, dtype=np.float32)


def _simulate_pair_obs(edges: list[tuple[str, str]], key: tuple[str, str]) -> str:
    if key in edges:
        return "forward"
    if (key[1], key[0]) in edges:
        return "reverse"
    return "absent"


def run_policy_simulation(
    policy: str,
    candidate_keys: list[tuple[str, str]],
    worlds: list[dict[str, Any]],
    std_edges: list[tuple[str, str]],
    tr_edges: list[tuple[str, str]],
    trusted_price: int = EVAL_TRUSTED_PRICE,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run ranker or greedy policy via independent simulation of pair responses.

    No DP or teacher calls are made. Explicit unanimity stopping, filtering,
    and non-split masking match J66.
    """
    actions, obs_matrix, outcomes = _make_action_table_with_cost(
        candidate_keys, worlds, trusted_price
    )
    n_worlds = len(worlds)
    surviving_mask = (1 << n_worlds) - 1
    used_mask = 0
    used_actions: set[tuple[str, tuple[str, str]]] = set()
    calls_by_source = {"standard": 0, "trusted": 0}
    misses_by_source = {"standard": 0, "trusted": 0}
    trace: list[dict[str, Any]] = []
    finite_ok = True

    while True:
        count, counts, parent_gini, unanimous = _mask_stats(surviving_mask, outcomes)
        if count == 0:
            final_out = OUT_GAP
            break
        if unanimous:
            final_out = next(iter(counts))
            break

        best_score: float | None = None
        best_a_idx = -1
        for a_idx, (src, action_cost, _key) in enumerate(actions):
            if (used_mask >> a_idx) & 1:
                continue
            buckets = _partition_mask(surviving_mask, obs_matrix[a_idx])
            if len(buckets) < 2:
                continue
            if policy == "ranker":
                assert weights is not None
                src_bit = 0.0 if src == "standard" else 1.0
                feat = extract_candidate_features(
                    source_bit=src_bit,
                    action_price=float(action_cost),
                    trusted_price=float(trusted_price),
                    surviving_count=count,
                    parent_gini=parent_gini,
                    branch_masks=list(buckets.values()),
                    outcomes=outcomes,
                )
                pred = float(np.dot(feat, weights))
                if not np.isfinite(pred):
                    finite_ok = False
                score = pred  # minimize
            elif policy == "greedy":
                expected_child = 0.0
                inv_n = 1.0 / count
                for b_mask in buckets.values():
                    bc, _bcounts, bgini, _bu = _mask_stats(b_mask, outcomes)
                    expected_child += (bc * inv_n) * bgini
                gini_drop_per_cost = (parent_gini - expected_child) / float(action_cost)
                if not np.isfinite(gini_drop_per_cost):
                    finite_ok = False
                score = -gini_drop_per_cost  # minimize negative gain
            else:
                raise ValueError(f"Unknown policy: {policy}")

            if best_score is None or score < best_score:
                best_score = score
                best_a_idx = a_idx

        if best_a_idx == -1:
            final_out = OUT_GAP
            break

        src, _cost, key = actions[best_a_idx]
        if (src, key) in used_actions:
            raise RuntimeError(f"Repeated action {(src, key)}")
        used_actions.add((src, key))
        used_mask |= 1 << best_a_idx

        edges = std_edges if src == "standard" else tr_edges
        obs = _simulate_pair_obs(edges, key)
        calls_by_source[src] += 1
        if obs == "absent":
            misses_by_source[src] += 1
        trace.append({"source": src, "key": list(key), "obs": obs})

        obs_row = obs_matrix[best_a_idx]
        new_mask = 0
        for i in range(n_worlds):
            if ((surviving_mask >> i) & 1) and obs_row[i] == obs:
                new_mask |= 1 << i
        surviving_mask = new_mask

    total_cost = (
        calls_by_source["standard"] * STANDARD_PRICE
        + calls_by_source["trusted"] * int(trusted_price)
    )
    return {
        "out": int(final_out),
        "cost": int(total_cost),
        "calls_by_source": calls_by_source,
        "misses_by_source": misses_by_source,
        "finite_ok": finite_ok,
        "no_repeat": len(trace) == len(used_actions),
        "trace": trace,
    }


def _independent_reachability_label(
    edges: list[tuple[str, str]],
    x_name: str,
    y_name: str,
    goal: str,
) -> int:
    closure = set(edges)
    nodes = sorted({v for edge in edges for v in edge})
    for node in nodes:
        closure |= {(a, d) for a, b in closure for c, d in closure if b == c == node}
    start, end = (x_name, y_name) if goal == "left" else (y_name, x_name)
    if (start, end) not in closure:
        return j66.j58.OUT_UNPROVEN
    return j66.j58.OUT_CONFLICT if (end, start) in closure else j66.j58.OUT_SUPPORT


def evaluate_seed(
    seed_record: dict[str, Any],
    weights: np.ndarray,
) -> dict[str, Any]:
    seed = int(seed_record["seed"])
    all_q = j52.generate_queries(seed + j66.QUERY_SEED_OFFSET)
    strat_q = j59.select_stratified_queries(all_q)
    q_map = {int(q["query_id"]): q for q in strat_q}

    records = seed_record["records"]
    assert len(records) == EXPECTED_TRIALS_PER_SEED

    hyp_oracle_ok = True
    truth_ok = True
    rk_exact = 0
    rk_cost = 0
    rk_std = 0
    rk_tr = 0
    rk_std_miss = 0
    rk_tr_miss = 0
    rk_finite = True
    rk_no_repeat = True

    gr_exact = 0
    gr_cost = 0
    gr_std = 0
    gr_tr = 0

    ex_cost = 0
    ex_std = 0
    ex_tr = 0
    to_cost = 0
    to_tr = 0

    first_agree_rk = 0
    first_agree_gr = 0
    first_nonterm = 0

    root_classes_seen: dict[int, int] = {}
    compact_traces: list[dict[str, Any]] = []

    for r in records:
        q = q_map[int(r["query_id"])]
        x_name, y_name = j44.parse_surface_question(q["question"])
        orig_clauses = list(q["clauses"])
        orig_edges = [tuple(e) for e in q["gold_edges"]]
        cuts = j61.build_interior_cuts(orig_clauses, x_name, y_name)
        info = cuts["cut_both"]
        vis_gold = [orig_edges[i] for i in info["kept_indices"]]
        removed = list(info["removed_indices"])

        cond = r["cond"]
        std_edges = orig_edges.copy()
        if cond != "intact":
            idx = removed[{"flip_first": 0, "flip_second": 1}[cond]]
            std_edges[idx] = std_edges[idx][::-1]

        vis_rows = [(e, cl) for e, cl in zip(vis_gold, info["clauses"])]
        candidate_keys, completions = j66.j63.enumerate_two_gap_completions(vis_rows)

        goal = r["goal"]
        full_truth = _independent_reachability_label(orig_edges, x_name, y_name, goal)
        if full_truth != int(r["full_out"]):
            truth_ok = False

        hyp_outcomes = [int(o) for o in r["hyp_outcomes"]]
        oracle_outcomes = [
            _independent_reachability_label(vis_gold + [e1, e2], x_name, y_name, goal)
            for e1, e2 in completions
        ]
        if hyp_outcomes != oracle_outcomes:
            hyp_oracle_ok = False

        n_cls = len(set(hyp_outcomes))
        root_classes_seen[n_cls] = root_classes_seen.get(n_cls, 0) + 1

        worlds = j66.build_source_choice_worlds(candidate_keys, completions, hyp_outcomes)

        rk = run_policy_simulation(
            "ranker", candidate_keys, worlds, std_edges, orig_edges,
            trusted_price=EVAL_TRUSTED_PRICE, weights=weights,
        )
        gr = run_policy_simulation(
            "greedy", candidate_keys, worlds, std_edges, orig_edges,
            trusted_price=EVAL_TRUSTED_PRICE,
        )

        if rk["out"] == full_truth:
            rk_exact += 1
        rk_cost += rk["cost"]
        rk_std += rk["calls_by_source"]["standard"]
        rk_tr += rk["calls_by_source"]["trusted"]
        rk_std_miss += rk["misses_by_source"]["standard"]
        rk_tr_miss += rk["misses_by_source"]["trusted"]
        rk_finite = rk_finite and rk["finite_ok"]
        rk_no_repeat = rk_no_repeat and rk["no_repeat"]

        if gr["out"] == full_truth:
            gr_exact += 1
        gr_cost += gr["cost"]
        gr_std += gr["calls_by_source"]["standard"]
        gr_tr += gr["calls_by_source"]["trusted"]

        ex_cost += int(r["pr_cost"])
        ex_std += int(r["pr_std_calls"])
        ex_tr += int(r["pr_tr_calls"])
        to_cost += int(r["to_cost"])
        to_tr += int(r["to_tr_calls"])

        ex_trace = r["pr_trace"]
        if ex_trace:
            first_nonterm += 1
            ex_first = (ex_trace[0]["source"], tuple(ex_trace[0]["key"]))
            if rk["trace"] and (rk["trace"][0]["source"], tuple(rk["trace"][0]["key"])) == ex_first:
                first_agree_rk += 1
            if gr["trace"] and (gr["trace"][0]["source"], tuple(gr["trace"][0]["key"])) == ex_first:
                first_agree_gr += 1

        compact_traces.append(
            {
                "qid": int(r["query_id"]),
                "goal": goal,
                "cond": cond,
                "n_cls": n_cls,
                "rk_cost": rk["cost"],
                "gr_cost": gr["cost"],
                "ex_cost": int(r["pr_cost"]),
                "to_cost": int(r["to_cost"]),
                "rk_ok": rk["out"] == full_truth,
                "rk_t": [f"{t['source'][0]}:{t['key'][0]}-{t['key'][1]}={t['obs'][0]}" for t in rk["trace"]],
            }
        )

    gate = {
        "ranker_exact_216": rk_exact == EXPECTED_TRIALS_PER_SEED,
        "cost_le_105pct_exact": rk_cost <= 1.05 * ex_cost,
        "strictly_cheaper_than_trusted_only": rk_cost < to_cost,
        "strictly_cheaper_than_greedy": rk_cost < gr_cost,
        "both_sources_used": rk_std > 0 and rk_tr > 0,
        "finite": bool(np.all(np.isfinite(weights))) and rk_finite,
        "no_repeated_action": rk_no_repeat,
        "frozen_truth_verified": truth_ok,
        "frozen_hyp_oracle_verified": hyp_oracle_ok,
    }

    return {
        "seed": seed,
        "trials": len(records),
        "root_classes": {str(k): v for k, v in sorted(root_classes_seen.items())},
        "ranker": {
            "exact": rk_exact,
            "cost": rk_cost,
            "mean_cost": round(rk_cost / len(records), 4),
            "std_calls": rk_std,
            "std_misses": rk_std_miss,
            "tr_calls": rk_tr,
            "tr_misses": rk_tr_miss,
            "pct_of_exact": round(100.0 * rk_cost / ex_cost, 2),
        },
        "exact_planner": {
            "cost": ex_cost,
            "mean_cost": round(ex_cost / len(records), 4),
            "std_calls": ex_std,
            "tr_calls": ex_tr,
        },
        "trusted_only": {
            "cost": to_cost,
            "mean_cost": round(to_cost / len(records), 4),
            "tr_calls": to_tr,
        },
        "greedy": {
            "exact": gr_exact,
            "cost": gr_cost,
            "mean_cost": round(gr_cost / len(records), 4),
            "std_calls": gr_std,
            "tr_calls": gr_tr,
        },
        "first_action_agreement": {
            "nonterminal": first_nonterm,
            "ranker_agree": first_agree_rk,
            "ranker_rate": round(first_agree_rk / first_nonterm, 4) if first_nonterm else None,
            "greedy_agree": first_agree_gr,
            "greedy_rate": round(first_agree_gr / first_nonterm, 4) if first_nonterm else None,
        },
        "gate": gate,
        "passed": all(gate.values()),
        "traces": compact_traces,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    tr = payload["training"]
    lines = [
        "# J67: Query Ranker — Learned Source and Pair Choice",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['passed'] else 'FAIL'}**",
        f"- Training: abstract 24-world schema, `{tr['n_binary_vectors']}` nonconstant binary 8-outcome vectors, trusted prices `{tr['trusted_prices']}`, `{tr['n_distinct_subsets_sum']}` nonterminal subset counts summed over training tasks, `{tr['n_examples']}` training rows, `{tr['n_features']}` raw features (intercept + 16 base + 136 upper-triangular quadratic), JAX float32 ridge penalty `{RIDGE_PENALTY}` (unstandardized, incl. bias).",
        f"- Evaluation: J66 seeds 3 and 4, 216 trials/seed at held-out trusted price `{EVAL_TRUSTED_PRICE}` (standard `{STANDARD_PRICE}`), simulated pair responses from regenerated directed edges (perfect atomic reads assumed).",
        f"- Note: potential binary pattern overlap between synthetic 2-class training vectors and held-out 3-class evaluation hypotheses is acknowledged. Root 3-class counts are reported separately below.",
        "",
        "| Seed | Ranker exact | Ranker cost (% exact) | Exact cost | Trusted-only cost | Greedy cost (exact) | Ranker std/tr | 1st-act agree (rk / gr) | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        rk, ex, to, gr = s["ranker"], s["exact_planner"], s["trusted_only"], s["greedy"]
        fa = s["first_action_agreement"]
        lines.append(
            f"| {s['seed']} | {rk['exact']}/{s['trials']} | "
            f"{rk['cost']} ({rk['pct_of_exact']}%) | {ex['cost']} | {to['cost']} | "
            f"{gr['cost']} ({gr['exact']}/{s['trials']}) | "
            f"{rk['std_calls']}/{rk['tr_calls']} | "
            f"{fa['ranker_agree']}/{fa['nonterminal']} ({fa['ranker_rate']}) / "
            f"{fa['greedy_agree']}/{fa['nonterminal']} ({fa['greedy_rate']}) | "
            f"{s['passed']} |"
        )

    lines += [
        "",
        "## Root Outcome Class Split",
        "",
        "| Seed | Root distinct classes |",
        "| --- | --- |",
    ]
    for s in payload["seeds"]:
        lines.append(f"| {s['seed']} | `{s['root_classes']}` |")

    lines += [
        "",
        "## Gate Checks",
        "",
        "| Check | Seed 3 | Seed 4 |",
        "| --- | --- | --- |",
    ]
    if len(payload["seeds"]) >= 2:
        g0, g1 = payload["seeds"][0]["gate"], payload["seeds"][1]["gate"]
        for k in g0:
            lines.append(f"| `{k}` | {g0[k]} | {g1[k]} |")

    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.query_ranker",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_query_ranker.py tests/test_source_choice.py",
        "```",
        "",
        "## Scope and Limitations",
        "",
        "- Independent simulation assumes perfect atomic reads of regenerated directed edges.",
        "- Synthetic training uses only 2-class binary 8-outcome vectors at prices 2 and 8; price 5 is held out.",
        "- Potential binary pattern overlap with 3-class evaluation hypotheses is disclosed.",
        "- No learned stopping, generality, or speedup claim. No weights saved.",
    ]
    for label, run in [("Original", payload), ("Independent rerun", payload.get("rerun"))]:
        if not run:
            continue
        lines += ["", f"## {label} three-class trials", "",
                  "| Seed | Trials | Ranker | Exact | Greedy | Trusted only |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for seed in run["seeds"]:
            rows = [t for t in seed["traces"] if t["n_cls"] == 3]
            costs = [sum(t[k] for t in rows) for k in ("rk_cost", "ex_cost", "gr_cost", "to_cost")]
            lines.append(f"| {seed['seed']} | {len(rows)} | " + " | ".join(map(str, costs)) + " |")
    if "rerun" in payload:
        lines += ["", "## Reproducibility check", "",
                  "The table above the gate checks uses the original fit. On an independent GPU run the ranker cost 1057 and 1050 for seeds 3 and 4. Both fits missed the 105% cost ceiling on both seeds. Only the rerun beat the greedy and trusted-only controls. All answers remained correct under explicit unanimity stopping.",
                  "",
                  "The weight norm changed from 156.61 to 5601.32. A training-only float32 check found a maximum Gram diagonal of 105201408. Adding 0.1 left three diagonal entries unchanged after rounding. This implementation cannot reliably resolve the intended penalty. These results establish numerical instability and leave the underlying feature quality unresolved. The saved JSON includes both fits’ traces under the original fields and `rerun`. The command above generates one fit at a time."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J67 query ranker")
    parser.add_argument("--source-json", type=Path, default=j66.RESULT_JSON)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    # Fit ONCE strictly BEFORE loading any evaluation records.
    t0 = time.perf_counter()
    X_train, y_train, train_stats = build_synthetic_training_set(TRAIN_TRUSTED_PRICES)
    weights = fit_ridge_jax(X_train, y_train, penalty=RIDGE_PENALTY)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    train_stats["fit_elapsed_ms"] = round(fit_ms, 2)
    train_stats["weights_finite"] = bool(np.all(np.isfinite(weights)))
    train_stats["weights_l2_norm"] = round(float(np.linalg.norm(weights)), 4)

    # Now load frozen J66 saved JSON hypotheses for evaluation only.
    source_payload = json.loads(args.source_json.read_text())
    seed_results = [evaluate_seed(sr, weights) for sr in source_payload["seeds"]]

    payload = {
        "experiment": "J67-query-ranker",
        "config": {
            "ridge_penalty": RIDGE_PENALTY,
            "train_trusted_prices": list(TRAIN_TRUSTED_PRICES),
            "eval_trusted_price": EVAL_TRUSTED_PRICE,
            "standard_price": STANDARD_PRICE,
            "n_features": N_FEATURES,
            "base_features": list(NON_INTERCEPT_NAMES),
            "simulation": "independent pair responses from regenerated stored directed edges; perfect atomic reads assumed",
        },
        "training": train_stats,
        "seeds": seed_results,
        "passed": all(s["passed"] for s in seed_results),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.write_text(render_markdown(payload))
    print(f"J67 passed={payload['passed']} json_bytes={args.out_json.stat().st_size}")


if __name__ == "__main__":
    main()
