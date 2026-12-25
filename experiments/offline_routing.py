"""Offline-first routing with anonymous J41 local maps and selective retrieval (J42 / R3+R5).

Freezes the J41 unlabelled EM mixture (k=2, 16 restarts, 30 rounds) once per seed
and evaluates the same fitted maps on 384 paired, shuffled three-step queries:
  - 128 local:   unit(unit(start @ W_{e%2} @ W_a @ W_b) + noise)
  - 128 indexed: unit(unit(start @ E_e @ W_a @ W_b) + noise)
  - 128 absent:  unit(unit(start @ E_absent @ W_a @ W_b) + noise)

Offline mode receives only starts, goals, and anonymous fitted maps (no store
reference). It exhaustively scores all 8 length-three local sequences by cosine
similarity and accepts only a unique winner (tie_atol=1e-12) with angular error
<= 0.10 rad; otherwise it abstains.

Connected mode preserves every accepted offline local pick without issuing any
store lookup. Only on offline abstentions does it issue J40's 4 physical top-1
lookups using solve(W_fwd, I) keys, deduplicate returned opaque maps, cross them
with all 4 suffixes, and rerank with the exact same unique-winner and 0.10 rad
angular veto.

Scoring runs strictly after predictions, with local cluster IDs aligned post-hoc
by demo-label overlap only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.anonymous_suffix import (
    K_CLUSTERS,
    MIN_CLUSTER_SIZE,
    N_EM_ROUNDS,
    N_RESTARTS,
    N_TOTAL_DEMOS,
    align_clusters_by_demo_overlap,
    fit_em_mixture,
    make_initial_assignments,
    make_solve_keys,
    mix_local_demos,
)
from experiments.hidden_suffix import (
    CALLS_PER_QUERY,
    SUFFIXES,
    TIE_ATOL,
    JaxActionStore,
    _unique_winner,
    build_local_operator,
    cosine_sim_jax,
    make_query_combinations,
    select_plan_for_query,
)
from experiments.missing_action import build_external_system
from experiments.reverse_key import (
    ANISO_SCALES,
    DIM,
    DISJOINT_ATOL,
    N_EXT_PER_MAP,
    N_INDEXED,
    N_LOCAL_DEMOS,
    N_QUERIES,
    NOISE_STD,
    PRIMARY_MIN_CORRECT,
    RIDGE,
    _unit_rows_jax,
    _unit_vec_jax,
    check_disjointness_jax,
    draw_paired_data,
)

SEEDS = (62, 63, 64)
QUERY_TYPES: tuple[str, ...] = ("indexed", "local", "absent")
LOCAL_TRIPLETS: tuple[tuple[int, int, int], ...] = tuple(
    (c, a, b) for c in (0, 1) for a in (0, 1) for b in (0, 1)
)
ANGLE_THRESHOLD_RAD = 0.10
ENDPOINT_SEPARATION_ATOL = 1e-5
N_QUERIES_TOTAL = N_QUERIES * len(QUERY_TYPES)  # 384
N_NONLOCAL = N_QUERIES * 2  # 256
RESULTS_DIR = Path("notes/results")
JSON_PATH = RESULTS_DIR / "offline-routing.json"
MD_PATH = RESULTS_DIR / "offline-routing.md"


def _angular_error_rad(cosine_score: float) -> float:
    """Compute angular error in radians from a cosine similarity score."""
    return float(jnp.arccos(jnp.clip(jnp.asarray(cosine_score, dtype=jnp.float64), -1., 1.)))


def generate_paired_routing_queries(
    starts: np.ndarray,
    goal_noise: np.ndarray,
    true_ext_maps: np.ndarray,
    true_absent_map: np.ndarray,
    w_true_pair: tuple[jax.Array, jax.Array],
    combos: list[tuple[int, int, int]],
    seed: int,
) -> dict[str, Any]:
    """Generate 384 paired queries (128 indexed, 128 local, 128 absent) and shuffle.

    Each triplet shares the same start vector and goal noise vector.
    Goal rule: unit(unit(exact three-step endpoint) + noise).
    """
    starts_j = jnp.asarray(starts, dtype=jnp.float64)
    noise_j = jnp.asarray(goal_noise, dtype=jnp.float64)
    ext_j = jnp.asarray(true_ext_maps, dtype=jnp.float64)
    absent_j = jnp.asarray(true_absent_map, dtype=jnp.float64)
    w_local = jnp.stack([w_true_pair[0], w_true_pair[1]], axis=0)

    e_idx = np.asarray([c[0] for c in combos], dtype=np.int64)
    a_idx = np.asarray([c[1] for c in combos], dtype=np.int64)
    b_idx = np.asarray([c[2] for c in combos], dtype=np.int64)
    c_idx = e_idx % 2

    # Indexed: start @ E_e @ W_a @ W_b
    idx_inter1 = jnp.einsum("nd,nde->ne", starts_j, ext_j[e_idx])
    idx_inter2 = jnp.einsum("nd,nde->ne", idx_inter1, w_local[a_idx])
    idx_raw = jnp.einsum("nd,nde->ne", idx_inter2, w_local[b_idx])
    idx_norm = _unit_rows_jax(idx_raw)
    idx_goals = _unit_rows_jax(idx_norm + noise_j)

    # Local: start @ W_{e%2} @ W_a @ W_b
    loc_inter1 = jnp.einsum("nd,nde->ne", starts_j, w_local[c_idx])
    loc_inter2 = jnp.einsum("nd,nde->ne", loc_inter1, w_local[a_idx])
    loc_raw = jnp.einsum("nd,nde->ne", loc_inter2, w_local[b_idx])
    loc_norm = _unit_rows_jax(loc_raw)
    loc_goals = _unit_rows_jax(loc_norm + noise_j)

    # Absent: start @ E_absent @ W_a @ W_b
    abs_inter1 = jnp.einsum("nd,de->ne", starts_j, absent_j)
    abs_inter2 = jnp.einsum("nd,nde->ne", abs_inter1, w_local[a_idx])
    abs_raw = jnp.einsum("nd,nde->ne", abs_inter2, w_local[b_idx])
    abs_norm = _unit_rows_jax(abs_raw)
    abs_goals = _unit_rows_jax(abs_norm + noise_j)

    all_starts = jnp.concatenate([starts_j, starts_j, starts_j], axis=0)
    all_inter1 = jnp.concatenate([idx_inter1, loc_inter1, abs_inter1], axis=0)
    all_inter2 = jnp.concatenate([idx_inter2, loc_inter2, abs_inter2], axis=0)
    all_goals = jnp.concatenate([idx_goals, loc_goals, abs_goals], axis=0)
    all_raw_norm = jnp.concatenate([idx_norm, loc_norm, abs_norm], axis=0)

    truth_unshuffled: list[dict[str, Any]] = []
    for i, (e, a, b) in enumerate(combos):
        truth_unshuffled.append(
            {"triplet": i, "type": "indexed", "first": int(e), "a": int(a), "b": int(b)}
        )
    for i, (e, a, b) in enumerate(combos):
        truth_unshuffled.append(
            {"triplet": i, "type": "local", "first": int(e % 2), "a": int(a), "b": int(b)}
        )
    for i, (_e, a, b) in enumerate(combos):
        truth_unshuffled.append(
            {"triplet": i, "type": "absent", "first": -1, "a": int(a), "b": int(b)}
        )

    perm = np.random.default_rng(seed + 11000).permutation(len(truth_unshuffled))
    perm_j = jnp.asarray(perm, dtype=jnp.int64)

    return {
        "starts": np.asarray(all_starts[perm_j], dtype=np.float64),
        "inter1": np.asarray(all_inter1[perm_j], dtype=np.float64),
        "inter2": np.asarray(all_inter2[perm_j], dtype=np.float64),
        "goals": np.asarray(all_goals[perm_j], dtype=np.float64),
        "raw_norm": np.asarray(all_raw_norm[perm_j], dtype=np.float64),
        "truth": [truth_unshuffled[int(i)] for i in perm],
        "perm": [int(i) for i in perm],
        "indexed_raw_norm": np.asarray(idx_norm, dtype=np.float64),
        "absent_raw_norm": np.asarray(abs_norm, dtype=np.float64),
    }


def check_endpoint_separation_jax(
    starts: np.ndarray,
    true_ext_maps: np.ndarray,
    w_true_pair: tuple[jax.Array, jax.Array],
    indexed_raw_norm: np.ndarray,
    absent_raw_norm: np.ndarray,
    atol: float = ENDPOINT_SEPARATION_ATOL,
) -> dict[str, int]:
    """Check no alternative noiseless normalized endpoint lies within Euclidean atol.

    Checks:
      - absent_vs_local_hits: each absent endpoint vs all 8 local plans
      - absent_vs_indexed_hits: each absent endpoint vs all 128 indexed plans
      - indexed_vs_local_hits: each indexed endpoint vs all 8 local plans
    """
    starts_j = jnp.asarray(starts, dtype=jnp.float64)
    ext_j = jnp.asarray(true_ext_maps, dtype=jnp.float64)
    w_local = jnp.stack([w_true_pair[0], w_true_pair[1]], axis=0)
    idx_norm_j = jnp.asarray(indexed_raw_norm, dtype=jnp.float64)
    abs_norm_j = jnp.asarray(absent_raw_norm, dtype=jnp.float64)

    # All 8 local 3-step operators: W_c @ W_a @ W_b
    local_ops = jnp.stack(
        [w_local[c] @ w_local[a] @ w_local[b] for c, a, b in LOCAL_TRIPLETS],
        axis=0,
    )  # (8, D, D)
    local_eps = _unit_rows_jax(
        jnp.einsum("nd,kde->nke", starts_j, local_ops).reshape(-1, DIM)
    ).reshape(starts_j.shape[0], len(LOCAL_TRIPLETS), DIM)  # (N, 8, D)

    # All 128 indexed 3-step operators: E_e @ W_a @ W_b
    idx_ops = jnp.stack(
        [
            ext_j[e] @ w_local[a] @ w_local[b]
            for e in range(ext_j.shape[0])
            for a in (0, 1)
            for b in (0, 1)
        ],
        axis=0,
    )  # (128, D, D)
    idx_eps = _unit_rows_jax(
        jnp.einsum("nd,kde->nke", starts_j, idx_ops).reshape(-1, DIM)
    ).reshape(starts_j.shape[0], idx_ops.shape[0], DIM)  # (N, 128, D)

    abs_vs_local = jnp.linalg.norm(abs_norm_j[:, None, :] - local_eps, axis=-1)
    abs_vs_idx = jnp.linalg.norm(abs_norm_j[:, None, :] - idx_eps, axis=-1)
    idx_vs_local = jnp.linalg.norm(idx_norm_j[:, None, :] - local_eps, axis=-1)

    return {
        "absent_vs_local_hits": int(jnp.sum(abs_vs_local <= atol)),
        "absent_vs_indexed_hits": int(jnp.sum(abs_vs_idx <= atol)),
        "indexed_vs_local_hits": int(jnp.sum(idx_vs_local <= atol)),
    }


def select_local_plan_with_veto(
    start: np.ndarray,
    goal: np.ndarray,
    w_fwd_pair: tuple[np.ndarray, np.ndarray],
    tie_atol: float = TIE_ATOL,
    angle_threshold: float = ANGLE_THRESHOLD_RAD,
) -> dict[str, Any]:
    """Exhaustively score all 8 length-three local sequences with tie and angle veto."""
    s_j = jnp.asarray(start, dtype=jnp.float64)
    g_j = _unit_vec_jax(jnp.asarray(goal, dtype=jnp.float64))
    w_fwd = (
        jnp.asarray(w_fwd_pair[0], dtype=jnp.float64),
        jnp.asarray(w_fwd_pair[1], dtype=jnp.float64),
    )

    scores: list[jax.Array] = []
    for c, a, b in LOCAL_TRIPLETS:
        pred = s_j @ w_fwd[c] @ w_fwd[a] @ w_fwd[b]
        scores.append(cosine_sim_jax(pred, g_j))

    scores_j = jnp.stack(scores)
    max_cos = float(jnp.max(scores_j))
    idx = int(_unique_winner(scores_j, tie_atol))
    if idx < 0:
        return {
            "accepted": False,
            "reason": "tie",
            "pick": None,
            "best_cosine": max_cos,
            "angle_rad": _angular_error_rad(max_cos),
        }

    angle_rad = _angular_error_rad(max_cos)
    if not bool(jnp.less_equal(angle_rad, angle_threshold)):
        return {
            "accepted": False,
            "reason": "angle_veto",
            "pick": None,
            "best_cosine": max_cos,
            "angle_rad": angle_rad,
        }

    c, a, b = LOCAL_TRIPLETS[idx]
    return {
        "accepted": True,
        "reason": "accepted",
        "pick": [int(c), int(a), int(b)],
        "best_cosine": max_cos,
        "angle_rad": angle_rad,
    }


def select_retrieved_plan_with_veto(
    start: np.ndarray,
    goal: np.ndarray,
    returned_entries: dict[str, np.ndarray],
    w_fwd_pair: tuple[np.ndarray, np.ndarray],
    tie_atol: float = TIE_ATOL,
    angle_threshold: float = ANGLE_THRESHOLD_RAD,
) -> dict[str, Any]:
    """Rerank deduplicated opaque maps x 4 suffixes with identical tie and angle veto."""
    if not returned_entries:
        return {
            "accepted": False,
            "reason": "no_candidates",
            "pick": None,
            "best_cosine": None,
            "angle_rad": None,
            "n_candidates": 0,
        }

    s_j = jnp.asarray(start, dtype=jnp.float64)
    g_j = _unit_vec_jax(jnp.asarray(goal, dtype=jnp.float64))
    w_fwd = (
        jnp.asarray(w_fwd_pair[0], dtype=jnp.float64),
        jnp.asarray(w_fwd_pair[1], dtype=jnp.float64),
    )

    plans: list[tuple[str, int, int]] = []
    scores: list[jax.Array] = []
    for oid, w_e in returned_entries.items():
        w_e_j = jnp.asarray(w_e, dtype=jnp.float64)
        after_e = s_j @ w_e_j
        for a, b in SUFFIXES:
            pred = after_e @ w_fwd[a] @ w_fwd[b]
            scores.append(cosine_sim_jax(pred, g_j))
            plans.append((oid, a, b))

    scores_j = jnp.stack(scores)
    max_cos = float(jnp.max(scores_j))
    angle_rad = _angular_error_rad(max_cos)
    idx = int(_unique_winner(scores_j, tie_atol))
    if idx < 0:
        return {
            "accepted": False,
            "reason": "tie",
            "pick": None,
            "best_cosine": max_cos,
            "angle_rad": angle_rad,
            "n_candidates": len(plans),
        }

    if not bool(jnp.less_equal(angle_rad, angle_threshold)):
        return {
            "accepted": False,
            "reason": "angle_veto",
            "pick": None,
            "best_cosine": max_cos,
            "angle_rad": angle_rad,
            "n_candidates": len(plans),
        }

    oid, a, b = plans[idx]
    return {
        "accepted": True,
        "reason": "accepted",
        "pick": [str(oid), int(a), int(b)],
        "best_cosine": max_cos,
        "angle_rad": angle_rad,
        "n_candidates": len(plans),
    }


def run_offline_policy(
    starts: np.ndarray,
    goals: np.ndarray,
    w_fwd_pair: tuple[np.ndarray, np.ndarray],
    tie_atol: float = TIE_ATOL,
    angle_threshold: float = ANGLE_THRESHOLD_RAD,
) -> dict[str, Any]:
    """Run offline-only routing: receives NO store reference."""
    decisions: list[dict[str, Any]] = []
    for i in range(starts.shape[0]):
        dec = select_local_plan_with_veto(
            starts[i],
            goals[i],
            w_fwd_pair,
            tie_atol=tie_atol,
            angle_threshold=angle_threshold,
        )
        decisions.append(dec)
    return {
        "lookup_calls": 0,
        "decisions": decisions,
    }


def run_connected_policy(
    store: JaxActionStore,
    starts: np.ndarray,
    goals: np.ndarray,
    w_fwd_pair: tuple[np.ndarray, np.ndarray],
    key_pair: tuple[np.ndarray, np.ndarray],
    offline_decisions: list[dict[str, Any]],
    tie_atol: float = TIE_ATOL,
    angle_threshold: float = ANGLE_THRESHOLD_RAD,
) -> dict[str, Any]:
    """Preserve accepted offline local picks; call store only on abstentions."""
    store.reset_counter()
    key_j = (
        jnp.asarray(key_pair[0], dtype=jnp.float64),
        jnp.asarray(key_pair[1], dtype=jnp.float64),
    )

    decisions: list[dict[str, Any]] = []
    for i in range(starts.shape[0]):
        off = offline_decisions[i]
        if off["accepted"]:
            c, a, b = off["pick"]
            decisions.append(
                {
                    "route": "local_preserved",
                    "accepted": True,
                    "reason": "local_preserved",
                    "pick": ["local", int(c), int(a), int(b)],
                    "best_cosine": off["best_cosine"],
                    "angle_rad": off["angle_rad"],
                    "calls": 0,
                    "returned_ids": [],
                }
            )
            continue

        # Offline abstained: issue J40 physical 4-call fallback.
        s_i = starts[i]
        g_i = jnp.asarray(goals[i], dtype=jnp.float64)
        returned_ids: list[str | None] = []
        unique_entries: dict[str, np.ndarray] = {}
        calls_before = int(store.lookup_calls)

        for a, b in SUFFIXES:
            desired_out = _unit_vec_jax(g_i @ key_j[b] @ key_j[a])
            hit = store.lookup(s_i, np.asarray(desired_out))
            if hit is None:
                returned_ids.append(None)
            else:
                oid, w_e = hit
                returned_ids.append(oid)
                if oid not in unique_entries:
                    unique_entries[oid] = w_e

        calls_used = int(store.lookup_calls) - calls_before
        dec = select_retrieved_plan_with_veto(
            s_i,
            goals[i],
            unique_entries,
            w_fwd_pair,
            tie_atol=tie_atol,
            angle_threshold=angle_threshold,
        )
        route = "retrieved_accept" if dec["accepted"] else "retrieved_abstain"
        decisions.append(
            {
                "route": route,
                "accepted": dec["accepted"],
                "reason": dec["reason"],
                "pick": dec["pick"],
                "best_cosine": dec["best_cosine"],
                "angle_rad": dec["angle_rad"],
                "calls": calls_used,
                "returned_ids": returned_ids,
            }
        )

    return {
        "lookup_calls": int(store.lookup_calls),
        "decisions": decisions,
    }


def score_routing(
    truth: list[dict[str, Any]],
    offline_out: dict[str, Any],
    connected_out: dict[str, Any],
    opaque_to_true: dict[str, int],
    cluster_map: list[int],
) -> dict[str, Any]:
    """Score offline and connected modes strictly after predictions."""
    off_local_exact = 0
    off_local_wrong = 0
    off_local_abstain = 0
    off_indexed_refused = 0
    off_indexed_wrong = 0
    off_absent_refused = 0
    off_absent_wrong = 0

    conn_local_exact = 0
    conn_local_wrong = 0
    conn_local_abstain = 0
    conn_indexed_exact = 0
    conn_indexed_wrong = 0
    conn_indexed_abstain = 0
    conn_absent_refused = 0
    conn_absent_wrong = 0

    local_acceptances_preserved = True
    fallback_calls_ok = True
    per_query: list[dict[str, Any]] = []

    for i, (t, off_d, conn_d) in enumerate(
        zip(truth, offline_out["decisions"], connected_out["decisions"], strict=True)
    ):
        qtype = t["type"]
        t_first = t["first"]
        t_a = t["a"]
        t_b = t["b"]

        # Check preservation and call accounting.
        if off_d["accepted"]:
            expected_pick = ["local", off_d["pick"][0], off_d["pick"][1], off_d["pick"][2]]
            if conn_d["route"] != "local_preserved" or conn_d["pick"] != expected_pick:
                local_acceptances_preserved = False
            if conn_d["calls"] != 0:
                fallback_calls_ok = False
        else:
            if conn_d["calls"] != CALLS_PER_QUERY:
                fallback_calls_ok = False

        # Score offline.
        off_correct = False
        if off_d["accepted"]:
            p_c = cluster_map[int(off_d["pick"][0])]
            p_a = cluster_map[int(off_d["pick"][1])]
            p_b = cluster_map[int(off_d["pick"][2])]
            if qtype == "local":
                if (p_c == t_first) and (p_a == t_a) and (p_b == t_b):
                    off_local_exact += 1
                    off_correct = True
                else:
                    off_local_wrong += 1
            elif qtype == "indexed":
                off_indexed_wrong += 1
            else:
                off_absent_wrong += 1
        else:
            if qtype == "local":
                off_local_abstain += 1
            elif qtype == "indexed":
                off_indexed_refused += 1
            else:
                off_absent_refused += 1

        # Score connected.
        conn_correct = False
        if conn_d["accepted"]:
            p_kind = conn_d["pick"][0]
            if p_kind == "local":
                p_c = cluster_map[int(conn_d["pick"][1])]
                p_a = cluster_map[int(conn_d["pick"][2])]
                p_b = cluster_map[int(conn_d["pick"][3])]
                if qtype == "local":
                    if (p_c == t_first) and (p_a == t_a) and (p_b == t_b):
                        conn_local_exact += 1
                        conn_correct = True
                    else:
                        conn_local_wrong += 1
                elif qtype == "indexed":
                    conn_indexed_wrong += 1
                else:
                    conn_absent_wrong += 1
            else:
                p_e = opaque_to_true[str(p_kind)]
                p_a = cluster_map[int(conn_d["pick"][1])]
                p_b = cluster_map[int(conn_d["pick"][2])]
                if qtype == "indexed":
                    if (p_e == t_first) and (p_a == t_a) and (p_b == t_b):
                        conn_indexed_exact += 1
                        conn_correct = True
                    else:
                        conn_indexed_wrong += 1
                elif qtype == "local":
                    conn_local_wrong += 1
                else:
                    conn_absent_wrong += 1
        else:
            if qtype == "local":
                conn_local_abstain += 1
            elif qtype == "indexed":
                conn_indexed_abstain += 1
            else:
                conn_absent_refused += 1

        per_query.append(
            {
                "idx": i,
                "triplet": t["triplet"],
                "type": qtype,
                "truth": [t_first, t_a, t_b],
                "offline": {
                    "accepted": off_d["accepted"],
                    "reason": off_d["reason"],
                    "pick": off_d["pick"],
                    "angle_rad": off_d["angle_rad"],
                    "correct": off_correct,
                },
                "connected": {
                    "route": conn_d["route"],
                    "accepted": conn_d["accepted"],
                    "reason": conn_d["reason"],
                    "pick": conn_d["pick"],
                    "angle_rad": conn_d["angle_rad"],
                    "calls": conn_d["calls"],
                    "returned_ids": conn_d["returned_ids"],
                    "correct": conn_correct,
                },
            }
        )

    offline_accepted_wrong = off_local_wrong + off_indexed_wrong + off_absent_wrong
    connected_accepted_wrong = conn_local_wrong + conn_indexed_wrong + conn_absent_wrong
    offline_nonlocal_refused = off_indexed_refused + off_absent_refused

    return {
        "metrics": {
            "offline_local_exact": off_local_exact,
            "offline_local_wrong": off_local_wrong,
            "offline_local_abstain": off_local_abstain,
            "offline_indexed_refused": off_indexed_refused,
            "offline_indexed_wrong": off_indexed_wrong,
            "offline_absent_refused": off_absent_refused,
            "offline_absent_wrong": off_absent_wrong,
            "offline_nonlocal_refused": offline_nonlocal_refused,
            "offline_accepted_wrong": offline_accepted_wrong,
            "offline_lookup_calls": offline_out["lookup_calls"],
            "connected_local_exact": conn_local_exact,
            "connected_local_wrong": conn_local_wrong,
            "connected_local_abstain": conn_local_abstain,
            "connected_indexed_exact": conn_indexed_exact,
            "connected_indexed_wrong": conn_indexed_wrong,
            "connected_indexed_abstain": conn_indexed_abstain,
            "connected_absent_refused": conn_absent_refused,
            "connected_absent_wrong": conn_absent_wrong,
            "connected_accepted_wrong": connected_accepted_wrong,
            "connected_lookup_calls": connected_out["lookup_calls"],
            "local_acceptances_preserved": local_acceptances_preserved,
            "fallback_calls_ok": fallback_calls_ok,
        },
        "per_query": per_query,
    }


def evaluate_seed_verdict(
    metrics: dict[str, Any],
    disjoint_checks: dict[str, int],
    separation_checks: dict[str, int],
    all_invalid: bool,
) -> dict[str, bool]:
    checks = {
        "not_all_invalid": not all_invalid,
        "offline_local_exact_ge_120": metrics["offline_local_exact"] >= PRIMARY_MIN_CORRECT,
        "offline_nonlocal_refused_256": metrics["offline_nonlocal_refused"] == N_NONLOCAL,
        "connected_indexed_exact_ge_120": metrics["connected_indexed_exact"] >= PRIMARY_MIN_CORRECT,
        "connected_absent_refused_128": metrics["connected_absent_refused"] == N_QUERIES,
        "offline_accepted_wrong_0": metrics["offline_accepted_wrong"] == 0,
        "connected_accepted_wrong_0": metrics["connected_accepted_wrong"] == 0,
        "offline_lookup_calls_0": metrics["offline_lookup_calls"] == 0,
        "fallback_calls_4_each": metrics["fallback_calls_ok"],
        "local_acceptances_preserved": metrics["local_acceptances_preserved"],
        "no_demo_collisions": all(v == 0 for v in disjoint_checks.values()),
        "endpoint_separation_clean": all(v == 0 for v in separation_checks.values()),
    }
    checks["pass"] = all(checks.values())
    return checks


def check_query_nodes(demo_nodes, queries):
    """Count collisions at each step separately for the reported gate."""
    inter1_check = check_disjointness_jax(
        demo_nodes, queries["starts"], queries["inter1"], queries["goals"]
    )
    inter2_check = check_disjointness_jax(
        demo_nodes, queries["starts"], queries["inter2"], queries["goals"]
    )
    return {
        "start_hits": inter1_check["start_hits"],
        "inter1_hits": inter1_check["intermediate_hits"],
        "inter2_hits": inter2_check["intermediate_hits"],
        "goal_hits": inter1_check["goal_hits"],
    }


def run_seed(seed: int) -> dict[str, Any]:
    true_ext, true_absent, store, opaque_to_true, ext_x, ext_y = build_external_system(
        seed,
        dim=DIM,
        n_indexed=N_INDEXED,
        n_per_map=N_EXT_PER_MAP,
        noise_std=NOISE_STD,
        ridge=RIDGE,
    )
    store = JaxActionStore.from_store(store)
    paired_0 = draw_paired_data(seed)
    paired_1 = draw_paired_data(seed + 100)

    loc_0 = build_local_operator(paired_0, ANISO_SCALES)
    loc_1 = build_local_operator(paired_1, ANISO_SCALES)

    starts = paired_0["starts"]
    goal_noise = paired_0["goal_noise"]
    combos = make_query_combinations(seed)

    queries = generate_paired_routing_queries(
        starts=starts,
        goal_noise=goal_noise,
        true_ext_maps=true_ext,
        true_absent_map=true_absent,
        w_true_pair=(loc_0["w_true"], loc_1["w_true"]),
        combos=combos,
        seed=seed,
    )

    demo_nodes = np.concatenate(
        [
            ext_x,
            ext_y,
            paired_0["x_local"],
            loc_0["y_local"],
            paired_1["x_local"],
            loc_1["y_local"],
        ],
        axis=0,
    )
    disjoint_checks = check_query_nodes(demo_nodes, queries)
    separation_checks = check_endpoint_separation_jax(
        starts=starts,
        true_ext_maps=true_ext,
        w_true_pair=(loc_0["w_true"], loc_1["w_true"]),
        indexed_raw_norm=queries["indexed_raw_norm"],
        absent_raw_norm=queries["absent_raw_norm"],
        atol=ENDPOINT_SEPARATION_ATOL,
    )

    # Exact J41 unlabelled primary fit once per seed.
    x_mixed, y_mixed, mixed_true_labels, _mix_perm = mix_local_demos(
        paired_0["x_local"],
        loc_0["y_local"],
        paired_1["x_local"],
        loc_1["y_local"],
        seed=seed,
    )
    init_assignments = make_initial_assignments(seed, n_restarts=N_RESTARTS)
    em_result = fit_em_mixture(
        x_mixed,
        y_mixed,
        init_assignments,
        ridge=RIDGE,
        n_rounds=N_EM_ROUNDS,
        min_cluster_size=MIN_CLUSTER_SIZE,
    )
    if em_result["all_invalid"]:
        raise RuntimeError(f"All {N_RESTARTS} EM restarts were degenerate for seed={seed}")

    w_fwd_pair = em_result["w_fwd_pair"]
    key_pair = make_solve_keys(w_fwd_pair)

    # Offline policy: NO store reference passed.
    offline_out = run_offline_policy(
        queries["starts"],
        queries["goals"],
        w_fwd_pair,
        tie_atol=TIE_ATOL,
        angle_threshold=ANGLE_THRESHOLD_RAD,
    )

    # Connected policy: preserves accepted local picks, calls store only on abstentions.
    connected_out = run_connected_policy(
        store,
        queries["starts"],
        queries["goals"],
        w_fwd_pair,
        key_pair,
        offline_out["decisions"],
        tie_atol=TIE_ATOL,
        angle_threshold=ANGLE_THRESHOLD_RAD,
    )

    # Post-hoc alignment by demo overlap only.
    cluster_map, demo_aligned = align_clusters_by_demo_overlap(
        em_result["labels"], mixed_true_labels
    )
    scored = score_routing(
        queries["truth"],
        offline_out,
        connected_out,
        opaque_to_true,
        cluster_map,
    )
    metrics = scored["metrics"]
    verdict = evaluate_seed_verdict(
        metrics, disjoint_checks, separation_checks, all_invalid=False
    )

    return {
        "seed": seed,
        "em": {
            "selected_restart": em_result["selected_restart"],
            "valid_restarts": em_result["valid_restarts"],
            "selected_residual": em_result["selected_residual"],
            "demo_aligned": demo_aligned,
            "demo_total": N_TOTAL_DEMOS,
            "cluster_alignment": cluster_map,
        },
        "opaque_to_true": opaque_to_true,
        "metrics": metrics,
        "checks": {
            **disjoint_checks,
            **separation_checks,
        },
        "verdict": verdict,
        "queries": scored["per_query"],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# J42 Offline-First Routing with Anonymous Local Maps",
        "",
        "R3/R5 test evaluating whether the same frozen J41 anonymous local maps can solve new three-step local plans offline, abstain when missing an action, and selectively recover indexed plans with physical retrieval.",
        "",
        "## Config",
        "",
        f"- Seeds: `{list(report['config']['seeds'])}`",
        f"- Dim: `{report['config']['dim']}`, indexed external maps: `{report['config']['n_indexed']}`, demos/map: `{report['config']['n_ext_per_map']}`",
        f"- Local demos: `{report['config']['n_local_demos']}` per action (`{report['config']['n_total_demos']}` mixed), EM: `k={report['config']['k_clusters']}`, `{report['config']['n_restarts']}` restarts, `{report['config']['n_em_rounds']}` rounds",
        f"- Queries/seed: `{report['config']['n_queries_total']}` (`128` local, `128` indexed, `128` absent), paired triplets sharing `starts` and `goal_noise`, shuffled via `default_rng(seed + 11000)`",
        f"- Noise std: `{report['config']['noise_std']}`, ridge: `{report['config']['ridge']}`",
        f"- Tie tolerance: `{report['config']['tie_atol']}` cosine; angular veto: `<= {report['config']['angle_threshold_rad']}` rad (~3x endpoint noise norm)",
        f"- Endpoint separation tolerance: Euclidean `{report['config']['endpoint_separation_atol']}`",
        "- Goal rule: `unit(unit(exact three-step endpoint) + noise)` using J40/J41 `W_0, W_1`, `E_e`, and withheld `E_absent` from `build_external_system`.",
        "- Offline mode: receives only starts, goals, and anonymous fitted maps (no store reference). Exhaustively ranks 8 local sequences `(c, a, b)` by cosine.",
        "- Connected mode: preserves every accepted offline local pick (0 calls); only on abstentions issues J40's 4 physical top-1 lookups with `solve(W_fwd, I)` keys, deduplicates opaque actions, crosses with 4 suffixes, and reranks with the same unique-winner and `0.10` rad veto.",
        "- Alignment: post-hoc max demo-label overlap (identity on tie); never uses query labels.",
        "- Pass gate per seed: offline local `>= 120/128`, offline nonlocal refused `256/256`, connected indexed `>= 120/128`, connected absent refused `128/128`, 0 accepted wrong either mode, 0 offline calls, 4 calls per fallback (0 otherwise), local acceptances preserved, 0 demo/separation hits.",
        f"- Overall verdict: **{'PASS' if report['aggregate']['all_seeds_pass'] else 'FAIL'}** ({report['aggregate']['seeds_passed']}/{len(report['seeds'])} seeds)",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Demo Aligned | Off Local | Off Nonlocal Ref | Off Wrong | Conn Indexed | Conn Absent Ref | Conn Wrong | Off/Conn Calls | Coll/Sep | Verdict |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for s in report["seeds"]:
        m = s["metrics"]
        em = s["em"]
        coll_sep = sum(s["checks"].values())
        v = "PASS" if s["verdict"]["pass"] else "FAIL"
        lines.append(
            f"| {s['seed']} | {em['demo_aligned']}/192 | {m['offline_local_exact']}/128 | "
            f"{m['offline_nonlocal_refused']}/256 | {m['offline_accepted_wrong']} | "
            f"{m['connected_indexed_exact']}/128 | {m['connected_absent_refused']}/128 | "
            f"{m['connected_accepted_wrong']} | {m['offline_lookup_calls']}/{m['connected_lookup_calls']} | "
            f"{coll_sep} | **{v}** |"
        )

    lines.extend([
        "",
        "## Aggregate",
        "",
        f"- Offline local exact: `{report['aggregate']['offline_local_exact']}`",
        f"- Offline nonlocal refused: `{report['aggregate']['offline_nonlocal_refused']}`",
        f"- Offline accepted wrong: `{report['aggregate']['offline_accepted_wrong']}`",
        f"- Connected indexed exact: `{report['aggregate']['connected_indexed_exact']}`",
        f"- Connected absent refused: `{report['aggregate']['connected_absent_refused']}`",
        f"- Connected accepted wrong: `{report['aggregate']['connected_accepted_wrong']}`",
        f"- Connected lookup calls: `{report['aggregate']['connected_lookup_calls']}`",
        "",
        "## Reproduction",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.offline_routing",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_offline_routing.py",
        "```",
        "",
        "## Costs & Limitations",
        "",
        "- Cost: 16 restarts × 30 EM rounds (JAX x64 on 192×12) + 8-way local scoring per query + 4 physical linear-scan lookups (32 maps each) per offline abstention.",
        "- Synthetic known `k=2` and fixed length-3 local / length-2 suffix grammar.",
        "- Linear scan over opaque store (no approximate index).",
        "- Unnormalized local demo outputs expose operator scale during fitting.",
        "- Far absence only (`build_external_system` independent withheld map); no near-absence robustness claim.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    seed_reports = [run_seed(seed) for seed in SEEDS]

    aggregate = {
        "seeds_passed": sum(1 for s in seed_reports if s["verdict"]["pass"]),
        "all_seeds_pass": all(s["verdict"]["pass"] for s in seed_reports),
        "offline_local_exact": [s["metrics"]["offline_local_exact"] for s in seed_reports],
        "offline_nonlocal_refused": [s["metrics"]["offline_nonlocal_refused"] for s in seed_reports],
        "offline_accepted_wrong": [s["metrics"]["offline_accepted_wrong"] for s in seed_reports],
        "connected_indexed_exact": [s["metrics"]["connected_indexed_exact"] for s in seed_reports],
        "connected_absent_refused": [s["metrics"]["connected_absent_refused"] for s in seed_reports],
        "connected_accepted_wrong": [s["metrics"]["connected_accepted_wrong"] for s in seed_reports],
        "connected_lookup_calls": [s["metrics"]["connected_lookup_calls"] for s in seed_reports],
    }

    report = {
        "experiment": "J42-offline-routing",
        "config": {
            "seeds": list(SEEDS),
            "dim": DIM,
            "n_indexed": N_INDEXED,
            "n_ext_per_map": N_EXT_PER_MAP,
            "n_local_demos": N_LOCAL_DEMOS,
            "n_total_demos": N_TOTAL_DEMOS,
            "n_queries_per_type": N_QUERIES,
            "n_queries_total": N_QUERIES_TOTAL,
            "noise_std": NOISE_STD,
            "ridge": RIDGE,
            "disjoint_atol": DISJOINT_ATOL,
            "tie_atol": TIE_ATOL,
            "angle_threshold_rad": ANGLE_THRESHOLD_RAD,
            "endpoint_separation_atol": ENDPOINT_SEPARATION_ATOL,
            "k_clusters": K_CLUSTERS,
            "n_restarts": N_RESTARTS,
            "n_em_rounds": N_EM_ROUNDS,
            "min_cluster_size": MIN_CLUSTER_SIZE,
            "primary_min_correct": PRIMARY_MIN_CORRECT,
            "aniso_scales": list(ANISO_SCALES),
            "y_normalized_during_fit": False,
        },
        "aggregate": aggregate,
        "seeds": seed_reports,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    MD_PATH.write_text(render_markdown(report), encoding="utf-8")

    for s in seed_reports:
        m = s["metrics"]
        print(
            f"seed={s['seed']} aligned={s['em']['demo_aligned']}/192 "
            f"off_loc={m['offline_local_exact']}/128 "
            f"off_nonloc_ref={m['offline_nonlocal_refused']}/256 "
            f"off_wrong={m['offline_accepted_wrong']} "
            f"conn_idx={m['connected_indexed_exact']}/128 "
            f"conn_abs_ref={m['connected_absent_refused']}/128 "
            f"conn_wrong={m['connected_accepted_wrong']} "
            f"calls={m['offline_lookup_calls']}/{m['connected_lookup_calls']} "
            f"coll_sep={sum(s['checks'].values())} "
            f"pass={s['verdict']['pass']}"
        )
    print(f"Wrote {JSON_PATH} and {MD_PATH}")


if __name__ == "__main__":
    main()
