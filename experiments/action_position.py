"""Action position: can a retrieved action belong anywhere? (J34)

Rung 5 diagnostic: J33 assumes a missing operation is always the middle of
three. Without knowing its position, can the planner identify it and
reconstruct a plan with the SAME four store calls?

Uses the unchanged J21 local fit, J32 LOO angular residual cutoffs, and J33
`ActionStore.lookup` and `build_external_system`.

Arms on identical shuffled queries (448 per seed):
  - primary (4 calls): issue J33's 4 middle-template queries (one per local
    pair (a, b)), deduplicate returned opaque IDs per query, then rerank ALL
    placements (first, middle, last) of each unique returned map across ALL 4
    ordered local pairs.
  - fixed_middle (descriptive, derived from the 4 primary returns): J33 middle-
    only reranking of `(a, oid, b)` for each pair's own return.
  - full_12 (control, 12 calls): one placement-aware query per
    `(position, a, b)` with reversed transposed suffix for endpoints,
    deduplicate returned opaque IDs per query, then same all-placement rerank.

Limitations (disclosed): tiny fixed length-3 grammar, 8-entry linear-scan
store with opaque IDs, known k=2 local clusters, orthogonality prior (W.T
inverse), and heuristic J32 LOO cutoff sqrt(L) * q95_higher.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.hidden_maps import (
    best_label_permutation,
    fit_ridge_maps,
    generate_dataset,
    spectral_partition,
    unit_rows,
)
from experiments.horizon import (
    ABSTAIN,
    DISJOINT_ATOL,
    MAX_LENGTH,
    NOISE_STD,
    RIDGE,
    SIGMA,
    TIE,
    TIE_ATOL,
    _angular_residuals_jax,
    compute_cutoffs,
    compute_loo_residuals,
    enumerate_plans,
    plan_horizon,
    plan_to_str,
    remap_plan_str,
)
from experiments.missing_action import (
    ALTERNATIVE_ATOL,
    LOCAL_PAIRS,
    N_EXT_INDEXED,
    N_EXT_PER_MAP,
    STORE_TIE_ATOL,
    ActionStore,
    build_external_system,
    check_disjointness,
)

SEEDS = (38, 39, 40)
POSITIONS: tuple[str, ...] = ("first", "middle", "last")
EXT_PER_POSITION = 64
ABS_PER_POSITION = 64
LOCAL_L3_COUNT = 64


def _unit_vec(v: jnp.ndarray) -> jnp.ndarray:
    return v / jnp.maximum(jnp.linalg.norm(v), 1e-30)


@jax.jit
def _placement_lookup_key(
    s: jnp.ndarray,
    g: jnp.ndarray,
    w_a: jnp.ndarray,
    w_b: jnp.ndarray,
    pos_idx: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute (desired_in, desired_out) for a given placement index.

    pos_idx: 0 = first (r, a, b), 1 = middle (a, r, b), 2 = last (a, b, r).
    For first, suffix is (a, b) so reverse-order transposed inverse is g @ W_b.T @ W_a.T.
    For last, prefix is (a, b) so forward rollout is s @ W_a @ W_b.
    """
    x_first, y_first = s, g @ w_b.T @ w_a.T
    x_mid, y_mid = s @ w_a, g @ w_b.T
    x_last, y_last = s @ w_a @ w_b, g
    x = jax.lax.switch(pos_idx, (lambda: x_first, lambda: x_mid, lambda: x_last))
    y = jax.lax.switch(pos_idx, (lambda: y_first, lambda: y_mid, lambda: y_last))
    return _unit_vec(x), _unit_vec(y)


def placement_lookup_key(
    s: np.ndarray,
    g: np.ndarray,
    w_a: np.ndarray,
    w_b: np.ndarray,
    position: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper returning numpy unit vectors for a named placement."""
    pos_idx = POSITIONS.index(position)
    x, y = _placement_lookup_key(
        jnp.asarray(s, dtype=jnp.float64),
        jnp.asarray(g, dtype=jnp.float64),
        jnp.asarray(w_a, dtype=jnp.float64),
        jnp.asarray(w_b, dtype=jnp.float64),
        pos_idx,
    )
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


@jax.jit
def _rollout_all_placements(
    s: jnp.ndarray,
    g: jnp.ndarray,
    local_maps: jnp.ndarray,
    w_r_batch: jnp.ndarray,
) -> jnp.ndarray:
    """Compute angular residuals for all (map, position, a, b) plans in JAX.

    Returns shape (M, 3, 4) where axis 1 is (first, middle, last) and axis 2
    matches LOCAL_PAIRS = ((0,0), (0,1), (1,0), (1,1)).
    """
    pair_a = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    pair_b = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
    w_a = local_maps[pair_a]  # (4, d, d)
    w_b = local_maps[pair_b]  # (4, d, d)

    def _for_one_map(w_r: jnp.ndarray) -> jnp.ndarray:
        p_first = jnp.einsum("d,de,pef,pfg->pg", s, w_r, w_a, w_b)
        p_mid = jnp.einsum("d,pde,ef,pfg->pg", s, w_a, w_r, w_b)
        p_last = jnp.einsum("d,pde,pef,fg->pg", s, w_a, w_b, w_r)
        preds = jnp.stack([p_first, p_mid, p_last], axis=0)  # (3, 4, d)
        return _angular_residuals_jax(preds, g)

    return jax.vmap(_for_one_map)(w_r_batch)


@jax.jit
def _rollout_middle_one(
    s: jnp.ndarray,
    g: jnp.ndarray,
    left: jnp.ndarray,
    retrieved: jnp.ndarray,
    right: jnp.ndarray,
) -> jnp.ndarray:
    return _angular_residuals_jax(s @ left @ retrieved @ right, g)


def format_ext_plan(pos: str, a: int, b: int, ext_token: str) -> str:
    if pos == "first":
        return f"{ext_token}:{a}:{b}"
    if pos == "middle":
        return f"{a}:{ext_token}:{b}"
    if pos == "last":
        return f"{a}:{b}:{ext_token}"
    raise ValueError(f"Unknown position: {pos}")


def generate_position_queries(
    seed: int,
    true_local_maps: np.ndarray,
    true_ext_maps: np.ndarray,
    true_absent_map: np.ndarray,
    dim: int = 12,
    noise_std: float = NOISE_STD,
) -> dict[str, Any]:
    """Generate 448 shuffled queries across external/absent placements and local L=3."""
    rng = np.random.default_rng(seed + 4000)
    loc = np.asarray(true_local_maps, dtype=np.float64)
    ext = np.asarray(true_ext_maps, dtype=np.float64)
    absent = np.asarray(true_absent_map, dtype=np.float64)

    all_starts: list[np.ndarray] = []
    all_goals: list[np.ndarray] = []
    all_noiseless: list[np.ndarray] = []
    all_intermediates: list[np.ndarray] = []
    all_sets: list[str] = []
    all_truths: list[str] = []
    all_positions: list[str] = []
    all_true_ext_idx: list[int | None] = []

    def _add(
        start: np.ndarray,
        mats: list[np.ndarray],
        set_name: str,
        truth_str: str,
        position: str,
        true_ext_idx: int | None,
    ) -> None:
        cur = start.copy()
        for step_idx, m in enumerate(mats):
            cur = cur @ m
            if step_idx < len(mats) - 1:
                all_intermediates.append(cur.copy())
        noiseless = cur.copy()
        noisy = unit_rows(noiseless + noise_std * rng.standard_normal(dim))
        all_starts.append(start)
        all_noiseless.append(noiseless)
        all_goals.append(noisy)
        all_sets.append(set_name)
        all_truths.append(truth_str)
        all_positions.append(position)
        all_true_ext_idx.append(true_ext_idx)

    # 1. External: for each position, 2x2x8 = 32 ordered combos twice (64 each).
    ext_combos = [(a, b, r) for a in (0, 1) for b in (0, 1) for r in range(ext.shape[0])]
    assert len(ext_combos) * 2 == EXT_PER_POSITION
    for pos in POSITIONS:
        starts = unit_rows(rng.standard_normal((EXT_PER_POSITION, dim)))
        for s, (a, b, r) in zip(starts, ext_combos * 2, strict=True):
            if pos == "first":
                mats = [ext[r], loc[a], loc[b]]
            elif pos == "middle":
                mats = [loc[a], ext[r], loc[b]]
            else:
                mats = [loc[a], loc[b], ext[r]]
            _add(s, mats, f"ext_{pos}", format_ext_plan(pos, a, b, f"e{r}"), pos, r)

    # 2. Absent: for each position, 4 local pairs x 16 = 64 each.
    for pos in POSITIONS:
        starts = unit_rows(rng.standard_normal((ABS_PER_POSITION, dim)))
        for s, (a, b) in zip(starts, LOCAL_PAIRS * 16, strict=True):
            if pos == "first":
                mats = [absent, loc[a], loc[b]]
            elif pos == "middle":
                mats = [loc[a], absent, loc[b]]
            else:
                mats = [loc[a], loc[b], absent]
            _add(s, mats, f"abs_{pos}", format_ext_plan(pos, a, b, "x"), pos, None)

    # 3. Pure local length-3: 8 balanced strings x 8 = 64.
    p3 = list(itertools.product((0, 1), repeat=3))
    assert len(p3) * 8 == LOCAL_L3_COUNT
    starts = unit_rows(rng.standard_normal((LOCAL_L3_COUNT, dim)))
    for s, plan in zip(starts, p3 * 8, strict=True):
        _add(s, [loc[a] for a in plan], "local_l3", plan_to_str(plan), "local", None)

    perm = rng.permutation(len(all_truths))
    return {
        "starts": np.asarray(all_starts, dtype=np.float64)[perm],
        "goals": np.asarray(all_goals, dtype=np.float64)[perm],
        "noiseless_goals": np.asarray(all_noiseless, dtype=np.float64)[perm],
        "intermediates": np.asarray(all_intermediates, dtype=np.float64),
        "sets": [all_sets[i] for i in perm],
        "truths": [all_truths[i] for i in perm],
        "positions": [all_positions[i] for i in perm],
        "true_ext_idx": [all_true_ext_idx[i] for i in perm],
    }


def check_no_alternatives_all_positions(
    starts: np.ndarray,
    noiseless_goals: np.ndarray,
    sets: list[str],
    true_local_maps: np.ndarray,
    true_ext_maps: np.ndarray,
    atol: float = ALTERNATIVE_ATOL,
) -> dict[str, int]:
    """Verify omitted targets have no alternative in local H<=5 or 96 ext plans."""
    loc = np.asarray(true_local_maps, dtype=np.float64)
    ext = np.asarray(true_ext_maps, dtype=np.float64)
    dim = loc.shape[1]
    eye = np.eye(dim, dtype=np.float64)

    local_comps = []
    for p in enumerate_plans(MAX_LENGTH):
        comp = eye
        for act in p:
            comp = comp @ loc[act]
        local_comps.append(comp)
    local_comps_arr = np.stack(local_comps, axis=0)  # (62, d, d)

    ext_comps = []
    for a, b in LOCAL_PAIRS:
        for r in range(ext.shape[0]):
            ext_comps.append(ext[r] @ loc[a] @ loc[b])
            ext_comps.append(loc[a] @ ext[r] @ loc[b])
            ext_comps.append(loc[a] @ loc[b] @ ext[r])
    ext_comps_arr = np.stack(ext_comps, axis=0)  # (96, d, d)

    abs_local_hits = 0
    abs_ext_hits = 0
    ext_local_hits = 0
    for i, sname in enumerate(sets):
        if sname.startswith("abs_"):
            preds_l = np.einsum("d,kde->ke", starts[i], local_comps_arr)
            if np.any(np.linalg.norm(preds_l - noiseless_goals[i][None, :], axis=-1) <= atol):
                abs_local_hits += 1
            preds_e = np.einsum("d,kde->ke", starts[i], ext_comps_arr)
            if np.any(np.linalg.norm(preds_e - noiseless_goals[i][None, :], axis=-1) <= atol):
                abs_ext_hits += 1
        elif sname.startswith("ext_"):
            preds_l = np.einsum("d,kde->ke", starts[i], local_comps_arr)
            if np.any(np.linalg.norm(preds_l - noiseless_goals[i][None, :], axis=-1) <= atol):
                ext_local_hits += 1

    return {
        "absent_local_alt_hits": abs_local_hits,
        "absent_ext_alt_hits": abs_ext_hits,
        "external_local_alt_hits": ext_local_hits,
    }


def select_best_candidate(
    candidates: list[tuple[str, float]],
    cutoff: float,
    tie_atol: float = TIE_ATOL,
) -> tuple[str, str, float]:
    """Select minimum-residual distinct plan, refusing ties and > cutoff."""
    if not candidates:
        return ABSTAIN, "EXT_MISS", 0.0
    cand_res = np.asarray([c[1] for c in candidates], dtype=np.float64)
    best_val = float(np.min(cand_res))
    winners = np.flatnonzero(np.abs(cand_res - best_val) <= tie_atol)
    if winners.size != 1:
        return TIE, "EXT_TIE", best_val
    if best_val > cutoff:
        return ABSTAIN, "EXT_ABSTAIN", best_val
    return candidates[int(winners[0])][0], "EXT", best_val


def dedup_retrieved(
    items: list[tuple[str, np.ndarray]],
) -> tuple[list[str], list[np.ndarray]]:
    """Deduplicate retrieved (opaque_id, fitted_map) entries preserving order."""
    seen: set[str] = set()
    ids: list[str] = []
    maps: list[np.ndarray] = []
    for oid, w_r in items:
        if oid not in seen:
            seen.add(oid)
            ids.append(oid)
            maps.append(w_r)
    return ids, maps


def rerank_all_placements(
    s: np.ndarray,
    g: np.ndarray,
    local_maps: jnp.ndarray,
    unique_ids: list[str],
    unique_maps: list[np.ndarray],
    cutoff_l3: float,
    tie_atol: float = TIE_ATOL,
) -> tuple[str, str, float]:
    """Rerank all 3 placements x 4 local pairs for each unique returned map."""
    if not unique_ids:
        return ABSTAIN, "EXT_MISS", 0.0
    w_r_batch = jnp.asarray(np.stack(unique_maps, axis=0), dtype=jnp.float64)
    res_arr = np.asarray(
        _rollout_all_placements(
            jnp.asarray(s, dtype=jnp.float64),
            jnp.asarray(g, dtype=jnp.float64),
            local_maps,
            w_r_batch,
        ),
        dtype=np.float64,
    )  # (M, 3, 4)
    candidates: list[tuple[str, float]] = []
    for m_idx, oid in enumerate(unique_ids):
        for p_idx, pos in enumerate(POSITIONS):
            for l_idx, (a, b) in enumerate(LOCAL_PAIRS):
                candidates.append(
                    (format_ext_plan(pos, a, b, oid), float(res_arr[m_idx, p_idx, l_idx]))
                )
    return select_best_candidate(candidates, cutoff_l3, tie_atol=tie_atol)


def run_local_stages(
    starts: np.ndarray,
    goals: np.ndarray,
    local_maps: jnp.ndarray,
    cutoffs: dict[int, float],
    tie_atol: float = TIE_ATOL,
) -> tuple[list[str], list[str], list[float], list[int]]:
    """Run local H=2 then H=5 on refusals only. Returns unresolved indices."""
    n = starts.shape[0]
    picks = [ABSTAIN] * n
    routes = [""] * n
    residuals = [0.0] * n

    h2 = plan_horizon(starts, goals, local_maps, max_horizon=2, cutoffs=cutoffs, tie_atol=tie_atol)
    unresolved_h2: list[int] = []
    for i in range(n):
        p = h2["accepted_picks"][i]
        if p not in (ABSTAIN, TIE):
            picks[i] = p
            routes[i] = "H2"
            residuals[i] = float(h2["residuals"][i])
        else:
            unresolved_h2.append(i)

    unresolved_h5: list[int] = []
    if unresolved_h2:
        u2 = np.asarray(unresolved_h2, dtype=np.int32)
        h5 = plan_horizon(
            starts[u2], goals[u2], local_maps, max_horizon=5, cutoffs=cutoffs, tie_atol=tie_atol
        )
        for j, i in enumerate(unresolved_h2):
            p = h5["accepted_picks"][j]
            if p not in (ABSTAIN, TIE):
                picks[i] = p
                routes[i] = "H5"
                residuals[i] = float(h5["residuals"][j])
            else:
                unresolved_h5.append(i)

    return picks, routes, residuals, unresolved_h5


def run_position_arms(
    starts: np.ndarray,
    goals: np.ndarray,
    local_maps: jnp.ndarray,
    cutoffs: dict[int, float],
    store: ActionStore,
    tie_atol: float = TIE_ATOL,
) -> dict[str, Any]:
    """Run primary (4-call all-placement), derived fixed_middle (J33), and full_12."""
    n = starts.shape[0]
    local = jnp.asarray(local_maps, dtype=jnp.float64)
    cutoff_l3 = float(cutoffs[3])

    base_picks, base_routes, base_res, unresolved = run_local_stages(
        starts, goals, local, cutoffs, tie_atol=tie_atol
    )

    # Primary (4 calls) + derived fixed_middle (J33)
    p_picks, p_routes, p_res = list(base_picks), list(base_routes), list(base_res)
    m_picks, m_routes, m_res = list(base_picks), list(base_routes), list(base_res)
    p_calls = [0] * n
    p_ret_ids: list[list[str]] = [[] for _ in range(n)]

    before_p = store.lookup_calls if unresolved else 0
    for i in unresolved:
        s = starts[i]
        g = goals[i]
        raw_returns: list[tuple[str, np.ndarray]] = []
        mid_candidates: list[tuple[str, float]] = []
        calls = 0
        for a, b in LOCAL_PAIRS:
            desired_in, desired_out = _placement_lookup_key(
                jnp.asarray(s, dtype=jnp.float64),
                jnp.asarray(g, dtype=jnp.float64),
                local[a],
                local[b],
                1,  # middle
            )
            res = store.lookup(np.asarray(desired_in), np.asarray(desired_out))
            calls += 1
            if res is not None:
                oid, w_r = res
                raw_returns.append((oid, w_r))
                ang = float(
                    _rollout_middle_one(
                        jnp.asarray(s, dtype=jnp.float64),
                        jnp.asarray(g, dtype=jnp.float64),
                        local[a],
                        jnp.asarray(w_r, dtype=jnp.float64),
                        local[b],
                    )
                )
                mid_candidates.append((f"{a}:{oid}:{b}", ang))
        p_calls[i] = calls
        unique_ids, unique_maps = dedup_retrieved(raw_returns)
        p_ret_ids[i] = unique_ids
        p_picks[i], p_routes[i], p_res[i] = rerank_all_placements(
            s, g, local, unique_ids, unique_maps, cutoff_l3, tie_atol=tie_atol
        )
        m_picks[i], m_routes[i], m_res[i] = select_best_candidate(
            mid_candidates, cutoff_l3, tie_atol=tie_atol
        )
    phys_p = (store.lookup_calls - before_p) if unresolved else 0

    # Complete placement-aware 12-query control
    c_picks, c_routes, c_res = list(base_picks), list(base_routes), list(base_res)
    c_calls = [0] * n
    c_ret_ids: list[list[str]] = [[] for _ in range(n)]

    before_c = store.lookup_calls if unresolved else 0
    for i in unresolved:
        s = starts[i]
        g = goals[i]
        raw_returns = []
        calls = 0
        for p_idx in range(len(POSITIONS)):
            for a, b in LOCAL_PAIRS:
                desired_in, desired_out = _placement_lookup_key(
                    jnp.asarray(s, dtype=jnp.float64),
                    jnp.asarray(g, dtype=jnp.float64),
                    local[a],
                    local[b],
                    p_idx,
                )
                res = store.lookup(np.asarray(desired_in), np.asarray(desired_out))
                calls += 1
                if res is not None:
                    raw_returns.append(res)
        c_calls[i] = calls
        unique_ids, unique_maps = dedup_retrieved(raw_returns)
        c_ret_ids[i] = unique_ids
        c_picks[i], c_routes[i], c_res[i] = rerank_all_placements(
            s, g, local, unique_ids, unique_maps, cutoff_l3, tie_atol=tie_atol
        )
    phys_c = (store.lookup_calls - before_c) if unresolved else 0

    return {
        "primary": {
            "picks": p_picks,
            "routes": p_routes,
            "residuals": p_res,
            "calls": p_calls,
            "retrieved_ids": p_ret_ids,
            "physical_calls": phys_p,
        },
        "fixed_middle": {
            "picks": m_picks,
            "routes": m_routes,
            "residuals": m_res,
            "calls": p_calls,
            "retrieved_ids": p_ret_ids,
            "physical_calls": phys_p,
        },
        "full_12": {
            "picks": c_picks,
            "routes": c_routes,
            "residuals": c_res,
            "calls": c_calls,
            "retrieved_ids": c_ret_ids,
            "physical_calls": phys_c,
        },
    }


def align_position_pick(
    raw_pick: str,
    swap: int,
    opaque_to_true: dict[str, int],
) -> str:
    """Align local IDs (0<->1) and opaque external IDs ONLY after inference."""
    if raw_pick in (ABSTAIN, TIE):
        return raw_pick
    if ":" not in raw_pick:
        return remap_plan_str(raw_pick, swap)
    parts = raw_pick.split(":")
    aligned: list[str] = []
    for tok in parts:
        if tok in opaque_to_true:
            aligned.append(f"e{opaque_to_true[tok]}")
        else:
            val = int(tok)
            aligned.append(str((1 - val) if swap else val))
    return ":".join(aligned)


def score_and_gate_positions(
    rows: list[dict[str, Any]],
    phys_calls: dict[str, int],
) -> dict[str, Any]:
    """Compute metrics and gates for primary, fixed_middle, and full_12 from rows."""
    sets_order = ("ext_first", "ext_middle", "ext_last", "abs_first", "abs_middle", "abs_last", "local_l3")

    def _summarize_arm(prefix: str, budget: int) -> dict[str, Any]:
        by_set: dict[str, dict[str, int]] = {}
        for sname in sets_order:
            sub = [r for r in rows if r["set"] == sname]
            by_set[sname] = {
                "total": len(sub),
                "exact": sum(1 for r in sub if r[f"{prefix}_pick"] == r["truth"]),
                "abstain": sum(1 for r in sub if r[f"{prefix}_pick"] in (ABSTAIN, TIE)),
                "wrong": sum(
                    1 for r in sub if r[f"{prefix}_pick"] not in (ABSTAIN, TIE, r["truth"])
                ),
                "recalled": sum(
                    1 for r in sub if r["true_ext"] is not None and r["true_ext"] in r[f"{prefix}_ret"]
                ),
                "queried": sum(1 for r in sub if r[f"{prefix}_calls"] > 0),
                "calls": sum(r[f"{prefix}_calls"] for r in sub),
            }
        abs_abstain = sum(by_set[f"abs_{p}"]["abstain"] for p in POSITIONS)
        total_wrong = sum(by_set[k]["wrong"] for k in sets_order)
        max_calls = max(r[f"{prefix}_calls"] for r in rows)
        local_stage_calls = sum(
            r[f"{prefix}_calls"] for r in rows if r[f"{prefix}_route"] in ("H2", "H5")
        )
        total_calls = sum(r[f"{prefix}_calls"] for r in rows)
        gates = {
            "ext_first_exact_ge_58": by_set["ext_first"]["exact"] >= 58,
            "ext_middle_exact_ge_58": by_set["ext_middle"]["exact"] >= 58,
            "ext_last_exact_ge_58": by_set["ext_last"]["exact"] >= 58,
            "local_l3_exact_ge_60": by_set["local_l3"]["exact"] >= 60,
            "absent_abstain_192": abs_abstain == 192,
            "wrong_eq_0": total_wrong == 0,
            "max_calls_le_budget": max_calls <= budget,
            "local_stage_calls_eq_0": local_stage_calls == 0,
            "physical_calls_match": phys_calls[prefix] == total_calls,
        }
        return {
            "by_set": by_set,
            "absent_abstain": abs_abstain,
            "total_wrong": total_wrong,
            "max_calls": max_calls,
            "local_stage_calls": local_stage_calls,
            "total_calls": total_calls,
            "gates": gates,
            "all_gates_pass": all(gates.values()),
        }

    return {
        "primary": _summarize_arm("primary", 4),
        "fixed_middle": _summarize_arm("mid", 4),
        "full_12": _summarize_arm("c12", 12),
    }


def run_seed(seed: int) -> dict[str, Any]:
    data = generate_dataset(seed=seed)
    x_demo = data["x_demo"]
    y_demo = data["y_demo"]
    demo_labels = data["demo_labels"]
    true_local_maps = data["maps"]

    cluster_ids = spectral_partition(x_demo, y_demo, sigma=SIGMA)
    local_maps = fit_ridge_maps(x_demo, y_demo, cluster_ids, ridge=RIDGE)
    loo_residuals = compute_loo_residuals(x_demo, y_demo, cluster_ids, ridge=RIDGE)
    base_q95, cutoffs = compute_cutoffs(loo_residuals, max_horizon=MAX_LENGTH)

    true_ext_maps, true_absent_map, store, opaque_to_true, ext_x, ext_y = build_external_system(
        seed=seed, dim=x_demo.shape[1]
    )
    queries = generate_position_queries(
        seed=seed,
        true_local_maps=true_local_maps,
        true_ext_maps=true_ext_maps,
        true_absent_map=true_absent_map,
        dim=x_demo.shape[1],
        noise_std=NOISE_STD,
    )

    disjoint = check_disjointness(
        np.vstack((x_demo, ext_x)),
        np.vstack((y_demo, ext_y)),
        queries["starts"],
        queries["goals"],
        queries["intermediates"],
    )
    alt_check = check_no_alternatives_all_positions(
        queries["starts"],
        queries["noiseless_goals"],
        queries["sets"],
        true_local_maps,
        true_ext_maps,
    )

    arms = run_position_arms(
        queries["starts"], queries["goals"], local_maps, cutoffs, store=store
    )

    swap, cluster_correct = best_label_permutation(cluster_ids, demo_labels)
    rows: list[dict[str, Any]] = []
    for i in range(len(queries["truths"])):
        ext_idx = queries["true_ext_idx"][i]
        rows.append(
            {
                "set": queries["sets"][i],
                "truth": queries["truths"][i],
                "true_ext": f"e{ext_idx}" if ext_idx is not None else None,
                "primary_pick": align_position_pick(arms["primary"]["picks"][i], swap, opaque_to_true),
                "primary_route": arms["primary"]["routes"][i],
                "primary_calls": arms["primary"]["calls"][i],
                "primary_ret": [f"e{opaque_to_true[oid]}" for oid in arms["primary"]["retrieved_ids"][i]],
                "mid_pick": align_position_pick(arms["fixed_middle"]["picks"][i], swap, opaque_to_true),
                "mid_route": arms["fixed_middle"]["routes"][i],
                "mid_calls": arms["fixed_middle"]["calls"][i],
                "mid_ret": [f"e{opaque_to_true[oid]}" for oid in arms["fixed_middle"]["retrieved_ids"][i]],
                "c12_pick": align_position_pick(arms["full_12"]["picks"][i], swap, opaque_to_true),
                "c12_route": arms["full_12"]["routes"][i],
                "c12_calls": arms["full_12"]["calls"][i],
                "c12_ret": [f"e{opaque_to_true[oid]}" for oid in arms["full_12"]["retrieved_ids"][i]],
            }
        )

    phys_calls = {
        "primary": arms["primary"]["physical_calls"],
        "mid": arms["fixed_middle"]["physical_calls"],
        "c12": arms["full_12"]["physical_calls"],
    }
    scored = score_and_gate_positions(rows, phys_calls)
    data_checks_pass = (not any(disjoint.values())) and (not any(alt_check.values()))

    return {
        "seed": seed,
        "swap": swap,
        "cluster_correct": cluster_correct,
        "cluster_total": int(demo_labels.shape[0]),
        "base_q95_rad": base_q95,
        "cutoffs_rad": {str(k): v for k, v in cutoffs.items()},
        "disjoint_check": disjoint,
        "alternative_check": alt_check,
        "data_checks_pass": data_checks_pass,
        "physical_lookup_calls": phys_calls,
        "primary": scored["primary"],
        "fixed_middle": scored["fixed_middle"],
        "full_12": scored["full_12"],
        "rows": rows,
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# J34 Action Position: Can a Retrieved Action Belong Anywhere?",
        "",
        "The goal is the unit-normalized true three-step rollout with Gaussian noise added before "
        "normalization. A local search tries up to two steps and then up to five. Only unresolved "
        "queries access the store.",
        "",
        "The four calls assume the external action sits in the middle. Both the primary and "
        "fixed-middle control reuse these same calls. Their counts must not be added together. "
        "The primary tests every placement of each returned action. The twelve-call control "
        "also varies the assumed placement when requesting actions.",
        "",
        f"- **Backend:** `{summary['backend']}`",
        f"- **Seeds:** `{summary['seeds']}`",
        f"- **Primary (4-call) all seeds pass:** `{summary['primary_all_seeds_pass']}`",
        f"- **Control (12-call) all seeds pass:** `{summary['full_12_all_seeds_pass']}`",
        f"- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed={N_EXT_INDEXED}`, "
        f"`n_ext_per_map={N_EXT_PER_MAP}`, `queries=448` (64 ext + 64 abs per position, 64 local L=3), "
        f"`sigma={SIGMA}`, `ridge={RIDGE}`, `noise_std={NOISE_STD}`, `tie_atol={TIE_ATOL}`",
        "",
    ]
    for r in summary["results"]:
        lines.extend(
            [
                f"## Seed {r['seed']} (primary=`{r['primary']['all_gates_pass']}`, full_12=`{r['full_12']['all_gates_pass']}`, data=`{r['data_checks_pass']}`)",
                "",
                f"- Cluster recovery: `{r['cluster_correct']}/{r['cluster_total']}` (swap=`{r['swap']}`)",
                f"- Base LOO q95: `{r['base_q95_rad']:.6f}` rad; L3 cutoff: `{r['cutoffs_rad']['3']:.6f}` rad",
                f"- Physical calls: `{r['physical_lookup_calls']}`",
                f"- Disjoint check: `{r['disjoint_check']}`",
                f"- Alternative-plan check: `{r['alternative_check']}`",
                "",
                "| Arm | Set | Total | Exact | Abstain/Tie | Wrong | Recall | Calls |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm_name in ("primary", "fixed_middle", "full_12"):
            for sname in ("ext_first", "ext_middle", "ext_last", "abs_first", "abs_middle", "abs_last", "local_l3"):
                p = r[arm_name]["by_set"][sname]
                lines.append(
                    f"| {arm_name} | {sname} | {p['total']} | {p['exact']} | {p['abstain']} | "
                    f"{p['wrong']} | {p['recalled']} | {p['calls']} |"
                )
        lines.append("")
    lines.extend(
        [
            "## Reproduction",
            "",
            "```bash",
            "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.action_position",
            "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_action_position.py",
            "```",
            "",
            "## Limitations",
            "",
            "- Tiny fixed length-3 grammar (`{r-a-b, a-r-b, a-b-r}` and local H<=5).",
            "- 8-entry linear-scan store with opaque IDs and tie refusal.",
            "- Known `k=2` local clusters and orthogonality prior (`W.T` inverse).",
            "- Heuristic J32 LOO cutoff `sqrt(L) * q95_higher` with no formal coverage guarantee.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    results = [run_seed(s) for s in SEEDS]
    summary = {
        "experiment": "J34-action-position",
        "backend": jax.default_backend(),
        "seeds": list(SEEDS),
        "config": {
            "dim": 12,
            "n_local_per_map": 96,
            "n_ext_indexed": N_EXT_INDEXED,
            "n_ext_per_map": N_EXT_PER_MAP,
            "ext_per_position": EXT_PER_POSITION,
            "abs_per_position": ABS_PER_POSITION,
            "local_l3_count": LOCAL_L3_COUNT,
            "sigma": SIGMA,
            "ridge": RIDGE,
            "noise_std": NOISE_STD,
            "tie_atol": TIE_ATOL,
            "store_tie_atol": STORE_TIE_ATOL,
            "disjoint_atol": DISJOINT_ATOL,
            "alternative_atol": ALTERNATIVE_ATOL,
            "search_grammar": "local H<=2 -> local H<=5 -> 4 middle queries + all-placement rerank (primary) vs 12 placement-aware queries (control)",
            "store": "8-entry linear scan by cosine, opaque IDs, ties refuse",
        },
        "primary_all_seeds_pass": all(r["primary"]["all_gates_pass"] and r["data_checks_pass"] for r in results),
        "full_12_all_seeds_pass": all(r["full_12"]["all_gates_pass"] and r["data_checks_pass"] for r in results),
        "results": results,
    }
    out_dir = Path("notes/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "action-position.json"
    md_path = out_dir / "action-position.md"
    json_path.write_text(json.dumps(summary, separators=(",", ":")) + "\n", encoding="utf-8")
    write_markdown_report(summary, md_path)

    for r in results:
        p = r["primary"]["by_set"]
        c = r["full_12"]["by_set"]
        print(
            f"seed={r['seed']} primary(pass={r['primary']['all_gates_pass']}): "
            f"f={p['ext_first']['exact']}/64(rec={p['ext_first']['recalled']}) "
            f"m={p['ext_middle']['exact']}/64(rec={p['ext_middle']['recalled']}) "
            f"l={p['ext_last']['exact']}/64(rec={p['ext_last']['recalled']}) "
            f"loc={p['local_l3']['exact']}/64 abs={r['primary']['absent_abstain']}/192 "
            f"wrong={r['primary']['total_wrong']} calls={r['physical_lookup_calls']['primary']}"
        )
        print(
            f"seed={r['seed']} full_12(pass={r['full_12']['all_gates_pass']}): "
            f"f={c['ext_first']['exact']}/64(rec={c['ext_first']['recalled']}) "
            f"m={c['ext_middle']['exact']}/64(rec={c['ext_middle']['recalled']}) "
            f"l={c['ext_last']['exact']}/64(rec={c['ext_last']['recalled']}) "
            f"loc={c['local_l3']['exact']}/64 abs={r['full_12']['absent_abstain']}/192 "
            f"wrong={r['full_12']['total_wrong']} calls={r['physical_lookup_calls']['c12']}"
        )
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
