"""Deeper search, ask for a missing action, or stop? (J33)

Rung 3/5 diagnostic: fit two anonymous orthogonal local maps from noisy
single-step pairs (J21) and calibrate J32 leave-one-out angular residual
cutoffs up to L=5. Given a new query:
  1. Try local H=2.
  2. Only refusals retry local H=5.
  3. Only unresolved queries issue exactly 4 template-constrained queries
     to an external action store (for every local prefix/suffix pair (a, b),
     request input = start @ W_a and desired output = goal @ W_b.T).
  4. Rerank up to 4 returned (a, r, b) plans via full learned rollout angular
     residual; strict ties refuse; apply unchanged J32 length-3 cutoff.

This is template-constrained model-based querying with a hardcoded search
grammar ({local H<=2, local H<=5, a-r-b length 3}) and an 8-entry linear scan
store. No teacher, task labels, lengths, query identities, or true maps are
passed to the planner.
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
    haar_orthogonal,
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

SEEDS = (35, 36, 37)
QUERIES_PER_SET = 128
N_EXT_INDEXED = 8
N_EXT_PER_MAP = 96
LOCAL_PAIRS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
ALTERNATIVE_ATOL = 1e-5
STORE_TIE_ATOL = 1e-12


class ActionStore:
    """Opaque linear-scan store of fitted single-step external maps.

    Stores only opaque IDs and fitted linear maps (no labels, queries, or true
    maps). Lookup returns (opaque_id, fitted_map) for the unique maximum cosine
    match, or None on a tie. Never exposes scores or the full table.
    """

    def __init__(
        self,
        opaque_ids: list[str],
        fitted_maps: np.ndarray,
        tie_atol: float = STORE_TIE_ATOL,
    ) -> None:
        if len(opaque_ids) != fitted_maps.shape[0]:
            raise ValueError("opaque_ids length must match fitted_maps first axis")
        self._opaque_ids = list(opaque_ids)
        self._maps = jnp.asarray(fitted_maps, dtype=jnp.float64)
        self._tie_atol = float(tie_atol)
        self.lookup_calls = 0

    def reset_counter(self) -> None:
        self.lookup_calls = 0

    def lookup(
        self,
        desired_in: np.ndarray,
        desired_out: np.ndarray,
    ) -> tuple[str, np.ndarray] | None:
        """Linear scan over entries by cosine(desired_in @ W_r, desired_out)."""
        self.lookup_calls += 1
        x = jnp.asarray(desired_in, dtype=jnp.float64)
        y = jnp.asarray(desired_out, dtype=jnp.float64)
        x = x / jnp.maximum(jnp.linalg.norm(x), 1e-30)
        y = y / jnp.maximum(jnp.linalg.norm(y), 1e-30)
        preds = jnp.einsum("d,kde->ke", x, self._maps)
        p_norms = jnp.maximum(jnp.linalg.norm(preds, axis=-1), 1e-30)
        cosines = np.asarray((preds @ y) / p_norms, dtype=np.float64)
        best = float(np.max(cosines))
        winners = np.flatnonzero(np.abs(cosines - best) <= self._tie_atol)
        if winners.size != 1:
            return None
        idx = int(winners[0])
        return self._opaque_ids[idx], np.asarray(self._maps[idx], dtype=np.float64)


def fit_single_ridge_map(
    x: np.ndarray,
    y: np.ndarray,
    ridge: float = RIDGE,
) -> np.ndarray:
    """Fit one linear transition map via JAX ridge solve."""
    xj = jnp.asarray(x, dtype=jnp.float64)
    yj = jnp.asarray(y, dtype=jnp.float64)
    dim = xj.shape[1]
    eye = ridge * jnp.eye(dim, dtype=jnp.float64)
    w = jnp.linalg.solve(xj.T @ xj + eye, xj.T @ yj)
    return np.asarray(w, dtype=np.float64)


def build_external_system(
    seed: int,
    dim: int = 12,
    n_indexed: int = N_EXT_INDEXED,
    n_per_map: int = N_EXT_PER_MAP,
    noise_std: float = NOISE_STD,
    ridge: float = RIDGE,
) -> tuple[np.ndarray, np.ndarray, ActionStore, dict[str, int], np.ndarray, np.ndarray]:
    """Sample 9 independent Haar maps; fit & index only the first 8 in opaque order."""
    rng = np.random.default_rng(seed + 2000)
    total_ext = n_indexed + 1
    true_ext_maps = np.stack(
        [haar_orthogonal(rng, dim) for _ in range(total_ext)], axis=0
    )

    fitted_list, ext_x, ext_y = [], [], []
    for k in range(n_indexed):
        xs = unit_rows(rng.standard_normal((n_per_map, dim)))
        noise = noise_std * rng.standard_normal((n_per_map, dim))
        ys = unit_rows(xs @ true_ext_maps[k] + noise)
        ext_x.append(xs)
        ext_y.append(ys)
        fitted_list.append(fit_single_ridge_map(xs, ys, ridge=ridge))
    fitted_arr = np.stack(fitted_list, axis=0)

    # Shuffle store order and assign opaque IDs.
    perm = rng.permutation(n_indexed)
    shuffled_maps = fitted_arr[perm]
    opaque_ids = [f"op_{i}" for i in range(n_indexed)]
    opaque_to_true = {opaque_ids[i]: int(perm[i]) for i in range(n_indexed)}

    store = ActionStore(opaque_ids=opaque_ids, fitted_maps=shuffled_maps)
    return (true_ext_maps[:n_indexed], true_ext_maps[n_indexed], store, opaque_to_true,
            np.concatenate(ext_x), np.concatenate(ext_y))


def generate_queries(
    seed: int,
    true_local_maps: np.ndarray,
    true_ext_maps: np.ndarray,
    true_absent_map: np.ndarray,
    dim: int = 12,
    per_set: int = QUERIES_PER_SET,
    noise_std: float = NOISE_STD,
) -> dict[str, Any]:
    """Generate 4 balanced query sets of size per_set, shuffled together."""
    rng = np.random.default_rng(seed + 3000)
    loc = np.asarray(true_local_maps, dtype=np.float64)
    ext = np.asarray(true_ext_maps, dtype=np.float64)
    absent = np.asarray(true_absent_map, dtype=np.float64)

    all_starts: list[np.ndarray] = []
    all_goals: list[np.ndarray] = []
    all_noiseless: list[np.ndarray] = []
    all_intermediates: list[np.ndarray] = []
    all_sets: list[str] = []
    all_truths: list[str] = []

    def _add_query(
        start: np.ndarray,
        mats: list[np.ndarray],
        set_name: str,
        truth_str: str,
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

    # 1. local_short: length 2, 4 plans x 32
    p2 = list(itertools.product((0, 1), repeat=2))
    assert per_set % len(p2) == 0
    s2 = unit_rows(rng.standard_normal((per_set, dim)))
    for s, plan in zip(s2, p2 * (per_set // len(p2)), strict=True):
        _add_query(s, [loc[a] for a in plan], "local_short", plan_to_str(plan))

    # 2. local_long: length 5, 32 plans x 4
    p5 = list(itertools.product((0, 1), repeat=5))
    assert per_set % len(p5) == 0
    s5 = unit_rows(rng.standard_normal((per_set, dim)))
    for s, plan in zip(s5, p5 * (per_set // len(p5)), strict=True):
        _add_query(s, [loc[a] for a in plan], "local_long", plan_to_str(plan))

    # 3. external: length 3 (a, r, b), 2x8x2 = 32 plans x 4
    pe = [(a, r, b) for a in (0, 1) for r in range(ext.shape[0]) for b in (0, 1)]
    assert per_set % len(pe) == 0
    se = unit_rows(rng.standard_normal((per_set, dim)))
    for s, (a, r, b) in zip(se, pe * (per_set // len(pe)), strict=True):
        _add_query(s, [loc[a], ext[r], loc[b]], "external", f"{a}:e{r}:{b}")

    # 4. absent: length 3 (a, absent, b), 2x1x2 = 4 plans x 32
    pa = [(a, b) for a in (0, 1) for b in (0, 1)]
    assert per_set % len(pa) == 0
    sa = unit_rows(rng.standard_normal((per_set, dim)))
    for s, (a, b) in zip(sa, pa * (per_set // len(pa)), strict=True):
        _add_query(s, [loc[a], absent, loc[b]], "absent", f"{a}:x:{b}")

    perm = rng.permutation(len(all_truths))
    return {
        "starts": np.asarray(all_starts, dtype=np.float64)[perm],
        "goals": np.asarray(all_goals, dtype=np.float64)[perm],
        "noiseless_goals": np.asarray(all_noiseless, dtype=np.float64)[perm],
        "intermediates": np.asarray(all_intermediates, dtype=np.float64),
        "sets": [all_sets[i] for i in perm],
        "truths": [all_truths[i] for i in perm],
    }


def check_disjointness(
    x_demo: np.ndarray,
    y_demo: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
    intermediates: np.ndarray,
    atol: float = DISJOINT_ATOL,
) -> dict[str, int]:
    """Verify no demo node matches any query start, goal, or exact intermediate."""
    demo_nodes = np.concatenate([x_demo, y_demo], axis=0).astype(np.float64)

    def _count_hits(pts: np.ndarray) -> int:
        if pts.shape[0] == 0:
            return 0
        hits = 0
        for i in range(0, pts.shape[0], 128):
            chunk = pts[i : i + 128]
            diffs = np.max(np.abs(chunk[:, None, :] - demo_nodes[None, :, :]), axis=-1)
            hits += int(np.sum(np.min(diffs, axis=1) <= atol))
        return hits

    return {
        "start_hits": _count_hits(starts),
        "goal_hits": _count_hits(goals),
        "intermediate_hits": _count_hits(intermediates),
    }


def check_no_alternative_available_plans(
    starts: np.ndarray,
    noiseless_goals: np.ndarray,
    sets: list[str],
    true_local_maps: np.ndarray,
    true_ext_maps: np.ndarray,
    atol: float = ALTERNATIVE_ATOL,
) -> dict[str, int]:
    """Verify external/absent targets have no exact alternative in declared classes."""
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
    for a in (0, 1):
        for r in range(ext.shape[0]):
            for b in (0, 1):
                ext_comps.append(loc[a] @ ext[r] @ loc[b])
    ext_comps_arr = np.stack(ext_comps, axis=0)  # (32, d, d)

    ext_idx = [i for i, s in enumerate(sets) if s == "external"]
    abs_idx = [i for i, s in enumerate(sets) if s == "absent"]

    ext_local_hits = 0
    for i in ext_idx:
        preds = np.einsum("d,kde->ke", starts[i], local_comps_arr)
        dists = np.linalg.norm(preds - noiseless_goals[i][None, :], axis=-1)
        if np.any(dists <= atol):
            ext_local_hits += 1

    abs_local_hits = 0
    abs_ext_hits = 0
    for i in abs_idx:
        preds_l = np.einsum("d,kde->ke", starts[i], local_comps_arr)
        if np.any(np.linalg.norm(preds_l - noiseless_goals[i][None, :], axis=-1) <= atol):
            abs_local_hits += 1
        preds_e = np.einsum("d,kde->ke", starts[i], ext_comps_arr)
        if np.any(np.linalg.norm(preds_e - noiseless_goals[i][None, :], axis=-1) <= atol):
            abs_ext_hits += 1

    return {
        "external_local_alt_hits": ext_local_hits,
        "absent_local_alt_hits": abs_local_hits,
        "absent_ext_alt_hits": abs_ext_hits,
    }


@jax.jit
def _lookup_key(s, g, left, right):
    x, y = s @ left, g @ right.T
    return x / jnp.linalg.norm(x), y / jnp.linalg.norm(y)


@jax.jit
def _rollout_angle(s, g, left, retrieved, right):
    return _angular_residuals_jax(s @ left @ retrieved @ right, g)


def run_policy(
    starts: np.ndarray,
    goals: np.ndarray,
    local_maps: jnp.ndarray,
    cutoffs: dict[int, float],
    store: ActionStore | None = None,
    wrong_key: bool = False,
    tie_atol: float = TIE_ATOL,
) -> dict[str, Any]:
    """Fixed-budget planner: H2 -> H5 (refusals only) -> 4 store lookups (unresolved only)."""
    n = starts.shape[0]
    local = jnp.asarray(local_maps, dtype=jnp.float64)
    picks: list[str] = [ABSTAIN] * n
    routes: list[str] = [""] * n
    lookups_per_query = [0] * n
    residuals: list[float] = [0.0] * n

    before_total = 0

    # Stage 1: local H=2 on all queries.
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

    # Stage 2: local H=5 on H2 refusals only.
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

    # Stage 3: external lookup (4 queries per unresolved row) if store provided.
    if store is None:
        for i in unresolved_h5:
            picks[i] = ABSTAIN
            routes[i] = "ABSTAIN_NO_STORE"
    else:
        before_total = store.lookup_calls if unresolved_h5 else 0
        cutoff_l3 = float(cutoffs[3])
        for i in unresolved_h5:
            s = starts[i]
            g = goals[i]
            candidates: list[tuple[str, float]] = []
            calls = 0
            for a, b in LOCAL_PAIRS:
                desired_in, desired_out = _lookup_key(s, g, local[a], local[b])
                if wrong_key:
                    desired_out = -desired_out
                res = store.lookup(desired_in, desired_out)
                calls += 1
                if res is not None:
                    oid, w_r = res
                    ang = float(_rollout_angle(s, g, local[a], w_r, local[b]))
                    candidates.append((f"{a}:{oid}:{b}", ang))
            lookups_per_query[i] = calls
            if not candidates:
                picks[i] = ABSTAIN
                routes[i] = "EXT_MISS"
                continue
            cand_res = np.asarray([c[1] for c in candidates], dtype=np.float64)
            best_val = float(np.min(cand_res))
            winners = np.flatnonzero(np.abs(cand_res - best_val) <= tie_atol)
            if winners.size != 1:
                picks[i] = TIE
                routes[i] = "EXT_TIE"
                residuals[i] = best_val
                continue
            w_idx = int(winners[0])
            residuals[i] = best_val
            if best_val > cutoff_l3:
                picks[i] = ABSTAIN
                routes[i] = "EXT_ABSTAIN"
            else:
                picks[i] = candidates[w_idx][0]
                routes[i] = "EXT"

    after_total = store.lookup_calls if store is not None and unresolved_h5 else 0
    return {
        "picks": picks,
        "routes": routes,
        "lookups_per_query": lookups_per_query,
        "residuals": residuals,
        "physical_lookup_calls": after_total - before_total,
    }


def align_pick(
    raw_pick: str,
    swap: int,
    opaque_to_true: dict[str, int],
) -> str:
    """Align local IDs (0<->1) and opaque external IDs ONLY after inference."""
    if raw_pick in (ABSTAIN, TIE):
        return raw_pick
    if ":" not in raw_pick:
        return remap_plan_str(raw_pick, swap)
    a_str, oid, b_str = raw_pick.split(":")
    a = (1 - int(a_str)) if swap else int(a_str)
    b = (1 - int(b_str)) if swap else int(b_str)
    r = opaque_to_true[oid]
    return f"{a}:e{r}:{b}"


def score_and_gate(rows: list[dict[str, Any]], phys_calls: dict[str, int]) -> dict[str, Any]:
    """Compute all metrics and gates from compact saved decision rows."""
    by_set: dict[str, dict[str, int]] = {}
    for sname in ("local_short", "local_long", "external", "absent"):
        sub = [r for r in rows if r["set"] == sname]
        by_set[sname] = {
            "total": len(sub),
            "primary_exact": sum(1 for r in sub if r["primary_pick"] == r["truth"]),
            "primary_abstain": sum(1 for r in sub if r["primary_pick"] in (ABSTAIN, TIE)),
            "primary_wrong": sum(
                1 for r in sub if r["primary_pick"] not in (ABSTAIN, TIE, r["truth"])
            ),
            "primary_h2": sum(1 for r in sub if r["primary_route"] == "H2"),
            "primary_h5": sum(1 for r in sub if r["primary_route"] == "H5"),
            "primary_ext": sum(1 for r in sub if r["primary_route"] == "EXT"),
            "primary_queried": sum(1 for r in sub if r["primary_lookups"] > 0),
            "primary_lookups": sum(r["primary_lookups"] for r in sub),
            "disc_abstain": sum(1 for r in sub if r["disc_pick"] in (ABSTAIN, TIE)),
            "wrong_key_exact": sum(1 for r in sub if r["wrong_key_pick"] == r["truth"]),
        }

    local_queried = (
        by_set["local_short"]["primary_queried"] + by_set["local_long"]["primary_queried"]
    )
    total_primary_wrong = sum(by_set[k]["primary_wrong"] for k in by_set)
    disc_abs_ext_abs = by_set["external"]["disc_abstain"] + by_set["absent"]["disc_abstain"]
    net_ext_over_wrong_key = (
        by_set["external"]["primary_exact"] - by_set["external"]["wrong_key_exact"]
    )

    gates = {
        "local_short_exact_ge_120": by_set["local_short"]["primary_exact"] >= 120,
        "local_short_h2_ge_120": by_set["local_short"]["primary_h2"] >= 120,
        "local_long_exact_ge_120": by_set["local_long"]["primary_exact"] >= 120,
        "local_long_h5_ge_120": by_set["local_long"]["primary_h5"] >= 120,
        "external_exact_ge_115": by_set["external"]["primary_exact"] >= 115,
        "external_net_over_wrong_key_ge_100": net_ext_over_wrong_key >= 100,
        "absent_abstain_128": by_set["absent"]["primary_abstain"] == 128,
        "disconnected_abstain_256": disc_abs_ext_abs == 256,
        "local_queried_le_8": local_queried <= 8,
        "primary_wrong_eq_0": total_primary_wrong == 0,
        "physical_calls_match_primary": (
            phys_calls["primary"] == sum(r["primary_lookups"] for r in rows)
        ),
        "physical_calls_match_wrong_key": (
            phys_calls["wrong_key"] == sum(r["wrong_key_lookups"] for r in rows)
        ),
    }
    return {
        "by_set": by_set,
        "local_queried": local_queried,
        "total_primary_wrong": total_primary_wrong,
        "disconnected_ext_absent_abstain": disc_abs_ext_abs,
        "external_net_over_wrong_key": net_ext_over_wrong_key,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }


def run_seed(seed: int) -> dict[str, Any]:
    data = generate_dataset(seed=seed)
    x_demo = data["x_demo"]
    y_demo = data["y_demo"]
    demo_labels = data["demo_labels"]
    true_local_maps = data["maps"]

    # Local fit and LOO calibration (unchanged J21/J32).
    cluster_ids = spectral_partition(x_demo, y_demo, sigma=SIGMA)
    local_maps = fit_ridge_maps(x_demo, y_demo, cluster_ids, ridge=RIDGE)
    loo_residuals = compute_loo_residuals(x_demo, y_demo, cluster_ids, ridge=RIDGE)
    base_q95, cutoffs = compute_cutoffs(loo_residuals, max_horizon=MAX_LENGTH)

    # External system (9 Haar maps: 8 fitted & indexed in opaque order, 1 absent).
    true_ext_maps, true_absent_map, store, opaque_to_true, ext_x, ext_y = build_external_system(
        seed=seed, dim=x_demo.shape[1]
    )

    # Fresh shuffled query sets.
    queries = generate_queries(
        seed=seed,
        true_local_maps=true_local_maps,
        true_ext_maps=true_ext_maps,
        true_absent_map=true_absent_map,
        dim=x_demo.shape[1],
        per_set=QUERIES_PER_SET,
        noise_std=NOISE_STD,
    )

    disjoint = check_disjointness(
        np.vstack((x_demo, ext_x)), np.vstack((y_demo, ext_y)), queries["starts"], queries["goals"], queries["intermediates"]
    )
    alt_check = check_no_alternative_available_plans(
        queries["starts"],
        queries["noiseless_goals"],
        queries["sets"],
        true_local_maps,
        true_ext_maps,
    )

    # Run primary, disconnected, and wrong-key control.
    primary = run_policy(
        queries["starts"], queries["goals"], local_maps, cutoffs, store=store, wrong_key=False
    )
    disconnected = run_policy(
        queries["starts"], queries["goals"], local_maps, cutoffs, store=None, wrong_key=False
    )
    wrong_key = run_policy(
        queries["starts"], queries["goals"], local_maps, cutoffs, store=store, wrong_key=True
    )

    # Align IDs ONLY after inference.
    swap, cluster_correct = best_label_permutation(cluster_ids, demo_labels)
    rows: list[dict[str, Any]] = []
    for i in range(len(queries["truths"])):
        rows.append(
            {
                "set": queries["sets"][i],
                "truth": queries["truths"][i],
                "primary_pick": align_pick(primary["picks"][i], swap, opaque_to_true),
                "primary_route": primary["routes"][i],
                "primary_lookups": primary["lookups_per_query"][i],
                "primary_residual": round(primary["residuals"][i], 8),
                "disc_pick": align_pick(disconnected["picks"][i], swap, opaque_to_true),
                "disc_route": disconnected["routes"][i],
                "wrong_key_pick": align_pick(wrong_key["picks"][i], swap, opaque_to_true),
                "wrong_key_lookups": wrong_key["lookups_per_query"][i],
            }
        )

    phys_calls = {
        "primary": primary["physical_lookup_calls"],
        "disconnected": disconnected["physical_lookup_calls"],
        "wrong_key": wrong_key["physical_lookup_calls"],
    }
    scored = score_and_gate(rows, phys_calls)
    gates = dict(scored["gates"])
    gates["disjoint_pass"] = not any(disjoint.values())
    gates["no_alternative_pass"] = not any(alt_check.values())

    return {
        "seed": seed,
        "swap": swap,
        "cluster_correct": cluster_correct,
        "cluster_total": int(demo_labels.shape[0]),
        "base_q95_rad": base_q95,
        "cutoffs_rad": {str(k): v for k, v in cutoffs.items()},
        "disjoint_check": disjoint,
        "alternative_check": alt_check,
        "physical_lookup_calls": phys_calls,
        "by_set": scored["by_set"],
        "local_queried": scored["local_queried"],
        "total_primary_wrong": scored["total_primary_wrong"],
        "disconnected_ext_absent_abstain": scored["disconnected_ext_absent_abstain"],
        "external_net_over_wrong_key": scored["external_net_over_wrong_key"],
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "rows": rows,
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# J33 Missing Action: Deeper Search, Ask, or Stop?",
        "",
        f"- **Backend:** `{summary['backend']}`",
        f"- **Seeds:** `{summary['seeds']}`",
        f"- **All seeds pass:** `{summary['all_seeds_pass']}`",
        f"- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed={N_EXT_INDEXED}`, "
        f"`n_ext_per_map={N_EXT_PER_MAP}`, `queries_per_set={QUERIES_PER_SET}` (512 total), "
        f"`sigma={SIGMA}`, `ridge={RIDGE}`, `noise_std={NOISE_STD}`, `tie_atol={TIE_ATOL}`",
        "- **Search grammar (hardcoded):** local H<=2 -> local H<=5 (refusals only) -> "
        "4 template queries `(a, b) in {0,1}^2` with `desired_in = start @ W_a`, "
        "`desired_out = goal @ W_b.T` (orthogonal prior) over an **8-entry linear scan** store -> "
        "length-3 rerank and J32 cutoff `cutoffs[3]`.",
        "",
    ]
    for r in summary["results"]:
        lines.extend(
            [
                f"## Seed {r['seed']} (pass=`{r['all_gates_pass']}`)",
                "",
                f"- Cluster recovery: `{r['cluster_correct']}/{r['cluster_total']}` (swap=`{r['swap']}`)",
                f"- Base LOO q95: `{r['base_q95_rad']:.6f}` rad; L3 cutoff: `{r['cutoffs_rad']['3']:.6f}` rad",
                f"- Physical lookup calls: `{r['physical_lookup_calls']}`",
                f"- Local goals queried: `{r['local_queried']}/256`",
                f"- External net exact over wrong-key: `{r['external_net_over_wrong_key']}`",
                f"- Disconnected abstain (ext+absent): `{r['disconnected_ext_absent_abstain']}/256`",
                f"- Total primary wrong: `{r['total_primary_wrong']}`",
                f"- Disjoint check: `{r['disjoint_check']}`",
                f"- Alternative-plan check: `{r['alternative_check']}`",
                "",
                "| Set | Total | Exact | Abstain/Tie | Wrong | H2 | H5 | EXT | Queried | Lookups | Disc Abstain | Wrong-Key Exact |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for sname in ("local_short", "local_long", "external", "absent"):
            p = r["by_set"][sname]
            lines.append(
                f"| {sname} | {p['total']} | {p['primary_exact']} | {p['primary_abstain']} | "
                f"{p['primary_wrong']} | {p['primary_h2']} | {p['primary_h5']} | {p['primary_ext']} | "
                f"{p['primary_queried']} | {p['primary_lookups']} | {p['disc_abstain']} | {p['wrong_key_exact']} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Reproduction",
            "",
            "Goals are unit-normalized true rollouts plus Gaussian observation noise before normalization. "
            "External training uses seed + 2000 and queries use seed + 3000. The overlap check includes "
            "both local and external demonstrations. Wrong-key queries negate the requested output.",
            "",
            "```bash",
            "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.missing_action",
            "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_missing_action.py",
            "```",
            "",
            "## Limitations",
            "",
            "- Template-constrained model-based querying (`a-r-b` length 3), not discovery of arbitrary tool language.",
            "- Hardcoded 8-entry linear scan store with opaque IDs.",
            "- Known `k=2` local clusters and orthogonality prior (`W_b.T` inverse).",
            "- Heuristic J32 LOO cutoff `sqrt(L) * q95_higher` with no formal coverage guarantee.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    results = [run_seed(s) for s in SEEDS]
    summary = {
        "experiment": "J33-missing-action",
        "backend": jax.default_backend(),
        "seeds": list(SEEDS),
        "config": {
            "dim": 12,
            "n_local_per_map": 96,
            "n_ext_indexed": N_EXT_INDEXED,
            "n_ext_per_map": N_EXT_PER_MAP,
            "queries_per_set": QUERIES_PER_SET,
            "sigma": SIGMA,
            "ridge": RIDGE,
            "noise_std": NOISE_STD,
            "tie_atol": TIE_ATOL,
            "store_tie_atol": STORE_TIE_ATOL,
            "disjoint_atol": DISJOINT_ATOL,
            "alternative_atol": ALTERNATIVE_ATOL,
            "search_grammar": "local H<=2 -> local H<=5 -> 4 queries (a,b) in {0,1}^2 -> length-3 rerank",
            "store": "8-entry linear scan by cosine, opaque IDs, ties refuse",
        },
        "all_seeds_pass": all(r["all_gates_pass"] for r in results),
        "results": results,
    }
    out_dir = Path("notes/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "missing-action.json"
    md_path = out_dir / "missing-action.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(summary, md_path)

    for r in results:
        b = r["by_set"]
        print(
            f"seed={r['seed']} cluster={r['cluster_correct']}/{r['cluster_total']} | "
            f"short={b['local_short']['primary_exact']}/128(h2={b['local_short']['primary_h2']}) "
            f"long={b['local_long']['primary_exact']}/128(h5={b['local_long']['primary_h5']}) "
            f"ext={b['external']['primary_exact']}/128(wk={b['external']['wrong_key_exact']}) "
            f"abs_stop={b['absent']['primary_abstain']}/128 "
            f"loc_q={r['local_queried']} wrong={r['total_primary_wrong']} "
            f"calls={r['physical_lookup_calls']['primary']} pass={r['all_gates_pass']}"
        )
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
