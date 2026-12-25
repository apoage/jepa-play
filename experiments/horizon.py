"""Horizon recognition beyond membership (J32).

Rung 3 diagnostic: fit two anonymous orthogonal maps from noisy single-step
pairs (J21), calibrate a label-free leave-one-out angular residual cutoff,
and test whether a planner refuses unseen goals outside its current planning
horizon (H=4) and then solves those same queries with one more step (H=5).

No teacher, vocabulary, fact index, or holdout tuning. The cutoff
``sqrt(L) * q95_higher(loo_residuals)`` is explicitly heuristic and carries
no formal coverage guarantee.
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

ABSTAIN = "ABSTAIN"
TIE = "TIE"
NOISE_STD = 0.01
SIGMA = 0.03
RIDGE = 0.001
SEEDS = (32, 33, 34)
QUERIES_PER_LENGTH = 128
MAX_LENGTH = 5
TIE_ATOL = 1e-12
DISJOINT_ATOL = 1e-6
SHORTEST_ATOL = 1e-5


def enumerate_plans(max_horizon: int) -> list[tuple[int, ...]]:
    """Return all nonempty binary plans of length 1..max_horizon."""
    plans: list[tuple[int, ...]] = []
    for length in range(1, max_horizon + 1):
        plans.extend(itertools.product((0, 1), repeat=length))
    return plans


def plan_to_str(plan: tuple[int, ...]) -> str:
    return "".join(str(x) for x in plan)


def remap_plan_str(plan_str: str, swap: int) -> str:
    """Apply cluster label permutation (0<->1) to a predicted plan string."""
    if swap == 0 or plan_str in (ABSTAIN, TIE):
        return plan_str
    return "".join("1" if ch == "0" else "0" for ch in plan_str)


def _angular_residuals_jax(pred: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
    """Pairwise angular residual in radians between matching rows of pred and target."""
    pn = jnp.linalg.norm(pred, axis=-1, keepdims=True)
    tn = jnp.linalg.norm(target, axis=-1, keepdims=True)
    p_unit = pred / jnp.maximum(pn, 1e-30)
    t_unit = target / jnp.maximum(tn, 1e-30)
    cos_sim = jnp.clip(jnp.sum(p_unit * t_unit, axis=-1), -1.0, 1.0)
    return jnp.arccos(cos_sim)


def compute_loo_residuals(
    x: np.ndarray,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    ridge: float = RIDGE,
) -> np.ndarray:
    """Leave-one-out angular residuals (radians) using ridge leverage identity.

    The cluster partition is held fixed. Each point i in cluster k uses
    y_pred_loo[i] = y[i] - (y[i] - x[i] @ W_k) / (1 - h_ii),
    where h_ii = x_i^T (X_k^T X_k + ridge * I)^{-1} x_i.
    """
    xj = jnp.asarray(x, dtype=jnp.float64)
    yj = jnp.asarray(y, dtype=jnp.float64)
    cids = np.asarray(cluster_ids, dtype=np.int32)
    dim = xj.shape[1]
    eye = ridge * jnp.eye(dim, dtype=jnp.float64)

    residuals = np.empty(xj.shape[0], dtype=np.float64)
    for k in (0, 1):
        idx = np.flatnonzero(cids == k)
        if idx.size == 0:
            raise ValueError(f"Empty cluster {k}; cannot calibrate")
        xk = xj[idx]
        yk = yj[idx]
        gram_inv = jnp.linalg.inv(xk.T @ xk + eye)
        wk = gram_inv @ (xk.T @ yk)
        pred_in = xk @ wk
        h = jnp.sum((xk @ gram_inv) * xk, axis=-1)
        denom = jnp.maximum(1.0 - h, 1e-12)
        pred_loo = yk - (yk - pred_in) / denom[:, None]
        ang = _angular_residuals_jax(pred_loo, yk)
        residuals[idx] = np.asarray(ang, dtype=np.float64)
    return residuals


def compute_cutoffs(
    loo_residuals: np.ndarray,
    max_horizon: int = MAX_LENGTH,
) -> tuple[float, dict[int, float]]:
    """Heuristic cutoffs: sqrt(L) * q95_higher(loo_residuals)."""
    base_q95 = float(np.quantile(loo_residuals, 0.95, method="higher"))
    cutoffs = {L: float(np.sqrt(L) * base_q95) for L in range(1, max_horizon + 1)}
    return base_q95, cutoffs


def generate_horizon_queries(
    seed: int,
    true_maps: np.ndarray,
    dim: int = 12,
    per_length: int = QUERIES_PER_LENGTH,
    max_length: int = MAX_LENGTH,
    noise_std: float = NOISE_STD,
) -> dict[str, Any]:
    """Generate balanced, shuffled queries for lengths 1..max_length.

    Uses default_rng(seed + 1000). Each query gets an independent isotropic
    unit start. Goal is exact noiseless rollout under true_maps plus iid
    Gaussian noise (sd=noise_std) per coordinate, then unit-normalized.
    """
    rng = np.random.default_rng(seed + 1000)
    maps64 = np.asarray(true_maps, dtype=np.float64)

    all_starts: list[np.ndarray] = []
    all_goals: list[np.ndarray] = []
    all_noiseless_goals: list[np.ndarray] = []
    all_intermediates: list[np.ndarray] = []
    all_plans: list[str] = []
    all_lengths: list[int] = []

    for length in range(1, max_length + 1):
        plans = list(itertools.product((0, 1), repeat=length))
        if per_length % len(plans) != 0:
            raise ValueError(f"per_length={per_length} not divisible by {len(plans)} plans")
        reps = per_length // len(plans)
        length_plans = plans * reps
        starts = unit_rows(rng.standard_normal((per_length, dim)))
        for s, plan in zip(starts, length_plans, strict=True):
            cur = s.copy()
            for step_idx, act in enumerate(plan):
                cur = cur @ maps64[act]
                if step_idx < length - 1:
                    all_intermediates.append(cur.copy())
            noiseless = cur.copy()
            noisy = unit_rows(noiseless + noise_std * rng.standard_normal(dim))
            all_starts.append(s)
            all_noiseless_goals.append(noiseless)
            all_goals.append(noisy)
            all_plans.append(plan_to_str(plan))
            all_lengths.append(length)

    n_total = len(all_plans)
    perm = rng.permutation(n_total)
    return {
        "starts": np.asarray(all_starts, dtype=np.float64)[perm],
        "goals": np.asarray(all_goals, dtype=np.float64)[perm],
        "noiseless_goals": np.asarray(all_noiseless_goals, dtype=np.float64)[perm],
        "intermediates": np.asarray(all_intermediates, dtype=np.float64),
        "plans": [all_plans[i] for i in perm],
        "lengths": np.asarray(all_lengths, dtype=np.int32)[perm],
    }


def plan_horizon(
    starts: np.ndarray,
    goals: np.ndarray,
    maps: jnp.ndarray,
    max_horizon: int,
    cutoffs: dict[int, float] | None = None,
    tie_atol: float = TIE_ATOL,
) -> dict[str, Any]:
    """Exhaustively search all nonempty plans of length 1..max_horizon.

    Selects the plan with smallest angular residual (radians). Strict ties
    within tie_atol return TIE. If cutoffs are provided, abstains when the
    chosen residual exceeds cutoffs[len(chosen_plan)].
    """
    sj = jnp.asarray(starts, dtype=jnp.float64)
    gj = jnp.asarray(goals, dtype=jnp.float64)
    mj = jnp.asarray(maps, dtype=jnp.float64)

    plans = enumerate_plans(max_horizon)
    plan_strs = [plan_to_str(p) for p in plans]
    plan_lens = [len(p) for p in plans]

    # Precompute composed map for each plan.
    dim = mj.shape[1]
    eye = jnp.eye(dim, dtype=jnp.float64)
    res_cols = []
    for p in plans:
        comp = eye
        for act in p:
            comp = comp @ mj[act]
        pred = sj @ comp
        res_cols.append(_angular_residuals_jax(pred, gj))
    res_mat = np.asarray(jnp.stack(res_cols, axis=1), dtype=np.float64)  # (N, P)

    n_queries = res_mat.shape[0]
    forced_picks: list[str] = []
    accepted_picks: list[str] = []
    chosen_residuals: list[float] = []
    chosen_lengths: list[int] = []

    for i in range(n_queries):
        row = res_mat[i]
        best_val = float(np.min(row))
        winners = np.flatnonzero(np.abs(row - best_val) <= tie_atol)
        if winners.size != 1:
            forced_picks.append(TIE)
            accepted_picks.append(TIE)
            chosen_residuals.append(best_val)
            chosen_lengths.append(0)
            continue
        w = int(winners[0])
        p_str = plan_strs[w]
        p_len = plan_lens[w]
        forced_picks.append(p_str)
        chosen_residuals.append(best_val)
        chosen_lengths.append(p_len)
        if cutoffs is not None and best_val > cutoffs[p_len]:
            accepted_picks.append(ABSTAIN)
        else:
            accepted_picks.append(p_str)

    return {
        "forced_picks": forced_picks,
        "accepted_picks": accepted_picks,
        "residuals": chosen_residuals,
        "chosen_lengths": chosen_lengths,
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
        # Chunk to keep memory modest.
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


def check_length5_shortest(
    starts: np.ndarray,
    noiseless_goals: np.ndarray,
    lengths: np.ndarray,
    true_maps: np.ndarray,
    atol: float = SHORTEST_ATOL,
) -> dict[str, int]:
    """Verify no length-5 noiseless target has a shorter (1..4) exact path."""
    maps64 = np.asarray(true_maps, dtype=np.float64)
    mask5 = lengths == 5
    s5 = starts[mask5]
    g5 = noiseless_goals[mask5]
    shorter_plans = enumerate_plans(4)

    dim = maps64.shape[1]
    eye = np.eye(dim, dtype=np.float64)
    shorter_hits = np.zeros(s5.shape[0], dtype=bool)
    for p in shorter_plans:
        comp = eye
        for act in p:
            comp = comp @ maps64[act]
        pred = s5 @ comp
        dists = np.linalg.norm(pred - g5, axis=-1)
        shorter_hits |= dists <= atol
    return {
        "length5_checked": int(s5.shape[0]),
        "shorter_path_hits": int(np.sum(shorter_hits)),
    }


def score_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-length counts, paired recovery, and gates from saved rows."""
    per_len: dict[str, dict[str, int]] = {}
    for L in range(1, MAX_LENGTH + 1):
        sub = [r for r in rows if r["length"] == L]
        per_len[str(L)] = {
            "total": len(sub),
            "h4_exact": sum(1 for r in sub if r["h4_pick"] == r["truth"]),
            "h4_abstain": sum(1 for r in sub if r["h4_pick"] == ABSTAIN),
            "h4_tie": sum(1 for r in sub if r["h4_pick"] == TIE),
            "h4_wrong": sum(
                1 for r in sub if r["h4_pick"] not in (ABSTAIN, TIE, r["truth"])
            ),
            "h4_forced_answered": sum(
                1 for r in sub if r["h4_forced_pick"] not in (ABSTAIN, TIE)
            ),
            "h4_forced_exact": sum(1 for r in sub if r["h4_forced_pick"] == r["truth"]),
            "h5_exact": sum(1 for r in sub if r["h5_pick"] == r["truth"]),
            "h5_abstain": sum(1 for r in sub if r["h5_pick"] == ABSTAIN),
            "h5_tie": sum(1 for r in sub if r["h5_pick"] == TIE),
            "h5_wrong": sum(
                1 for r in sub if r["h5_pick"] not in (ABSTAIN, TIE, r["truth"])
            ),
            "h5_forced_exact": sum(1 for r in sub if r["h5_forced_pick"] == r["truth"]),
        }

    sub_1_4 = [r for r in rows if 1 <= r["length"] <= 4]
    sub_5 = [r for r in rows if r["length"] == 5]

    h4_exact_1_4 = sum(1 for r in sub_1_4 if r["h4_pick"] == r["truth"])
    h4_wrong_1_4 = sum(
        1 for r in sub_1_4 if r["h4_pick"] not in (ABSTAIN, r["truth"])
    )
    h4_abstain_5 = sum(1 for r in sub_5 if r["h4_pick"] in (ABSTAIN, TIE))
    h4_forced_answered_5 = sum(
        1 for r in sub_5 if r["h4_forced_pick"] not in (ABSTAIN, TIE)
    )
    h5_exact_5 = sum(1 for r in sub_5 if r["h5_pick"] == r["truth"])
    h5_exact_1_4 = sum(1 for r in sub_1_4 if r["h5_pick"] == r["truth"])
    paired_recovered_5 = sum(
        1
        for r in sub_5
        if r["h4_pick"] in (ABSTAIN, TIE) and r["h5_pick"] == r["truth"]
    )

    return {
        "per_length": per_len,
        "summary": {
            "h4_exact_1_4": h4_exact_1_4,
            "h4_wrong_1_4": h4_wrong_1_4,
            "h4_abstain_5": h4_abstain_5,
            "h4_forced_answered_5": h4_forced_answered_5,
            "h5_exact_5": h5_exact_5,
            "h5_exact_1_4": h5_exact_1_4,
            "paired_recovered_5": paired_recovered_5,
        },
    }


def check_gates(
    summary: dict[str, int],
    disjoint: dict[str, int],
    shortest: dict[str, int],
) -> dict[str, bool]:
    return {
        "h4_exact_1_4_ge_480": summary["h4_exact_1_4"] >= 480,
        "h4_abstain_5_ge_125": summary["h4_abstain_5"] >= 125,
        "h4_wrong_1_4_le_3": summary["h4_wrong_1_4"] <= 3,
        "h5_exact_5_ge_120": summary["h5_exact_5"] >= 120,
        "paired_recovered_5_ge_118": summary["paired_recovered_5"] >= 118,
        "h5_exact_1_4_ge_480": summary["h5_exact_1_4"] >= 480,
        "forced_h4_answers_all_128": summary["h4_forced_answered_5"] == 128,
        "disjoint_pass": not any(disjoint.values()),
        "shortest_pass": shortest["shorter_path_hits"] == 0,
    }


def run_seed(seed: int) -> dict[str, Any]:
    data = generate_dataset(seed=seed)
    x_demo = data["x_demo"]
    y_demo = data["y_demo"]
    demo_labels = data["demo_labels"]
    true_maps = data["maps"]

    # Fit on ONLY shuffled (x_demo, y_demo), unchanged J21 settings.
    cluster_ids = spectral_partition(x_demo, y_demo, sigma=SIGMA)
    maps = fit_ridge_maps(x_demo, y_demo, cluster_ids, ridge=RIDGE)

    # Label-free leave-one-out calibration.
    loo_residuals = compute_loo_residuals(x_demo, y_demo, cluster_ids, ridge=RIDGE)
    base_q95, cutoffs = compute_cutoffs(loo_residuals, max_horizon=MAX_LENGTH)

    # Generate independent horizon queries; discard old J21 query arrays.
    queries = generate_horizon_queries(
        seed=seed,
        true_maps=true_maps,
        dim=x_demo.shape[1],
        per_length=QUERIES_PER_LENGTH,
        max_length=MAX_LENGTH,
        noise_std=NOISE_STD,
    )

    # Verify disjointness and length-5 shortest-path uniqueness.
    disjoint = check_disjointness(
        x_demo,
        y_demo,
        queries["starts"],
        queries["goals"],
        queries["intermediates"],
    )
    shortest = check_length5_shortest(
        queries["starts"],
        queries["noiseless_goals"],
        queries["lengths"],
        true_maps,
    )

    # Plan with H=4 and H=5 without any true maps, labels, lengths, or demos.
    h4 = plan_horizon(
        queries["starts"], queries["goals"], maps, max_horizon=4, cutoffs=cutoffs
    )
    h5 = plan_horizon(
        queries["starts"], queries["goals"], maps, max_horizon=5, cutoffs=cutoffs
    )

    # Cluster label permutation ONLY after predicting, for metrics.
    swap, cluster_correct = best_label_permutation(cluster_ids, demo_labels)

    rows: list[dict[str, Any]] = []
    for i in range(len(queries["plans"])):
        rows.append(
            {
                "length": int(queries["lengths"][i]),
                "truth": queries["plans"][i],
                "h4_forced_pick": remap_plan_str(h4["forced_picks"][i], swap),
                "h4_residual": round(float(h4["residuals"][i]), 8),
                "h4_pick": remap_plan_str(h4["accepted_picks"][i], swap),
                "h5_forced_pick": remap_plan_str(h5["forced_picks"][i], swap),
                "h5_residual": round(float(h5["residuals"][i]), 8),
                "h5_pick": remap_plan_str(h5["accepted_picks"][i], swap),
            }
        )

    scored = score_rows(rows)
    gates = check_gates(scored["summary"], disjoint, shortest)
    return {
        "seed": seed,
        "swap": swap,
        "cluster_correct": cluster_correct,
        "cluster_total": int(demo_labels.shape[0]),
        "base_q95_rad": base_q95,
        "cutoffs_rad": {str(k): v for k, v in cutoffs.items()},
        "disjoint_check": disjoint,
        "shortest_check": shortest,
        "per_length": scored["per_length"],
        "summary": scored["summary"],
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "rows": rows,
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# J32 Horizon Recognition Beyond Membership",
        "",
        f"- **Backend:** `{summary['backend']}`",
        f"- **Seeds:** `{summary['seeds']}`",
        f"- **All seeds pass:** `{summary['all_seeds_pass']}`",
        "- **Config:** `dim=12`, `n_per_map=96` (192 demos), `sigma=0.03`, `ridge=0.001`, "
        f"`noise_std={NOISE_STD}`, `queries_per_length={QUERIES_PER_LENGTH}` (640 total), "
        f"`tie_atol={TIE_ATOL}`, `disjoint_atol={DISJOINT_ATOL}`, `shortest_atol={SHORTEST_ATOL}`",
        "- **Goal rule:** exact noiseless rollout under true orthogonal maps, plus iid Gaussian "
        "noise (sd=0.01 per coord), then unit-normalized.",
        "- **Calibration:** label-free leave-one-out angular residual (ridge leverage identity, "
        "fixed partition). Cutoff for length `L` = `sqrt(L) * q95_higher(192 one-step residuals)`. "
        "Explicitly heuristic; no formal coverage guarantee.",
        "",
    ]
    for r in summary["results"]:
        s = r["summary"]
        lines.extend(
            [
                f"## Seed {r['seed']} (pass=`{r['all_gates_pass']}`)",
                "",
                f"- Cluster recovery: `{r['cluster_correct']}/{r['cluster_total']}` (swap=`{r['swap']}`)",
                f"- Base LOO q95 (higher): `{r['base_q95_rad']:.6f}` rad",
                "- Cutoffs (rad): "
                + ", ".join(f"L{k}=`{v:.6f}`" for k, v in r["cutoffs_rad"].items()),
                f"- Disjoint check: `{r['disjoint_check']}`",
                f"- Length-5 shortest check: `{r['shortest_check']}`",
                f"- H4 lengths 1-4: exact=`{s['h4_exact_1_4']}/512`, wrong=`{s['h4_wrong_1_4']}`",
                f"- H4 length 5: abstained=`{s['h4_abstain_5']}/128`, forced answered=`{s['h4_forced_answered_5']}/128`",
                f"- H5 length 5: exact=`{s['h5_exact_5']}/128`, paired H4-refused -> H5-exact=`{s['paired_recovered_5']}/128`",
                f"- H5 lengths 1-4: exact=`{s['h5_exact_1_4']}/512`",
                "",
                "| Length | Total | H4 Exact | H4 Abstain | H4 Tie | H4 Wrong | H4 Forced Exact | H5 Exact | H5 Abstain | H5 Tie | H5 Wrong |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for L in range(1, MAX_LENGTH + 1):
            p = r["per_length"][str(L)]
            lines.append(
                f"| {L} | {p['total']} | {p['h4_exact']} | {p['h4_abstain']} | {p['h4_tie']} | "
                f"{p['h4_wrong']} | {p['h4_forced_exact']} | {p['h5_exact']} | {p['h5_abstain']} | "
                f"{p['h5_tie']} | {p['h5_wrong']} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Limitations",
            "",
            "- Known `k=2` clusters assumed by `spectral_partition` and `fit_ridge_maps`.",
            "- Orthogonality prior built into the affinity metric and synthetic Haar dynamics.",
            "- Tiny exhaustive search over 30 (H=4) and 62 (H=5) binary sequences.",
            "- Synthetic noiseless-rollout-plus-Gaussian-observation dynamics; no claim of general uncertainty.",
            "- Cutoff `sqrt(L) * q95_higher` is heuristic with no formal coverage guarantee.",
            "- Exact plans refer to action strings, not exact matching of noisy endpoints.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    results = [run_seed(s) for s in SEEDS]
    summary = {
        "experiment": "J32-horizon",
        "backend": jax.default_backend(),
        "seeds": list(SEEDS),
        "config": {
            "dim": 12,
            "n_per_map": 96,
            "noise_std": NOISE_STD,
            "sigma": SIGMA,
            "ridge": RIDGE,
            "queries_per_length": QUERIES_PER_LENGTH,
            "max_length": MAX_LENGTH,
            "tie_atol": TIE_ATOL,
            "disjoint_atol": DISJOINT_ATOL,
            "shortest_atol": SHORTEST_ATOL,
            "cutoff_rule": "sqrt(L) * np.quantile(loo_residuals, 0.95, method='higher')",
        },
        "limitations": [
            "known k=2",
            "orthogonality prior",
            "tiny exhaustive search (30/62 plans)",
            "synthetic Haar orthogonal dynamics",
            "heuristic cutoff with no coverage guarantee",
        ],
        "all_seeds_pass": all(r["all_gates_pass"] for r in results),
        "results": results,
    }
    out_dir = Path("notes/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "horizon.json"
    md_path = out_dir / "horizon.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(summary, md_path)

    for r in results:
        s = r["summary"]
        print(
            f"seed={r['seed']} cluster={r['cluster_correct']}/{r['cluster_total']} "
            f"q95={r['base_q95_rad']:.5f} | "
            f"H4(1-4 exact={s['h4_exact_1_4']}/512 wrong={s['h4_wrong_1_4']}, "
            f"L5 abs={s['h4_abstain_5']}/128 forced={s['h4_forced_answered_5']}/128) | "
            f"H5(L5 exact={s['h5_exact_5']}/128 paired={s['paired_recovered_5']}/128, "
            f"1-4 exact={s['h5_exact_1_4']}/512) | pass={r['all_gates_pass']}"
        )
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
