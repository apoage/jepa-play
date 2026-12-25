"""Anonymous-suffix retrieval via EM mixture of two regressions (J41 / R3+R5).

Removes J40's local demo grouping: the two anisotropic local demo sets (96 each)
are concatenated and randomly permuted into 192 unlabelled (x, y) transitions.
The primary arm fits a k=2 mixture of ridge regressions using 16 independent
random restarts and exactly 30 EM rounds (ridge fit -> assign by smallest
squared prediction error, tie to lower index, no enforced balance), refits on
the final assignments, rejects degenerate restarts (min final cluster size < 12
or nonfinite fit), and selects the minimum total assigned squared residual.

All three arms (primary, labelled control, frozen random-init control) use
solve keys B = solve(W_fwd, I), J40's physical four-call policy, and identical
forward reranking. Local cluster IDs are aligned post-hoc by max demo-label
overlap (identity on tie) — never using query labels.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.hidden_suffix import (
    EXPECTED_CALLS,
    TIE_ATOL,
    JaxActionStore,
    build_local_operator,
    generate_hidden_suffix_queries,
    make_query_combinations,
    run_arm_policy,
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
    check_disjointness_jax,
    draw_paired_data,
    paired_gain_loss,
)

SEEDS = (59, 60, 61)
K_CLUSTERS = 2
N_TOTAL_DEMOS = N_LOCAL_DEMOS * K_CLUSTERS
N_RESTARTS = 16
N_EM_ROUNDS = 30
MIN_CLUSTER_SIZE = 12
PRIMARY_MIN_DEMO_ALIGNED = 183
MAX_DROP_VS_LABELLED = 4
MIN_GAIN_OVER_RANDOM = 40
ARMS = ("primary", "labelled", "random")
RESULTS_DIR = Path("notes/results")
JSON_PATH = RESULTS_DIR / "anonymous-suffix.json"
MD_PATH = RESULTS_DIR / "anonymous-suffix.md"


def _fit_masked_ridge_pair(
    x: jax.Array,
    y: jax.Array,
    labels: jax.Array,
    ridge: float = RIDGE,
) -> jax.Array:
    """Fit two ridge maps X -> Y for cluster labels in {0, 1} using JAX x64."""
    d = x.shape[1]
    eye = jnp.eye(d, dtype=jnp.float64) * ridge

    def fit_one(c: int) -> jax.Array:
        mask = (labels == c).astype(jnp.float64)[:, None]
        xm = x * mask
        xtx = xm.T @ x + eye
        xty = xm.T @ y
        return jnp.linalg.solve(xtx, xty)

    return jnp.stack([fit_one(0), fit_one(1)], axis=0)


def _assign_and_residual(
    x: jax.Array,
    y: jax.Array,
    w_pair: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Assign each row to smaller squared prediction error (tie -> lower index)."""
    preds = jnp.einsum("nd,kde->kne", x, w_pair)  # (2, N, D)
    sq_err = jnp.sum((preds - y[None, :, :]) ** 2, axis=-1)  # (2, N)
    labels = jnp.argmin(sq_err, axis=0)  # (N,), ties go to index 0
    row_err = sq_err[labels, jnp.arange(x.shape[0])]
    total_res = jnp.sum(row_err)
    return labels, total_res


def _single_restart_em(
    x: jax.Array,
    y: jax.Array,
    init_labels: jax.Array,
    ridge: float = RIDGE,
    n_rounds: int = N_EM_ROUNDS,
    min_cluster_size: int = MIN_CLUSTER_SIZE,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run exactly n_rounds of EM from init_labels, then refit final labels."""

    def body_fn(_i: int, labels: jax.Array) -> jax.Array:
        w_pair = _fit_masked_ridge_pair(x, y, labels, ridge=ridge)
        new_labels, _ = _assign_and_residual(x, y, w_pair)
        return new_labels

    final_labels = jax.lax.fori_loop(0, n_rounds, body_fn, init_labels)
    final_w = _fit_masked_ridge_pair(x, y, final_labels, ridge=ridge)
    # Score the partition used for the refit, without a further reassignment.
    assigned = jnp.einsum("nd,nde->ne", x, final_w[final_labels])
    final_res = jnp.sum((assigned - y) ** 2)

    size_0 = jnp.sum(final_labels == 0)
    size_1 = jnp.sum(final_labels == 1)
    size_ok = (size_0 >= min_cluster_size) & (size_1 >= min_cluster_size)
    finite_ok = jnp.all(jnp.isfinite(final_w)) & jnp.isfinite(final_res)
    valid = size_ok & finite_ok
    return final_labels, final_w, final_res, valid


_batched_em_jit = jax.jit(
    jax.vmap(_single_restart_em, in_axes=(None, None, 0, None, None, None)),
    static_argnums=(4,),
)


def make_initial_assignments(seed: int, n_restarts: int = N_RESTARTS) -> np.ndarray:
    """Draw n_restarts sequential permutations of [0]*96 + [1]*96."""
    rng = np.random.default_rng(seed + 10000)
    base = np.array([0] * N_LOCAL_DEMOS + [1] * N_LOCAL_DEMOS, dtype=np.int64)
    return np.stack([rng.permutation(base) for _ in range(n_restarts)], axis=0)


def fit_em_mixture(
    x_mixed: np.ndarray,
    y_mixed: np.ndarray,
    init_assignments: np.ndarray,
    ridge: float = RIDGE,
    n_rounds: int = N_EM_ROUNDS,
    min_cluster_size: int = MIN_CLUSTER_SIZE,
) -> dict[str, Any]:
    """Fit k=2 mixture via batched JAX x64 EM and select best valid restart."""
    x_j = jnp.asarray(x_mixed, dtype=jnp.float64)
    y_j = jnp.asarray(y_mixed, dtype=jnp.float64)
    inits_j = jnp.asarray(init_assignments, dtype=jnp.int64)

    all_labels, all_w, all_res, all_valid = _batched_em_jit(
        x_j, y_j, inits_j, ridge, n_rounds, min_cluster_size
    )

    valid_np = np.asarray(all_valid, dtype=bool)
    res_np = np.asarray(all_res, dtype=np.float64)
    labels_np = np.asarray(all_labels, dtype=np.int64)
    w_np = np.asarray(all_w, dtype=np.float64)

    sizes = [
        [int(np.sum(labels_np[r] == 0)), int(np.sum(labels_np[r] == 1))]
        for r in range(labels_np.shape[0])
    ]

    if not bool(jnp.any(all_valid)):
        return {
            "all_invalid": True,
            "selected_restart": None,
            "valid_restarts": 0,
            "labels": None,
            "w_fwd_pair": None,
            "selected_residual": None,
            "restart_residuals": [float(r) if np.isfinite(r) else None for r in res_np],
            "restart_valid": [bool(v) for v in valid_np],
            "restart_sizes": sizes,
        }

    masked_res = jnp.where(all_valid, all_res, jnp.inf)
    best_idx = int(jnp.argmin(masked_res))  # earliest index on tie

    return {
        "all_invalid": False,
        "selected_restart": best_idx,
        "valid_restarts": int(np.sum(valid_np)),
        "labels": labels_np[best_idx],
        "w_fwd_pair": (w_np[best_idx, 0], w_np[best_idx, 1]),
        "selected_residual": float(res_np[best_idx]),
        "restart_residuals": [float(r) if np.isfinite(r) else None for r in res_np],
        "restart_valid": [bool(v) for v in valid_np],
        "restart_sizes": sizes,
    }


def fit_from_fixed_labels(
    x_mixed: np.ndarray,
    y_mixed: np.ndarray,
    labels: np.ndarray,
    ridge: float = RIDGE,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ridge X -> Y for each cluster from fixed labels in JAX x64."""
    x_j = jnp.asarray(x_mixed, dtype=jnp.float64)
    y_j = jnp.asarray(y_mixed, dtype=jnp.float64)
    l_j = jnp.asarray(labels, dtype=jnp.int64)
    w_pair = _fit_masked_ridge_pair(x_j, y_j, l_j, ridge=ridge)
    return np.asarray(w_pair[0], dtype=np.float64), np.asarray(w_pair[1], dtype=np.float64)


def make_solve_keys(w_fwd_pair: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compute solve(W_fwd, I) for each local operator in JAX x64."""
    eye = jnp.eye(DIM, dtype=jnp.float64)
    k0 = jnp.linalg.solve(jnp.asarray(w_fwd_pair[0], dtype=jnp.float64), eye)
    k1 = jnp.linalg.solve(jnp.asarray(w_fwd_pair[1], dtype=jnp.float64), eye)
    return np.asarray(k0, dtype=np.float64), np.asarray(k1, dtype=np.float64)


def align_clusters_by_demo_overlap(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
) -> tuple[list[int], int]:
    """Align predicted cluster IDs {0, 1} to true demo labels by max overlap.

    Returns (mapping, aligned_count) where mapping[pred_id] = true_id.
    Tie resolves to identity [0, 1].
    """
    pred = np.asarray(pred_labels, dtype=np.int64)
    true = np.asarray(true_labels, dtype=np.int64)
    overlap_id = int(np.sum((pred == 0) & (true == 0)) + np.sum((pred == 1) & (true == 1)))
    overlap_swap = int(np.sum((pred == 0) & (true == 1)) + np.sum((pred == 1) & (true == 0)))
    if overlap_id >= overlap_swap:
        return [0, 1], overlap_id
    return [1, 0], overlap_swap


def score_aligned_arm(
    arm_out: dict[str, Any],
    truth: list[tuple[int, int, int]],
    opaque_to_true: dict[str, int],
    cluster_map: list[int],
) -> dict[str, Any]:
    """Score predictions after post-hoc demo-based cluster alignment."""
    correct_mask: list[bool] = []
    coverage_errors = 0
    rerank_errors = 0
    null_or_tie = 0

    for pick, returned_ids, (t_e, t_a, t_b) in zip(
        arm_out["picks"], arm_out["returned_ids"], truth, strict=True
    ):
        returned_true = {opaque_to_true[oid] for oid in returned_ids if oid is not None}
        covered = t_e in returned_true
        if pick is None:
            null_or_tie += 1
            correct_mask.append(False)
            if not covered:
                coverage_errors += 1
            else:
                rerank_errors += 1
            continue

        p_oid, p_a_raw, p_b_raw = pick
        p_e = opaque_to_true[str(p_oid)]
        p_a = cluster_map[int(p_a_raw)]
        p_b = cluster_map[int(p_b_raw)]
        is_exact = (p_e == t_e) and (p_a == t_a) and (p_b == t_b)
        correct_mask.append(is_exact)
        if not is_exact:
            if not covered:
                coverage_errors += 1
            else:
                rerank_errors += 1

    correct = int(sum(correct_mask))
    total = len(truth)
    return {
        "correct": correct,
        "total": total,
        "errors": total - correct,
        "accuracy": correct / total,
        "coverage_errors": coverage_errors,
        "rerank_errors": rerank_errors,
        "null_or_tie": null_or_tie,
        "correct_mask": correct_mask,
    }


def evaluate_seed_verdict(
    arms_out: dict[str, Any],
    disjoint_checks: dict[str, int],
    all_invalid: bool,
) -> dict[str, bool]:
    prim = arms_out["primary"]
    lab = arms_out["labelled"]
    rnd = arms_out["random"]

    not_all_invalid = not all_invalid
    demo_aligned_ge_183 = prim["demo_aligned"] >= PRIMARY_MIN_DEMO_ALIGNED
    primary_ge_120 = prim["correct"] >= PRIMARY_MIN_CORRECT
    within_4_of_labelled = prim["correct"] >= (lab["correct"] - MAX_DROP_VS_LABELLED)
    gain_over_random_ge_40 = (prim["correct"] - rnd["correct"]) >= MIN_GAIN_OVER_RANDOM
    exact_calls = all(arms_out[arm]["lookup_calls"] == EXPECTED_CALLS for arm in ARMS)
    no_collisions = all(v == 0 for v in disjoint_checks.values())

    passed = (
        not_all_invalid
        and demo_aligned_ge_183
        and primary_ge_120
        and within_4_of_labelled
        and gain_over_random_ge_40
        and exact_calls
        and no_collisions
    )
    return {
        "not_all_invalid": not_all_invalid,
        "demo_aligned_ge_183": demo_aligned_ge_183,
        "primary_ge_120": primary_ge_120,
        "within_4_of_labelled": within_4_of_labelled,
        "gain_over_random_ge_40": gain_over_random_ge_40,
        "exact_calls_512": exact_calls,
        "no_collisions": no_collisions,
        "pass": passed,
    }


def mix_local_demos(
    x_0: np.ndarray,
    y_0: np.ndarray,
    x_1: np.ndarray,
    y_1: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate both local demo sets and mix rows with default_rng(seed+9000)."""
    x_cat = np.concatenate([x_0, x_1], axis=0)
    y_cat = np.concatenate([y_0, y_1], axis=0)
    true_labels = np.array([0] * x_0.shape[0] + [1] * x_1.shape[0], dtype=np.int64)
    perm = np.random.default_rng(seed + 9000).permutation(x_cat.shape[0])
    return x_cat[perm], y_cat[perm], true_labels[perm], perm


def run_seed(seed: int) -> dict[str, Any]:
    true_ext, _true_absent, store, opaque_to_true, ext_x, ext_y = build_external_system(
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
    truth = make_query_combinations(seed)

    queries = generate_hidden_suffix_queries(
        starts=starts,
        goal_noise=goal_noise,
        true_ext_maps=true_ext,
        w_true_pair=(loc_0["w_true"], loc_1["w_true"]),
        combos=truth,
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
    inter1_check = check_disjointness_jax(
        demo_nodes, starts, queries["inter1"], queries["goals"]
    )
    inter2_check = check_disjointness_jax(
        demo_nodes, starts, queries["inter2"], queries["goals"]
    )
    disjoint_checks = {
        "start_hits": inter1_check["start_hits"],
        "inter1_hits": inter1_check["intermediate_hits"],
        "inter2_hits": inter2_check["intermediate_hits"],
        "goal_hits": inter1_check["goal_hits"],
    }

    x_mixed, y_mixed, mixed_true_labels, mix_perm = mix_local_demos(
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

    arm_labels: dict[str, np.ndarray] = {
        "primary": em_result["labels"],
        "labelled": mixed_true_labels,
        "random": init_assignments[0],
    }
    arm_w_fwd: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "primary": em_result["w_fwd_pair"],
        "labelled": fit_from_fixed_labels(x_mixed, y_mixed, mixed_true_labels, ridge=RIDGE),
        "random": fit_from_fixed_labels(x_mixed, y_mixed, init_assignments[0], ridge=RIDGE),
    }

    arms_out: dict[str, Any] = {}
    masks: dict[str, list[bool]] = {}
    for arm in ARMS:
        w_fwd_pair = arm_w_fwd[arm]
        key_pair = make_solve_keys(w_fwd_pair)
        raw = run_arm_policy(store, starts, queries["goals"], w_fwd_pair, key_pair, tie_atol=TIE_ATOL)

        cluster_map, demo_aligned = align_clusters_by_demo_overlap(
            arm_labels[arm], mixed_true_labels
        )
        scored = score_aligned_arm(raw, truth, opaque_to_true, cluster_map)
        masks[arm] = scored.pop("correct_mask")
        arms_out[arm] = {
            **scored,
            "demo_aligned": demo_aligned,
            "demo_total": N_TOTAL_DEMOS,
            "cluster_alignment": cluster_map,
            "assignments": [int(v) for v in arm_labels[arm]],
            "lookup_calls": raw["lookup_calls"],
            "mean_unique_actions": float(np.mean(raw["unique_action_counts"])),
            "mean_candidates": float(np.mean(raw["candidate_counts"])),
            "returned_ids": raw["returned_ids"],
            "picks": raw["picks"],
        }

    paired = {
        "primary_vs_labelled": paired_gain_loss(masks["primary"], masks["labelled"]),
        "primary_vs_random": paired_gain_loss(masks["primary"], masks["random"]),
        "labelled_vs_random": paired_gain_loss(masks["labelled"], masks["random"]),
    }

    verdict = evaluate_seed_verdict(arms_out, disjoint_checks, all_invalid=False)
    return {
        "seed": seed,
        "mix_perm": [int(v) for v in mix_perm],
        "mixed_true_labels": [int(v) for v in mixed_true_labels],
        "em": {
            "selected_restart": em_result["selected_restart"],
            "valid_restarts": em_result["valid_restarts"],
            "selected_residual": em_result["selected_residual"],
            "restart_residuals": em_result["restart_residuals"],
            "restart_valid": em_result["restart_valid"],
            "restart_sizes": em_result["restart_sizes"],
        },
        "truth": [[e, a, b] for e, a, b in truth],
        "opaque_to_true": opaque_to_true,
        "arms": arms_out,
        "paired": paired,
        "checks": disjoint_checks,
        "verdict": verdict,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# J41 Anonymous-Suffix Retrieval (EM Mixture of Two Regressions)",
        "",
        "R3/R5 test removing J40's local demo grouping. The two anisotropic local demo sets (96 rows each) are concatenated and shuffled into 192 unlabelled `(x, y)` transitions.",
        "",
        "## Config",
        "",
        f"- Seeds: `{list(report['config']['seeds'])}`",
        f"- Dim: `{report['config']['dim']}`, indexed external maps: `{report['config']['n_indexed']}`, demos/map: `{report['config']['n_ext_per_map']}`",
        f"- Local demos: `{report['config']['n_local_demos']}` per action (`{report['config']['n_total_demos']}` mixed), queries/seed: `{report['config']['n_queries']}`, calls/arm/seed: `{report['config']['expected_calls']}`",
        f"- Noise std: `{report['config']['noise_std']}`, ridge: `{report['config']['ridge']}`, tie atol: `{report['config']['tie_atol']}`",
        f"- EM: `k={report['config']['k_clusters']}`, `{report['config']['n_restarts']}` independent restarts (`default_rng(seed+10000)`), `{report['config']['n_em_rounds']}` rounds, min cluster size `{report['config']['min_cluster_size']}`",
        "- Mix permutation: `np.random.default_rng(seed + 9000).permutation(192)`",
        "- Query permutation: `np.random.default_rng(seed + 8000)` over all 128 `(e, a, b)` triples exactly once",
        "- Goal rule: `unit(unit(start @ true_external @ W_a @ W_b) + noise)` using J40 `draw_paired_data(seed)` and `draw_paired_data(seed + 100)` with `geomspace(0.25, 4.0, 12)` singular values and unnormalized local demo outputs.",
        "- Arms: `primary` (EM mixture), `labelled` (oracle demo grouping control), `random` (frozen first random init without reassignment). All use `solve(W_fwd, I)` keys, J40 physical 4-call policy, and identical forward reranking.",
        "- Alignment: post-hoc max demo-label overlap (identity on tie); never uses query labels.",
        "- Pass gate per seed: `primary` demo aligned `>= 183/192`, exact triples `>= 120/128`, `>= labelled - 4`, `>= random + 40`, 512 actual calls/arm, 0 collisions.",
        f"- Overall verdict: **{'PASS' if report['aggregate']['all_seeds_pass'] else 'FAIL'}** ({report['aggregate']['seeds_passed']}/{len(report['seeds'])} seeds)",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Demo Aligned | Primary | Labelled | Random | Prim - Lab | Prim - Rnd | Cov/Rerank | Valid Restarts | Calls | Coll | Verdict |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for s in report["seeds"]:
        p = s["arms"]["primary"]
        la = s["arms"]["labelled"]
        rn = s["arms"]["random"]
        pl = s["paired"]["primary_vs_labelled"]["net"]
        pr = s["paired"]["primary_vs_random"]["net"]
        calls = f"{p['lookup_calls']}/{la['lookup_calls']}/{rn['lookup_calls']}"
        coll = sum(s["checks"].values())
        v = "PASS" if s["verdict"]["pass"] else "FAIL"
        lines.append(
            f"| {s['seed']} | {p['demo_aligned']}/192 | {p['correct']}/128 | {la['correct']}/128 | {rn['correct']}/128 | "
            f"{pl:+d} | {pr:+d} | {p['coverage_errors']}/{p['rerank_errors']} | "
            f"{s['em']['valid_restarts']}/{report['config']['n_restarts']} | {calls} | {coll} | **{v}** |"
        )

    lines.extend([
        "",
        "## Aggregate",
        "",
        f"- `primary` demo aligned: `{report['aggregate']['primary_demo_aligned']}`",
        f"- `primary` exact triples: `{report['aggregate']['primary']['counts']}` (mean `{report['aggregate']['primary']['mean_correct']:.2f}`)",
        f"- `labelled` exact triples: `{report['aggregate']['labelled']['counts']}` (mean `{report['aggregate']['labelled']['mean_correct']:.2f}`)",
        f"- `random` exact triples: `{report['aggregate']['random']['counts']}` (mean `{report['aggregate']['random']['mean_correct']:.2f}`)",
        f"- `primary - labelled`: `{report['aggregate']['primary_vs_labelled_net']}`",
        f"- `primary - random`: `{report['aggregate']['primary_vs_random_net']}`",
        "",
        "## Reproduction",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.anonymous_suffix",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_anonymous_suffix.py",
        "```",
        "",
        "## Costs & Limitations",
        "",
        "- Cost: 16 restarts × 30 EM rounds (batched JAX x64 on 192×12) + 3 × 512 physical linear-scan lookups (32 maps each).",
        "- Synthetic known `k=2` and fixed length-2 suffix grammar.",
        "- Linear scan over opaque store (no approximate index).",
        "- Unnormalized local demo outputs expose operator scale during fitting.",
        "- No open-set claim (fixed 2 local operators, invertible maps).",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    seed_reports = [run_seed(seed) for seed in SEEDS]

    aggregate: dict[str, Any] = {
        "seeds_passed": sum(1 for s in seed_reports if s["verdict"]["pass"]),
        "all_seeds_pass": all(s["verdict"]["pass"] for s in seed_reports),
        "primary_demo_aligned": [s["arms"]["primary"]["demo_aligned"] for s in seed_reports],
        "primary_vs_labelled_net": [
            s["paired"]["primary_vs_labelled"]["net"] for s in seed_reports
        ],
        "primary_vs_random_net": [
            s["paired"]["primary_vs_random"]["net"] for s in seed_reports
        ],
    }
    for arm in ARMS:
        counts = [s["arms"][arm]["correct"] for s in seed_reports]
        aggregate[arm] = {
            "counts": counts,
            "mean_correct": float(np.mean(counts)),
            "min_correct": int(np.min(counts)),
            "max_correct": int(np.max(counts)),
        }

    report = {
        "experiment": "J41-anonymous-suffix",
        "config": {
            "seeds": list(SEEDS),
            "dim": DIM,
            "n_indexed": N_INDEXED,
            "n_ext_per_map": N_EXT_PER_MAP,
            "n_local_demos": N_LOCAL_DEMOS,
            "n_total_demos": N_TOTAL_DEMOS,
            "n_queries": N_QUERIES,
            "expected_calls": EXPECTED_CALLS,
            "noise_std": NOISE_STD,
            "ridge": RIDGE,
            "disjoint_atol": DISJOINT_ATOL,
            "tie_atol": TIE_ATOL,
            "k_clusters": K_CLUSTERS,
            "n_restarts": N_RESTARTS,
            "n_em_rounds": N_EM_ROUNDS,
            "min_cluster_size": MIN_CLUSTER_SIZE,
            "primary_min_demo_aligned": PRIMARY_MIN_DEMO_ALIGNED,
            "primary_min_correct": PRIMARY_MIN_CORRECT,
            "max_drop_vs_labelled": MAX_DROP_VS_LABELLED,
            "min_gain_over_random": MIN_GAIN_OVER_RANDOM,
            "aniso_scales": list(ANISO_SCALES),
            "y_normalized_during_fit": False,
        },
        "aggregate": aggregate,
        "seeds": seed_reports,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    MD_PATH.write_text(render_markdown(report), encoding="utf-8")

    for s in seed_reports:
        p = s["arms"]["primary"]
        la = s["arms"]["labelled"]
        rn = s["arms"]["random"]
        print(
            f"seed={s['seed']} aligned={p['demo_aligned']}/192 "
            f"primary={p['correct']}/128 labelled={la['correct']}/128 "
            f"random={rn['correct']}/128 "
            f"valid={s['em']['valid_restarts']}/{N_RESTARTS} "
            f"calls={p['lookup_calls']} coll={sum(s['checks'].values())} "
            f"pass={s['verdict']['pass']}"
        )
    print(f"Wrote {JSON_PATH} and {MD_PATH}")


if __name__ == "__main__":
    main()
