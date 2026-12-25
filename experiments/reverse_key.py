"""Reverse-key retrieval through anisotropic suffix dynamics (J39 / R5).

Diagnostic with a known local suffix: isolate backward retrieval through one
learned local operator W when transpose (W_fwd.T) is no longer the inverse.
Compares three query-key operators B applied as (start, unit(goal @ B)) in a
single physical top-1 lookup against an opaque 32-entry linear-scan store:
  - reverse_ridge (primary): independently fitted ridge map y -> x
  - forward_transpose (baseline): forward_fit.T
  - forward_solve (diagnostic control): solve(forward_fit, I)

No claim of discovery or autonomous planning. Magnitude of y = x @ W + noise is
available during local operator fitting (outputs y are intentionally
unnormalized).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.hidden_maps import haar_orthogonal
from experiments.missing_action import (
    ActionStore,
    build_external_system,
    fit_single_ridge_map,
)

SEEDS = (53, 54, 55)
DIM = 12
N_INDEXED = 32
N_EXT_PER_MAP = 96
N_LOCAL_DEMOS = 96
N_QUERIES = 128
NOISE_STD = 0.01
RIDGE = 0.001
DISJOINT_ATOL = 1e-5
ANISO_SCALES = tuple(np.geomspace(0.25, 4.0, DIM).tolist())
ORTHO_SCALES = tuple(np.ones(DIM).tolist())
PRIMARY_MIN_CORRECT = 120
MIN_GAIN_OVER_TRANSPOSE = 12
ARMS = ("reverse_ridge", "forward_transpose", "forward_solve")
RESULTS_DIR = Path("notes/results")
JSON_PATH = RESULTS_DIR / "reverse-key.json"
MD_PATH = RESULTS_DIR / "reverse-key.md"


def _unit_rows_jax(x: jax.Array) -> jax.Array:
    norms = jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-30)
    return x / norms


def _unit_vec_jax(x: jax.Array) -> jax.Array:
    norm = jnp.maximum(jnp.linalg.norm(x), 1e-30)
    return x / norm


def check_disjointness_jax(
    demo_nodes: np.ndarray,
    starts: np.ndarray,
    intermediates: np.ndarray,
    goals: np.ndarray,
    atol: float = DISJOINT_ATOL,
) -> dict[str, int]:
    """Verify no demo node matches any start, intermediate, or goal within atol."""
    nodes = jnp.asarray(demo_nodes, dtype=jnp.float64)

    def _count_hits(pts_np: np.ndarray) -> int:
        pts = jnp.asarray(pts_np, dtype=jnp.float64)
        if pts.shape[0] == 0:
            return 0
        hits = 0
        for i in range(0, pts.shape[0], 64):
            chunk = pts[i : i + 64]
            diffs = jnp.max(jnp.abs(chunk[:, None, :] - nodes[None, :, :]), axis=-1)
            hits += int(jnp.sum(jnp.min(diffs, axis=1) <= atol))
        return hits

    return {
        "start_hits": _count_hits(starts),
        "intermediate_hits": _count_hits(intermediates),
        "goal_hits": _count_hits(goals),
    }


def draw_paired_data(seed: int) -> dict[str, np.ndarray]:
    """Draw all random arrays shared across anisotropic and orthogonal conditions."""
    rng = np.random.default_rng(seed + 7000)
    u = haar_orthogonal(rng, DIM)
    v = haar_orthogonal(rng, DIM)

    # Fresh local operator demo inputs and additive noise (y unnormalized).
    x_local = np.asarray(
        _unit_rows_jax(jnp.asarray(rng.standard_normal((N_LOCAL_DEMOS, DIM)), dtype=jnp.float64)),
        dtype=np.float64,
    )
    local_noise = NOISE_STD * rng.standard_normal((N_LOCAL_DEMOS, DIM))

    # Fresh query starts, additive goal noises, and balanced permuted labels.
    starts = np.asarray(
        _unit_rows_jax(jnp.asarray(rng.standard_normal((N_QUERIES, DIM)), dtype=jnp.float64)),
        dtype=np.float64,
    )
    goal_noise = NOISE_STD * rng.standard_normal((N_QUERIES, DIM))
    base_labels = np.repeat(np.arange(N_INDEXED, dtype=np.int64), N_QUERIES // N_INDEXED)
    labels = rng.permutation(base_labels)

    return {
        "u": u,
        "v": v,
        "x_local": x_local,
        "local_noise": local_noise,
        "starts": starts,
        "goal_noise": goal_noise,
        "labels": labels,
    }


def build_condition(
    paired: dict[str, np.ndarray],
    scales: tuple[float, ...],
    true_ext_maps: np.ndarray,
) -> dict[str, Any]:
    """Construct one condition (anisotropic or orthogonal) from paired draws."""
    u = jnp.asarray(paired["u"], dtype=jnp.float64)
    v = jnp.asarray(paired["v"], dtype=jnp.float64)
    s = jnp.asarray(scales, dtype=jnp.float64)
    w = u @ jnp.diag(s) @ v

    # Unnormalized outputs y = x @ W + noise (magnitude available during fitting).
    x_local = jnp.asarray(paired["x_local"], dtype=jnp.float64)
    local_noise = jnp.asarray(paired["local_noise"], dtype=jnp.float64)
    y_local = x_local @ w + local_noise

    w_fwd = jnp.asarray(
        fit_single_ridge_map(np.asarray(x_local), np.asarray(y_local), ridge=RIDGE),
        dtype=jnp.float64,
    )
    w_rev = jnp.asarray(
        fit_single_ridge_map(np.asarray(y_local), np.asarray(x_local), ridge=RIDGE),
        dtype=jnp.float64,
    )
    w_solve = jnp.linalg.solve(w_fwd, jnp.eye(DIM, dtype=jnp.float64))

    # Query rollouts in JAX x64.
    starts = jnp.asarray(paired["starts"], dtype=jnp.float64)
    goal_noise = jnp.asarray(paired["goal_noise"], dtype=jnp.float64)
    labels = np.asarray(paired["labels"], dtype=np.int64)
    ext = jnp.asarray(true_ext_maps, dtype=jnp.float64)

    intermediates = jnp.einsum("nd,nde->ne", starts, ext[labels])
    noiseless_goals = _unit_rows_jax(intermediates @ w)
    goals = _unit_rows_jax(noiseless_goals + goal_noise)

    # Diagnostic condition numbers and inverse residuals.
    fwd_err = float(jnp.linalg.norm(w_fwd - w))
    rev_vs_inv = float(jnp.linalg.norm(w_rev - jnp.linalg.inv(w)))
    trans_vs_inv = float(jnp.linalg.norm(w_fwd.T - jnp.linalg.inv(w)))
    solve_vs_inv = float(jnp.linalg.norm(w_solve - jnp.linalg.inv(w)))

    return {
        "y_local": np.asarray(y_local, dtype=np.float64),
        "keys": {
            "reverse_ridge": np.asarray(w_rev, dtype=jnp.float64),
            "forward_transpose": np.asarray(w_fwd.T, dtype=jnp.float64),
            "forward_solve": np.asarray(w_solve, dtype=jnp.float64),
        },
        "intermediates": np.asarray(intermediates, dtype=jnp.float64),
        "goals": np.asarray(goals, dtype=np.float64),
        "diagnostics": {
            "cond_true_w": float(jnp.linalg.cond(w)),
            "cond_fwd": float(jnp.linalg.cond(w_fwd)),
            "fwd_fro_err": fwd_err,
            "rev_vs_inv_fro": rev_vs_inv,
            "trans_vs_inv_fro": trans_vs_inv,
            "solve_vs_inv_fro": solve_vs_inv,
        },
    }


def run_retrieval_policy(
    store: ActionStore,
    starts: np.ndarray,
    goals: np.ndarray,
    key_op: np.ndarray,
) -> tuple[list[str | None], int]:
    """Run one physical top-1 lookup per query with no access to truth or ID maps."""
    store.reset_counter()
    key_j = jnp.asarray(key_op, dtype=jnp.float64)
    starts_j = jnp.asarray(starts, dtype=jnp.float64)
    goals_j = jnp.asarray(goals, dtype=jnp.float64)

    decisions: list[str | None] = []
    for i in range(starts_j.shape[0]):
        desired_out = _unit_vec_jax(goals_j[i] @ key_j)
        hit = store.lookup(np.asarray(starts_j[i]), np.asarray(desired_out))
        decisions.append(None if hit is None else hit[0])
    return decisions, int(store.lookup_calls)


def score_decisions(
    decisions: list[str | None],
    truth: np.ndarray,
    opaque_to_true: dict[str, int],
) -> dict[str, Any]:
    """Align opaque decisions to true labels only after policy execution."""
    correct_mask: list[bool] = []
    misses = 0
    for dec, t in zip(decisions, truth, strict=True):
        if dec is None:
            misses += 1
            correct_mask.append(False)
        else:
            correct_mask.append(opaque_to_true[dec] == int(t))
    correct = int(sum(correct_mask))
    return {
        "correct": correct,
        "total": len(decisions),
        "misses_or_ties": misses,
        "errors": len(decisions) - correct,
        "accuracy": correct / len(decisions),
        "correct_mask": correct_mask,
    }


def paired_gain_loss(
    primary_mask: list[bool],
    baseline_mask: list[bool],
) -> dict[str, int]:
    gains = sum(1 for p, b in zip(primary_mask, baseline_mask, strict=True) if p and not b)
    losses = sum(1 for p, b in zip(primary_mask, baseline_mask, strict=True) if not p and b)
    both_correct = sum(1 for p, b in zip(primary_mask, baseline_mask, strict=True) if p and b)
    both_wrong = sum(1 for p, b in zip(primary_mask, baseline_mask, strict=True) if not p and not b)
    return {
        "gains": gains,
        "losses": losses,
        "net": gains - losses,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
    }


def evaluate_seed_verdict(
    cond_results: dict[str, Any],
    disjoint_checks: dict[str, dict[str, int]],
) -> dict[str, bool]:
    aniso = cond_results["anisotropic"]
    ortho = cond_results["orthogonal"]
    aniso_prim = aniso["arms"]["reverse_ridge"]["correct"]
    aniso_trans = aniso["arms"]["forward_transpose"]["correct"]
    ortho_prim = ortho["arms"]["reverse_ridge"]["correct"]
    ortho_trans = ortho["arms"]["forward_transpose"]["correct"]

    no_collisions = all(
        all(v == 0 for v in checks.values())
        for checks in disjoint_checks.values()
    )
    exact_calls = all(
        cond_results[c]["arms"][a]["lookup_calls"] == N_QUERIES
        for c in ("anisotropic", "orthogonal")
        for a in ARMS
    )
    aniso_primary_ge_120 = aniso_prim >= PRIMARY_MIN_CORRECT
    aniso_gain_ge_12 = (aniso_prim - aniso_trans) >= MIN_GAIN_OVER_TRANSPOSE
    ortho_primary_ge_120 = ortho_prim >= PRIMARY_MIN_CORRECT
    ortho_transpose_ge_120 = ortho_trans >= PRIMARY_MIN_CORRECT

    passed = (
        aniso_primary_ge_120
        and aniso_gain_ge_12
        and ortho_primary_ge_120
        and ortho_transpose_ge_120
        and no_collisions
        and exact_calls
    )
    return {
        "aniso_primary_ge_120": aniso_primary_ge_120,
        "aniso_gain_ge_12": aniso_gain_ge_12,
        "ortho_primary_ge_120": ortho_primary_ge_120,
        "ortho_transpose_ge_120": ortho_transpose_ge_120,
        "no_collisions": no_collisions,
        "exact_calls": exact_calls,
        "pass": passed,
    }


def run_seed(seed: int) -> dict[str, Any]:
    true_ext, _true_absent, store, opaque_to_true, ext_x, ext_y = build_external_system(
        seed, dim=DIM, n_indexed=N_INDEXED, n_per_map=N_EXT_PER_MAP,
        noise_std=NOISE_STD, ridge=RIDGE,
    )
    paired = draw_paired_data(seed)
    truth = paired["labels"]

    cond_specs = (
        ("anisotropic", ANISO_SCALES),
        ("orthogonal", ORTHO_SCALES),
    )
    cond_results: dict[str, Any] = {}
    disjoint_checks: dict[str, dict[str, int]] = {}

    for cond_name, scales in cond_specs:
        cond = build_condition(paired, scales, true_ext)
        demo_nodes = np.concatenate(
            [ext_x, ext_y, paired["x_local"], cond["y_local"]], axis=0
        )
        disjoint_checks[cond_name] = check_disjointness_jax(
            demo_nodes, paired["starts"], cond["intermediates"], cond["goals"]
        )

        arms_out: dict[str, Any] = {}
        masks: dict[str, list[bool]] = {}
        for arm in ARMS:
            decisions, calls = run_retrieval_policy(
                store, paired["starts"], cond["goals"], cond["keys"][arm]
            )
            scored = score_decisions(decisions, truth, opaque_to_true)
            masks[arm] = scored.pop("correct_mask")
            arms_out[arm] = {
                **scored,
                "lookup_calls": calls,
                "decisions": decisions,
            }

        cond_results[cond_name] = {
            "diagnostics": cond["diagnostics"],
            "arms": arms_out,
            "paired_vs_transpose": {
                "reverse_ridge": paired_gain_loss(masks["reverse_ridge"], masks["forward_transpose"]),
                "forward_solve": paired_gain_loss(masks["forward_solve"], masks["forward_transpose"]),
            },
            "paired_reverse_vs_solve": paired_gain_loss(masks["reverse_ridge"], masks["forward_solve"]),
        }

    verdict = evaluate_seed_verdict(cond_results, disjoint_checks)
    return {
        "seed": seed,
        "truth": [int(t) for t in truth],
        "opaque_to_true": opaque_to_true,
        "conditions": cond_results,
        "checks": disjoint_checks,
        "verdict": verdict,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# J39 Reverse-Key Retrieval Diagnostic",
        "",
        "R5 diagnostic isolating backward retrieval through one known local suffix `W = U diag(s) V` when transpose (`W_fwd.T`) is no longer the inverse.",
        "Magnitude of `y = x @ W + noise` is intentionally available during local operator fitting (outputs `y` are unnormalized).",
        "",
        "## Config",
        "",
        f"- Seeds: `{list(report['config']['seeds'])}`",
        f"- Dim: `{report['config']['dim']}`, indexed external maps: `{report['config']['n_indexed']}`, demos/map: `{report['config']['n_ext_per_map']}`",
        f"- Local demos: `{report['config']['n_local_demos']}`, queries/condition: `{report['config']['n_queries']}`, noise std: `{report['config']['noise_std']}`, ridge: `{report['config']['ridge']}`",
        f"- Anisotropic singular values: `geomspace(0.25, 4.0, 12)`",
        f"- Orthogonal control singular values: `ones(12)`",
        f"- Pass gate per seed: aniso `reverse_ridge >= 120/128` AND `>= +12` over `forward_transpose`, ortho `reverse_ridge >= 120/128` AND `forward_transpose >= 120/128`, 0 collisions, 128 calls/arm/condition.",
        f"- Overall verdict: **{'PASS' if report['aggregate']['all_seeds_pass'] else 'FAIL'}** ({report['aggregate']['seeds_passed']}/{len(report['seeds'])} seeds)",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Condition | reverse_ridge | forward_transpose | forward_solve (diag) | rev - trans (gains/losses) | Calls/arm | Collisions |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["seeds"]:
        for cond_name in ("anisotropic", "orthogonal"):
            c = s["conditions"][cond_name]
            rr = c["arms"]["reverse_ridge"]
            ft = c["arms"]["forward_transpose"]
            fs = c["arms"]["forward_solve"]
            gl = c["paired_vs_transpose"]["reverse_ridge"]
            calls = f"{rr['lookup_calls']}/{ft['lookup_calls']}/{fs['lookup_calls']}"
            coll = sum(s["checks"][cond_name].values())
            lines.append(
                f"| {s['seed']} | {cond_name} | {rr['correct']}/128 | {ft['correct']}/128 | "
                f"{fs['correct']}/128 | {gl['net']:+d} (+{gl['gains']}/-{gl['losses']}) | {calls} | {coll} |"
            )

    lines.extend([
        "",
        "## Verdicts",
        "",
        "| Seed | aniso_rev >= 120 | aniso_gain >= 12 | ortho_rev >= 120 | ortho_trans >= 120 | no_collisions | exact_calls | PASS |",
        "|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])
    for s in report["seeds"]:
        v = s["verdict"]
        lines.append(
            f"| {s['seed']} | {v['aniso_primary_ge_120']} | {v['aniso_gain_ge_12']} | "
            f"{v['ortho_primary_ge_120']} | {v['ortho_transpose_ge_120']} | "
            f"{v['no_collisions']} | {v['exact_calls']} | **{'PASS' if v['pass'] else 'FAIL'}** |"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "- Linear scan over 32 indexed external actions per query.",
        "- Fixed, known single-step local suffix grammar (no discovery or autonomous planning).",
        "- No abstention or calibration study; tie/miss counts as error.",
        "- Assumes invertible `W` and unnormalized outputs exposing scale during local fitting.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    seed_reports = [run_seed(seed) for seed in SEEDS]

    aggregate: dict[str, Any] = {
        "seeds_passed": sum(1 for s in seed_reports if s["verdict"]["pass"]),
        "all_seeds_pass": all(s["verdict"]["pass"] for s in seed_reports),
    }
    for cond_name in ("anisotropic", "orthogonal"):
        agg_cond: dict[str, Any] = {}
        for arm in ARMS:
            counts = [s["conditions"][cond_name]["arms"][arm]["correct"] for s in seed_reports]
            agg_cond[arm] = {
                "counts": counts,
                "mean_correct": float(np.mean(counts)),
                "min_correct": int(np.min(counts)),
                "max_correct": int(np.max(counts)),
            }
        nets = [
            s["conditions"][cond_name]["paired_vs_transpose"]["reverse_ridge"]["net"]
            for s in seed_reports
        ]
        agg_cond["reverse_vs_transpose_net"] = nets
        aggregate[cond_name] = agg_cond

    report = {
        "experiment": "J39-reverse-key",
        "config": {
            "seeds": list(SEEDS),
            "dim": DIM,
            "n_indexed": N_INDEXED,
            "n_ext_per_map": N_EXT_PER_MAP,
            "n_local_demos": N_LOCAL_DEMOS,
            "n_queries": N_QUERIES,
            "noise_std": NOISE_STD,
            "ridge": RIDGE,
            "disjoint_atol": DISJOINT_ATOL,
            "primary_min_correct": PRIMARY_MIN_CORRECT,
            "min_gain_over_transpose": MIN_GAIN_OVER_TRANSPOSE,
            "aniso_scales": list(ANISO_SCALES),
            "ortho_scales": list(ORTHO_SCALES),
            "y_normalized_during_fit": False,
        },
        "aggregate": aggregate,
        "seeds": seed_reports,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    MD_PATH.write_text(render_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
