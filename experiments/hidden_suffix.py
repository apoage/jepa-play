"""Hidden-suffix retrieval and forward reranking through anisotropic actions (J40 / R5).

Given two distinct learned anisotropic local operators W_0, W_1 (same singular
value spectrum as J39, separate labelled demo sets, unnormalized outputs y) and
a noisy goal g = unit(unit(start @ E @ W_a @ W_b) + noise), each arm issues 4
physical top-1 lookups (one per suffix hypothesis (a, b) in {0,1}^2) with
desired output unit(goal @ B_b @ B_a). Opaque returned actions are deduplicated
and crossed with all 4 suffixes, then reranked by cosine similarity of the
fitted forward rollout start @ W_e @ W_fwd_a @ W_fwd_b with goal.

Arms:
  - forward_solve (primary): B = solve(W_fwd, I)
  - reverse_ridge (diagnostic control): independently fitted ridge map y -> x
  - forward_transpose (baseline control): B = W_fwd.T

No labels, truth, true maps, or store ordering are exposed to any arm.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.missing_action import ActionStore, build_external_system, fit_single_ridge_map
from experiments.reverse_key import (
    ANISO_SCALES,
    DIM,
    DISJOINT_ATOL,
    MIN_GAIN_OVER_TRANSPOSE,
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
    paired_gain_loss,
)

SEEDS = (56, 57, 58)
SUFFIXES: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
CALLS_PER_QUERY = len(SUFFIXES)
EXPECTED_CALLS = N_QUERIES * CALLS_PER_QUERY
TIE_ATOL = 1e-12
ARMS = ("forward_solve", "reverse_ridge", "forward_transpose")
RESULTS_DIR = Path("notes/results")
JSON_PATH = RESULTS_DIR / "hidden-suffix.json"
MD_PATH = RESULTS_DIR / "hidden-suffix.md"


@jax.jit
def _unique_winner(scores, atol):
    tied = jnp.abs(scores - jnp.max(scores)) <= atol
    return jnp.where(jnp.sum(tied) == 1, jnp.argmax(tied), -1)


class JaxActionStore(ActionStore):
    """Keep the original opaque linear scan, including tie resolution, on device."""

    @classmethod
    def from_store(cls, store):
        return cls(store._opaque_ids, store._maps, store._tie_atol)

    def lookup(self, desired_in, desired_out):
        self.lookup_calls += 1
        x = _unit_vec_jax(jnp.asarray(desired_in, dtype=jnp.float64))
        y = _unit_vec_jax(jnp.asarray(desired_out, dtype=jnp.float64))
        preds = jnp.einsum("d,kde->ke", x, self._maps)
        scores = (preds @ y) / jnp.maximum(jnp.linalg.norm(preds, axis=-1), 1e-30)
        idx = int(_unique_winner(scores, self._tie_atol))
        if idx < 0:
            return None
        return self._opaque_ids[idx], np.asarray(self._maps[idx])


def build_local_operator(
    paired: dict[str, np.ndarray],
    scales: tuple[float, ...] = ANISO_SCALES,
) -> dict[str, Any]:
    """Construct one anisotropic local operator and its fitted forward/key maps."""
    u = jnp.asarray(paired["u"], dtype=jnp.float64)
    v = jnp.asarray(paired["v"], dtype=jnp.float64)
    s = jnp.asarray(scales, dtype=jnp.float64)
    w_true = u @ jnp.diag(s) @ v

    x_local = jnp.asarray(paired["x_local"], dtype=jnp.float64)
    local_noise = jnp.asarray(paired["local_noise"], dtype=jnp.float64)
    y_local = x_local @ w_true + local_noise

    w_fwd = jnp.asarray(
        fit_single_ridge_map(np.asarray(x_local), np.asarray(y_local), ridge=RIDGE),
        dtype=jnp.float64,
    )
    w_rev = jnp.asarray(
        fit_single_ridge_map(np.asarray(y_local), np.asarray(x_local), ridge=RIDGE),
        dtype=jnp.float64,
    )
    w_solve = jnp.linalg.solve(w_fwd, jnp.eye(DIM, dtype=jnp.float64))

    return {
        "w_true": w_true,
        "y_local": np.asarray(y_local, dtype=np.float64),
        "w_fwd": np.asarray(w_fwd, dtype=np.float64),
        "keys": {
            "forward_solve": np.asarray(w_solve, dtype=np.float64),
            "reverse_ridge": np.asarray(w_rev, dtype=np.float64),
            "forward_transpose": np.asarray(w_fwd.T, dtype=np.float64),
        },
        "diagnostics": {
            "cond_true_w": float(jnp.linalg.cond(w_true)),
            "cond_fwd": float(jnp.linalg.cond(w_fwd)),
            "fwd_fro_err": float(jnp.linalg.norm(w_fwd - w_true)),
            "solve_vs_inv_fro": float(jnp.linalg.norm(w_solve - jnp.linalg.inv(w_true))),
            "rev_vs_inv_fro": float(jnp.linalg.norm(w_rev - jnp.linalg.inv(w_true))),
            "trans_vs_inv_fro": float(jnp.linalg.norm(w_fwd.T - jnp.linalg.inv(w_true))),
        },
    }


def make_query_combinations(seed: int) -> list[tuple[int, int, int]]:
    """Permute all 128 (external, a, b) combinations exactly once."""
    rng = np.random.default_rng(seed + 8000)
    combos = [
        (e, a, b)
        for e in range(N_INDEXED)
        for a in (0, 1)
        for b in (0, 1)
    ]
    perm = rng.permutation(len(combos))
    return [combos[int(i)] for i in perm]


def generate_hidden_suffix_queries(
    starts: np.ndarray,
    goal_noise: np.ndarray,
    true_ext_maps: np.ndarray,
    w_true_pair: tuple[jax.Array, jax.Array],
    combos: list[tuple[int, int, int]],
) -> dict[str, np.ndarray]:
    """Roll out goal = unit(unit(start @ E @ W_a @ W_b) + noise) in JAX x64."""
    starts_j = jnp.asarray(starts, dtype=jnp.float64)
    noise_j = jnp.asarray(goal_noise, dtype=jnp.float64)
    ext_j = jnp.asarray(true_ext_maps, dtype=jnp.float64)
    w_local = jnp.stack([w_true_pair[0], w_true_pair[1]], axis=0)

    e_idx = np.asarray([c[0] for c in combos], dtype=np.int64)
    a_idx = np.asarray([c[1] for c in combos], dtype=np.int64)
    b_idx = np.asarray([c[2] for c in combos], dtype=np.int64)

    inter1 = jnp.einsum("nd,nde->ne", starts_j, ext_j[e_idx])
    inter2 = jnp.einsum("nd,nde->ne", inter1, w_local[a_idx])
    raw_goal = jnp.einsum("nd,nde->ne", inter2, w_local[b_idx])
    goals = _unit_rows_jax(_unit_rows_jax(raw_goal) + noise_j)

    return {
        "inter1": np.asarray(inter1, dtype=np.float64),
        "inter2": np.asarray(inter2, dtype=np.float64),
        "goals": np.asarray(goals, dtype=np.float64),
    }


def cosine_sim_jax(a: jax.Array, b: jax.Array) -> jax.Array:
    """Cosine similarity between two vectors in JAX x64."""
    a_u = _unit_vec_jax(a)
    b_u = _unit_vec_jax(b)
    return jnp.dot(a_u, b_u)


def select_plan_for_query(
    start: np.ndarray,
    goal: np.ndarray,
    returned_entries: dict[str, np.ndarray],
    w_fwd_pair: tuple[np.ndarray, np.ndarray],
    tie_atol: float = TIE_ATOL,
) -> tuple[tuple[str, int, int] | None, int]:
    """Rerank deduplicated opaque actions crossed with all 4 suffixes.

    Returns (best_plan, n_candidates) where best_plan is (opaque_id, a, b) or
    None when there are no candidates or distinct plans tie within tie_atol.
    """
    if not returned_entries:
        return None, 0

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

    idx = int(_unique_winner(jnp.stack(scores), tie_atol))
    return (None if idx < 0 else plans[idx]), len(plans)


def run_arm_policy(
    store: ActionStore,
    starts: np.ndarray,
    goals: np.ndarray,
    w_fwd_pair: tuple[np.ndarray, np.ndarray],
    key_pair: tuple[np.ndarray, np.ndarray],
    tie_atol: float = TIE_ATOL,
) -> dict[str, Any]:
    """Execute one arm using only fitted local maps, starts, goals, and lookup."""
    store.reset_counter()
    starts_j = jnp.asarray(starts, dtype=jnp.float64)
    goals_j = jnp.asarray(goals, dtype=jnp.float64)
    key_j = (
        jnp.asarray(key_pair[0], dtype=jnp.float64),
        jnp.asarray(key_pair[1], dtype=jnp.float64),
    )

    all_returned_ids: list[list[str | None]] = []
    picks: list[list[str | int] | None] = []
    unique_action_counts: list[int] = []
    candidate_counts: list[int] = []

    for i in range(starts_j.shape[0]):
        s_i = starts_j[i]
        g_i = goals_j[i]
        returned_ids: list[str | None] = []
        unique_entries: dict[str, np.ndarray] = {}

        for a, b in SUFFIXES:
            # Noncommuting reverse order: invert W_b first, then W_a.
            desired_out = _unit_vec_jax(g_i @ key_j[b] @ key_j[a])
            hit = store.lookup(np.asarray(s_i), np.asarray(desired_out))
            if hit is None:
                returned_ids.append(None)
            else:
                oid, w_e = hit
                returned_ids.append(oid)
                if oid not in unique_entries:
                    unique_entries[oid] = w_e

        plan, n_cands = select_plan_for_query(
            np.asarray(s_i),
            np.asarray(g_i),
            unique_entries,
            w_fwd_pair,
            tie_atol=tie_atol,
        )
        all_returned_ids.append(returned_ids)
        unique_action_counts.append(len(unique_entries))
        candidate_counts.append(n_cands)
        if plan is None:
            picks.append(None)
        else:
            picks.append([plan[0], int(plan[1]), int(plan[2])])

    return {
        "lookup_calls": int(store.lookup_calls),
        "returned_ids": all_returned_ids,
        "picks": picks,
        "unique_action_counts": unique_action_counts,
        "candidate_counts": candidate_counts,
    }


def score_arm(
    arm_out: dict[str, Any],
    truth: list[tuple[int, int, int]],
    opaque_to_true: dict[str, int],
) -> dict[str, Any]:
    """Score predictions after aligning opaque IDs post-hoc."""
    correct_mask: list[bool] = []
    coverage_errors = 0
    rerank_errors = 0
    null_or_tie = 0

    for pick, returned_ids, (t_e, t_a, t_b) in zip(
        arm_out["picks"], arm_out["returned_ids"], truth, strict=True
    ):
        returned_true = {
            opaque_to_true[oid] for oid in returned_ids if oid is not None
        }
        covered = t_e in returned_true
        if pick is None:
            null_or_tie += 1
            correct_mask.append(False)
            if not covered:
                coverage_errors += 1
            else:
                rerank_errors += 1
            continue

        p_oid, p_a, p_b = pick
        p_e = opaque_to_true[str(p_oid)]
        is_exact = (p_e == t_e) and (int(p_a) == t_a) and (int(p_b) == t_b)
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
) -> dict[str, bool]:
    prim = arms_out["forward_solve"]["correct"]
    trans = arms_out["forward_transpose"]["correct"]
    primary_ge_120 = prim >= PRIMARY_MIN_CORRECT
    gain_ge_12 = (prim - trans) >= MIN_GAIN_OVER_TRANSPOSE
    exact_calls = all(
        arms_out[arm]["lookup_calls"] == EXPECTED_CALLS for arm in ARMS
    )
    no_collisions = all(v == 0 for v in disjoint_checks.values())
    passed = primary_ge_120 and gain_ge_12 and exact_calls and no_collisions
    return {
        "primary_ge_120": primary_ge_120,
        "gain_over_transpose_ge_12": gain_ge_12,
        "exact_calls_512": exact_calls,
        "no_collisions": no_collisions,
        "pass": passed,
    }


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

    # Reuse first draw starts and goal_noise only.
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

    w_fwd_pair = (loc_0["w_fwd"], loc_1["w_fwd"])
    arms_out: dict[str, Any] = {}
    masks: dict[str, list[bool]] = {}
    for arm in ARMS:
        key_pair = (loc_0["keys"][arm], loc_1["keys"][arm])
        raw = run_arm_policy(store, starts, queries["goals"], w_fwd_pair, key_pair)
        scored = score_arm(raw, truth, opaque_to_true)
        masks[arm] = scored.pop("correct_mask")
        arms_out[arm] = {
            **scored,
            "lookup_calls": raw["lookup_calls"],
            "mean_unique_actions": float(np.mean(raw["unique_action_counts"])),
            "mean_candidates": float(np.mean(raw["candidate_counts"])),
            "returned_ids": raw["returned_ids"],
            "picks": raw["picks"],
            "unique_action_counts": raw["unique_action_counts"],
            "candidate_counts": raw["candidate_counts"],
        }

    paired = {
        "solve_vs_transpose": paired_gain_loss(
            masks["forward_solve"], masks["forward_transpose"]
        ),
        "solve_vs_reverse": paired_gain_loss(
            masks["forward_solve"], masks["reverse_ridge"]
        ),
        "reverse_vs_transpose": paired_gain_loss(
            masks["reverse_ridge"], masks["forward_transpose"]
        ),
    }

    verdict = evaluate_seed_verdict(arms_out, disjoint_checks)
    return {
        "seed": seed,
        "truth": [[e, a, b] for e, a, b in truth],
        "opaque_to_true": opaque_to_true,
        "local_diagnostics": {
            "action_0": loc_0["diagnostics"],
            "action_1": loc_1["diagnostics"],
        },
        "arms": arms_out,
        "paired": paired,
        "checks": disjoint_checks,
        "verdict": verdict,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# J40 Hidden-Suffix Retrieval and Forward Reranking",
        "",
        "R5 test extending J39 from one known suffix to an unknown pair of anisotropic local actions `(a, b)` in `{0, 1}^2`.",
        "",
        "## Config",
        "",
        f"- Seeds: `{list(report['config']['seeds'])}`",
        f"- Dim: `{report['config']['dim']}`, indexed external maps: `{report['config']['n_indexed']}`, demos/map: `{report['config']['n_ext_per_map']}`",
        f"- Local demos/action: `{report['config']['n_local_demos']}`, queries/seed: `{report['config']['n_queries']}`, calls/arm/seed: `{report['config']['expected_calls']}`",
        f"- Noise std: `{report['config']['noise_std']}`, ridge: `{report['config']['ridge']}`, tie atol: `{report['config']['tie_atol']}`",
        "- Goal rule: `unit(unit(start @ true_external @ W_a @ W_b) + noise)` with `W_0, W_1` drawn from `draw_paired_data(seed)` and `draw_paired_data(seed + 100)`, using `geomspace(0.25, 4.0, 12)` singular values and unnormalized local demo outputs.",
        "- Query permutation: `np.random.default_rng(seed + 8000)` over all 128 `(e, a, b)` combinations exactly once.",
        "- Retrieval: for each suffix `(a, b)`, top-1 physical lookup `(start, unit(goal @ B_b @ B_a))`. Primary `forward_solve`: `B = solve(W_fwd, I)`. Controls: `reverse_ridge` (diagnostic) and `forward_transpose`.",
        "- Reranking: deduplicate opaque returned actions, cross with all 4 suffixes, rank by cosine of `start @ W_e @ W_fwd_a @ W_fwd_b` with `goal`. Null or tied distinct plans within `1e-12` count wrong.",
        f"- Pass gate per seed: `forward_solve >= 120/128` AND `>= +12` over `forward_transpose`, 512 calls/arm, 0 collisions.",
        f"- Overall verdict: **{'PASS' if report['aggregate']['all_seeds_pass'] else 'FAIL'}** ({report['aggregate']['seeds_passed']}/{len(report['seeds'])} seeds)",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | forward_solve | reverse_ridge (diag) | forward_transpose | solve - trans (g/l) | solve cov/rerank | Calls | Collisions | Verdict |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for s in report["seeds"]:
        fs = s["arms"]["forward_solve"]
        rr = s["arms"]["reverse_ridge"]
        ft = s["arms"]["forward_transpose"]
        gl = s["paired"]["solve_vs_transpose"]
        calls = f"{fs['lookup_calls']}/{rr['lookup_calls']}/{ft['lookup_calls']}"
        coll = sum(s["checks"].values())
        v = "PASS" if s["verdict"]["pass"] else "FAIL"
        lines.append(
            f"| {s['seed']} | {fs['correct']}/128 | {rr['correct']}/128 | {ft['correct']}/128 | "
            f"{gl['net']:+d} (+{gl['gains']}/-{gl['losses']}) | "
            f"{fs['coverage_errors']}/{fs['rerank_errors']} | {calls} | {coll} | **{v}** |"
        )

    lines.extend([
        "",
        "## Aggregate",
        "",
        f"- `forward_solve`: `{report['aggregate']['forward_solve']['counts']}` (mean `{report['aggregate']['forward_solve']['mean_correct']:.2f}`)",
        f"- `reverse_ridge`: `{report['aggregate']['reverse_ridge']['counts']}` (mean `{report['aggregate']['reverse_ridge']['mean_correct']:.2f}`)",
        f"- `forward_transpose`: `{report['aggregate']['forward_transpose']['counts']}` (mean `{report['aggregate']['forward_transpose']['mean_correct']:.2f}`)",
        f"- `solve - transpose`: `{report['aggregate']['solve_vs_transpose_net']}`",
        "",
        "## Reproduction",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.hidden_suffix",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_hidden_suffix.py",
        "```",
        "",
        "## Limitations",
        "",
        "- 32 linear scans per physical lookup (4 lookups per query, 512 per arm per seed).",
        "- Fixed length-2 suffix grammar over two known local actions `{0, 1}`.",
        "- Known, pre-labelled local demo groups (no action discovery).",
        "- Unnormalized local demo outputs expose operator scale during fitting.",
        "- Assumes invertible local operators `W_0, W_1`.",
        "- No abstention or calibration study; null/tie outputs count as errors.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    seed_reports = [run_seed(seed) for seed in SEEDS]

    aggregate: dict[str, Any] = {
        "seeds_passed": sum(1 for s in seed_reports if s["verdict"]["pass"]),
        "all_seeds_pass": all(s["verdict"]["pass"] for s in seed_reports),
        "solve_vs_transpose_net": [
            s["paired"]["solve_vs_transpose"]["net"] for s in seed_reports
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
        "experiment": "J40-hidden-suffix",
        "config": {
            "seeds": list(SEEDS),
            "dim": DIM,
            "n_indexed": N_INDEXED,
            "n_ext_per_map": N_EXT_PER_MAP,
            "n_local_demos": N_LOCAL_DEMOS,
            "n_queries": N_QUERIES,
            "expected_calls": EXPECTED_CALLS,
            "noise_std": NOISE_STD,
            "ridge": RIDGE,
            "disjoint_atol": DISJOINT_ATOL,
            "tie_atol": TIE_ATOL,
            "primary_min_correct": PRIMARY_MIN_CORRECT,
            "min_gain_over_transpose": MIN_GAIN_OVER_TRANSPOSE,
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
        fs = s["arms"]["forward_solve"]
        rr = s["arms"]["reverse_ridge"]
        ft = s["arms"]["forward_transpose"]
        print(
            f"seed={s['seed']} solve={fs['correct']}/128 "
            f"rev={rr['correct']}/128 trans={ft['correct']}/128 "
            f"net={s['paired']['solve_vs_transpose']['net']:+d} "
            f"calls={fs['lookup_calls']} coll={sum(s['checks'].values())} "
            f"pass={s['verdict']['pass']}"
        )
    print(f"Wrote {JSON_PATH} and {MD_PATH}")


if __name__ == "__main__":
    main()
