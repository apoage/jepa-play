"""J68: Stable query ranker — test whether J67's cost failure is numerical.

Keeps J67's task, rows, raw 153-dim features, and ridge regression objective
(penalty=0.1, unstandardized, including bias) fixed, replacing float32 normal
equations with scoped JAX float64 reduced QR + triangular solve on vertically
stacked [X; sqrt(0.1)*I] and [y; 0].

Fits twice serially (original and reversed row order) BEFORE loading frozen
J66 evaluation records, then scores both fits with unchanged J67.evaluate_seed.

Limitations:
- Simulation assumes perfect atomic reads of regenerated directed edges.
- Synthetic training uses only 2-class binary 8-outcome vectors at prices 2 and 8; price 5 is held out.
- Fixed synthetic 24-world schema and unit costs (standard=1, trusted=5).
- Known prior and explicit unanimity stopping.
- No learned stopping, generality, or speedup claim. No weights saved.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import query_ranker as j67
from experiments import source_choice as j66

RIDGE_PENALTY = j67.RIDGE_PENALTY  # 0.1
TRAIN_TRUSTED_PRICES = j67.TRAIN_TRUSTED_PRICES  # (2, 8)
EVAL_TRUSTED_PRICE = j67.EVAL_TRUSTED_PRICE  # 5
STANDARD_PRICE = j67.STANDARD_PRICE  # 1
MAX_COEF_DISCREPANCY = 1e-6

RESULT_JSON = ROOT / "notes" / "results" / "stable-ranker.json"
RESULT_MD = ROOT / "notes" / "results" / "stable-ranker.md"


def fit_ridge_qr_jax_f64(
    X: np.ndarray,
    y: np.ndarray,
    penalty: float = RIDGE_PENALTY,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit unstandardized ridge regression via reduced QR in scoped JAX float64.

    Solves min_w ||X w - y||_2^2 + penalty * ||w||_2^2 (including bias) by
    forming A = [X; sqrt(penalty) * I], b = [y; 0], computing reduced QR
    A = Q R, and solving R w = Q^T b via upper-triangular solve.
    No normal equations are formed.
    """
    with jax.enable_x64():
        Xj = jnp.asarray(X, dtype=jnp.float64)
        yj = jnp.asarray(y, dtype=jnp.float64)
        n_features = Xj.shape[1]
        sqrt_lam = jnp.sqrt(jnp.float64(penalty))
        aug_x = jnp.vstack([Xj, sqrt_lam * jnp.eye(n_features, dtype=jnp.float64)])
        aug_y = jnp.concatenate([yj, jnp.zeros((n_features,), dtype=jnp.float64)])
        q, r = jnp.linalg.qr(aug_x, mode="reduced")
        rhs = q.T @ aug_y
        w = jax.scipy.linalg.solve_triangular(r, rhs, lower=False)
        resid = Xj @ w - yj
        rss = float(jnp.sum(resid * resid))
        w_norm_sq = float(jnp.sum(w * w))
        obj = rss + float(penalty) * w_norm_sq
        w_np = np.asarray(w, dtype=np.float64)

    metrics = {
        "weights_l2_norm": float(np.linalg.norm(w_np)),
        "rss": rss,
        "penalty_term": float(penalty) * w_norm_sq,
        "objective": obj,
        "mse": rss / float(X.shape[0]),
        "weights_finite": bool(np.all(np.isfinite(w_np))),
        "dtype": str(w_np.dtype),
    }
    return w_np, metrics


def _ranker_actions(seed_result: dict[str, Any]) -> list[list[str]]:
    return [list(t["rk_t"]) for t in seed_result["traces"]]


def _three_class_summary(seed_result: dict[str, Any]) -> dict[str, Any]:
    rows = [t for t in seed_result["traces"] if t["n_cls"] == 3]
    return {
        "trials": len(rows),
        "rk_exact": sum(1 for t in rows if t["rk_ok"]),
        "rk_cost": sum(t["rk_cost"] for t in rows),
        "ex_cost": sum(t["ex_cost"] for t in rows),
        "gr_cost": sum(t["gr_cost"] for t in rows),
        "to_cost": sum(t["to_cost"] for t in rows),
    }


def _load_j67_costs(path: Path) -> dict[str, dict[str, int]] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    out: dict[str, dict[str, int]] = {
        "original": {str(s["seed"]): int(s["ranker"]["cost"]) for s in data["seeds"]}
    }
    if "rerun" in data and data["rerun"]:
        out["rerun"] = {
            str(s["seed"]): int(s["ranker"]["cost"]) for s in data["rerun"]["seeds"]
        }
    return out


def render_markdown(payload: dict[str, Any]) -> str:
    tr = payload["training"]
    st = payload["stability"]
    j67c = payload.get("j67_comparison") or {}
    lines = [
        "# J68: Stable Query Ranker (Scoped Float64 Reduced QR)",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['passed'] else 'FAIL'}**",
        f"- Cost gate (both fits, both seeds): **{'PASS' if payload['cost_passed'] else 'FAIL'}**",
        f"- Stability gate (coef discrepancy <= `{MAX_COEF_DISCREPANCY}` and identical action sequences for 432 trials): **{'PASS' if st['passed'] else 'FAIL'}**",
        f"- Training: exact `J67.build_synthetic_training_set`, `{tr['n_binary_vectors']}` nonconstant binary 8-outcome vectors, trusted prices `{tr['trusted_prices']}`, `{tr['n_distinct_subsets_sum']}` nonterminal subsets summed, `{tr['n_examples']}` rows, `{tr['n_features']}` raw features, unstandardized ridge penalty `{RIDGE_PENALTY}` (incl. bias).",
        f"- Solver: scoped `with jax.enable_x64():`, reduced QR of `[X; sqrt({RIDGE_PENALTY})*I]` and `[y; 0]`, upper-triangular solve. No normal equations, no scaling, no tuning, no saved weights.",
        f"- Evaluation: frozen J66 seeds 3 and 4, 216 trials/seed at held-out trusted price `{EVAL_TRUSTED_PRICE}` (standard `{STANDARD_PRICE}`), scored via unchanged `J67.evaluate_seed` with float64 weights.",
        "",
        "## Stability (Original vs Reversed Row Order)",
        "",
        f"- Max absolute coefficient discrepancy: `{st['max_abs_coef_discrepancy']:.3e}` (limit `{MAX_COEF_DISCREPANCY:.1e}`)",
        f"- Identical ranker actions across all 432 trials: `{st['identical_actions_all_432']}` (seed 3: `{st['identical_actions_by_seed']['3']}/216`, seed 4: `{st['identical_actions_by_seed']['4']}/216`)",
        f"- Original fit: weight L2 norm `{payload['fits']['original']['weights_l2_norm']:.6f}`, objective `{payload['fits']['original']['objective']:.6f}`, MSE `{payload['fits']['original']['mse']:.6f}`, elapsed `{payload['fits']['original']['fit_elapsed_ms']:.2f} ms`",
        f"- Reversed fit: weight L2 norm `{payload['fits']['reversed']['weights_l2_norm']:.6f}`, objective `{payload['fits']['reversed']['objective']:.6f}`, MSE `{payload['fits']['reversed']['mse']:.6f}`, elapsed `{payload['fits']['reversed']['fit_elapsed_ms']:.2f} ms`",
        "",
        "## Cost and Accuracy",
        "",
        "| Fit | Seed | Ranker exact | Ranker cost (% exact) | Exact cost | Trusted-only | Greedy (exact) | Ranker std/tr | 1st-act agree (rk / gr) | J67 orig | J67 rerun | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for fit_name in ("original", "reversed"):
        for s in payload["fits"][fit_name]["seeds"]:
            rk, ex, to, gr = s["ranker"], s["exact_planner"], s["trusted_only"], s["greedy"]
            fa = s["first_action_agreement"]
            sk = str(s["seed"])
            j67_orig = j67c.get("original", {}).get(sk, "-")
            j67_rerun = j67c.get("rerun", {}).get(sk, "-")
            lines.append(
                f"| {fit_name} | {s['seed']} | {rk['exact']}/{s['trials']} | "
                f"{rk['cost']} ({rk['pct_of_exact']}%) | {ex['cost']} | {to['cost']} | "
                f"{gr['cost']} ({gr['exact']}/{s['trials']}) | "
                f"{rk['std_calls']}/{rk['tr_calls']} | "
                f"{fa['ranker_agree']}/{fa['nonterminal']} ({fa['ranker_rate']}) / "
                f"{fa['greedy_agree']}/{fa['nonterminal']} ({fa['greedy_rate']}) | "
                f"{j67_orig} | {j67_rerun} | {s['passed']} |"
            )

    lines += [
        "",
        "## Three-Class Trials",
        "",
        "| Fit | Seed | Trials | Ranker exact | Ranker cost | Exact cost | Greedy cost | Trusted-only cost |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for fit_name in ("original", "reversed"):
        for s in payload["fits"][fit_name]["seeds"]:
            tc = s["three_class"]
            lines.append(
                f"| {fit_name} | {s['seed']} | {tc['trials']} | {tc['rk_exact']}/{tc['trials']} | "
                f"{tc['rk_cost']} | {tc['ex_cost']} | {tc['gr_cost']} | {tc['to_cost']} |"
            )

    lines += [
        "",
        "## Gate Checks",
        "",
        "| Check | orig s3 | orig s4 | rev s3 | rev s4 |",
        "| --- | --- | --- | --- | --- |",
    ]
    g_orig = payload["fits"]["original"]["seeds"]
    g_rev = payload["fits"]["reversed"]["seeds"]
    for k in g_orig[0]["gate"]:
        lines.append(
            f"| `{k}` | {g_orig[0]['gate'][k]} | {g_orig[1]['gate'][k]} | "
            f"{g_rev[0]['gate'][k]} | {g_rev[1]['gate'][k]} |"
        )

    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.stable_ranker",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_stable_ranker.py tests/test_query_ranker.py",
        "```",
        "",
        "## Scope and Limitations",
        "",
        "- Explicit unanimity stopping, simulated perfect atomic reads of regenerated directed edges, synthetic 2-class training at prices 2 and 8, frozen J66 traces, and known prior.",
        "- No claims of learned stopping, generality, or speedup. No weights saved.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J68 stable query ranker")
    parser.add_argument("--source-json", type=Path, default=j66.RESULT_JSON)
    parser.add_argument("--j67-json", type=Path, default=j67.RESULT_JSON)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    # Fit twice serially (original and reversed row order) BEFORE loading eval records.
    X_train, y_train, train_stats = j67.build_synthetic_training_set(TRAIN_TRUSTED_PRICES)

    t0 = time.perf_counter()
    w_orig, m_orig = fit_ridge_qr_jax_f64(X_train, y_train, penalty=RIDGE_PENALTY)
    m_orig["fit_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    w_rev, m_rev = fit_ridge_qr_jax_f64(X_train[::-1], y_train[::-1], penalty=RIDGE_PENALTY)
    m_rev["fit_elapsed_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

    max_abs_diff = float(np.max(np.abs(w_orig - w_rev)))

    # Load frozen J66 saved JSON hypotheses for evaluation only.
    source_payload = json.loads(args.source_json.read_text())
    seeds_orig = [j67.evaluate_seed(sr, w_orig) for sr in source_payload["seeds"]]
    seeds_rev = [j67.evaluate_seed(sr, w_rev) for sr in source_payload["seeds"]]

    for s in seeds_orig + seeds_rev:
        s["three_class"] = _three_class_summary(s)

    same_by_seed: dict[str, int] = {}
    all_actions_identical = True
    for so, sr in zip(seeds_orig, seeds_rev):
        ao = _ranker_actions(so)
        ar = _ranker_actions(sr)
        matches = sum(1 for a, b in zip(ao, ar) if a == b)
        same_by_seed[str(so["seed"])] = matches
        if matches != len(ao):
            all_actions_identical = False

    stability_passed = bool(max_abs_diff <= MAX_COEF_DISCREPANCY and all_actions_identical)
    cost_passed = bool(all(s["passed"] for s in seeds_orig + seeds_rev))
    j67_costs = _load_j67_costs(args.j67_json)

    payload: dict[str, Any] = {
        "experiment": "J68-stable-ranker",
        "config": {
            "solver": "scoped jax.enable_x64 reduced QR on [X; sqrt(0.1)*I], [y; 0] + solve_triangular",
            "ridge_penalty": RIDGE_PENALTY,
            "train_trusted_prices": list(TRAIN_TRUSTED_PRICES),
            "eval_trusted_price": EVAL_TRUSTED_PRICE,
            "standard_price": STANDARD_PRICE,
            "n_features": j67.N_FEATURES,
            "base_features": list(j67.NON_INTERCEPT_NAMES),
            "max_coef_discrepancy_limit": MAX_COEF_DISCREPANCY,
            "simulation": "independent pair responses from regenerated stored directed edges; perfect atomic reads assumed",
        },
        "training": train_stats,
        "stability": {
            "max_abs_coef_discrepancy": max_abs_diff,
            "coef_discrepancy_ok": bool(max_abs_diff <= MAX_COEF_DISCREPANCY),
            "identical_actions_all_432": all_actions_identical,
            "identical_actions_by_seed": same_by_seed,
            "passed": stability_passed,
        },
        "fits": {
            "original": {**m_orig, "seeds": seeds_orig, "passed": all(s["passed"] for s in seeds_orig)},
            "reversed": {**m_rev, "seeds": seeds_rev, "passed": all(s["passed"] for s in seeds_rev)},
        },
        "j67_comparison": j67_costs,
        "cost_passed": cost_passed,
        "passed": bool(cost_passed and stability_passed),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))

    print(
        f"J68 passed={payload['passed']} cost_passed={cost_passed} "
        f"stability_passed={stability_passed} max_diff={max_abs_diff:.3e} "
        f"identical_432={all_actions_identical}"
    )
    for fit_name in ("original", "reversed"):
        f = payload["fits"][fit_name]
        print(f"  {fit_name}: norm={f['weights_l2_norm']:.4f} obj={f['objective']:.4f} elapsed_ms={f['fit_elapsed_ms']}")
        for s in f["seeds"]:
            rk = s["ranker"]
            print(
                f"    seed {s['seed']}: exact={rk['exact']}/{s['trials']} "
                f"cost={rk['cost']} ({rk['pct_of_exact']}%) "
                f"ex={s['exact_planner']['cost']} gr={s['greedy']['cost']} to={s['trusted_only']['cost']} "
                f"std/tr={rk['std_calls']}/{rk['tr_calls']} passed={s['passed']}"
            )


if __name__ == "__main__":
    main()
