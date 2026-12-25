"""J69: Relative query ranker — learn within-decision cost differences.

Tests whether removing between-state cost variation improves ranking over J68's
stable absolute cost regression. Keeps J67's exact 51,168 synthetic rows,
153-dim raw features, targets, ridge penalty (0.1), and J68's scoped JAX float64
augmented QR solver fixed. Groups actions per distinct surviving mask within
each binary vector and trusted price (22,396 groups), subtracts each group's
float64 column means from X (including intercept and quadratic columns) and y,
and fits twice serially (original and reversed row order) BEFORE loading frozen
J66 evaluation records. At inference, unchanged raw J67 features and
J67.evaluate_seed are used (group mean subtraction cancels between candidate
scores). No DP or teacher calls for the ranker. No weights saved.

Limitations:
- Reused benchmarks: frozen J66 seeds 3 and 4 (216 trials/seed).
- Potential binary pattern overlap between synthetic 2-class training vectors
  and held-out 3-class evaluation hypotheses is acknowledged.
- Only trusted price 5 is held out (trained at prices 2 and 8; standard=1).
- Explicit non-split masks and unanimity stopping.
- Simulated perfect atomic reads of regenerated directed edges.
- No generality or speedup claim. No weights saved.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import query_ranker as j67
from experiments import source_choice as j66
from experiments import stable_ranker as j68

RIDGE_PENALTY = j67.RIDGE_PENALTY  # 0.1
TRAIN_TRUSTED_PRICES = j67.TRAIN_TRUSTED_PRICES  # (2, 8)
EVAL_TRUSTED_PRICE = j67.EVAL_TRUSTED_PRICE  # 5
STANDARD_PRICE = j67.STANDARD_PRICE  # 1
MAX_COEF_DISCREPANCY = j68.MAX_COEF_DISCREPANCY  # 1e-6
EXPECTED_RAW_ROWS = 51168
EXPECTED_GROUPS = 22396

RESULT_JSON = ROOT / "notes" / "results" / "relative-ranker.json"
RESULT_MD = ROOT / "notes" / "results" / "relative-ranker.md"


def build_grouped_training_set(
    trusted_prices: tuple[int, ...] = TRAIN_TRUSTED_PRICES,
) -> tuple[np.ndarray, np.ndarray, list[int], dict[str, Any]]:
    """Build J67 synthetic training set alongside per-mask action counts.

    Each group corresponds to one distinct surviving mask within a single
    binary 8-outcome vector and trusted price (no merging across vectors,
    prices, or masks).
    """
    candidate_keys, completions = j67.build_abstract_schema()
    all_xs: list[np.ndarray] = []
    all_ys: list[float] = []
    group_counts: list[int] = []
    total_subsets = 0
    n_vectors = 0
    for code in range(1, 255):
        vec = [(code >> bit) & 1 for bit in range(8)]
        n_vectors += 1
        for tp in trusted_prices:
            xs, ys, n_sub = j67.collect_exact_training_examples(
                candidate_keys,
                completions,
                vec,
                trusted_price=tp,
                group_counts=group_counts,
            )
            all_xs.extend(xs)
            all_ys.extend(ys)
            total_subsets += n_sub

    X = np.stack(all_xs, axis=0).astype(np.float32)
    y = np.asarray(all_ys, dtype=np.float32)
    stats: dict[str, Any] = {
        "n_binary_vectors": n_vectors,
        "trusted_prices": list(trusted_prices),
        "n_distinct_subsets_sum": total_subsets,
        "n_groups": len(group_counts),
        "n_examples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "min_group_size": int(min(group_counts)) if group_counts else 0,
        "max_group_size": int(max(group_counts)) if group_counts else 0,
    }
    return X, y, group_counts, stats


def center_groups_f64(
    X: np.ndarray,
    y: np.ndarray,
    group_counts: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract each group's column means from full X and y in float64.

    No scaling, weighting, or column dropping is performed.
    """
    if sum(group_counts) != X.shape[0]:
        raise ValueError(
            f"group_counts sum {sum(group_counts)} != X rows {X.shape[0]}"
        )
    if len(y) != X.shape[0]:
        raise ValueError(f"y length {len(y)} != X rows {X.shape[0]}")

    Xc = np.empty(X.shape, dtype=np.float64)
    yc = np.empty(y.shape, dtype=np.float64)
    offset = 0
    for count in group_counts:
        if count <= 0:
            raise ValueError(f"Group size must be positive, got {count}")
        end = offset + count
        xg = X[offset:end].astype(np.float64, copy=False)
        yg = y[offset:end].astype(np.float64, copy=False)
        Xc[offset:end] = xg - np.mean(xg, axis=0, keepdims=True)
        yc[offset:end] = yg - np.mean(yg)
        offset = end
    return Xc, yc


def _paired_vs_j68(
    j69_seeds: list[dict[str, Any]],
    j68_path: Path,
) -> dict[str, Any] | None:
    if not j68_path.exists():
        return None
    j68_data = json.loads(j68_path.read_text())
    j68_seeds = {str(s["seed"]): s for s in j68_data["fits"]["original"]["seeds"]}
    by_seed: dict[str, dict[str, Any]] = {}
    tot_wins = tot_losses = tot_ties = tot_j69 = tot_j68 = 0
    for s in j69_seeds:
        sk = str(s["seed"])
        ref = j68_seeds.get(sk)
        if ref is None:
            continue
        wins = losses = ties = 0
        for t_new, t_ref in zip(s["traces"], ref["traces"]):
            assert t_new["qid"] == t_ref["qid"] and t_new["goal"] == t_ref["goal"] and t_new["cond"] == t_ref["cond"]
            c_new = int(t_new["rk_cost"])
            c_ref = int(t_ref["rk_cost"])
            if c_new < c_ref:
                wins += 1
            elif c_new > c_ref:
                losses += 1
            else:
                ties += 1
        c69 = int(s["ranker"]["cost"])
        c68 = int(ref["ranker"]["cost"])
        by_seed[sk] = {
            "j69_cost": c69,
            "j68_cost": c68,
            "delta": c69 - c68,
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }
        tot_wins += wins
        tot_losses += losses
        tot_ties += ties
        tot_j69 += c69
        tot_j68 += c68
    return {
        "by_seed": by_seed,
        "total": {
            "j69_cost": tot_j69,
            "j68_cost": tot_j68,
            "delta": tot_j69 - tot_j68,
            "wins": tot_wins,
            "losses": tot_losses,
            "ties": tot_ties,
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    tr = payload["training"]
    st = payload["stability"]
    pv = payload.get("paired_vs_j68")
    lines = [
        "# J69: Relative Query Ranker (Within-Decision Centered Ridge)",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['passed'] else 'FAIL'}**",
        f"- Cost gate (both fits, both seeds): **{'PASS' if payload['cost_passed'] else 'FAIL'}**",
        f"- Stability gate (coef discrepancy <= `{MAX_COEF_DISCREPANCY:.1e}` and identical action sequences for 432 trials): **{'PASS' if st['passed'] else 'FAIL'}**",
        f"- Training: exact J67 synthetic set (`{tr['n_binary_vectors']}` binary vectors, prices `{tr['trusted_prices']}`, `{tr['n_examples']}` rows verified equal to J67, `{tr['n_groups']}` per-mask groups within vector and price, group sizes `{tr['min_group_size']}..{tr['max_group_size']}`).",
        f"- Centering: float64 per-group column-mean subtraction on full `{tr['n_features']}`-dim `X` (including intercept and quadratic columns) and `y`. No scaling, weighting, or tuning.",
        f"- Solver: unchanged J68 scoped `with jax.enable_x64():` reduced QR on `[X_c; sqrt({RIDGE_PENALTY})*I]` and `[y_c; 0]` + upper-triangular solve. No weights saved.",
        f"- Inference: unchanged raw J67 features and `J67.evaluate_seed` (group mean subtraction cancels between candidate scores). No DP or teacher calls.",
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
        "| Fit | Seed | Ranker exact | Ranker cost (% exact) | Exact cost | Trusted-only | Greedy (exact) | Ranker std/tr | 1st-act agree (rk / gr) | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for fit_name in ("original", "reversed"):
        for s in payload["fits"][fit_name]["seeds"]:
            rk, ex, to, gr = s["ranker"], s["exact_planner"], s["trusted_only"], s["greedy"]
            fa = s["first_action_agreement"]
            lines.append(
                f"| {fit_name} | {s['seed']} | {rk['exact']}/{s['trials']} | "
                f"{rk['cost']} ({rk['pct_of_exact']}%) | {ex['cost']} | {to['cost']} | "
                f"{gr['cost']} ({gr['exact']}/{s['trials']}) | "
                f"{rk['std_calls']}/{rk['tr_calls']} | "
                f"{fa['ranker_agree']}/{fa['nonterminal']} ({fa['ranker_rate']}) / "
                f"{fa['greedy_agree']}/{fa['nonterminal']} ({fa['greedy_rate']}) | "
                f"{s['passed']} |"
            )

    if pv:
        lines += [
            "",
            "## Paired Cost Comparison vs J68 (Original Fit)",
            "",
            "| Seed | J69 cost | J68 cost | Delta (J69 - J68) | Wins | Losses | Ties |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for sk in sorted(pv["by_seed"]):
            r = pv["by_seed"][sk]
            lines.append(
                f"| {sk} | {r['j69_cost']} | {r['j68_cost']} | {r['delta']:+d} | "
                f"{r['wins']} | {r['losses']} | {r['ties']} |"
            )
        tot = pv["total"]
        lines.append(
            f"| Total | {tot['j69_cost']} | {tot['j68_cost']} | {tot['delta']:+d} | "
            f"{tot['wins']} | {tot['losses']} | {tot['ties']} |"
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
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.relative_ranker",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_relative_ranker.py tests/test_stable_ranker.py tests/test_query_ranker.py",
        "```",
        "",
        "## Scope and Limitations",
        "",
        "- Reused benchmarks: frozen J66 seeds 3 and 4 (216 trials/seed).",
        "- Binary pattern overlap: synthetic training uses only 2-class binary 8-outcome vectors; potential overlap with 3-class evaluation hypotheses is disclosed.",
        "- Held-out price: trained at trusted prices 2 and 8; evaluated at trusted price 5 (standard=1).",
        "- Explicit non-split masks and unanimity stopping.",
        "- Simulated perfect atomic reads of regenerated directed edges.",
        "- No generality or speedup claim. No weights saved.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J69 relative query ranker")
    parser.add_argument("--source-json", type=Path, default=j66.RESULT_JSON)
    parser.add_argument("--j68-json", type=Path, default=j68.RESULT_JSON)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    # Build grouped training set and verify exact match with J67 BEFORE fitting.
    X_raw, y_raw, group_counts, train_stats = build_grouped_training_set(TRAIN_TRUSTED_PRICES)
    X_ref, y_ref, _ref_stats = j67.build_synthetic_training_set(TRAIN_TRUSTED_PRICES)

    assert X_raw.shape[0] == EXPECTED_RAW_ROWS, f"Expected {EXPECTED_RAW_ROWS} rows, got {X_raw.shape[0]}"
    assert len(group_counts) == EXPECTED_GROUPS, f"Expected {EXPECTED_GROUPS} groups, got {len(group_counts)}"
    assert np.array_equal(X_raw, X_ref), "Grouped X does not match original J67 X"
    assert np.array_equal(y_raw, y_ref), "Grouped y does not match original J67 y"
    train_stats["matches_j67_exact"] = True

    X_centered, y_centered = center_groups_f64(X_raw, y_raw, group_counts)

    # Fit twice serially (original and reversed row order) BEFORE loading eval data.
    t0 = time.perf_counter()
    w_orig, m_orig = j68.fit_ridge_qr_jax_f64(X_centered, y_centered, penalty=RIDGE_PENALTY)
    m_orig["fit_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    w_rev, m_rev = j68.fit_ridge_qr_jax_f64(
        X_centered[::-1], y_centered[::-1], penalty=RIDGE_PENALTY
    )
    m_rev["fit_elapsed_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

    max_abs_diff = float(np.max(np.abs(w_orig - w_rev)))

    # Load frozen J66 saved JSON hypotheses for evaluation only.
    source_payload = json.loads(args.source_json.read_text())
    seeds_orig = [j67.evaluate_seed(sr, w_orig) for sr in source_payload["seeds"]]
    seeds_rev = [j67.evaluate_seed(sr, w_rev) for sr in source_payload["seeds"]]

    for s in seeds_orig + seeds_rev:
        s["three_class"] = j68._three_class_summary(s)

    same_by_seed: dict[str, int] = {}
    all_actions_identical = True
    for so, sr in zip(seeds_orig, seeds_rev):
        ao = j68._ranker_actions(so)
        ar = j68._ranker_actions(sr)
        matches = sum(1 for a, b in zip(ao, ar) if a == b)
        same_by_seed[str(so["seed"])] = matches
        if matches != len(ao):
            all_actions_identical = False

    stability_passed = bool(max_abs_diff <= MAX_COEF_DISCREPANCY and all_actions_identical)
    cost_passed = bool(all(s["passed"] for s in seeds_orig + seeds_rev))
    paired_vs_j68 = _paired_vs_j68(seeds_orig, args.j68_json)

    payload: dict[str, Any] = {
        "experiment": "J69-relative-ranker",
        "config": {
            "centering": "per distinct surviving mask within vector and price; float64 column mean subtraction on full 153-dim X and y",
            "solver": "unchanged J68 scoped jax.enable_x64 reduced QR on [X_c; sqrt(0.1)*I], [y_c; 0] + solve_triangular",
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
        "paired_vs_j68": paired_vs_j68,
        "cost_passed": cost_passed,
        "passed": bool(cost_passed and stability_passed),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))

    print(
        f"J69 passed={payload['passed']} cost_passed={cost_passed} "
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
    if paired_vs_j68:
        t = paired_vs_j68["total"]
        print(f"  vs J68 total: delta={t['delta']:+d} (W={t['wins']} L={t['losses']} T={t['ties']})")


if __name__ == "__main__":
    main()
