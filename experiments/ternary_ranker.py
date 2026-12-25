"""J70: Ternary query ranker — include synthetic 3-outcome decision problems.

Tests whether adding all 966 canonical 3-class partitions of 8 positions to
J69's 254 binary vectors closes the three-class cost gap while keeping every
other piece of J69 fixed: training trusted prices (2, 8), J67 raw 153-dim
features and targets, J69 per-group float64 column-mean centering (within
vector, price, and distinct surviving mask), ridge penalty (0.1), and J68's
scoped JAX float64 augmented QR solver. Fits twice serially (original and
reversed row order) BEFORE loading frozen J66 evaluation records. At inference,
unchanged raw J67 features and J67.evaluate_seed are used; no DP or teacher
calls. No weights saved.

Limitations:
- Reused benchmarks: frozen J66 seeds 3 and 4 (216 trials/seed).
- Intentionally exhaustive structural pattern overlap: training enumerates all
  254 binary vectors and all 966 canonical 3-class partitions of 8 positions.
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
from experiments import relative_ranker as j69
from experiments import source_choice as j66
from experiments import stable_ranker as j68

RIDGE_PENALTY = j67.RIDGE_PENALTY  # 0.1
TRAIN_TRUSTED_PRICES = j67.TRAIN_TRUSTED_PRICES  # (2, 8)
EVAL_TRUSTED_PRICE = j67.EVAL_TRUSTED_PRICE  # 5
STANDARD_PRICE = j67.STANDARD_PRICE  # 1
MAX_COEF_DISCREPANCY = j68.MAX_COEF_DISCREPANCY  # 1e-6
EXPECTED_BINARY_VECTORS = 254
EXPECTED_TERNARY_PARTITIONS = 966

RESULT_JSON = ROOT / "notes" / "results" / "ternary-ranker.json"
RESULT_MD = ROOT / "notes" / "results" / "ternary-ranker.md"


def enumerate_binary_vectors() -> list[tuple[int, ...]]:
    """Return J69's 254 non-constant binary 8-outcome vectors."""
    return [tuple((code >> bit) & 1 for bit in range(8)) for code in range(1, 255)]


def enumerate_ternary_partitions(length: int = 8) -> list[tuple[int, ...]]:
    """Return all canonical 3-class partitions via restricted growth strings.

    Each tuple starts with 0, satisfies a[i] <= 1 + max(a[:i]), has max == 2
    (exactly 3 nonempty classes), and is emitted in lexicographical order.
    For length=8 this yields S(8, 3) = 966 partitions.
    """
    out: list[tuple[int, ...]] = []
    cur = [0] * length

    def rec(idx: int, max_used: int) -> None:
        if idx == length:
            if max_used == 2:
                out.append(tuple(cur))
            return
        upper = min(2, max_used + 1)
        for val in range(upper + 1):
            cur[idx] = val
            rec(idx + 1, max(max_used, val))

    rec(1, 0)
    return out


def build_ternary_training_set(
    trusted_prices: tuple[int, ...] = TRAIN_TRUSTED_PRICES,
) -> tuple[np.ndarray, np.ndarray, list[int], dict[str, Any]]:
    """Build combined binary + ternary synthetic training set with group counts."""
    candidate_keys, completions = j67.build_abstract_schema()
    binary_vecs = enumerate_binary_vectors()
    ternary_vecs = enumerate_ternary_partitions(8)
    all_vecs = binary_vecs + ternary_vecs

    all_xs: list[np.ndarray] = []
    all_ys: list[float] = []
    group_counts: list[int] = []
    total_subsets = 0
    binary_rows = 0
    ternary_rows = 0
    binary_groups = 0
    ternary_groups = 0

    for i, vec in enumerate(all_vecs):
        is_binary = i < len(binary_vecs)
        for tp in trusted_prices:
            g_before = len(group_counts)
            xs, ys, n_sub = j67.collect_exact_training_examples(
                candidate_keys,
                completions,
                list(vec),
                trusted_price=tp,
                group_counts=group_counts,
            )
            all_xs.extend(xs)
            all_ys.extend(ys)
            total_subsets += n_sub
            g_added = len(group_counts) - g_before
            if is_binary:
                binary_rows += len(xs)
                binary_groups += g_added
            else:
                ternary_rows += len(xs)
                ternary_groups += g_added

    X = np.stack(all_xs, axis=0).astype(np.float32)
    y = np.asarray(all_ys, dtype=np.float32)
    stats: dict[str, Any] = {
        "n_binary_vectors": len(binary_vecs),
        "n_ternary_partitions": len(ternary_vecs),
        "n_total_vectors": len(all_vecs),
        "trusted_prices": list(trusted_prices),
        "n_distinct_subsets_sum": total_subsets,
        "n_binary_rows": binary_rows,
        "n_ternary_rows": ternary_rows,
        "n_binary_groups": binary_groups,
        "n_ternary_groups": ternary_groups,
        "n_groups": len(group_counts),
        "n_examples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "min_group_size": int(min(group_counts)) if group_counts else 0,
        "max_group_size": int(max(group_counts)) if group_counts else 0,
    }
    return X, y, group_counts, stats


def _root_class_summary(seed_res: dict[str, Any], n_classes: int) -> dict[str, Any]:
    """Summarize ranker, exact, greedy, and trusted-only stats for root class count."""
    trials = [t for t in seed_res["traces"] if t["n_cls"] == n_classes]
    return {
        "n_cls": n_classes,
        "trials": len(trials),
        "rk_exact": sum(1 for t in trials if t["rk_ok"]),
        "rk_cost": sum(int(t["rk_cost"]) for t in trials),
        "ex_cost": sum(int(t["ex_cost"]) for t in trials),
        "gr_cost": sum(int(t["gr_cost"]) for t in trials),
        "to_cost": sum(int(t["to_cost"]) for t in trials),
    }


def _trial_id(t: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    return (t["qid"], t["goal"], t["cond"], t["n_cls"])


def _empty_bucket() -> dict[str, int]:
    return {
        "trials": 0,
        "j70_cost": 0,
        "j69_cost": 0,
        "delta": 0,
        "wins": 0,
        "losses": 0,
        "ties": 0,
    }


def _add_trial(bucket: dict[str, int], c_new: int, c_ref: int) -> None:
    bucket["trials"] += 1
    bucket["j70_cost"] += c_new
    bucket["j69_cost"] += c_ref
    bucket["delta"] += c_new - c_ref
    if c_new < c_ref:
        bucket["wins"] += 1
    elif c_new > c_ref:
        bucket["losses"] += 1
    else:
        bucket["ties"] += 1


def _paired_vs_j69(
    j70_seeds: list[dict[str, Any]],
    j69_path: Path,
) -> dict[str, Any] | None:
    if not j69_path.exists():
        return None
    j69_data = json.loads(j69_path.read_text())
    j69_seeds = {str(s["seed"]): s for s in j69_data["fits"]["original"]["seeds"]}
    by_seed: dict[str, dict[str, Any]] = {}
    total_overall = _empty_bucket()
    total_by_class: dict[str, dict[str, int]] = {"2": _empty_bucket(), "3": _empty_bucket()}
    identities_matched = True

    for s in j70_seeds:
        sk = str(s["seed"])
        ref = j69_seeds.get(sk)
        if ref is None:
            continue
        assert len(s["traces"]) == len(ref["traces"]), f"Seed {sk} trace length mismatch"
        ids_new = [_trial_id(t) for t in s["traces"]]
        ids_ref = [_trial_id(t) for t in ref["traces"]]
        assert set(ids_new) == set(ids_ref), f"Seed {sk} trial identity set mismatch"
        assert ids_new == ids_ref, f"Seed {sk} trial order mismatch"

        seed_overall = _empty_bucket()
        seed_by_class: dict[str, dict[str, int]] = {"2": _empty_bucket(), "3": _empty_bucket()}
        for t_new, t_ref in zip(s["traces"], ref["traces"]):
            c_new = int(t_new["rk_cost"])
            c_ref = int(t_ref["rk_cost"])
            ck = str(t_new["n_cls"])
            _add_trial(seed_overall, c_new, c_ref)
            _add_trial(total_overall, c_new, c_ref)
            if ck not in seed_by_class:
                seed_by_class[ck] = _empty_bucket()
            if ck not in total_by_class:
                total_by_class[ck] = _empty_bucket()
            _add_trial(seed_by_class[ck], c_new, c_ref)
            _add_trial(total_by_class[ck], c_new, c_ref)

        by_seed[sk] = {
            "overall": seed_overall,
            "by_root_class": seed_by_class,
        }

    return {
        "trial_identities_matched": identities_matched,
        "by_seed": by_seed,
        "total": {
            "overall": total_overall,
            "by_root_class": total_by_class,
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    tr = payload["training"]
    st = payload["stability"]
    pv = payload.get("paired_vs_j69")
    lines = [
        "# J70: Ternary Query Ranker (Binary + 3-Class Synthetic Partitions)",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['passed'] else 'FAIL'}**",
        f"- Cost gate (both fits, both seeds): **{'PASS' if payload['cost_passed'] else 'FAIL'}**",
        f"- Stability gate (coef discrepancy <= `{MAX_COEF_DISCREPANCY:.1e}` and identical action sequences for 432 trials): **{'PASS' if st['passed'] else 'FAIL'}**",
        f"- Training: `{tr['n_binary_vectors']}` binary vectors (`{tr['n_binary_rows']}` rows, `{tr['n_binary_groups']}` groups) + `{tr['n_ternary_partitions']}` canonical 3-class partitions (`{tr['n_ternary_rows']}` rows, `{tr['n_ternary_groups']}` groups) at prices `{tr['trusted_prices']}` = `{tr['n_examples']}` total rows, `{tr['n_groups']}` groups (sizes `{tr['min_group_size']}..{tr['max_group_size']}`).",
        f"- Centering: J69 float64 per-group column-mean subtraction on full `{tr['n_features']}`-dim `X` (including intercept and quadratic columns) and `y`. No scaling, weighting, or tuning.",
        f"- Solver: unchanged J68 scoped `with jax.enable_x64():` reduced QR on `[X_c; sqrt({RIDGE_PENALTY})*I]` and `[y_c; 0]` + upper-triangular solve. No weights saved.",
        f"- Inference: unchanged raw J67 features and `J67.evaluate_seed`. No DP or teacher calls.",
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
            "## Paired Cost Comparison vs J69 (Original Fit)",
            "",
            "| Seed | Subset | Trials | J70 cost | J69 cost | Delta (J70 - J69) | Wins | Losses | Ties |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for sk in sorted(pv["by_seed"]):
            b = pv["by_seed"][sk]
            ov = b["overall"]
            lines.append(
                f"| {sk} | overall | {ov['trials']} | {ov['j70_cost']} | {ov['j69_cost']} | "
                f"{ov['delta']:+d} | {ov['wins']} | {ov['losses']} | {ov['ties']} |"
            )
            for ck in sorted(b["by_root_class"]):
                rc = b["by_root_class"][ck]
                lines.append(
                    f"| {sk} | {ck}-class | {rc['trials']} | {rc['j70_cost']} | {rc['j69_cost']} | "
                    f"{rc['delta']:+d} | {rc['wins']} | {rc['losses']} | {rc['ties']} |"
                )
        tov = pv["total"]["overall"]
        lines.append(
            f"| Total | overall | {tov['trials']} | {tov['j70_cost']} | {tov['j69_cost']} | "
            f"{tov['delta']:+d} | {tov['wins']} | {tov['losses']} | {tov['ties']} |"
        )
        for ck in sorted(pv["total"]["by_root_class"]):
            rc = pv["total"]["by_root_class"][ck]
            lines.append(
                f"| Total | {ck}-class | {rc['trials']} | {rc['j70_cost']} | {rc['j69_cost']} | "
                f"{rc['delta']:+d} | {rc['wins']} | {rc['losses']} | {rc['ties']} |"
            )

    lines += [
        "",
        "## Root-Class Breakdown",
        "",
        "| Fit | Seed | Class | Trials | Ranker exact | Ranker cost | Exact cost | Greedy cost | Trusted-only cost |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for fit_name in ("original", "reversed"):
        for s in payload["fits"][fit_name]["seeds"]:
            for key, label in (("two_class", "2-class"), ("three_class", "3-class")):
                rc = s[key]
                lines.append(
                    f"| {fit_name} | {s['seed']} | {label} | {rc['trials']} | "
                    f"{rc['rk_exact']}/{rc['trials']} | {rc['rk_cost']} | "
                    f"{rc['ex_cost']} | {rc['gr_cost']} | {rc['to_cost']} |"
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
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.ternary_ranker",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_ternary_ranker.py tests/test_relative_ranker.py",
        "```",
        "",
        "## Scope and Limitations",
        "",
        "- Reused benchmarks: frozen J66 seeds 3 and 4 (216 trials/seed).",
        "- Intentionally exhaustive structural pattern overlap: training enumerates all 254 binary vectors and all 966 canonical 3-class partitions of 8 positions.",
        "- Held-out price only: trained at trusted prices 2 and 8; evaluated at trusted price 5 (standard=1).",
        "- Explicit non-split masks and unanimity stopping.",
        "- Simulated perfect atomic reads of regenerated directed edges.",
        "- No generality or speedup claim. No weights saved.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J70 ternary query ranker")
    parser.add_argument("--source-json", type=Path, default=j66.RESULT_JSON)
    parser.add_argument("--j69-json", type=Path, default=j69.RESULT_JSON)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    X_raw, y_raw, group_counts, train_stats = build_ternary_training_set(TRAIN_TRUSTED_PRICES)
    assert train_stats["n_binary_vectors"] == EXPECTED_BINARY_VECTORS
    assert train_stats["n_ternary_partitions"] == EXPECTED_TERNARY_PARTITIONS
    assert sum(group_counts) == X_raw.shape[0]

    X_centered, y_centered = j69.center_groups_f64(X_raw, y_raw, group_counts)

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
        s["two_class"] = _root_class_summary(s, 2)
        s["three_class"] = _root_class_summary(s, 3)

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
    paired_vs_j69 = _paired_vs_j69(seeds_orig, args.j69_json)

    payload: dict[str, Any] = {
        "experiment": "J70-ternary-ranker",
        "config": {
            "training_vectors": "254 binary vectors + 966 canonical 3-class partitions (restricted growth strings, max=2, lexical order)",
            "centering": "J69 per distinct surviving mask within vector and price; float64 column mean subtraction on full 153-dim X and y",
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
        "paired_vs_j69": paired_vs_j69,
        "cost_passed": cost_passed,
        "passed": bool(cost_passed and stability_passed),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))

    print(
        f"J70 passed={payload['passed']} cost_passed={cost_passed} "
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
    if paired_vs_j69:
        t = paired_vs_j69["total"]["overall"]
        print(f"  vs J69 total: delta={t['delta']:+d} (W={t['wins']} L={t['losses']} T={t['ties']})")
        for ck, rc in sorted(pv_rc := paired_vs_j69["total"]["by_root_class"].items()):
            print(f"    {ck}-class: delta={rc['delta']:+d} (W={rc['wins']} L={rc['losses']} T={rc['ties']})")


if __name__ == "__main__":
    main()
