"""J220: Fresh ranker — prospective transfer of learned question selection.

Roadmap 05, rung 5. Fits J219 (ranker) and J217 (MSE scorer) sequentially once
each unchanged on J204 reply-check.json (seeds 229..231 ONLY), freezes them,
then generates three fresh J204 planner fits (seeds 235, 236, 237 mapped to
J204 specs 229, 230, 231) and evaluates both frozen scorers plus live entropy,
greedy, and exact DP controls.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 \\
        orch-res run gpu -- .venv/bin/python -m experiments.fresh_ranker \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from experiments import coordinate_queries as j216
from experiments import fresh_stops as j213
from experiments import plan_groups as j215
from experiments import query_scorer as j217
from experiments import rank_queries as j219
from experiments import reply_check as j204

EXPERIMENT_NAME = "J220-fresh-ranker"
TRAIN_INPUT_FILE = j219.TRAIN_INPUT_FILE  # "reply-check.json"
TRAIN_SEEDS = j219.TRAIN_SEEDS  # (229, 230, 231)
EVAL_SEEDS = (235, 236, 237)
SOURCE_SEED_MAP = {235: 229, 236: 230, 237: 231}

FRESH_SEED_SPECS: dict[int, dict[str, Any]] = {
    new_seed: {
        "markers": tuple(j204.SEED_SPECS[old_seed]["markers"]),
        "relevant_xy": tuple(j204.SEED_SPECS[old_seed]["relevant_xy"]),
    }
    for new_seed, old_seed in SOURCE_SEED_MAP.items()
}

STRUCTURAL_GATES = j213.STRUCTURAL_GATES

GROUP_SIZE = j219.GROUP_SIZE  # 8
NUM_GROUPS = j219.NUM_GROUPS  # 64
TOTAL_CASES = j219.TOTAL_CASES  # 512
RNG_OFFSET = j219.RNG_OFFSET  # 41
NUM_QUESTIONS = j219.NUM_QUESTIONS  # 32
SUCCESS_SQ_THRESHOLD = j219.SUCCESS_SQ_THRESHOLD  # 0.01

MIN_SUCCESS_RATE = j219.MIN_SUCCESS_RATE  # 0.98
MIN_SAVING_VS_GREEDY = j219.MIN_SAVING_VS_GREEDY  # 0.10
MIN_SAVING_VS_J217 = j219.MIN_SAVING_VS_J217  # 0.07
MAX_GAP_VS_OPTIMAL = j219.MAX_GAP_VS_OPTIMAL  # 0.05
MAX_GAP_VS_ENTROPY = j219.MAX_GAP_VS_ENTROPY  # 0.02

ARM_NAMES = ("ranker", "j217_mse", "entropy", "greedy", "optimal")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    """Return the canonical J220 protocol configuration."""
    return {
        "experiment": EXPERIMENT_NAME,
        "train_input": TRAIN_INPUT_FILE,
        "train_seeds": list(TRAIN_SEEDS),
        "eval_seeds": list(EVAL_SEEDS),
        "source_seed_map": {str(k): v for k, v in SOURCE_SEED_MAP.items()},
        "seed_specs_renderer_only": {
            str(s): {
                "markers": list(spec["markers"]),
                "relevant_xy": list(spec["relevant_xy"]),
            }
            for s, spec in FRESH_SEED_SPECS.items()
        },
        "j204_structural_gates": list(STRUCTURAL_GATES),
        "j219_config": j219.protocol_config(),
        "j217_config": j217.protocol_config(),
        "group_size": GROUP_SIZE,
        "num_groups": NUM_GROUPS,
        "rng_formula": "default_rng(seed * 1000 + 41).permutation(512).reshape(64, 8)",
        "controls": "live entropy (j217.build_entropy_tree), greedy (j216.build_greedy_tree), exact DP (j216.build_optimal_tree)",
        "gates": {
            "all_resolved": True,
            "exact_plan_agreement": True,
            "all_paths_valid": True,
            "min_success_rate": MIN_SUCCESS_RATE,
            "min_saving_vs_greedy": MIN_SAVING_VS_GREEDY,
            "min_saving_vs_j217": MIN_SAVING_VS_J217,
            "max_gap_vs_optimal": MAX_GAP_VS_OPTIMAL,
            "competitive_max_gap_vs_entropy": MAX_GAP_VS_ENTROPY,
        },
    }


def _depth_distribution(reads: Sequence[int]) -> dict[str, int]:
    counts = Counter(int(r) for r in reads)
    return {str(k): counts[k] for k in sorted(counts)}


def _build_j217_full_precision_tree(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
    score_fn: Callable[[np.ndarray], float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build J217 tree via unchanged build_scored_tree."""
    tree, decisions = j217.build_scored_tree(
        observations, plan_ids, score_fn, record_decisions=True
    )
    # J217 rounds only its log. Recompute from the same frozen scorer for export.
    for decision in decisions:
        for candidate in decision["candidates"]:
            q, logged = candidate
            score = 0.0
            for bit in (0, 1):
                child = [plan_ids[i] for i in decision["indices"]
                         if j216.read_bit(observations[i], q) == bit]
                if len(set(child)) > 1:
                    score += max(0.0, float(score_fn(j217.plan_multiplicity_histogram(child))))
            if round(score, 8) != logged:
                raise ValueError("J217 score changed during export")
            candidate[1] = score
    return tree, decisions


def check_structural_records(seed_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate J204 first nine structural gates and distinct planner fits."""
    if len(seed_records) != len(EVAL_SEEDS):
        raise ValueError(f"expected {len(EVAL_SEEDS)} seed records, got {len(seed_records)}")
    seed_ids = [int(r["seed"]) for r in seed_records]
    if tuple(seed_ids) != EVAL_SEEDS:
        raise ValueError(f"unexpected seed order: {seed_ids}")

    per_seed_structural = []
    for rec in seed_records:
        seed = int(rec["seed"])
        spec = FRESH_SEED_SPECS[seed]
        ev = j204.evaluate_seed_record(rec, spec=spec)
        sg = {k: bool(ev["gates"][k]) for k in STRUCTURAL_GATES}
        per_seed_structural.append({
            "seed": seed,
            "gates": sg,
            "passed": bool(all(sg.values())),
        })

    distinct_final = len({r["planner"]["final_fingerprint"] for r in seed_records}) == len(EVAL_SEEDS)
    distinct_avg = len({r["planner"]["averaged_fingerprint"] for r in seed_records}) == len(EVAL_SEEDS)
    structural_ok = bool(
        distinct_final
        and distinct_avg
        and all(s["passed"] for s in per_seed_structural)
    )
    return {
        "distinct_final_fingerprints": bool(distinct_final),
        "distinct_averaged_fingerprints": bool(distinct_avg),
        "structural_per_seed": per_seed_structural,
        "structural_pass": structural_ok,
    }


def evaluate_fresh_records(
    seed_records: list[dict[str, Any]],
    ranker_params: dict[str, np.ndarray],
    j217_params: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Evaluate frozen J219 ranker and J217 MSE scorer plus live controls."""
    ranker_score_fn = j219.make_numpy_scorer(ranker_params)
    j217_score_fn = j217.make_numpy_scorer(j217_params)

    seed_results: list[dict[str, Any]] = []
    for rec in seed_records:
        seed = int(rec["seed"])
        obs_bins = j216.reconstruct_clean_bins(seed, rec)
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)

        groups = (
            np.random.default_rng(seed * 1000 + RNG_OFFSET)
            .permutation(TOTAL_CASES)
            .reshape(NUM_GROUPS, GROUP_SIZE)
        )

        reads_by_arm: dict[str, list[int]] = {name: [] for name in ARM_NAMES}
        resolved_by_arm: dict[str, int] = {name: 0 for name in ARM_NAMES}
        exact_by_arm: dict[str, int] = {name: 0 for name in ARM_NAMES}
        success_by_arm: dict[str, int] = {name: 0 for name in ARM_NAMES}
        all_paths_valid = True
        root_changed_vs_j217 = 0
        group_records: list[dict[str, Any]] = []

        for g_idx in range(NUM_GROUPS):
            g_rows = groups[g_idx]
            g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
            g_plans = j215.nearest_plans(pred_sq[g_rows])
            g_true = true_sq[g_rows]

            ranker_tree, ranker_decisions = j219.build_scored_tree(
                g_obs, g_plans, ranker_score_fn, record_decisions=True
            )
            j217_tree, j217_decisions = _build_j217_full_precision_tree(
                g_obs, g_plans, j217_score_fn
            )
            entropy_tree = j217.build_entropy_tree(g_obs, g_plans)
            greedy_tree = j216.build_greedy_tree(g_obs, g_plans)
            optimal_tree = j216.build_optimal_tree(g_obs, g_plans)

            ranker_root_q = ranker_tree.get("q")
            j217_root_q = j217_tree.get("q")
            if ranker_root_q != j217_root_q:
                root_changed_vs_j217 += 1

            trees = {
                "ranker": ranker_tree,
                "j217_mse": j217_tree,
                "entropy": entropy_tree,
                "greedy": greedy_tree,
                "optimal": optimal_tree,
            }

            cases: list[dict[str, Any]] = []
            for local_pos in range(GROUP_SIZE):
                target_obs = g_obs[local_pos]
                oracle = j216.make_bit_oracle(target_obs)
                case_out: dict[str, Any] = {
                    "pos": local_pos,
                    "nearest": g_plans[local_pos],
                }
                for arm_name in ARM_NAMES:
                    tree = trees[arm_name]
                    emitted, resolved, transcript = j216.execute_coordinate_tree(tree, oracle)
                    if not j216.verify_coordinate_transcript(
                        tree, target_obs, emitted, resolved, transcript
                    ):
                        all_paths_valid = False
                    reads = len(transcript)
                    reads_by_arm[arm_name].append(reads)
                    if resolved:
                        resolved_by_arm[arm_name] += 1
                    if resolved and emitted == g_plans[local_pos]:
                        exact_by_arm[arm_name] += 1
                    ok = int(
                        resolved
                        and emitted is not None
                        and g_true[local_pos, emitted] <= SUCCESS_SQ_THRESHOLD
                    )
                    success_by_arm[arm_name] += ok
                    case_out[f"{arm_name}_plan"] = emitted
                    case_out[f"{arm_name}_resolved"] = resolved
                    case_out[f"{arm_name}_reads"] = reads
                    case_out[f"{arm_name}_ok"] = ok
                    case_out[f"{arm_name}_transcript"] = transcript
                cases.append(case_out)

            group_records.append({
                "g": g_idx,
                "nearest": g_plans,
                "ranker_root_q": ranker_root_q,
                "j217_root_q": j217_root_q,
                "ranker_decisions": ranker_decisions,
                "j217_decisions": j217_decisions,
                "cases": cases,
            })

        mean_reads = {name: float(np.mean(reads_by_arm[name])) for name in ARM_NAMES}
        total_reads = {name: int(sum(reads_by_arm[name])) for name in ARM_NAMES}
        max_depth = {name: int(max(reads_by_arm[name])) for name in ARM_NAMES}
        over_three = {name: int(sum(r > 3 for r in reads_by_arm[name])) for name in ARM_NAMES}
        success_rates = {name: success_by_arm[name] / TOTAL_CASES for name in ARM_NAMES}

        saving_vs_greedy = mean_reads["greedy"] - mean_reads["ranker"]
        saving_vs_j217 = mean_reads["j217_mse"] - mean_reads["ranker"]
        gap_vs_optimal = mean_reads["ranker"] - mean_reads["optimal"]
        gap_vs_entropy = mean_reads["ranker"] - mean_reads["entropy"]

        gates = {
            "all_ranker_resolved": bool(resolved_by_arm["ranker"] == TOTAL_CASES),
            "exact_plan_agreement": bool(exact_by_arm["ranker"] == TOTAL_CASES),
            "success_ge_98": bool(success_rates["ranker"] >= MIN_SUCCESS_RATE),
            "beats_greedy_010": bool(saving_vs_greedy >= MIN_SAVING_VS_GREEDY),
            "beats_j217_007": bool(saving_vs_j217 >= MIN_SAVING_VS_J217),
            "within_optimal_005": bool(gap_vs_optimal <= MAX_GAP_VS_OPTIMAL),
            "all_paths_valid": bool(all_paths_valid),
        }
        gates["pass"] = bool(all(gates.values()))
        gates["competitive_within_entropy_002"] = bool(
            gates["pass"] and gap_vs_entropy <= MAX_GAP_VS_ENTROPY
        )

        seed_results.append({
            "seed": seed,
            "total_cases": TOTAL_CASES,
            "root_decisions_changed_vs_j217": root_changed_vs_j217,
            "resolved_counts": resolved_by_arm,
            "exact_match_counts": exact_by_arm,
            "success_counts": success_by_arm,
            "success_rates": success_rates,
            "total_reads": total_reads,
            "mean_reads": mean_reads,
            "max_depth": max_depth,
            "over_three": over_three,
            "read_distribution": {
                name: _depth_distribution(reads_by_arm[name]) for name in ARM_NAMES
            },
            "saving_vs_greedy": saving_vs_greedy,
            "saving_vs_j217": saving_vs_j217,
            "gap_vs_optimal": gap_vs_optimal,
            "gap_vs_entropy": gap_vs_entropy,
            "gates": gates,
            "groups": group_records,
        })

    return seed_results


def replay_and_verify(payload: dict[str, Any]) -> dict[str, Any]:
    """Independently replay persisted payload (structural, controls, choices, paths, gates)."""
    if payload.get("experiment") != EXPERIMENT_NAME:
        raise ValueError(f"unexpected experiment name: {payload.get('experiment')!r}")
    if payload.get("config") != protocol_config():
        raise ValueError("config mismatch")

    freeze = payload.get("freeze_verification")
    if not isinstance(freeze, dict):
        raise ValueError("missing freeze_verification")
    for name in ("ranker", "j217_mse"):
        f_info = freeze.get(name)
        if not isinstance(f_info, dict):
            raise ValueError(f"missing freeze_verification[{name!r}]")
        if f_info.get("before_fresh_worlds") != f_info.get("after_eval"):
            raise ValueError(f"frozen fingerprint mismatch for {name}")
    if not payload.get("frozen_verified"):
        raise ValueError("frozen_verified is not True")

    seed_records = payload.get("seed_records")
    if not isinstance(seed_records, list):
        raise ValueError("missing seed_records")
    structural = check_structural_records(seed_records)
    if payload.get("structural") != structural:
        raise ValueError("structural summary mismatch")

    saved_seeds = payload.get("seeds")
    if not isinstance(saved_seeds, list) or len(saved_seeds) != len(EVAL_SEEDS):
        raise ValueError("missing or invalid seeds results")

    replayed_overall = bool(payload["frozen_verified"] and structural["structural_pass"])
    replayed_competitive = replayed_overall

    for rec, saved in zip(seed_records, saved_seeds, strict=True):
        seed = int(rec["seed"])
        if int(saved["seed"]) != seed:
            raise ValueError(f"seed mismatch: {saved['seed']} != {seed}")
        obs_bins = j216.reconstruct_clean_bins(seed, rec)
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        groups = (
            np.random.default_rng(seed * 1000 + RNG_OFFSET)
            .permutation(TOTAL_CASES)
            .reshape(NUM_GROUPS, GROUP_SIZE)
        )

        reads_by_arm: dict[str, list[int]] = {name: [] for name in ARM_NAMES}
        resolved_by_arm: dict[str, int] = {name: 0 for name in ARM_NAMES}
        exact_by_arm: dict[str, int] = {name: 0 for name in ARM_NAMES}
        success_by_arm: dict[str, int] = {name: 0 for name in ARM_NAMES}
        root_changed = 0

        if len(saved["groups"]) != NUM_GROUPS:
            raise ValueError(f"seed {seed}: expected {NUM_GROUPS} groups")

        for g_idx in range(NUM_GROUPS):
            g_rows = groups[g_idx]
            g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
            g_plans = j215.nearest_plans(pred_sq[g_rows])
            g_true = true_sq[g_rows]
            sg = saved["groups"][g_idx]
            if sg["nearest"] != g_plans:
                raise ValueError(f"seed {seed} group {g_idx}: nearest mismatch")

            # Verify live controls match saved transcripts and outcomes
            ctrl_trees = {
                "entropy": j217.build_entropy_tree(g_obs, g_plans),
                "greedy": j216.build_greedy_tree(g_obs, g_plans),
                "optimal": j216.build_optimal_tree(g_obs, g_plans),
            }

            if sg["ranker_root_q"] != sg["j217_root_q"]:
                root_changed += 1

            for dec_key in ("ranker_decisions", "j217_decisions"):
                for dec in sg[dec_key]:
                    cands = dec["candidates"]
                    if not cands:
                        raise ValueError(f"seed {seed} group {g_idx}: empty candidates in {dec_key}")
                    best_q, best_s = min(cands, key=lambda item: (item[1], item[0]))
                    if dec["chosen_q"] != best_q:
                        raise ValueError(
                            f"seed {seed} group {g_idx}: chosen_q {dec['chosen_q']} != argmin {best_q} in {dec_key}"
                        )

            for arm, prefix in (("ranker", "ranker"), ("j217_mse", "j217")):
                decisions = sg[f"{prefix}_decisions"]
                nodes = {tuple(d["indices"]): d for d in decisions}
                root = tuple(range(GROUP_SIZE))
                if len(nodes) != len(decisions) or nodes.get(root, {}).get("chosen_q") != sg[f"{prefix}_root_q"]:
                    raise ValueError("duplicate node or root mismatch")
                visited = set()
                for pos, case in enumerate(sg["cases"]):
                    active = root
                    for step in case[f"{arm}_transcript"]:
                        visited.add(active)
                        node = nodes[active]
                        legal = [q for q in range(32)
                                 if len({j216.read_bit(g_obs[i], q) for i in active}) == 2]
                        if [q for q, _ in node["candidates"]] != legal:
                            raise ValueError("candidate coverage mismatch")
                        q = node["chosen_q"]
                        bit = j216.read_bit(g_obs[pos], q)
                        if step != {"q": q, "a": bit} or len({g_plans[i] for i in active}) == 1:
                            raise ValueError("learned path mismatch")
                        active = tuple(i for i in active if j216.read_bit(g_obs[i], q) == bit)
                    remaining = {g_plans[i] for i in active}
                    expected = next(iter(remaining)) if len(remaining) == 1 else None
                    if case[f"{arm}_plan"] != expected or case[f"{arm}_resolved"] != (expected is not None):
                        raise ValueError("learned leaf mismatch")
                if visited != set(nodes):
                    raise ValueError("unvisited decisions")

            for local_pos in range(GROUP_SIZE):
                case = sg["cases"][local_pos]
                if case["nearest"] != g_plans[local_pos]:
                    raise ValueError(f"seed {seed} g{g_idx} p{local_pos}: case nearest mismatch")
                target_obs = g_obs[local_pos]
                oracle = j216.make_bit_oracle(target_obs)
                for arm_name in ARM_NAMES:
                    emitted = case[f"{arm_name}_plan"]
                    resolved = bool(case[f"{arm_name}_resolved"])
                    reads = int(case[f"{arm_name}_reads"])
                    ok = int(case[f"{arm_name}_ok"])
                    transcript = case[f"{arm_name}_transcript"]
                    if len(transcript) != reads:
                        raise ValueError(f"seed {seed} g{g_idx} p{local_pos} {arm_name}: transcript len mismatch")
                    expected_ok = int(
                        resolved
                        and emitted is not None
                        and g_true[local_pos, emitted] <= SUCCESS_SQ_THRESHOLD
                    )
                    if ok != expected_ok:
                        raise ValueError(f"seed {seed} g{g_idx} p{local_pos} {arm_name}: ok mismatch")
                    if arm_name in ctrl_trees:
                        c_em, c_res, c_tr = j216.execute_coordinate_tree(ctrl_trees[arm_name], oracle)
                        if (c_em, c_res, c_tr) != (emitted, resolved, transcript):
                            raise ValueError(f"seed {seed} g{g_idx} p{local_pos} {arm_name}: control replay mismatch")
                    reads_by_arm[arm_name].append(reads)
                    if resolved:
                        resolved_by_arm[arm_name] += 1
                    if resolved and emitted == g_plans[local_pos]:
                        exact_by_arm[arm_name] += 1
                    success_by_arm[arm_name] += ok

        if saved["root_decisions_changed_vs_j217"] != root_changed:
            raise ValueError(f"seed {seed}: root_decisions_changed_vs_j217 mismatch")
        if saved["resolved_counts"] != resolved_by_arm:
            raise ValueError(f"seed {seed}: resolved_counts mismatch")
        if saved["exact_match_counts"] != exact_by_arm:
            raise ValueError(f"seed {seed}: exact_match_counts mismatch")
        if saved["success_counts"] != success_by_arm:
            raise ValueError(f"seed {seed}: success_counts mismatch")

        mean_reads = {name: float(np.mean(reads_by_arm[name])) for name in ARM_NAMES}
        total_reads = {name: int(sum(reads_by_arm[name])) for name in ARM_NAMES}
        if saved["total_reads"] != total_reads:
            raise ValueError(f"seed {seed}: total_reads mismatch")
        for name in ARM_NAMES:
            if not np.isclose(saved["mean_reads"][name], mean_reads[name], rtol=0.0, atol=1e-12):
                raise ValueError(f"seed {seed}: mean_reads[{name}] mismatch")

        saving_vs_greedy = mean_reads["greedy"] - mean_reads["ranker"]
        saving_vs_j217 = mean_reads["j217_mse"] - mean_reads["ranker"]
        gap_vs_optimal = mean_reads["ranker"] - mean_reads["optimal"]
        gap_vs_entropy = mean_reads["ranker"] - mean_reads["entropy"]

        gates = {
            "all_ranker_resolved": bool(resolved_by_arm["ranker"] == TOTAL_CASES),
            "exact_plan_agreement": bool(exact_by_arm["ranker"] == TOTAL_CASES),
            "success_ge_98": bool((success_by_arm["ranker"] / TOTAL_CASES) >= MIN_SUCCESS_RATE),
            "beats_greedy_010": bool(saving_vs_greedy >= MIN_SAVING_VS_GREEDY),
            "beats_j217_007": bool(saving_vs_j217 >= MIN_SAVING_VS_J217),
            "within_optimal_005": bool(gap_vs_optimal <= MAX_GAP_VS_OPTIMAL),
            "all_paths_valid": bool(saved["gates"]["all_paths_valid"]),
        }
        gates["pass"] = bool(all(gates.values()))
        gates["competitive_within_entropy_002"] = bool(
            gates["pass"] and gap_vs_entropy <= MAX_GAP_VS_ENTROPY
        )
        if saved["gates"] != gates:
            raise ValueError(f"seed {seed}: gates mismatch")

        replayed_overall = bool(replayed_overall and gates["pass"])
        replayed_competitive = bool(replayed_competitive and gates["competitive_within_entropy_002"])

    if payload.get("overall_pass") != replayed_overall:
        raise ValueError("overall_pass mismatch")
    if payload.get("competitive_pass") != replayed_competitive:
        raise ValueError("competitive_pass mismatch")

    return {
        "structural_pass": structural["structural_pass"],
        "overall_pass": replayed_overall,
        "competitive_pass": replayed_competitive,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    tr_r = payload["training"]["ranker"]
    tr_j = payload["training"]["j217_mse"]
    st = payload["structural"]
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "Prospective transfer of J219 pairwise ranking scorer vs J217 MSE scorer on "
        "three freshly trained J204 planner worlds (seeds 235, 236, 237 mapped to specs 229, 230, 231). "
        "Both scorers are fitted once each unchanged on J204 `reply-check.json` (seeds 229..231 ONLY) "
        "and frozen before any fresh world is generated.",
        "",
        f"- Structural gates & distinct fits: **{'PASS' if st['structural_pass'] else 'FAIL'}**",
        f"- Frozen fingerprints verified (before fresh worlds == after eval): "
        f"**{payload['frozen_verified']}**",
        f"- Overall PASS (all eval seeds): **{'PASS' if payload['overall_pass'] else 'FAIL'}**",
        f"- Competitive test (also <=0.02 above entropy each seed): "
        f"**{'PASS' if payload['competitive_pass'] else 'FAIL'}**",
        f"- J219 train pairs: **{tr_r['num_total_pairs']}** "
        f"({tr_r['num_root_pairs']} root, {tr_r['num_deeper_pairs']} deeper) | "
        f"root loss {tr_r['initial_root_loss']:.6f} -> {tr_r['final_root_loss']:.6f} | "
        f"deeper loss {tr_r['initial_deeper_loss']:.6f} -> {tr_r['final_deeper_loss']:.6f}",
        f"- J217 train examples: **{tr_j['num_examples']}** "
        f"({tr_j['num_pure_examples']} pure) | "
        f"MSE {tr_j['initial_full_mse']:.6f} -> {tr_j['final_full_mse']:.6f}",
        "",
        "| Seed | Src | Root Chg | Exact ID | Success | Ranker Q | J217 Q | Entropy Q | Greedy Q | DP Q | "
        "Save G | Save J217 | Gap DP | Gap E | PASS | Comp |",
        "|-----:|----:|---------:|---------:|---------|---------:|-------:|----------:|---------:|-----:|"
        "-------:|----------:|-------:|------:|:----:|:----:|",
    ]
    for r in payload["seeds"]:
        m = r["mean_reads"]
        sr = r["success_rates"]["ranker"]
        sc = r["success_counts"]["ranker"]
        g = r["gates"]
        src = SOURCE_SEED_MAP[r["seed"]]
        lines.append(
            f"| {r['seed']} | {src} | {r['root_decisions_changed_vs_j217']}/64 | "
            f"{r['exact_match_counts']['ranker']}/512 | "
            f"{sr*100:.2f}% ({sc}) | "
            f"{m['ranker']:.3f} | {m['j217_mse']:.3f} | {m['entropy']:.3f} | "
            f"{m['greedy']:.3f} | {m['optimal']:.3f} | "
            f"{r['saving_vs_greedy']:+.3f} | {r['saving_vs_j217']:+.3f} | "
            f"{r['gap_vs_optimal']:+.3f} | {r['gap_vs_entropy']:+.3f} | "
            f"{'PASS' if g['pass'] else 'FAIL'} | "
            f"{'PASS' if g['competitive_within_entropy_002'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Scope & Limitations",
        "",
        "- Trained only on J204 `reply-check.json` seeds 229..231; no J213 data or archived scorer results used.",
        "- Fresh J204 worlds generated after both scorers were frozen (seeds 235, 236, 237).",
        "- Live controls computed per seed: entropy, greedy, and exact DP.",
        "- Raw differences reported; no equivalence claim. No weights or local paths saved.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path, results_dir: Path | None = None) -> dict[str, Any]:
    src_dir = DEFAULT_RESULTS_DIR if results_dir is None else Path(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Sequentially fit J219 then J217 once each on J204 reply-check.json (229..231 ONLY)
    root_pairs, deeper_pairs, ranker_data_meta = j219.build_training_dataset(src_dir)
    ranker_params, ranker_train_log = j219.init_and_train_jax(root_pairs, deeper_pairs)
    del root_pairs, deeper_pairs

    x_train, y_train, j217_data_meta = j217.build_training_dataset(src_dir)
    j217_params, j217_train_log = j217.init_and_train_jax(x_train, y_train)
    del x_train, y_train

    ranker_fp_before = ranker_train_log["frozen_fingerprint_before_eval"]
    j217_fp_before = j217_train_log["frozen_fingerprint_before_eval"]

    # 2) Generate fresh J204 worlds (seeds 235, 236, 237) sequentially
    seed_records: list[dict[str, Any]] = []
    for seed in EVAL_SEEDS:
        rec = j204.run_seed(seed, spec=FRESH_SEED_SPECS[seed])
        seed_records.append(rec)

    structural = check_structural_records(seed_records)

    # 3) Evaluate both frozen scorers + live controls
    seed_results = evaluate_fresh_records(seed_records, ranker_params, j217_params)

    ranker_fp_after = j217.param_fingerprint(ranker_params)
    j217_fp_after = j217.param_fingerprint(j217_params)
    frozen_verified = bool(
        ranker_fp_before == ranker_fp_after and j217_fp_before == j217_fp_after
    )

    overall_pass = bool(
        frozen_verified
        and structural["structural_pass"]
        and all(r["gates"]["pass"] for r in seed_results)
    )
    competitive_pass = bool(
        frozen_verified
        and structural["structural_pass"]
        and all(r["gates"]["competitive_within_entropy_002"] for r in seed_results)
    )

    payload = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "hashes": {
            "j219_train_input_sha256": ranker_data_meta["train_input_sha256"],
            "j217_train_input_sha256": j217_data_meta["train_input_sha256"],
        },
        "training": {
            "ranker": {
                **ranker_data_meta,
                **ranker_train_log,
                "frozen_fingerprint_after_eval": ranker_fp_after,
            },
            "j217_mse": {
                **j217_data_meta,
                **j217_train_log,
                "frozen_fingerprint_after_eval": j217_fp_after,
            },
        },
        "freeze_verification": {
            "ranker": {
                "before_fresh_worlds": ranker_fp_before,
                "after_eval": ranker_fp_after,
            },
            "j217_mse": {
                "before_fresh_worlds": j217_fp_before,
                "after_eval": j217_fp_after,
            },
        },
        "frozen_verified": frozen_verified,
        "structural": structural,
        "seed_records": seed_records,
        "seeds": seed_results,
        "overall_pass": overall_pass,
        "competitive_pass": competitive_pass,
    }

    (out_dir / "fresh-ranker.json").write_text(
        json.dumps(payload, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "fresh-ranker.md").write_text(
        render_markdown(payload),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="J220 fresh-ranker prospective transfer")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    payload = run(args.output_dir)
    st = payload["structural"]
    print(
        f"{EXPERIMENT_NAME}: structural={st['structural_pass']} "
        f"frozen={payload['frozen_verified']} "
        f"overall_pass={payload['overall_pass']} "
        f"competitive_pass={payload['competitive_pass']}"
    )
    for r in payload["seeds"]:
        m = r["mean_reads"]
        print(
            f"  seed {r['seed']}: ranker={m['ranker']:.3f} j217={m['j217_mse']:.3f} "
            f"entropy={m['entropy']:.3f} greedy={m['greedy']:.3f} dp={m['optimal']:.3f} "
            f"save_g={r['saving_vs_greedy']:+.3f} save_j217={r['saving_vs_j217']:+.3f} "
            f"gap_dp={r['gap_vs_optimal']:+.3f} gap_e={r['gap_vs_entropy']:+.3f} "
            f"root_chg={r['root_decisions_changed_vs_j217']}/64 "
            f"pass={r['gates']['pass']} comp={r['gates']['competitive_within_entropy_002']}"
        )


if __name__ == "__main__":
    main()
