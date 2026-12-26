"""J325-update-audit: Frozen repeated-revision diagnostic for J314 policies.

Evaluates frozen J314 recurrent controllers (``jepa_play.read_action``) on
J324 supplied-prefix streams (``single``, ``length``, ``double``) without
training or modifying weights.

Lazily imports ``experiments.two_updates.iter_cases`` so unit tests can
inject mocked case providers without importing J324.

CLI (exclusive output directory):
    python -m experiments.update_audit --data-dir .data/j314/first --output .data/j325/first
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import memory_fit
from experiments import revision_fit
from jepa_play import read_action

EXPERIMENT_ID: str = "J325-update-audit"
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(313000, 313032))
FRESH_SEEDS: Tuple[int, ...] = tuple(range(324000, 324032))
DELAYS: Tuple[int, ...] = (1, 2)
GOALS: Tuple[int, ...] = (0, 1)
CONDITIONS: Tuple[str, ...] = ("single", "length", "double")
FIT_SEEDS: Tuple[int, ...] = revision_fit.FIT_SEEDS  # (2501, 2502, 2503)
MIN_SUBSET_GROUPS: int = 32
GATE_FRACTION: float = 0.9

CaseKey = Tuple[int, int, int, int, str, int, int, int]
GroupKey = Tuple[int, int, int]
IterCasesFn = Callable[[int, int, int, str], Iterable[Tuple[int, int, int, np.ndarray, np.ndarray]]]
PolicyFn = Callable[[Mapping[str, jax.Array], np.ndarray], np.ndarray]


def _import_two_updates():
    from experiments import two_updates

    return two_updates


def _gate_threshold(total_groups: int, override: Optional[int] = None) -> int:
    if override is not None:
        return int(override)
    return int(math.ceil(GATE_FRACTION * int(total_groups)))


def _expected_group_size(condition: str) -> int:
    if condition == "double":
        return 8
    return 4


@jax.jit
def _jitted_argmax_scan(
    params: Mapping[str, jax.Array],
    obs_batch: jax.Array,
) -> jax.Array:
    """Jitted FP32 highest-precision scan returning 7-way argmax actions [B, T]."""
    with jax.default_matmul_precision("highest"):
        _, logits = memory_fit.scan_policy(params, obs_batch)
        return jnp.argmax(logits, axis=-1).astype(jnp.int32)


def _default_policy_fn(
    params: Mapping[str, jax.Array],
    obs_batch: np.ndarray,
) -> np.ndarray:
    preds = _jitted_argmax_scan(params, jnp.asarray(obs_batch, dtype=jnp.float32))
    return np.asarray(preds, dtype=np.int32)


def _collect_cases(
    *,
    seeds: Sequence[int],
    delays: Sequence[int],
    goals: Sequence[int],
    conditions: Sequence[str],
    iter_cases_fn: IterCasesFn,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for seed in seeds:
        for d1 in delays:
            for goal in goals:
                for condition in conditions:
                    emitted = list(iter_cases_fn(int(seed), int(d1), int(goal), str(condition)))
                    expected_n = _expected_group_size(condition)
                    if len(emitted) != expected_n:
                        raise ValueError(
                            f"Coverage mismatch for (seed={seed}, d1={d1}, goal={goal}, "
                            f"condition={condition}): got {len(emitted)}, expected {expected_n}"
                        )
                    required = {(o, f, s) for o in (0, 1) for f in (0, 1)
                                for s in ((0, 1) if condition == "double" else (0,))}
                    seen_subkeys: Set[Tuple[int, int, int]] = set()
                    for order, first, second, obs, actions in emitted:
                        subkey = (order, first, second)
                        if any(type(x) is not int for x in subkey) or subkey not in required:
                            raise ValueError(f"Invalid subkey {subkey}")
                        if subkey in seen_subkeys:
                            raise ValueError(
                                f"Duplicate subkey {subkey} in (seed={seed}, d1={d1}, "
                                f"goal={goal}, condition={condition})"
                            )
                        seen_subkeys.add(subkey)
                        obs_arr = np.asarray(obs, dtype=np.float32)
                        act_arr = np.asarray(actions, dtype=np.int32)
                        if obs_arr.ndim != 2 or obs_arr.shape[1] != read_action.OBS_DIM:
                            raise ValueError(
                                f"Invalid obs shape {obs_arr.shape}; expected [T, {read_action.OBS_DIM}]"
                            )
                        if act_arr.ndim != 1 or act_arr.shape[0] != obs_arr.shape[0]:
                            raise ValueError(
                                f"Invalid actions shape {act_arr.shape} for obs shape {obs_arr.shape}"
                            )
                        if obs_arr.shape[0] < 1:
                            raise ValueError("Empty sequence is not allowed")
                        cases.append(
                            {
                                "seed": int(seed),
                                "d1": int(d1),
                                "goal": int(goal),
                                "condition": str(condition),
                                "order": int(order),
                                "first": int(first),
                                "second": int(second),
                                "obs": obs_arr,
                                "expected_actions": act_arr,
                            }
                        )
                    if seen_subkeys != required:
                        raise ValueError("Incomplete case coverage")
    return cases


def _run_bucketed_policy(
    params: Mapping[str, jax.Array],
    cases: Sequence[Mapping[str, Any]],
    *,
    policy_fn: PolicyFn,
) -> List[List[int]]:
    """Run policy grouped by sequence length T without padding."""
    buckets: Dict[int, List[int]] = defaultdict(list)
    for idx, case in enumerate(cases):
        buckets[int(case["obs"].shape[0])].append(idx)

    predictions: List[Optional[List[int]]] = [None] * len(cases)
    for length, indices in sorted(buckets.items()):
        obs_batch = np.stack([cases[i]["obs"] for i in indices], axis=0)
        pred_batch = np.asarray(policy_fn(params, obs_batch))
        if pred_batch.dtype.kind not in "iu" or np.any((pred_batch < 0) | (pred_batch >= 7)):
            raise ValueError("Invalid policy action")
        if pred_batch.shape != (len(indices), length):
            raise ValueError(
                f"Policy returned shape {pred_batch.shape}, expected {(len(indices), length)}"
            )
        for row_idx, case_idx in enumerate(indices):
            predictions[case_idx] = [int(a) for a in pred_batch[row_idx].tolist()]

    return [p for p in predictions if p is not None]


def _summarize_condition(
    traces: Sequence[Mapping[str, Any]],
    *,
    expected_groups: int,
    condition: str,
    threshold: int,
) -> Tuple[Dict[str, Any], Set[GroupKey], Set[GroupKey]]:
    by_group: Dict[GroupKey, List[Mapping[str, Any]]] = defaultdict(list)
    fork_correct_total = 0
    exact_total = 0
    first_read_total = 0
    first_read_hits = 0
    second_read_total = 0
    second_read_hits = 0

    for t in traces:
        gkey: GroupKey = (int(t["seed"]), int(t["d1"]), int(t["goal"]))
        by_group[gkey].append(t)
        if t["fork_correct"]:
            fork_correct_total += 1
        if t["exact"]:
            exact_total += 1
        first_read_total += int(t["has_first_q"])
        first_read_hits += int(t["first_read_hit"])
        second_read_total += int(t["has_second_q"])
        second_read_hits += int(t["second_read_hit"])

    if len(by_group) != expected_groups:
        raise ValueError(
            f"Group count mismatch for condition {condition}: {len(by_group)} != {expected_groups}"
        )

    supplied_passed_groups: Set[GroupKey] = set()
    exact_passed_groups: Set[GroupKey] = set()
    expected_n = _expected_group_size(condition)
    for gkey, items in by_group.items():
        if len(items) != expected_n:
            raise ValueError(
                f"Incomplete group {gkey} for {condition}: {len(items)} != {expected_n}"
            )
        if all(it["fork_correct"] for it in items):
            supplied_passed_groups.add(gkey)
        if all(it["exact"] for it in items):
            exact_passed_groups.add(gkey)

    summary = {
        "groups_total": int(expected_groups),
        "groups_supplied_passed": len(supplied_passed_groups),
        "groups_exact_passed": len(exact_passed_groups),
        "decisions_total": len(traces),
        "decisions_fork_correct": fork_correct_total,
        "decisions_exact": exact_total,
        "first_q_total": first_read_total,
        "first_q_read_hits": first_read_hits,
        "second_q_total": second_read_total,
        "second_q_read_hits": second_read_hits,
        "supplied_gate_pass": len(supplied_passed_groups) >= threshold,
        "exact_gate_pass": len(exact_passed_groups) >= threshold,
    }
    return summary, supplied_passed_groups, exact_passed_groups


def _subset_diagnostic(
    single_groups: Set[GroupKey],
    length_groups: Set[GroupKey],
    double_groups: Set[GroupKey],
    *,
    min_subset_groups: int,
) -> Dict[str, Any]:
    control_passed = single_groups & length_groups
    subset_count = len(control_passed)
    double_on_subset = len(control_passed & double_groups)
    if subset_count < min_subset_groups:
        return {
            "control_passed_groups": subset_count,
            "double_passed_on_subset": double_on_subset,
            "double_rate": None,
            "status": "inconclusive",
            "min_subset_groups": int(min_subset_groups),
        }
    rate = float(double_on_subset) / float(subset_count)
    # Strictly below 50% indicates a composition gap for that fit.
    status = "composition_gap" if (double_on_subset * 2 < subset_count) else "no_gap"
    return {
        "control_passed_groups": subset_count,
        "double_passed_on_subset": double_on_subset,
        "double_rate": rate,
        "status": status,
        "min_subset_groups": int(min_subset_groups),
    }


def run_audit(
    fits: Mapping[int, Mapping[str, jax.Array]],
    output_dir: Path,
    *,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    fresh_seeds: Sequence[int] = FRESH_SEEDS,
    delays: Sequence[int] = DELAYS,
    goals: Sequence[int] = GOALS,
    conditions: Sequence[str] = CONDITIONS,
    iter_cases_fn: Optional[IterCasesFn] = None,
    policy_fn: Optional[PolicyFn] = None,
    gate_threshold: Optional[int] = None,
    min_subset_groups: int = MIN_SUBSET_GROUPS,
) -> Dict[str, Any]:
    """Run frozen repeated-revision audit and write traces.jsonl and summary.json."""
    output_dir = Path(output_dir)
    memory_fit._refuse_overwrite(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not fits or not all((train_seeds, fresh_seeds, delays, goals, conditions)):
        raise ValueError("Nonempty fits, splits and conditions required")
    if set(train_seeds).intersection(fresh_seeds):
        raise ValueError("Training and fresh seeds overlap")
    if iter_cases_fn is None:
        world = _import_two_updates()
        for seed in (*train_seeds, *fresh_seeds):
            for d1 in delays:
                for goal in goals:
                    world.validate_group(seed, d1, goal)
    case_fn = _import_two_updates().iter_cases if iter_cases_fn is None else iter_cases_fn
    eval_fn = _default_policy_fn if policy_fn is None else policy_fn

    splits: List[Tuple[str, Sequence[int]]] = [
        ("TRAIN", train_seeds),
        ("FRESH", fresh_seeds),
    ]

    cases_by_split: Dict[str, List[Dict[str, Any]]] = {}
    for split_name, seeds in splits:
        cases_by_split[split_name] = _collect_cases(
            seeds=seeds,
            delays=delays,
            goals=goals,
            conditions=conditions,
            iter_cases_fn=case_fn,
        )

    all_traces: List[Dict[str, Any]] = []
    seen_keys: Set[CaseKey] = set()
    fingerprints: Dict[str, Dict[str, str]] = {}
    per_fit_summary: Dict[str, Dict[str, Any]] = {}
    fit_ids = sorted(int(k) for k in fits.keys())

    fresh_expected_groups = len(fresh_seeds) * len(delays) * len(goals)
    train_expected_groups = len(train_seeds) * len(delays) * len(goals)
    fresh_threshold = _gate_threshold(fresh_expected_groups, gate_threshold)
    train_threshold = _gate_threshold(train_expected_groups, gate_threshold)

    for fit_id in fit_ids:
        params = fits[fit_id]
        fp_before = read_action.param_fingerprint(params)

        fit_splits: Dict[str, Any] = {}
        fresh_supplied_sets: Dict[str, Set[GroupKey]] = {}
        fresh_exact_sets: Dict[str, Set[GroupKey]] = {}

        for split_name, seeds in splits:
            split_cases = cases_by_split[split_name]
            expected_groups = len(seeds) * len(delays) * len(goals)
            threshold = fresh_threshold if split_name == "FRESH" else train_threshold
            preds = _run_bucketed_policy(params, split_cases, policy_fn=eval_fn)

            split_trace_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for case, pred_actions in zip(split_cases, preds):
                key: CaseKey = (
                    fit_id,
                    case["seed"],
                    case["d1"],
                    case["goal"],
                    case["condition"],
                    case["order"],
                    case["first"],
                    case["second"],
                )
                if key in seen_keys:
                    raise ValueError(f"Duplicate trace key: {key}")
                seen_keys.add(key)

                expected_actions = [int(a) for a in case["expected_actions"].tolist()]
                fork_correct = bool(pred_actions[-1] == expected_actions[-1])
                exact = bool(pred_actions == expected_actions)

                q_positions = [
                    idx for idx, act in enumerate(expected_actions) if act == read_action.READ
                ]
                has_first_q = len(q_positions) >= 1
                first_read_hit = has_first_q and pred_actions[q_positions[0]] == read_action.READ
                has_second_q = len(q_positions) >= 2
                second_read_hit = has_second_q and pred_actions[q_positions[1]] == read_action.READ

                trace = {
                    "fit": fit_id,
                    "seed": case["seed"],
                    "d1": case["d1"],
                    "goal": case["goal"],
                    "condition": case["condition"],
                    "order": case["order"],
                    "first": case["first"],
                    "second": case["second"],
                    "split": split_name,
                    "actions": pred_actions,
                    "fork_correct": fork_correct,
                    "exact": exact,
                }
                all_traces.append(trace)
                split_trace_records[case["condition"]].append(
                    {
                        **trace,
                        "has_first_q": has_first_q,
                        "first_read_hit": first_read_hit,
                        "has_second_q": has_second_q,
                        "second_read_hit": second_read_hit,
                    }
                )

            cond_summaries: Dict[str, Any] = {}
            for cond in conditions:
                cond_sum, sup_groups, ex_groups = _summarize_condition(
                    split_trace_records[cond],
                    expected_groups=expected_groups,
                    condition=cond,
                    threshold=threshold,
                )
                cond_summaries[cond] = cond_sum
                if split_name == "FRESH":
                    fresh_supplied_sets[cond] = sup_groups
                    fresh_exact_sets[cond] = ex_groups

            fit_splits[split_name] = {
                "threshold": threshold,
                "conditions": cond_summaries,
            }

        fp_after = read_action.param_fingerprint(params)
        if fp_before != fp_after:
            raise RuntimeError(
                f"Parameter fingerprint changed for fit {fit_id}: {fp_before} != {fp_after}"
            )
        fingerprints[str(fit_id)] = {"before": fp_before, "after": fp_after, "unchanged": True}

        supplied_ok = all(
            fit_splits["FRESH"]["conditions"][c]["supplied_gate_pass"] for c in conditions
        )
        exact_ok = all(
            fit_splits["FRESH"]["conditions"][c]["exact_gate_pass"] for c in conditions
        )
        subset_diag = (
            _subset_diagnostic(
                fresh_supplied_sets["single"],
                fresh_supplied_sets["length"],
                fresh_supplied_sets["double"],
                min_subset_groups=min_subset_groups,
            )
            if all(c in fresh_supplied_sets for c in ("single", "length", "double"))
            else None
        )

        per_fit_summary[str(fit_id)] = {
            "fit": fit_id,
            "splits": fit_splits,
            "gates": {
                "supplied_pass": supplied_ok,
                "exact_pass": exact_ok,
            },
            "fresh_subset_diagnostic": subset_diag,
        }

    overall_gates = {
        "supplied_composition_pass": all(
            per_fit_summary[str(fid)]["gates"]["supplied_pass"] for fid in fit_ids
        ),
        "exact_sequence_pass": all(
            per_fit_summary[str(fid)]["gates"]["exact_pass"] for fid in fit_ids
        ),
    }

    summary: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "fit_seeds": fit_ids,
        "train_seeds": [int(s) for s in train_seeds],
        "fresh_seeds": [int(s) for s in fresh_seeds],
        "delays": [int(d) for d in delays],
        "goals": [int(g) for g in goals],
        "conditions": list(conditions),
        "fresh_threshold": fresh_threshold,
        "train_threshold": train_threshold,
        "gate_fraction": GATE_FRACTION,
        "min_subset_groups": int(min_subset_groups),
        "fingerprints": fingerprints,
        "fits": per_fit_summary,
        "gates": overall_gates,
        "num_traces": len(all_traces),
    }

    traces_path = output_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as f:
        for row in all_traces:
            f.write(json.dumps(row) + "\n")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J325-update-audit CLI")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing frozen J314 checkpoints and manifest",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Exclusive output directory for traces.jsonl and summary.json",
    )
    args = parser.parse_args(argv)
    fits = revision_fit.load_frozen(args.data_dir)
    run_audit(fits, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
