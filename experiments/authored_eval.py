"""J328-authored-eval: Independent live and supplied revision evaluation.

Evaluates a single authored ``jepa_play.read_action`` parameter dict against
the frozen J327 gates on:
1. Live closed-loop J315 worlds (``revision_world``), compared with ``script``
   and ``keep_initial`` baselines.
2. Supplied J324 streams (``two_updates``: ``single``, ``length``, ``double``)
   using the J325 schema with ``fit=327`` and ``split="FRESH"``.

Lazily imports ``experiments.authored_revision.build_params`` in ``main()``
so unit tests can inject mock parameters directly.

CLI (exclusive output directory):
    python -m experiments.authored_eval --output .data/j328/first
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import memory_fit
from experiments import revision_eval
from experiments import update_audit
from jepa_play import read_action

EXPERIMENT_ID: str = "J328-authored-eval"
FIT_ID: int = 327
FRESH_SEEDS: Tuple[int, ...] = tuple(range(328000, 328032))
ALL_DELAY_PAIRS: Tuple[Tuple[int, int], ...] = revision_eval.ALL_DELAY_PAIRS
ORDERS: Tuple[int, ...] = revision_eval.ORDERS
GOALS: Tuple[int, ...] = revision_eval.GOALS
MODES: Tuple[str, ...] = revision_eval.MODES
SUPPLIED_DELAYS: Tuple[int, ...] = update_audit.DELAYS
SUPPLIED_CONDITIONS: Tuple[str, ...] = update_audit.CONDITIONS
LIVE_CONTROL_VARIANTS: Tuple[str, ...] = ("script", "keep_initial")
LIVE_GATE_MIN_GROUPS_OF_32: int = 29
SUPPLIED_GATE_MIN_GROUPS_OF_128: int = 116
SUPPLIED_GATE_FRACTION: float = 0.9

LiveKey = Tuple[int, int, int, int, int, str]
SuppliedKey = Tuple[int, int, int, int, str, int, int, int]
StepFn = Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]


def _make_jitted_step() -> StepFn:
    @jax.jit
    def _step(
        params: Mapping[str, jax.Array],
        obs: jax.Array,
        state: jax.Array,
    ) -> Any:
        with jax.default_matmul_precision("highest"):
            return read_action.step(params, obs, state)

    return _step


def _live_threshold(num_seeds: int, override: Optional[int] = None) -> int:
    if override is not None:
        return int(override)
    if num_seeds == 32:
        return LIVE_GATE_MIN_GROUPS_OF_32
    return int(num_seeds)


def _supplied_threshold(total_groups: int, override: Optional[int] = None) -> int:
    if override is not None:
        return int(override)
    if total_groups == 128:
        return SUPPLIED_GATE_MIN_GROUPS_OF_128
    return int(math.ceil(SUPPLIED_GATE_FRACTION * int(total_groups)))


def _run_live_control(
    variant: str,
    *,
    seeds: Sequence[int],
    delay_pairs: Sequence[Tuple[int, int]],
    orders: Sequence[int],
    goals: Sequence[int],
    modes: Sequence[str],
    make_world_fn: Callable[..., Any],
) -> List[Dict[str, Any]]:
    script = revision_eval.RevisionScript(variant)
    records: List[Dict[str, Any]] = []
    for seed in seeds:
        for d1, d2 in delay_pairs:
            for order in orders:
                for goal in goals:
                    for mode in modes:
                        world = make_world_fn(seed, d1, d2, order, goal, mode)
                        env = revision_eval.MemoryEnv(world)
                        script.reset()
                        records.append(
                            revision_eval._run_episode(
                                env,
                                policy_name=variant,
                                seed=seed,
                                d1=d1,
                                d2=d2,
                                order=order,
                                goal=goal,
                                mode=mode,
                                choose_action=script.act,
                            )
                        )
    return records


def _run_live_authored(
    params: Mapping[str, jax.Array],
    *,
    seeds: Sequence[int],
    delay_pairs: Sequence[Tuple[int, int]],
    orders: Sequence[int],
    goals: Sequence[int],
    modes: Sequence[str],
    make_world_fn: Callable[..., Any],
    step_fn: StepFn,
    script_by_key: Mapping[LiveKey, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for seed in seeds:
        for d1, d2 in delay_pairs:
            for order in orders:
                for goal in goals:
                    for mode in modes:
                        world = make_world_fn(seed, d1, d2, order, goal, mode)
                        env = revision_eval.MemoryEnv(world)
                        state = jnp.asarray(params["h0"], dtype=jnp.float32)

                        def _neural_act(obs: np.ndarray) -> int:
                            nonlocal state
                            out = step_fn(
                                params,
                                jnp.asarray(obs, dtype=jnp.float32),
                                state,
                            )
                            state = out.state
                            return int(jnp.argmax(out.logits))

                        rec = revision_eval._run_episode(
                            env,
                            policy_name="authored",
                            seed=seed,
                            d1=d1,
                            d2=d2,
                            order=order,
                            goal=goal,
                            mode=mode,
                            choose_action=_neural_act,
                        )
                        key: LiveKey = (int(seed), int(d1), int(d2), int(order), int(goal), mode)
                        script_rec = script_by_key[key]
                        rec["script_actions"] = list(script_rec["actions"])
                        rec["exact_script_match"] = bool(rec["actions"] == rec["script_actions"])
                        records.append(rec)
    return records


def _complete_group_script_stats(
    records: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    delay_pairs: Sequence[Tuple[int, int]],
    cases_per_group: int,
) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for d1, d2 in delay_pairs:
        pk = revision_eval._pair_key(d1, d2)
        by_seed: Dict[int, List[Mapping[str, Any]]] = {int(s): [] for s in seeds}
        for rec in records:
            if int(rec["d1"]) == d1 and int(rec["d2"]) == d2:
                by_seed[int(rec["seed"])].append(rec)

        exact_script_groups = 0
        complete_groups = 0
        complete_groups_matching_script = 0
        complete_groups_mismatched_script = 0
        for s in seeds:
            grp = by_seed[int(s)]
            if len(grp) != cases_per_group:
                continue
            if all(bool(r["exact_script_match"]) for r in grp):
                exact_script_groups += 1
            if all(bool(r["success"]) for r in grp):
                complete_groups += 1
                if all(bool(r["exact_script_match"]) for r in grp):
                    complete_groups_matching_script += 1
                else:
                    complete_groups_mismatched_script += 1

        out[pk] = {
            "complete_groups": complete_groups,
            "exact_script_groups": exact_script_groups,
            "complete_groups_matching_script": complete_groups_matching_script,
            "complete_groups_mismatched_script": complete_groups_mismatched_script,
        }
    return out


def _refusal_and_read_counts(records: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    return {
        "refusals": sum(1 for r in records if r["termination"] == "ABSTAIN"),
        "reads": sum(int(r["reads"]) for r in records),
        "unsupported": sum(1 for r in records if r["unsupported"]),
    }


def _summarize_live_policy(
    records: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    delay_pairs: Sequence[Tuple[int, int]],
) -> Dict[str, Dict[str, Any]]:
    stats = revision_eval._evaluate_policy_pair_stats(
        list(records),
        seeds=seeds,
        delay_pairs=delay_pairs,
    )
    for d1, d2 in delay_pairs:
        pk = revision_eval._pair_key(d1, d2)
        pair_recs = [r for r in records if int(r["d1"]) == d1 and int(r["d2"]) == d2]
        stats[pk].update(_refusal_and_read_counts(pair_recs))
    return stats


def _validate_live_coverage(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_keys: Set[LiveKey],
    label: str,
) -> None:
    seen: Set[LiveKey] = set()
    for rec in records:
        key: LiveKey = (
            int(rec["seed"]),
            int(rec["d1"]),
            int(rec["d2"]),
            int(rec["order"]),
            int(rec["goal"]),
            str(rec["mode"]),
        )
        if key in seen:
            raise ValueError(f"Duplicate live key for {label}: {key}")
        seen.add(key)
    if seen != expected_keys:
        raise ValueError(
            f"Incomplete live coverage for {label}: got {len(seen)}, expected {len(expected_keys)}"
        )


def run(
    params: Mapping[str, jax.Array],
    output_dir: Path | str,
    *,
    seeds: Sequence[int] = FRESH_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = ALL_DELAY_PAIRS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Sequence[str] = MODES,
    supplied_delays: Sequence[int] = SUPPLIED_DELAYS,
    supplied_conditions: Sequence[str] = SUPPLIED_CONDITIONS,
    make_world_fn: Optional[Callable[..., Any]] = None,
    iter_cases_fn: Optional[update_audit.IterCasesFn] = None,
    step_fn: Optional[StepFn] = None,
    policy_fn: Optional[update_audit.PolicyFn] = None,
    live_min_groups_per_pair: Optional[int] = None,
    supplied_gate_threshold: Optional[int] = None,
) -> Dict[str, Any]:
    """Run independent live and supplied evaluation for one authored policy."""
    if not seeds or not delay_pairs or not orders or not goals or not modes:
        raise ValueError("Live evaluation requires nonempty seeds, delay_pairs, orders, goals, modes")
    if not supplied_delays or not supplied_conditions:
        raise ValueError("Supplied evaluation requires nonempty delays and conditions")
    if len(set(seeds)) != len(seeds) or len(set(delay_pairs)) != len(delay_pairs):
        raise ValueError("Repeated seeds or delay pairs")

    out_dir = Path(output_dir)
    memory_fit._refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if make_world_fn is None:
        from experiments import revision_world as j313

        make_world_fn = j313.make_world

    if iter_cases_fn is None:
        two_updates = update_audit._import_two_updates()
        for seed in seeds:
            for d1 in supplied_delays:
                for goal in goals:
                    two_updates.validate_group(seed, d1, goal)
        iter_cases_fn = two_updates.iter_cases

    live_step_fn = _make_jitted_step() if step_fn is None else step_fn
    supplied_policy_fn = update_audit._default_policy_fn if policy_fn is None else policy_fn

    read_action.validate_params(params)
    fp_before = read_action.param_fingerprint(params)

    # --- Live evaluation ---
    expected_live_keys: Set[LiveKey] = {
        (int(s), int(d1), int(d2), int(o), int(g), str(m))
        for s in seeds
        for d1, d2 in delay_pairs
        for o in orders
        for g in goals
        for m in modes
    }
    cases_per_group = len(orders) * len(goals) * len(modes)

    script_records = _run_live_control(
        "script",
        seeds=seeds,
        delay_pairs=delay_pairs,
        orders=orders,
        goals=goals,
        modes=modes,
        make_world_fn=make_world_fn,
    )
    keep_initial_records = _run_live_control(
        "keep_initial",
        seeds=seeds,
        delay_pairs=delay_pairs,
        orders=orders,
        goals=goals,
        modes=modes,
        make_world_fn=make_world_fn,
    )
    _validate_live_coverage(script_records, expected_keys=expected_live_keys, label="script")
    _validate_live_coverage(
        keep_initial_records, expected_keys=expected_live_keys, label="keep_initial"
    )

    script_by_key: Dict[LiveKey, Mapping[str, Any]] = {
        (
            int(r["seed"]),
            int(r["d1"]),
            int(r["d2"]),
            int(r["order"]),
            int(r["goal"]),
            str(r["mode"]),
        ): r
        for r in script_records
    }

    authored_live_records = _run_live_authored(
        params,
        seeds=seeds,
        delay_pairs=delay_pairs,
        orders=orders,
        goals=goals,
        modes=modes,
        make_world_fn=make_world_fn,
        step_fn=live_step_fn,
        script_by_key=script_by_key,
    )
    _validate_live_coverage(
        authored_live_records, expected_keys=expected_live_keys, label="authored"
    )

    live_threshold = _live_threshold(len(seeds), live_min_groups_per_pair)
    live_authored_stats = _summarize_live_policy(
        authored_live_records, seeds=seeds, delay_pairs=delay_pairs
    )
    live_script_match = _complete_group_script_stats(
        authored_live_records,
        seeds=seeds,
        delay_pairs=delay_pairs,
        cases_per_group=cases_per_group,
    )
    for pk, mstat in live_script_match.items():
        live_authored_stats[pk].update(mstat)

    live_script_stats = _summarize_live_policy(
        script_records, seeds=seeds, delay_pairs=delay_pairs
    )
    live_keep_initial_stats = _summarize_live_policy(
        keep_initial_records, seeds=seeds, delay_pairs=delay_pairs
    )

    live_gate_failures: List[str] = []
    for d1, d2 in delay_pairs:
        pk = revision_eval._pair_key(d1, d2)
        sstat = live_script_stats[pk]
        if sstat["passed_groups"] != sstat["total_groups"]:
            live_gate_failures.append(
                f"script:{pk}:passed_groups={sstat['passed_groups']}!={sstat['total_groups']}"
            )
        if sstat["unsupported"] > 0:
            live_gate_failures.append(f"script:{pk}:unsupported={sstat['unsupported']}")
        if sstat["erroneous_reads"] > 0:
            live_gate_failures.append(f"script:{pk}:erroneous_reads={sstat['erroneous_reads']}")

        astat = live_authored_stats[pk]
        if astat["passed_groups"] < live_threshold:
            live_gate_failures.append(
                f"authored:{pk}:passed_groups={astat['passed_groups']}<{live_threshold}"
            )
        if astat["unsupported"] > 0:
            live_gate_failures.append(f"authored:{pk}:unsupported={astat['unsupported']}")
        if astat["complete_groups_mismatched_script"] > 0:
            live_gate_failures.append(
                f"authored:{pk}:complete_groups_mismatched_script="
                f"{astat['complete_groups_mismatched_script']}"
            )

    # --- Supplied evaluation (J324/J325 FRESH, fit=327) ---
    supplied_cases = update_audit._collect_cases(
        seeds=seeds,
        delays=supplied_delays,
        goals=goals,
        conditions=supplied_conditions,
        iter_cases_fn=iter_cases_fn,
    )
    supplied_preds = update_audit._run_bucketed_policy(
        params, supplied_cases, policy_fn=supplied_policy_fn
    )

    supplied_traces: List[Dict[str, Any]] = []
    supplied_by_cond: Dict[str, List[Dict[str, Any]]] = {c: [] for c in supplied_conditions}
    seen_supplied_keys: Set[SuppliedKey] = set()

    for case, pred_actions in zip(supplied_cases, supplied_preds):
        skey: SuppliedKey = (
            FIT_ID,
            case["seed"],
            case["d1"],
            case["goal"],
            case["condition"],
            case["order"],
            case["first"],
            case["second"],
        )
        if skey in seen_supplied_keys:
            raise ValueError(f"Duplicate supplied key: {skey}")
        seen_supplied_keys.add(skey)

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
            "fit": FIT_ID,
            "seed": case["seed"],
            "d1": case["d1"],
            "goal": case["goal"],
            "condition": case["condition"],
            "order": case["order"],
            "first": case["first"],
            "second": case["second"],
            "split": "FRESH",
            "actions": pred_actions,
            "fork_correct": fork_correct,
            "exact": exact,
        }
        supplied_traces.append(trace)
        supplied_by_cond[case["condition"]].append(
            {
                **trace,
                "has_first_q": has_first_q,
                "first_read_hit": first_read_hit,
                "has_second_q": has_second_q,
                "second_read_hit": second_read_hit,
            }
        )

    supplied_expected_groups = len(seeds) * len(supplied_delays) * len(goals)
    sup_threshold = _supplied_threshold(supplied_expected_groups, supplied_gate_threshold)
    supplied_cond_summaries: Dict[str, Any] = {}
    supplied_gate_failures: List[str] = []
    for cond in supplied_conditions:
        cond_sum, _, _ = update_audit._summarize_condition(
            supplied_by_cond[cond],
            expected_groups=supplied_expected_groups,
            condition=cond,
            threshold=sup_threshold,
        )
        supplied_cond_summaries[cond] = cond_sum
        if not cond_sum["exact_gate_pass"]:
            supplied_gate_failures.append(
                f"supplied:{cond}:groups_exact_passed="
                f"{cond_sum['groups_exact_passed']}<{sup_threshold}"
            )

    fp_after = read_action.param_fingerprint(params)
    fingerprints_unchanged = fp_before == fp_after
    if not fingerprints_unchanged:
        raise RuntimeError(f"Parameter fingerprint changed: {fp_before} != {fp_after}")

    # Write live.jsonl (strip internal q_reads helper).
    live_path = out_dir / "live.jsonl"
    with live_path.open("w", encoding="utf-8") as fh:
        for rec in authored_live_records:
            public = {k: v for k, v in rec.items() if k != "q_reads"}
            fh.write(json.dumps(public) + "\n")

    # Write supplied.jsonl (J325 schema, fit=327, split=FRESH).
    supplied_path = out_dir / "supplied.jsonl"
    with supplied_path.open("w", encoding="utf-8") as fh:
        for row in supplied_traces:
            fh.write(json.dumps(row) + "\n")

    live_pass = len(live_gate_failures) == 0
    supplied_pass = len(supplied_gate_failures) == 0
    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "fit": FIT_ID,
        "seeds": [int(s) for s in seeds],
        "fingerprints": {
            "before": fp_before,
            "after": fp_after,
            "unchanged": fingerprints_unchanged,
        },
        "gates": {
            "live_pass": live_pass,
            "supplied_pass": supplied_pass,
            "both_pass": live_pass and supplied_pass,
        },
        "live": {
            "delay_pairs": [list(p) for p in delay_pairs],
            "orders": [int(o) for o in orders],
            "goals": [int(g) for g in goals],
            "modes": list(modes),
            "min_groups_per_pair": int(live_threshold),
            "gate_pass": live_pass,
            "gate_failures": live_gate_failures,
            "totals": {
                "authored": _refusal_and_read_counts(authored_live_records),
                "script": _refusal_and_read_counts(script_records),
                "keep_initial": _refusal_and_read_counts(keep_initial_records),
            },
            "policies": {
                "authored": live_authored_stats,
                "script": live_script_stats,
                "keep_initial": live_keep_initial_stats,
            },
            "num_traces": len(authored_live_records),
        },
        "supplied": {
            "fit": FIT_ID,
            "split": "FRESH",
            "delays": [int(d) for d in supplied_delays],
            "goals": [int(g) for g in goals],
            "conditions": list(supplied_conditions),
            "threshold": int(sup_threshold),
            "gate_pass": supplied_pass,
            "gate_failures": supplied_gate_failures,
            "conditions_summary": supplied_cond_summaries,
            "num_traces": len(supplied_traces),
        },
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".data/j328/first"),
        help="Exclusive output directory for summary.json, live.jsonl, and supplied.jsonl",
    )
    args = parser.parse_args(argv)

    from experiments.authored_revision import build_params

    params = build_params()
    summary = run(params, args.output)
    return 0 if summary["gates"]["both_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
