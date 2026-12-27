"""Independent scorer for J467 persistence vs retention comparison.

Reads four JSONL files from ``--root``:
  - ``probe_tail.jsonl``
  - ``treatment_tail.jsonl``
  - ``probe_memory.jsonl``
  - ``treatment_memory.jsonl``

Reuses:
  - ``experiments.hidden_tail_score.score_rows`` (held-out seed 464000, n=32, delays=(1,2,3))
  - ``experiments.tail_transfer.check_script_rows_match``
  - ``experiments.memory_replay.replay_episode``

Never overwrites an existing output file.

CLI:
    python -m experiments.persistence_score --root DIR --out NEW.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J467-persistence-score"

TAIL_SEED: int = 464000
TAIL_N: int = 32
TAIL_DELAYS: Tuple[int, ...] = (1, 2, 3)

MEMORY_SEEDS: Tuple[int, ...] = tuple(range(465000, 465016))
MEMORY_DELAYS: Tuple[int, ...] = (1, 2, 3)
MEMORY_ORDERS: Tuple[int, ...] = (0, 1)
MEMORY_GOALS: Tuple[int, ...] = (0, 1)
MEMORY_MODES: Tuple[str, ...] = (
    "offline_complete",
    "online_complete",
    "offline_gap",
    "clean",
    "absent",
    "conflict",
    "spoof",
)
COMPLETE_MODES: Tuple[str, ...] = ("offline_complete", "online_complete")

EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
TAIL_MODEL_VARIANT: str = "feedback"
MEMORY_VARIANT: str = "aligned"
TAIL_MODEL_LABELS: Tuple[str, ...] = tuple(
    f"{p}:{TAIL_MODEL_VARIANT}" for p in EXPECTED_POLICIES
)

FILE_NAMES: Dict[str, str] = {
    "probe_tail": "probe_tail.jsonl",
    "treatment_tail": "treatment_tail.jsonl",
    "probe_memory": "probe_memory.jsonl",
    "treatment_memory": "treatment_memory.jsonl",
}

SHALLOW_PAIR_MIN: float = 0.90
DEEP_PAIR_MIN: float = 0.90
IMMEDIATE_MIN: float = 0.95
AGG_DEEP_GAIN_MIN: float = 0.05
MEMORY_OVERALL_MIN: float = 0.99
MEMORY_MODE_MIN: float = 0.99
MEMORY_MAX_LOSS_VS_PROBE: float = 0.01

REQUIRED_MEMORY_FIELDS: Tuple[str, ...] = (
    "policy",
    "variant",
    "seed",
    "delay",
    "order",
    "goal",
    "mode",
    "actions",
    "outcomes",
    "invalid",
    "reads",
    "scans",
    "at_goal",
    "success",
    "unsupported_answer",
)


def _get_hidden_tail_score():
    from experiments import hidden_tail_score

    return hidden_tail_score


def _get_tail_transfer():
    from experiments import tail_transfer

    return tail_transfer


def _get_memory_replay():
    from experiments import memory_replay

    return memory_replay


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _refuse_overwrite(out_path: Path) -> None:
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_path}")


def _paired_counts(
    probe_map: Mapping[Any, bool],
    treatment_map: Mapping[Any, bool],
) -> Dict[str, int]:
    """Compute paired wins/losses/both_pass/both_fail between probe and treatment."""
    if probe_map.keys() != treatment_map.keys():
        raise ValueError(
            f"Paired key mismatch: only_probe={len(set(probe_map) - set(treatment_map))}, "
            f"only_treatment={len(set(treatment_map) - set(probe_map))}"
        )
    wins = 0
    losses = 0
    both_pass = 0
    both_fail = 0
    for key in probe_map:
        p = bool(probe_map[key])
        t = bool(treatment_map[key])
        if t and not p:
            wins += 1
        elif p and not t:
            losses += 1
        elif p and t:
            both_pass += 1
        else:
            both_fail += 1
    return {
        "total": len(probe_map),
        "wins": wins,
        "losses": losses,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net": wins - losses,
    }


def _summarize_memory_group(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    success = sum(1 for x in items if x["success"])
    unsupported = sum(1 for x in items if x["unsupported_answer"])
    invalid = sum(int(x["invalid"]) for x in items)
    reads = sum(int(x["reads"]) for x in items)
    scans = sum(int(x["scans"]) for x in items)
    timeouts = sum(1 for x in items if x["timeout"])
    steps = sum(int(x["steps"]) for x in items)
    return {
        "count": n,
        "success": success,
        "success_rate": _rate(success, n),
        "unsupported": unsupported,
        "invalid": invalid,
        "reads": reads,
        "scans": scans,
        "timeouts": timeouts,
        "actions_total": steps,
        "mean_actions": _rate(steps, n),
        "mean_reads": _rate(reads, n),
        "mean_scans": _rate(scans, n),
    }


def score_memory_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    seeds: Sequence[int] = MEMORY_SEEDS,
    delays: Sequence[int] = MEMORY_DELAYS,
    orders: Sequence[int] = MEMORY_ORDERS,
    goals: Sequence[int] = MEMORY_GOALS,
    modes: Sequence[str] = MEMORY_MODES,
    variant: str = MEMORY_VARIANT,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate and replay aligned memory rows using ``memory_replay.replay_episode``."""
    replay = _get_memory_replay().replay_episode if replay_fn is None else replay_fn

    expected_keys = {
        (p, int(s), int(d), int(o), int(g), str(m))
        for p in expected_policies
        for s in seeds
        for d in delays
        for o in orders
        for g in goals
        for m in modes
    }

    seen: set[Tuple[Any, ...]] = set()
    by_policy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    episode_results: Dict[Tuple[Any, ...], bool] = {}

    for idx, row in enumerate(rows):
        missing = [k for k in REQUIRED_MEMORY_FIELDS if k not in row]
        if missing:
            raise ValueError(f"memory row {idx} missing fields: {missing}")

        for field in ("seed", "delay", "order", "goal", "invalid", "reads", "scans"):
            if type(row[field]) is not int:
                raise ValueError(f"memory row {idx} requires integer {field}")
        for field in ("at_goal", "success", "unsupported_answer"):
            if type(row[field]) is not bool:
                raise ValueError(f"memory row {idx} requires boolean {field}")
        for field in ("actions", "outcomes"):
            if not isinstance(row[field], list) or any(type(v) is not int for v in row[field]):
                raise ValueError(f"memory row {idx} requires integer list {field}")

        row_variant = str(row["variant"])
        if row_variant != variant:
            raise ValueError(
                f"memory row {idx} has variant {row_variant!r}; expected {variant!r}"
            )

        policy = str(row["policy"])
        seed = int(row["seed"])
        delay = int(row["delay"])
        order = int(row["order"])
        goal = int(row["goal"])
        mode = str(row["mode"])
        key = (policy, seed, delay, order, goal, mode)

        if key in seen:
            raise ValueError(f"duplicate memory key {key}")
        seen.add(key)

        actions = row["actions"]
        res = replay(delay, order, goal, mode, actions)

        logged_outcomes = [int(x) for x in row["outcomes"]]
        if logged_outcomes != list(res["outcomes"]):
            raise ValueError(f"memory outcome mismatch for {key}")

        for field in ("invalid", "reads", "scans"):
            if int(row[field]) != int(res[field]):
                raise ValueError(
                    f"memory field {field!r} mismatch for {key}: "
                    f"logged={row[field]!r}, replayed={res[field]!r}"
                )

        for field in ("at_goal", "success", "unsupported_answer"):
            if bool(row[field]) != bool(res[field]):
                raise ValueError(
                    f"memory field {field!r} mismatch for {key}: "
                    f"logged={row[field]!r}, replayed={res[field]!r}"
                )

        terminal = {4: "ANSWER", 5: "ABSTAIN"}.get(actions[-1], "TIMEOUT")
        if row.get("terminated_by") != terminal:
            raise ValueError(f"memory termination mismatch for {key}")
        is_timeout = terminal == "TIMEOUT"

        record = {
            "policy": policy,
            "seed": seed,
            "delay": delay,
            "order": order,
            "goal": goal,
            "mode": mode,
            "steps": len(actions),
            "invalid": int(res["invalid"]),
            "reads": int(res["reads"]),
            "scans": int(res["scans"]),
            "at_goal": bool(res["at_goal"]),
            "success": bool(res["success"]),
            "unsupported_answer": bool(res["unsupported_answer"]),
            "timeout": bool(is_timeout),
        }
        by_policy[policy].append(record)
        episode_results[key] = bool(res["success"])

    missing_keys = expected_keys - seen
    extra_keys = seen - expected_keys
    if missing_keys or extra_keys:
        raise ValueError(
            f"memory grid mismatch: missing={len(missing_keys)}, extra={len(extra_keys)}"
        )

    policies_summary: Dict[str, Any] = {}
    for policy in sorted(expected_policies):
        items = by_policy[policy]
        by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for item in items:
            by_mode[item["mode"]].append(item)
        complete_reads = sum(
            int(item["reads"]) for item in items if item["mode"] in COMPLETE_MODES
        )
        complete_scans = sum(
            int(item["scans"]) for item in items if item["mode"] in COMPLETE_MODES
        )
        policies_summary[policy] = {
            "overall": _summarize_memory_group(items),
            "by_mode": {m: _summarize_memory_group(by_mode[m]) for m in modes if m in by_mode},
            "complete_reads": complete_reads,
            "complete_scans": complete_scans,
        }

    return {
        "policies": policies_summary,
        "episodes": episode_results,
    }


def _tail_paired_maps(rows, worlds, policy):
    """Replay the validated rows to recover within-world changes."""
    score = _get_hidden_tail_score()
    maps = {"episodes": {}, "shallow": {}, "deep": {}, "immediate": {}}
    invalid = 0
    for row in rows:
        if row["policy"] != policy:
            continue
        key = tuple(row["key"])
        sim = score.replay_case(key, row["actions"], worlds[key])
        maps["episodes"][key] = sim["success"]
        invalid += row["invalid"]
    for key, success in maps["episodes"].items():
        group = key[:3]
        if key[3] == "immediate":
            maps["immediate"][group] = success
        elif key[3].endswith("_hit"):
            depth = key[3][:-4]
            maps[depth][group] = success and maps["episodes"][(*group, depth + "_miss")]
    return maps, invalid


def score_persistence(
    probe_tail_rows: Sequence[Mapping[str, Any]],
    treatment_tail_rows: Sequence[Mapping[str, Any]],
    probe_memory_rows: Sequence[Mapping[str, Any]],
    treatment_memory_rows: Sequence[Mapping[str, Any]],
    *,
    tail_seed: int = TAIL_SEED,
    tail_n: int = TAIL_N,
    tail_delays: Sequence[int] = TAIL_DELAYS,
    memory_seeds: Sequence[int] = MEMORY_SEEDS,
    memory_delays: Sequence[int] = MEMORY_DELAYS,
    memory_orders: Sequence[int] = MEMORY_ORDERS,
    memory_goals: Sequence[int] = MEMORY_GOALS,
    memory_modes: Sequence[str] = MEMORY_MODES,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    score_tail_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    check_script_fn: Optional[Callable[..., Tuple[bool, Optional[str]]]] = None,
    replay_memory_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Score J467 persistence vs retention across four JSONL datasets."""
    score_tail = _get_hidden_tail_score().score_rows if score_tail_fn is None else score_tail_fn
    check_script = (
        _get_tail_transfer().check_script_rows_match
        if check_script_fn is None
        else check_script_fn
    )

    tail_delays_t = tuple(int(d) for d in tail_delays)
    probe_tail_report = score_tail(
        list(probe_tail_rows),
        held_out=True,
        seed=int(tail_seed),
        n=int(tail_n),
        delays=tail_delays_t,
    )
    treatment_tail_report = score_tail(
        list(treatment_tail_rows),
        held_out=True,
        seed=int(tail_seed),
        n=int(tail_n),
        delays=tail_delays_t,
    )

    script_rows_match, script_match_error = check_script(
        probe_tail_rows, treatment_tail_rows
    )
    probe_script_ok = probe_tail_report.get("probe_ceiling_ok") is True
    treatment_script_ok = treatment_tail_report.get("probe_ceiling_ok") is True
    script_perfect = probe_script_ok and treatment_script_ok

    probe_mem = score_memory_rows(
        probe_memory_rows,
        expected_policies=expected_policies,
        seeds=memory_seeds,
        delays=memory_delays,
        orders=memory_orders,
        goals=memory_goals,
        modes=memory_modes,
        replay_fn=replay_memory_fn,
    )
    treatment_mem = score_memory_rows(
        treatment_memory_rows,
        expected_policies=expected_policies,
        seeds=memory_seeds,
        delays=memory_delays,
        orders=memory_orders,
        goals=memory_goals,
        modes=memory_modes,
        replay_fn=replay_memory_fn,
    )

    per_policy: Dict[str, Any] = {}
    all_policies_pass = True
    agg_probe_deep_passed = 0
    agg_treat_deep_passed = 0
    agg_deep_total = 0

    worlds = None
    if score_tail_fn is None:
        from experiments import hidden_tail
        worlds = dict(hidden_tail.cases(tail_seed, tail_n, tail_delays_t))

    for policy in expected_policies:
        label = f"{policy}:{TAIL_MODEL_VARIANT}"
        pt = probe_tail_report.get("labels", {}).get(label)
        tt = treatment_tail_report.get("labels", {}).get(label)
        pm = probe_mem["policies"].get(policy)
        tm = treatment_mem["policies"].get(policy)

        if pt is None or tt is None or pm is None or tm is None:
            per_policy[policy] = {
                "present_in_all": False,
                "pass": False,
            }
            all_policies_pass = False
            continue

        paired = {}
        if worlds is not None:
            before, invalid_before = _tail_paired_maps(probe_tail_rows, worlds, policy)
            after, invalid_after = _tail_paired_maps(treatment_tail_rows, worlds, policy)
            paired = {k: _paired_counts(before[k], after[k]) for k in before}
            for info, invalid, maps in ((pt, invalid_before, before), (tt, invalid_after, after)):
                info["overall"]["invalid"] = invalid
                for depth in ("shallow", "deep"):
                    if sum(maps[depth].values()) != info["pairs"][depth]["passed"]:
                        raise ValueError(f"{policy} {depth} pair replay mismatch")

        t_shallow_rate = float(tt["pairs"]["shallow"]["rate"])
        t_deep_rate = float(tt["pairs"]["deep"]["rate"])
        t_deep_passed = int(tt["pairs"]["deep"]["passed"])
        t_deep_total = int(tt["pairs"]["deep"]["total"])
        p_deep_passed = int(pt["pairs"]["deep"]["passed"])
        p_deep_total = int(pt["pairs"]["deep"]["total"])
        t_imm_rate = float(tt["by_mode"].get("immediate", {}).get("success_rate", 0.0))
        t_tail_unsupported = int(tt["overall"]["unsupported"])

        agg_probe_deep_passed += p_deep_passed
        agg_treat_deep_passed += t_deep_passed
        agg_deep_total += t_deep_total

        tail_shallow_ok = t_shallow_rate >= SHALLOW_PAIR_MIN
        tail_deep_ok = t_deep_rate >= DEEP_PAIR_MIN
        tail_imm_ok = t_imm_rate >= IMMEDIATE_MIN
        tail_unsupported_ok = t_tail_unsupported == 0
        tail_deep_no_drop_ok = t_deep_passed >= p_deep_passed

        tm_overall_rate = float(tm["overall"]["success_rate"])
        pm_overall_rate = float(pm["overall"]["success_rate"])
        mem_loss_vs_probe = pm_overall_rate - tm_overall_rate
        mem_min_mode_rate = min(
            float(tm["by_mode"][m]["success_rate"]) for m in memory_modes
        )
        mem_unsupported = int(tm["overall"]["unsupported"])
        mem_complete_reads = int(tm["complete_reads"])

        mem_overall_ok = tm_overall_rate >= MEMORY_OVERALL_MIN
        mem_modes_ok = mem_min_mode_rate >= MEMORY_MODE_MIN
        mem_unsupported_ok = mem_unsupported == 0
        mem_complete_reads_ok = mem_complete_reads == 0
        mem_loss_ok = mem_loss_vs_probe <= MEMORY_MAX_LOSS_VS_PROBE

        p_ep_map = {
            k[1:]: v for k, v in probe_mem["episodes"].items() if k[0] == policy
        }
        t_ep_map = {
            k[1:]: v for k, v in treatment_mem["episodes"].items() if k[0] == policy
        }
        mem_paired = _paired_counts(p_ep_map, t_ep_map)

        policy_pass = all(
            (
                tail_shallow_ok,
                tail_deep_ok,
                tail_imm_ok,
                tail_unsupported_ok,
                tail_deep_no_drop_ok,
                mem_overall_ok,
                mem_modes_ok,
                mem_unsupported_ok,
                mem_complete_reads_ok,
                mem_loss_ok,
            )
        )
        if not policy_pass:
            all_policies_pass = False

        per_policy[policy] = {
            "present_in_all": True,
            "tail": {
                "probe": pt,
                "treatment": tt,
                "paired": paired,
                "deep_count_delta": t_deep_passed - p_deep_passed,
                "deep_rate_delta": t_deep_rate - float(pt["pairs"]["deep"]["rate"]),
                "shallow_rate_delta": t_shallow_rate - float(pt["pairs"]["shallow"]["rate"]),
            },
            "memory": {
                "probe": pm,
                "treatment": tm,
                "overall_rate_delta": tm_overall_rate - pm_overall_rate,
                "paired": mem_paired,
            },
            "gates": {
                "tail_shallow_pair_ge_90": tail_shallow_ok,
                "tail_deep_pair_ge_90": tail_deep_ok,
                "tail_immediate_ge_95": tail_imm_ok,
                "tail_zero_unsupported": tail_unsupported_ok,
                "tail_deep_count_ge_probe": tail_deep_no_drop_ok,
                "memory_overall_ge_99": mem_overall_ok,
                "memory_per_mode_ge_99": mem_modes_ok,
                "memory_zero_unsupported": mem_unsupported_ok,
                "memory_complete_zero_reads": mem_complete_reads_ok,
                "memory_loss_vs_probe_le_1pp": mem_loss_ok,
                "pass": policy_pass,
            },
            "pass": policy_pass,
        }

    agg_deep_gain = _rate(agg_treat_deep_passed - agg_probe_deep_passed, agg_deep_total)
    agg_deep_gain_ok = agg_deep_total > 0 and agg_deep_gain >= AGG_DEEP_GAIN_MIN

    overall_pass = bool(
        all_policies_pass
        and agg_deep_gain_ok
        and script_perfect
        and script_rows_match
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "thresholds": {
            "shallow_pair_min": SHALLOW_PAIR_MIN,
            "deep_pair_min": DEEP_PAIR_MIN,
            "immediate_min": IMMEDIATE_MIN,
            "agg_deep_gain_min": AGG_DEEP_GAIN_MIN,
            "memory_overall_min": MEMORY_OVERALL_MIN,
            "memory_mode_min": MEMORY_MODE_MIN,
            "memory_max_loss_vs_probe": MEMORY_MAX_LOSS_VS_PROBE,
        },
        "script": {
            "probe_perfect": probe_script_ok,
            "treatment_perfect": treatment_script_ok,
            "perfect": script_perfect,
            "rows_match": bool(script_rows_match),
            "match_error": script_match_error,
        },
        "aggregate": {
            "probe_deep_passed": agg_probe_deep_passed,
            "treatment_deep_passed": agg_treat_deep_passed,
            "deep_total": agg_deep_total,
            "deep_gain": agg_deep_gain,
            "deep_gain_ge_5pp": agg_deep_gain_ok,
        },
        "per_policy": per_policy,
        "all_policies_pass": all_policies_pass,
        "decision": "adopt" if overall_pass else "reject",
        "pass": overall_pass,
    }


def score_directory(
    root: Path | str,
    *,
    out_path: Optional[Path | str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Load the four JSONL files from ``root`` and score them."""
    root_path = Path(root)
    if out_path is not None:
        _refuse_overwrite(Path(out_path))

    datasets = {
        key: _load_jsonl(root_path / name) for key, name in FILE_NAMES.items()
    }
    report = score_persistence(
        datasets["probe_tail"],
        datasets["treatment_tail"],
        datasets["probe_memory"],
        datasets["treatment_memory"],
        **kwargs,
    )
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score J467 persistence vs retention runs.")
    parser.add_argument("--root", type=Path, required=True, help="Directory with four JSONL files.")
    parser.add_argument("--out", type=Path, required=True, help="New output JSON file path.")
    args = parser.parse_args(argv)

    if args.out.exists():
        print(f"Refusing to overwrite existing output: {args.out}", file=sys.stderr)
        return 2

    score_directory(args.root, out_path=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
