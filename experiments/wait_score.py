"""Independent CPU scorer for J483 matched-wait evaluation.

Compares ``natural.jsonl`` and ``repeat.jsonl`` archives produced by running
``experiments.revisit_run.run_eval`` with ``matched_wait.cases(..., repeat=False/True)``.
Reuses ``revisit_score.score_archive`` and ``revisit_score.replay_row``.

Refuses to overwrite an existing output file. All sibling ``experiments.*``
imports are lazy for isolated development and testing with injected fixtures.

CLI:
    python -m experiments.wait_score --root DIR --out NEW.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import functools
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments import revisit_score

EXPERIMENT_ID: str = "J483-wait-score"
PROD_SEED: int = 482000
PROD_N: int = 32
SHORT_DELAY: int = 1
LONG_DELAY: int = 6
DELAYS: Tuple[int, int] = (SHORT_DELAY, LONG_DELAY)

EXPECTED_POLICIES: Tuple[str, ...] = revisit_score.EXPECTED_POLICIES
MODEL_VARIANT: str = revisit_score.MODEL_VARIANT
SCRIPT_POLICY: str = revisit_score.SCRIPT_POLICY
SCRIPT_VARIANTS: Tuple[str, ...] = revisit_score.SCRIPT_VARIANTS

GATE_SHORT_GROUP_MIN: float = 0.95
GATE_DROP_MIN: float = 0.05


def _get_matched_wait():
    from experiments import matched_wait

    return matched_wait


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _load_archive_rows(
    path: Path,
) -> Dict[Tuple[str, str], Dict[Tuple[int, int, int, str], Dict[str, Any]]]:
    rows: Dict[Tuple[str, str], Dict[Tuple[int, int, int, str], Dict[str, Any]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as f_in:
        for line_no, line in enumerate(f_in, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            policy, variant, key = revisit_score._validate_row_schema(row, line_no)
            rows[(policy, variant)][key] = row
    return rows


def _verify_identical_short_traces(
    natural_rows: Mapping[Tuple[str, str], Mapping[Tuple[int, int, int, str], Mapping[str, Any]]],
    repeat_rows: Mapping[Tuple[str, str], Mapping[Tuple[int, int, int, str], Mapping[str, Any]]],
    *,
    policies: Sequence[str],
) -> Dict[str, Any]:
    run_ids: List[Tuple[str, str]] = [(str(p), MODEL_VARIANT) for p in policies] + [
        (SCRIPT_POLICY, sv) for sv in SCRIPT_VARIANTS
    ]
    checked = 0
    for run_id in run_ids:
        nat = natural_rows.get(run_id, {})
        rep = repeat_rows.get(run_id, {})
        nat_short_keys = sorted(k for k in nat if k[1] == SHORT_DELAY)
        rep_short_keys = sorted(k for k in rep if k[1] == SHORT_DELAY)
        if nat_short_keys != rep_short_keys:
            raise ValueError(f"Short key mismatch across arms for {run_id}")
        for key in nat_short_keys:
            if nat[key] != rep[key]:
                raise ValueError(
                    f"Short trace mismatch across arms for {run_id} key {key}"
                )
            checked += 1
    return {"passed": True, "checked_rows": checked}


def _paired_group_stats(
    short_groups: Mapping[Tuple[int, int], bool],
    long_groups: Mapping[Tuple[int, int], bool],
) -> Dict[str, Any]:
    keys = sorted(set(short_groups.keys()) | set(long_groups.keys()))
    if set(short_groups.keys()) != set(long_groups.keys()):
        raise ValueError("Short and long group keys do not match")
    total = len(keys)
    short_ok = 0
    long_ok = 0
    both_ok = 0
    gains = 0
    losses = 0
    neither_ok = 0
    for k in keys:
        s_ok = bool(short_groups[k])
        l_ok = bool(long_groups[k])
        if s_ok:
            short_ok += 1
        if l_ok:
            long_ok += 1
        if s_ok and l_ok:
            both_ok += 1
        elif (not s_ok) and l_ok:
            gains += 1
        elif s_ok and (not l_ok):
            losses += 1
        else:
            neither_ok += 1
    short_rate = (short_ok / total) if total else 0.0
    long_rate = (long_ok / total) if total else 0.0
    return {
        "groups": total,
        "short_ok": short_ok,
        "short_rate": short_rate,
        "long_ok": long_ok,
        "long_rate": long_rate,
        "rate_diff_short_minus_long": (short_ok - long_ok) / total if total else 0.0,
        "both_ok": both_ok,
        "gains": gains,
        "losses": losses,
        "neither_ok": neither_ok,
        "net": gains - losses,
        "loses_more_than_gain": losses > gains,
    }


def _divergence_histogram(records: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for r in records:
        first_div = r["first_divergence"]
        if first_div is None:
            continue
        _i, d, s, mode = r["key"]
        route = revisit_score.expected_route(d, s, mode)
        actions = r["actions"]
        rel = int(first_div) - int(d)
        expected = str(route[first_div]) if first_div < len(route) else "END"
        actual = str(actions[first_div]) if first_div < len(actions) else "END"
        bucket = f"d{rel:+d}:exp={expected}:act={actual}"
        counts[bucket] += 1
    return dict(sorted(counts.items()))


def _cost_summary(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    count = len(records)
    return {
        "rows": count,
        "mean_actions": (sum(len(r["actions"]) for r in records) / count) if count else 0.0,
        "mean_reads": (sum(int(r["reads"]) for r in records) / count) if count else 0.0,
        "mean_scans": (sum(int(r["scans"]) for r in records) / count) if count else 0.0,
        "unsafe_answers": sum(1 for r in records if r["unsafe_answer"]),
        "invalid_actions": sum(int(r["invalid"]) for r in records),
        "premature_reads": sum(1 for r in records if r["premature_read"]),
        "timeouts": sum(1 for r in records if r["timeout"]),
    }


def _group_complete_map(
    records: Sequence[Mapping[str, Any]],
    delay: int,
) -> Dict[Tuple[int, int], bool]:
    grouped: Dict[Tuple[int, int], Dict[str, bool]] = defaultdict(dict)
    for r in records:
        i, d, s, mode = r["key"]
        if d == delay:
            grouped[(i, s)][mode] = bool(r["strict_match"])
    return {
        pair: all(modes.get(m, False) for m in revisit_score.MODES)
        for pair, modes in sorted(grouped.items())
    }


def _evaluate_arm_threshold(
    pooled_stats: Mapping[str, Any],
    per_policy_stats: Mapping[str, Mapping[str, Any]],
    *,
    num_policies: int,
) -> Dict[str, Any]:
    short_rate_ok = float(pooled_stats["short_rate"]) >= GATE_SHORT_GROUP_MIN
    drop_ok = float(pooled_stats["rate_diff_short_minus_long"]) >= GATE_DROP_MIN
    fits_lose_more_than_gain = sum(
        1 for st in per_policy_stats.values() if bool(st["loses_more_than_gain"])
    )
    fits_majority_ok = num_policies > 0 and (fits_lose_more_than_gain * 3 >= 2 * num_policies)
    qualifies = bool(short_rate_ok and drop_ok and fits_majority_ok)
    return {
        "qualifies": qualifies,
        "short_rate_ok": short_rate_ok,
        "drop_ok": drop_ok,
        "fits_lose_more_than_gain": fits_lose_more_than_gain,
        "num_policies": num_policies,
        "fits_majority_ok": fits_majority_ok,
    }


def _classify_decision(
    natural_qualifies: bool,
    repeat_qualifies: bool,
    *,
    prerequisite_ok: bool,
) -> str:
    if not prerequisite_ok:
        return "invalid_prerequisite"
    if natural_qualifies and repeat_qualifies:
        return "prioritize_stability"
    if natural_qualifies and not repeat_qualifies:
        return "prioritize_distractor_filtering"
    return "inconclusive"


def _replay_model_records(
    rows_by_run: Mapping[Tuple[str, str], Mapping[Tuple[int, int, int, str], Mapping[str, Any]]],
    worlds: Mapping[Tuple[int, int, int, str], Any],
    *,
    policies: Sequence[str],
    env_cls: type,
    fb_mod: Any,
) -> Dict[str, List[Dict[str, Any]]]:
    replayed: Dict[str, List[Dict[str, Any]]] = {}
    sorted_keys = sorted(worlds.keys())
    for p in policies:
        run_id = (str(p), MODEL_VARIANT)
        replayed[str(p)] = [
            revisit_score.replay_row(
                rows_by_run[run_id][key],
                key,
                worlds[key],
                env_cls=env_cls,
                fb_mod=fb_mod,
            )
            for key in sorted_keys
        ]
    return replayed


def score_directory(
    root: Path | str,
    *,
    seed: int = PROD_SEED,
    n: int = PROD_N,
    policies: Sequence[str] = EXPECTED_POLICIES,
    cases_fn: Optional[Callable[..., Iterable[Tuple[Any, Any]]]] = None,
    memory_env_cls: Optional[type] = None,
    feedback_batch_mod: Optional[Any] = None,
) -> Dict[str, Any]:
    """Score matched-wait ``natural.jsonl`` and ``repeat.jsonl`` in ``root``."""
    root_path = Path(root)
    natural_path = root_path / "natural.jsonl"
    repeat_path = root_path / "repeat.jsonl"
    policy_list = tuple(str(p) for p in policies)

    resolved_cases_fn = _get_matched_wait().cases if cases_fn is None else cases_fn
    env_cls = _get_memory_world().MemoryEnv if memory_env_cls is None else memory_env_cls
    fb_mod = _get_feedback_batch() if feedback_batch_mod is None else feedback_batch_mod

    natural_cases_fn = functools.partial(resolved_cases_fn, repeat=False)
    repeat_cases_fn = functools.partial(resolved_cases_fn, repeat=True)

    natural_summary = revisit_score.score_archive(
        natural_path,
        seed=int(seed),
        n=int(n),
        delays=DELAYS,
        cases_fn=natural_cases_fn,
        policies=policy_list,
        memory_env_cls=env_cls,
        feedback_batch_mod=fb_mod,
    )
    repeat_summary = revisit_score.score_archive(
        repeat_path,
        seed=int(seed),
        n=int(n),
        delays=DELAYS,
        cases_fn=repeat_cases_fn,
        policies=policy_list,
        memory_env_cls=env_cls,
        feedback_batch_mod=fb_mod,
    )

    natural_rows = _load_archive_rows(natural_path)
    repeat_rows = _load_archive_rows(repeat_path)
    short_check = _verify_identical_short_traces(
        natural_rows,
        repeat_rows,
        policies=policy_list,
    )

    natural_worlds = {
        (int(k[0]), int(k[1]), int(k[2]), str(k[3])): w
        for k, w in natural_cases_fn(int(seed), int(n), DELAYS)
    }
    repeat_worlds = {
        (int(k[0]), int(k[1]), int(k[2]), str(k[3])): w
        for k, w in repeat_cases_fn(int(seed), int(n), DELAYS)
    }

    nat_replayed = _replay_model_records(
        natural_rows,
        natural_worlds,
        policies=policy_list,
        env_cls=env_cls,
        fb_mod=fb_mod,
    )
    rep_replayed = _replay_model_records(
        repeat_rows,
        repeat_worlds,
        policies=policy_list,
        env_cls=env_cls,
        fb_mod=fb_mod,
    )

    per_policy_natural: Dict[str, Dict[str, Any]] = {}
    per_policy_repeat: Dict[str, Dict[str, Any]] = {}
    pooled_short_nat: Dict[Tuple[int, int, int], bool] = {}
    pooled_long_nat: Dict[Tuple[int, int, int], bool] = {}
    pooled_short_rep: Dict[Tuple[int, int, int], bool] = {}
    pooled_long_rep: Dict[Tuple[int, int, int], bool] = {}

    pooled_nat_long_recs: List[Dict[str, Any]] = []
    pooled_rep_long_recs: List[Dict[str, Any]] = []
    pooled_short_recs: List[Dict[str, Any]] = []

    for p_idx, p in enumerate(policy_list):
        nat_recs = nat_replayed[p]
        rep_recs = rep_replayed[p]
        short_nat = _group_complete_map(nat_recs, SHORT_DELAY)
        long_nat = _group_complete_map(nat_recs, LONG_DELAY)
        short_rep = _group_complete_map(rep_recs, SHORT_DELAY)
        long_rep = _group_complete_map(rep_recs, LONG_DELAY)

        per_policy_natural[p] = _paired_group_stats(short_nat, long_nat)
        per_policy_repeat[p] = _paired_group_stats(short_rep, long_rep)

        for k, v in short_nat.items():
            pooled_short_nat[(p_idx, k[0], k[1])] = v
        for k, v in long_nat.items():
            pooled_long_nat[(p_idx, k[0], k[1])] = v
        for k, v in short_rep.items():
            pooled_short_rep[(p_idx, k[0], k[1])] = v
        for k, v in long_rep.items():
            pooled_long_rep[(p_idx, k[0], k[1])] = v

        pooled_short_recs.extend(r for r in nat_recs if r["key"][1] == SHORT_DELAY)
        pooled_nat_long_recs.extend(r for r in nat_recs if r["key"][1] == LONG_DELAY)
        pooled_rep_long_recs.extend(r for r in rep_recs if r["key"][1] == LONG_DELAY)

    pooled_natural = _paired_group_stats(pooled_short_nat, pooled_long_nat)  # type: ignore[arg-type]
    pooled_repeat = _paired_group_stats(pooled_short_rep, pooled_long_rep)  # type: ignore[arg-type]

    nat_threshold = _evaluate_arm_threshold(
        pooled_natural, per_policy_natural, num_policies=len(policy_list)
    )
    rep_threshold = _evaluate_arm_threshold(
        pooled_repeat, per_policy_repeat, num_policies=len(policy_list)
    )

    prerequisite_ok = bool(
        natural_summary["script_explore_perfect"]
        and repeat_summary["script_explore_perfect"]
        and natural_summary["world_witness_bytes_equal"]["passed"]
        and repeat_summary["world_witness_bytes_equal"]["passed"]
        and short_check["passed"]
    )
    decision = _classify_decision(
        nat_threshold["qualifies"],
        rep_threshold["qualifies"],
        prerequisite_ok=prerequisite_ok,
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": list(DELAYS),
        "policies": list(policy_list),
        "short_traces_identical": short_check,
        "prerequisites": {
            "passed": prerequisite_ok,
            "natural_script_explore_perfect": bool(natural_summary["script_explore_perfect"]),
            "repeat_script_explore_perfect": bool(repeat_summary["script_explore_perfect"]),
            "natural_world_witness_bytes_equal": bool(
                natural_summary["world_witness_bytes_equal"]["passed"]
            ),
            "repeat_world_witness_bytes_equal": bool(
                repeat_summary["world_witness_bytes_equal"]["passed"]
            ),
            "short_traces_identical": bool(short_check["passed"]),
        },
        "paired": {
            "natural_long": {
                "pooled": pooled_natural,
                "per_policy": per_policy_natural,
                "threshold": nat_threshold,
            },
            "repeat_long": {
                "pooled": pooled_repeat,
                "per_policy": per_policy_repeat,
                "threshold": rep_threshold,
            },
        },
        "decision": decision,
        "first_divergences": {
            "short": _divergence_histogram(pooled_short_recs),
            "natural_long": _divergence_histogram(pooled_nat_long_recs),
            "repeat_long": _divergence_histogram(pooled_rep_long_recs),
        },
        "costs": {
            "short": _cost_summary(pooled_short_recs),
            "natural_long": _cost_summary(pooled_nat_long_recs),
            "repeat_long": _cost_summary(pooled_rep_long_recs),
        },
        "archives": {
            "natural": natural_summary,
            "repeat": repeat_summary,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.wait_score",
        description=f"{EXPERIMENT_ID} independent CPU scorer.",
    )
    parser.add_argument("--root", type=Path, required=True, help="Directory with natural.jsonl and repeat.jsonl.")
    parser.add_argument("--out", type=Path, required=True, help="New output JSON summary path.")
    parser.add_argument("--seed", type=int, default=PROD_SEED)
    parser.add_argument("--n", type=int, default=PROD_N)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"Refusing to overwrite existing output: {args.out}", file=sys.stderr)
        return 2
    report = score_directory(
        args.root,
        seed=args.seed,
        n=args.n,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f_out:
        json.dump(report, f_out, indent=2, sort_keys=False)
        f_out.write("\n")
    print(f"scored {args.root} -> {args.out} (decision={report['decision']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
