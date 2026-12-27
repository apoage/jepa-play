"""J433-integrated-score: Replay, validate and score J430–J432 integrated evaluation.

Uses stdlib and historical evaluation/replay modules only:
  - ``experiments.feedback_score.grid``
  - ``experiments.memory_replay``
  - ``experiments.revise_eval._replay_episode``
  - ``experiments.revise_world``
  - ``experiments.branch_env``

CLI:
  python -m experiments.integrated_score \\
    --memory MEMORY_JSONL --revision REVISION_JSONL --stream STREAM_JSONL \\
    --out NEW_JSON --held-out
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from experiments import branch_env, feedback_score, memory_replay, revise_eval, revise_world

EXPERIMENT_ID: str = "J433-integrated-score"

SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
POLICIES: Tuple[str, ...] = tuple(f"rotated_{s}" for s in SEEDS)
VARIANTS: Tuple[str, ...] = ("control", "constant", "aligned")
DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = tuple(memory_replay.MODES)

MEMORY_SEEDS: Tuple[int, ...] = tuple(range(430000, 430032))
REVISION_SEED: int = 431000
REVISION_N: int = 32

STREAM_MEMORY_SEED: int = 430000
STREAM_MEMORY_DELAY: int = 3
STREAM_REVISION_INDEX: int = 0
STREAM_REVISION_DELAY: int = 3

MEM_METRICS: Tuple[str, ...] = ("success", "unsupported_answer", "reads", "scans", "invalid")


def _new_mem_bucket() -> Dict[str, int]:
    return {k: 0 for k in MEM_METRICS} | {"total": 0}


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_text_s(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val)) and float(val) >= 0.0


def _validate_stream_row(
    row: Mapping[str, Any],
    *,
    seen_query_ids: Set[int],
    memory_actions: Mapping[Tuple[Any, ...], List[int]],
    revision_actions: Mapping[Tuple[Any, ...], List[int]],
) -> Tuple[str, Tuple[Any, ...], bool]:
    """Validate one stream row and return (policy, sample_key, row_passed)."""
    policy = row["policy"]
    variant = row["variant"]
    if variant != "aligned":
        raise ValueError(f"Stream row variant must be 'aligned', got {variant!r}")

    query_id = row["query_id"]
    if not _is_strict_int(query_id):
        raise ValueError(f"Stream query_id must be int, got {query_id!r}")
    if query_id in seen_query_ids:
        raise ValueError(f"Duplicate stream query_id: {query_id}")
    seen_query_ids.add(query_id)

    task = row["task"]
    actions = row["actions"]
    if not isinstance(actions, list) or not all(_is_strict_int(a) for a in actions):
        raise ValueError(f"Stream actions must be list[int] for query_id={query_id}")

    if task == "memory":
        sample_key: Tuple[Any, ...] = (
            policy,
            "memory",
            int(row["seed"]),
            int(row["delay"]),
            int(row["order"]),
            int(row["goal"]),
            str(row["mode"]),
        )
        ref_key = (
            policy,
            variant,
            int(row["seed"]),
            int(row["delay"]),
            int(row["order"]),
            int(row["goal"]),
            str(row["mode"]),
        )
        expected_actions = memory_actions.get(ref_key)
        if expected_actions is None:
            raise ValueError(f"Stream memory key missing from memory records: {ref_key}")
    elif task == "revision":
        key_tuple = tuple(int(x) for x in row["key"])
        sample_key = (policy, "revision", key_tuple)
        ref_key = (policy, variant, key_tuple)
        expected_actions = revision_actions.get(ref_key)
        if expected_actions is None:
            raise ValueError(f"Stream revision key missing from revision records: {ref_key}")
    else:
        raise ValueError(f"Unknown stream task {task!r} for query_id={query_id}")

    actions_match = actions == expected_actions
    if not actions_match:
        raise ValueError(
            f"Stream actions mismatch for {sample_key}: "
            f"stream={actions}, saved={expected_actions}"
        )

    tiles = row["tiles"]
    tiles_ok = _is_strict_int(tiles) and tiles == len(actions)
    text_s_ok = _is_valid_text_s(row["text_s"])
    stream_ok_flag = row["stream_ok"] is True

    digests = row["digests"]
    digests_ok = isinstance(digests, list) and len(digests) == len(actions)
    if digests_ok:
        for idx, d in enumerate(digests):
            if (
                not isinstance(d, Mapping)
                or not _is_strict_int(d.get("query_id"))
                or d.get("query_id") != query_id
                or not _is_strict_int(d.get("segment_index"))
                or d.get("segment_index") != idx
                or not isinstance(d.get("digest"), str)
                or len(d.get("digest", "")) == 0
            ):
                digests_ok = False
                break

    row_passed = bool(tiles_ok and text_s_ok and stream_ok_flag and digests_ok and actions_match)
    return policy, sample_key, row_passed


def _diff_counts(
    base_map: Mapping[Tuple[Any, ...], bool],
    other_map: Mapping[Tuple[Any, ...], bool],
) -> Dict[str, int]:
    gains = 0
    losses = 0
    both_true = 0
    both_false = 0
    for k, base_ok in base_map.items():
        other_ok = other_map[k]
        if base_ok and other_ok:
            both_true += 1
        elif (not base_ok) and other_ok:
            gains += 1
        elif base_ok and (not other_ok):
            losses += 1
        else:
            both_false += 1
    return {
        "gains": gains,
        "losses": losses,
        "both_true": both_true,
        "both_false": both_false,
    }


def score(
    memory_path: Path | str,
    revision_path: Path | str,
    stream_path: Path | str,
    *,
    policies: Sequence[str] = POLICIES,
    variants: Sequence[str] = VARIANTS,
    memory_seeds: Sequence[int] = MEMORY_SEEDS,
    revision_seed: int = REVISION_SEED,
    revision_n: int = REVISION_N,
    delays: Sequence[int] = DELAYS,
    stream_memory_seed: int = STREAM_MEMORY_SEED,
    stream_memory_delay: int = STREAM_MEMORY_DELAY,
    stream_revision_index: int = STREAM_REVISION_INDEX,
    stream_revision_delay: int = STREAM_REVISION_DELAY,
) -> Dict[str, Any]:
    """Validate grids, replay memory/revision/stream rows, and evaluate decision gates."""
    mem_p = Path(memory_path)
    rev_p = Path(revision_path)
    str_p = Path(stream_path)

    # 1. Memory grid + replay
    expected_mem = list(
        product(policies, variants, memory_seeds, delays, ORDERS, GOALS, MODES)
    )
    mem_summary: Dict[str, Dict[str, Any]] = {
        p: {
            v: {
                "overall": _new_mem_bucket(),
                "by_mode": {m: _new_mem_bucket() for m in MODES},
            }
            for v in variants
        }
        for p in policies
    }
    mem_success_map: Dict[Tuple[str, str], Dict[Tuple[Any, ...], bool]] = {
        (p, v): {} for p in policies for v in variants
    }
    memory_actions: Dict[Tuple[Any, ...], List[int]] = {}

    for r in feedback_score.grid(
        mem_p,
        ("policy", "variant", "seed", "delay", "order", "goal", "mode"),
        expected_mem,
    ):
        evidence = memory_replay.replay_episode(
            r["delay"], r["order"], r["goal"], r["mode"], r["actions"]
        )
        if any(r[k] != v for k, v in evidence.items()):
            raise ValueError(
                f"memory replay mismatch for {(r['policy'], r['variant'], r['seed'], r['delay'], r['order'], r['goal'], r['mode'])}"
            )
        p, v, mode = r["policy"], r["variant"], r["mode"]
        overall = mem_summary[p][v]["overall"]
        by_mode = mem_summary[p][v]["by_mode"][mode]
        overall["total"] += 1
        by_mode["total"] += 1
        for k in MEM_METRICS:
            val = int(evidence[k])
            overall[k] += val
            by_mode[k] += val

        case_key = (r["seed"], r["delay"], r["order"], r["goal"], mode)
        mem_success_map[(p, v)][case_key] = bool(evidence["success"])
        memory_actions[(p, v, *case_key)] = [int(a) for a in r["actions"]]

    # 2. Revision grid + replay
    worlds = dict(revise_world.cases(revision_seed, revision_n, tuple(delays)))
    expected_rev = list(product(policies, variants, worlds))
    rev_summary: Dict[str, Dict[str, Dict[str, int]]] = {
        p: {
            v: {"total": 0, "raw_success": 0, "efficient_success": 0}
            for v in variants
        }
        for p in policies
    }
    rev_eff_map: Dict[Tuple[str, str], Dict[Tuple[int, int, int, int], bool]] = {
        (p, v): {} for p in policies for v in variants
    }
    revision_actions: Dict[Tuple[Any, ...], List[int]] = {}

    for r in feedback_score.grid(
        rev_p,
        ("policy", "variant", "key"),
        expected_rev,
    ):
        k = tuple(int(x) for x in r["key"])
        evidence = revise_eval._replay_episode(
            worlds[k],
            k[1],
            k[3],
            r["actions"],
            r["outcomes"],
            r["raw_success"],
            r["efficient_success"],
            branch_env,
        )
        if not evidence["replay_ok"]:
            raise ValueError(f"revision replay mismatch for {(r['policy'], r['variant'], k)}")

        p, v = r["policy"], r["variant"]
        rev_summary[p][v]["total"] += 1
        rev_summary[p][v]["raw_success"] += int(evidence["raw_success"])
        rev_summary[p][v]["efficient_success"] += int(evidence["efficient_success"])
        rev_eff_map[(p, v)][k] = bool(evidence["efficient_success"])
        revision_actions[(p, v, k)] = [int(a) for a in r["actions"]]

    # 3. Stream grid + validation (aligned only)
    expected_stream_mem = [
        (p, "memory", stream_memory_seed, stream_memory_delay, order, goal, mode)
        for p in policies
        for order in ORDERS
        for goal in GOALS
        for mode in MODES
    ]
    expected_stream_rev = [
        (p, "revision", k)
        for p in policies
        for k in sorted(worlds)
        if k[0] == stream_revision_index and k[1] == stream_revision_delay
    ]
    pending_stream: Set[Tuple[Any, ...]] = set(expected_stream_mem) | set(expected_stream_rev)
    seen_query_ids: Set[int] = set()
    stream_summary: Dict[str, Dict[str, int]] = {
        p: {"total": 0, "passed": 0, "failed": 0, "memory": 0, "revision": 0}
        for p in policies
    }

    with str_p.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            policy, sample_key, row_passed = _validate_stream_row(
                row,
                seen_query_ids=seen_query_ids,
                memory_actions=memory_actions,
                revision_actions=revision_actions,
            )
            if sample_key not in pending_stream:
                raise ValueError(f"unrecognized or duplicate stream row {sample_key}")
            pending_stream.remove(sample_key)
            stream_summary[policy]["total"] += 1
            stream_summary[policy][row["task"]] += 1
            if row_passed:
                stream_summary[policy]["passed"] += 1
            else:
                stream_summary[policy]["failed"] += 1

    if pending_stream:
        raise ValueError(f"missing {len(pending_stream)} stream rows")

    # 4. Gains / losses & Decision gates per policy seed
    comparisons: Dict[str, Dict[str, Any]] = {}
    gates: Dict[str, Dict[str, bool]] = {}

    for p in policies:
        mem_vs_ctrl = _diff_counts(mem_success_map[(p, "control")], mem_success_map[(p, "aligned")])
        mem_vs_const = _diff_counts(mem_success_map[(p, "constant")], mem_success_map[(p, "aligned")])
        rev_vs_ctrl = _diff_counts(rev_eff_map[(p, "control")], rev_eff_map[(p, "aligned")])
        rev_vs_const = _diff_counts(rev_eff_map[(p, "constant")], rev_eff_map[(p, "aligned")])
        comparisons[p] = {
            "memory_aligned_vs_control": mem_vs_ctrl,
            "memory_aligned_vs_constant": mem_vs_const,
            "revision_aligned_vs_control": rev_vs_ctrl,
            "revision_aligned_vs_constant": rev_vs_const,
        }

        al_mem = mem_summary[p]["aligned"]["overall"]
        al_modes = mem_summary[p]["aligned"]["by_mode"]
        co_mem = mem_summary[p]["constant"]["overall"]
        al_rev = rev_summary[p]["aligned"]
        st = stream_summary[p]

        gates[p] = {
            "memory_overall_99": 100 * al_mem["success"] >= 99 * al_mem["total"],
            "memory_each_mode_99": all(
                100 * m["success"] >= 99 * m["total"] for m in al_modes.values()
            ),
            "memory_zero_unsupported": al_mem["unsupported_answer"] == 0,
            "memory_retain_control": mem_vs_ctrl["losses"] == 0,
            "memory_exceed_constant": al_mem["success"] > co_mem["success"],
            "revision_efficient_99": 100 * al_rev["efficient_success"] >= 99 * al_rev["total"],
            "revision_retain_control": rev_vs_ctrl["losses"] == 0,
            "stream_all_passed": st["total"] > 0 and st["passed"] == st["total"] and st["failed"] == 0,
        }

    passed = all(all(g.values()) for g in gates.values())
    return {
        "experiment_id": EXPERIMENT_ID,
        "memory": mem_summary,
        "revision": rev_summary,
        "stream": stream_summary,
        "comparisons": comparisons,
        "gates": gates,
        "passed": passed,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.integrated_score",
        description=f"{EXPERIMENT_ID} replay and scoring.",
    )
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--stream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--held-out", action="store_true", required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output file already exists (no overwrites): {args.out}")
    report = score(args.memory, args.revision, args.stream)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
