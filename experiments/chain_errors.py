"""J388-chain-errors: First-error localization from closed-loop chain traces.

No sibling imports from other J388-J390 modules or experiments.* modules.

CLI:
  python -m experiments.chain_errors --traces PATH --out NEW_DIR
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J388-chain-errors"

DEFAULT_ARMS: Tuple[str, ...] = ("carry_2901", "carry_2902", "carry_2903")
DEFAULT_SCHEDULES: Tuple[Tuple[int, int], ...] = ((2, 1), (3, 3))
DEFAULT_N: int = 32
PHASES: Tuple[str, ...] = ("root", "second_preview", "delay", "fork", "terminal")
DOMINANT_SHARE_THRESHOLD: float = 0.60

CaseKey = Tuple[int, int, int, int, int, int, int]


def expected_actions(d: int, side: int, missing: int) -> List[int]:
    """Expert action sequence for one episode: [1]*(d+2) + [1+side, 4+missing]."""
    return [1] * (int(d) + 2) + [1 + int(side), 4 + int(missing)]


def phase_for_step(d: int, t: int) -> str:
    """Map zero-based step index t within an episode of delay d to its phase."""
    d_i = int(d)
    t_i = int(t)
    if t_i == 0:
        return "root"
    if t_i == 1:
        return "second_preview"
    if 2 <= t_i <= d_i + 1:
        return "delay"
    if t_i == d_i + 2:
        return "fork"
    if t_i == d_i + 3:
        return "terminal"
    raise ValueError(f"step index t={t_i} out of range for d={d_i}")


def expected_keys(
    n: int,
    schedules: Sequence[Tuple[int, int]] = DEFAULT_SCHEDULES,
) -> set[CaseKey]:
    """Return the exact set of expected (i, d1, d2, s1, m1, s2, m2) keys."""
    return {
        (int(i), int(d1), int(d2), *bits)
        for i in range(int(n))
        for d1, d2 in schedules
        for bits in itertools.product(range(2), repeat=4)
    }


def _first_episode_error(
    episode: int,
    d: int,
    side: int,
    missing: int,
    actual_actions: Sequence[int],
) -> Optional[Dict[str, Any]]:
    exp = expected_actions(d, side, missing)
    for t, exp_act in enumerate(exp):
        if t >= len(actual_actions):
            raise ValueError(
                f"episode {episode} truncated at t={t} (got {len(actual_actions)} actions, expected {len(exp)})"
            )
        act = int(actual_actions[t])
        if act != exp_act:
            return {
                "episode": int(episode),
                "t": int(t),
                "phase": phase_for_step(d, t),
                "expected": int(exp_act),
                "actual": int(act),
            }
    return None


def find_first_error(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Find the earliest action deviation across E1 and E2, and check joint flags."""
    _, d1, d2, s1, m1, s2, m2 = (int(x) for x in rec["key"])
    t1_actions = rec["tree1_actions"]
    t2_actions = rec["tree2_actions"]
    e2_entered = bool(rec["e2_entered"])
    joint_correct = bool(rec["joint_correct"])
    t1_correct = bool(rec["tree1_correct"])
    t2_correct = bool(rec["tree2_correct"])

    if (t1_correct != (list(t1_actions) == expected_actions(d1, s1, m1))
            or t2_correct != (list(t2_actions) == expected_actions(d2, s2, m2))
            or bool(t2_actions) != e2_entered or not t1_actions
            or e2_entered != (t1_actions[-1] in (4, 5))
            or any(type(a) is not int or a not in range(7) for a in t1_actions + t2_actions)):
        raise ValueError("inconsistent episode trace")
    err1 = _first_episode_error(1, d1, s1, m1, t1_actions)
    if err1 is not None:
        if joint_correct:
            raise ValueError(
                f"inconsistent joint_correct=True with E1 error on key={rec['key']} arm={rec['arm']}"
            )
        return err1

    if not e2_entered:
        raise ValueError(
            f"inconsistent e2_entered=False after exact E1 on key={rec['key']} arm={rec['arm']}"
        )

    err2 = _first_episode_error(2, d2, s2, m2, t2_actions)
    if err2 is not None:
        if joint_correct:
            raise ValueError(
                f"inconsistent joint_correct=True with E2 error on key={rec['key']} arm={rec['arm']}"
            )
        return err2

    if not (joint_correct and t1_correct and t2_correct):
        raise ValueError(
            f"inconsistent flags (joint_correct={joint_correct}, tree1_correct={t1_correct}, "
            f"tree2_correct={t2_correct}) on exact action match key={rec['key']} arm={rec['arm']}"
        )
    return None


def _new_bucket() -> Dict[str, Any]:
    return {
        "total": 0,
        "exact": 0,
        "failed": 0,
        "phase_counts": {p: 0 for p in PHASES},
        "by_episode": {
            "1": {p: 0 for p in PHASES},
            "2": {p: 0 for p in PHASES},
        },
        "expected_vs_actual": {
            "1": {p: Counter() for p in PHASES},
            "2": {p: Counter() for p in PHASES},
        },
    }


def _update_bucket(bucket: Dict[str, Any], first_error: Optional[Dict[str, Any]]) -> None:
    bucket["total"] += 1
    if first_error is None:
        bucket["exact"] += 1
        return
    bucket["failed"] += 1
    ep = str(first_error["episode"])
    phase = first_error["phase"]
    bucket["phase_counts"][phase] += 1
    bucket["by_episode"][ep][phase] += 1
    pair = f"{first_error['expected']}->{first_error['actual']}"
    bucket["expected_vs_actual"][ep][phase][pair] += 1


def _finalize_bucket(bucket: Dict[str, Any]) -> Dict[str, Any]:
    failed = bucket["failed"]
    phase_shares = {
        p: (bucket["phase_counts"][p] / failed if failed else 0.0) for p in PHASES
    }
    dominant = None
    if failed > 0:
        top_phase, top_count = max(bucket["phase_counts"].items(), key=lambda kv: kv[1])
        if (top_count / failed) >= DOMINANT_SHARE_THRESHOLD:
            dominant = top_phase
    return {
        "total": bucket["total"],
        "exact": bucket["exact"],
        "failed": bucket["failed"],
        "phase_counts": dict(bucket["phase_counts"]),
        "phase_shares": phase_shares,
        "dominant_phase": dominant,
        "by_episode": {
            ep: dict(counts) for ep, counts in bucket["by_episode"].items()
        },
        "expected_vs_actual": {
            ep: {p: dict(sorted(c.items())) for p, c in phases.items()}
            for ep, phases in bucket["expected_vs_actual"].items()
        },
    }


def _iter_jsonl_gz(path: Path) -> Iterable[Dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                yield json.loads(line)


def analyze_traces(
    traces_path: Path,
    out_dir: Path,
    *,
    arms: Sequence[str] = DEFAULT_ARMS,
    schedules: Sequence[Tuple[int, int]] = DEFAULT_SCHEDULES,
    n: Optional[int] = DEFAULT_N,
) -> Dict[str, Any]:
    """Read traces, validate keys/duplicates/joint flags, write rows.jsonl.gz and summary.json."""
    traces_path = Path(traces_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    arm_set = set(arms)
    seen: Dict[str, set[CaseKey]] = {arm: set() for arm in arms}
    buckets: Dict[str, Dict[str, Dict[str, Any]]] = {
        arm: {f"{d1},{d2}": _new_bucket() for d1, d2 in schedules} for arm in arms
    }
    unseen_buckets: Dict[str, Dict[str, Dict[str, Any]]] = {
        arm: {f"{d1},{d2}": _new_bucket() for d1, d2 in schedules} for arm in arms
    }

    rows_path = out_dir / "rows.jsonl.gz"
    summary_path = out_dir / "summary.json"
    row_count = 0

    with gzip.open(rows_path, "wt", encoding="utf-8") as rows_out:
        for rec in _iter_jsonl_gz(traces_path):
            arm = rec["arm"]
            if arm not in arm_set:
                continue
            key_list = [int(x) for x in rec["key"]]
            key: CaseKey = tuple(key_list)  # type: ignore[assignment]
            if key in seen[arm]:
                raise ValueError(f"duplicate key {key} for arm {arm}")
            seen[arm].add(key)

            _, d1, d2, s1, m1, _, _ = key
            sched = f"{d1},{d2}"
            if sched not in buckets[arm]:
                raise ValueError(f"unexpected schedule {sched} for arm {arm} key {key}")

            first_error = find_first_error(rec)
            row = {
                "arm": arm,
                "key": key_list,
                "variant": "original",
                "first_error": first_error,
            }
            rows_out.write(json.dumps(row, separators=(",", ":")) + "\n")
            row_count += 1

            _update_bucket(buckets[arm][sched], first_error)
            if s1 == 1 and m1 == 1:
                _update_bucket(unseen_buckets[arm][sched], first_error)

    if n is not None:
        exp_keys = expected_keys(n, schedules)
        for arm in arms:
            if seen[arm] != exp_keys:
                missing_n = len(exp_keys - seen[arm])
                extra_n = len(seen[arm] - exp_keys)
                raise ValueError(
                    f"key mismatch for arm {arm}: missing={missing_n}, extra={extra_n}"
                )

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "traces_path": str(traces_path),
        "rows_path": str(rows_path),
        "row_count": row_count,
        "arms": list(arms),
        "n": int(n) if n is not None else None,
        "schedules": [f"{d1},{d2}" for d1, d2 in schedules],
        "dominant_share_threshold": DOMINANT_SHARE_THRESHOLD,
        "by_arm": {
            arm: {
                sched: {
                    "all": _finalize_bucket(buckets[arm][sched]),
                    "unseen_first_history": _finalize_bucket(unseen_buckets[arm][sched]),
                }
                for sched in sorted(buckets[arm])
            }
            for arm in arms
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J388 first-error trace analyzer")
    parser.add_argument("--traces", type=Path, required=True, help="Input traces.jsonl.gz")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    args = parser.parse_args(argv)

    analyze_traces(args.traces, args.out, arms=args.arms, n=args.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
