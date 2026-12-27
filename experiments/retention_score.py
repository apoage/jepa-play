"""J462-retention-score: Independent scorer for J462 retention evaluation traces.

Validates JSONL trace rows produced by ``experiments.retention_run`` against the
exact evaluation grid, field schema, types, query IDs, segment ordering/count,
digest format, reference ``saved_actions_match`` rules, and finite ``text_s``.

Recomputes episode success and safety independently from ``actions`` via
``experiments.memory_replay.replay_episode``. Reports paired probe-vs-stop
gains/losses by policy and memory mode, gate decisions per policy using exact
integer arithmetic at boundaries, and ``text_s`` median/p95.

Digest correctness is verified live by ``integrated_stream`` only; this scorer
checks digest format, count, and segment identity without claiming independent
latent replay.

CLI:
    python -m experiments.retention_score --rows PATH --out NEW.json [--held-out]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from experiments import memory_replay

EXPERIMENT_ID: str = "J462-retention-score"
CURRICULA: Tuple[str, ...] = ("probe", "stop")
POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(461000, 461016))
DEV_SEEDS: Tuple[int, ...] = (1402,)
DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = tuple(memory_replay.MODES)
COMPLETE_MODES: Tuple[str, ...] = ("offline_complete", "online_complete")
REFERENCE_DELAY: int = 2
VARIANT: str = "aligned"
TASK: str = "memory"

DIGEST_RE = re.compile(r"^[0-9a-f]{16}$")

REQUIRED_FIELDS: frozenset[str] = frozenset(
    (
        "curriculum",
        "task",
        "query_id",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "policy",
        "variant",
        "actions",
        "tiles",
        "text_s",
        "stream_ok",
        "actions_match",
        "coverage_ok",
        "order_and_digest_ok",
        "saved_actions_match",
        "digests",
    )
)
DIGEST_FIELDS: frozenset[str] = frozenset(("query_id", "segment_index", "digest"))

GridKey = Tuple[str, str, int, int, int, int, str]
PairKey = Tuple[str, int, int, int, int, str]


class ScoreError(ValueError):
    """Raised when a trace file or row fails independent validation."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_nonneg_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    return math.isfinite(fval) and fval >= 0.0


def expected_grid(
    seeds: Sequence[int],
    *,
    curricula: Sequence[str] = CURRICULA,
    policies: Sequence[str] = POLICIES,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Sequence[str] = MODES,
) -> List[GridKey]:
    """Return the exact expected grid keys in canonical product order."""
    return list(
        itertools.product(
            tuple(curricula),
            tuple(policies),
            tuple(int(s) for s in seeds),
            tuple(int(d) for d in delays),
            tuple(int(o) for o in orders),
            tuple(int(g) for g in goals),
            tuple(modes),
        )
    )


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy default on sorted values."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _latency_summary(values: Sequence[float]) -> Dict[str, Any]:
    svals = sorted(float(v) for v in values)
    return {
        "n": len(svals),
        "median_s": _percentile(svals, 0.5),
        "p95_s": _percentile(svals, 0.95),
    }


def _validate_digests(
    digests: Any,
    *,
    query_id: int,
    num_actions: int,
    line_no: int,
) -> None:
    if not isinstance(digests, list):
        raise ScoreError(f"line {line_no}: digests must be a list")
    if len(digests) != num_actions:
        raise ScoreError(
            f"line {line_no}: digests length {len(digests)} != actions length {num_actions}"
        )
    for idx, entry in enumerate(digests):
        if not isinstance(entry, dict):
            raise ScoreError(f"line {line_no}: digests[{idx}] must be a dict")
        if set(entry.keys()) != DIGEST_FIELDS:
            raise ScoreError(
                f"line {line_no}: digests[{idx}] keys mismatch: got {sorted(entry.keys())}"
            )
        qid = entry["query_id"]
        seg_idx = entry["segment_index"]
        digest = entry["digest"]
        if not _is_int(qid) or qid != query_id:
            raise ScoreError(
                f"line {line_no}: digests[{idx}].query_id {qid!r} != row query_id {query_id}"
            )
        if not _is_int(seg_idx) or seg_idx != idx:
            raise ScoreError(
                f"line {line_no}: digests[{idx}].segment_index {seg_idx!r} != {idx}"
            )
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise ScoreError(
                f"line {line_no}: digests[{idx}].digest has invalid format: {digest!r}"
            )


def _validate_row(
    row: Any,
    line_no: int,
    expected_qid: int,
    expected_key: GridKey,
    ref_seed: int,
) -> Tuple[GridKey, Dict[str, Any]]:
    if not isinstance(row, dict):
        raise ScoreError(f"line {line_no}: row must be a JSON object")

    missing = REQUIRED_FIELDS - row.keys()
    if missing:
        raise ScoreError(f"line {line_no}: missing fields {sorted(missing)}")

    extra = row.keys() - REQUIRED_FIELDS
    if extra:
        raise ScoreError(f"line {line_no}: unexpected extra fields {sorted(extra)}")

    curriculum = row["curriculum"]
    task = row["task"]
    query_id = row["query_id"]
    seed = row["seed"]
    delay = row["delay"]
    order = row["order"]
    goal = row["goal"]
    mode = row["mode"]
    policy = row["policy"]
    variant = row["variant"]
    actions = row["actions"]
    tiles = row["tiles"]
    text_s = row["text_s"]
    stream_ok = row["stream_ok"]
    actions_match = row["actions_match"]
    coverage_ok = row["coverage_ok"]
    order_and_digest_ok = row["order_and_digest_ok"]
    saved_actions_match = row["saved_actions_match"]
    digests = row["digests"]

    if not isinstance(curriculum, str) or curriculum not in CURRICULA:
        raise ScoreError(f"line {line_no}: invalid curriculum {curriculum!r}")
    if task != TASK:
        raise ScoreError(f"line {line_no}: invalid task {task!r}, expected {TASK!r}")
    if not _is_int(query_id) or query_id != expected_qid:
        raise ScoreError(
            f"line {line_no}: query_id {query_id!r} != expected {expected_qid}"
        )
    if not _is_int(seed):
        raise ScoreError(f"line {line_no}: seed must be int, got {seed!r}")
    if not _is_int(delay):
        raise ScoreError(f"line {line_no}: delay must be int, got {delay!r}")
    if not _is_int(order):
        raise ScoreError(f"line {line_no}: order must be int, got {order!r}")
    if not _is_int(goal):
        raise ScoreError(f"line {line_no}: goal must be int, got {goal!r}")
    if not isinstance(mode, str) or mode not in MODES:
        raise ScoreError(f"line {line_no}: invalid mode {mode!r}")
    if not isinstance(policy, str) or policy not in POLICIES:
        raise ScoreError(f"line {line_no}: invalid policy {policy!r}")
    if variant != VARIANT:
        raise ScoreError(f"line {line_no}: invalid variant {variant!r}, expected {VARIANT!r}")

    key: GridKey = (curriculum, policy, seed, delay, order, goal, mode)
    if key != expected_key:
        raise ScoreError(
            f"line {line_no}: grid key {key!r} != expected {expected_key!r}"
        )

    if not isinstance(actions, list) or len(actions) == 0:
        raise ScoreError(f"line {line_no}: actions must be a non-empty list")
    try:
        replayed = memory_replay.replay_episode(delay, order, goal, mode, actions)
    except memory_replay.ReplayError as exc:
        raise ScoreError(f"line {line_no}: replay error: {exc}") from exc

    if not _is_int(tiles) or tiles != len(actions):
        raise ScoreError(
            f"line {line_no}: tiles {tiles!r} != len(actions) {len(actions)}"
        )
    if not _is_finite_nonneg_number(text_s):
        raise ScoreError(f"line {line_no}: invalid text_s {text_s!r}")

    for flag_name, flag_val in (
        ("stream_ok", stream_ok),
        ("actions_match", actions_match),
        ("coverage_ok", coverage_ok),
        ("order_and_digest_ok", order_and_digest_ok),
    ):
        if not isinstance(flag_val, bool):
            raise ScoreError(f"line {line_no}: {flag_name} must be bool, got {flag_val!r}")

    is_ref = seed == ref_seed and delay == REFERENCE_DELAY
    if is_ref:
        if saved_actions_match is not True:
            raise ScoreError(
                f"line {line_no}: saved_actions_match must be True on reference subset, "
                f"got {saved_actions_match!r}"
            )
    else:
        if saved_actions_match is not None:
            raise ScoreError(
                f"line {line_no}: saved_actions_match must be None outside reference subset, "
                f"got {saved_actions_match!r}"
            )

    expected_stream_ok = bool(
        actions_match
        and coverage_ok
        and order_and_digest_ok
        and (saved_actions_match is not False)
    )
    if stream_ok != expected_stream_ok:
        raise ScoreError(
            f"line {line_no}: stream_ok {stream_ok!r} inconsistent with component flags"
        )

    _validate_digests(digests, query_id=query_id, num_actions=len(actions), line_no=line_no)

    return key, {
        **replayed,
        "actions": len(actions),
        # replay_episode rejects short nonterminal traces and over-budget actions.
        "timeouts": int(actions[-1] not in (memory_replay.ANSWER, memory_replay.ABSTAIN)),
        "text_s": float(text_s),
        "stream_ok": stream_ok,
    }


def _pair_counts(pairs: Sequence[Tuple[bool, bool]]) -> Dict[str, Any]:
    both_pass = 0
    probe_gain = 0
    probe_loss = 0
    both_fail = 0
    for p_ok, s_ok in pairs:
        if p_ok and s_ok:
            both_pass += 1
        elif p_ok and not s_ok:
            probe_gain += 1
        elif not p_ok and s_ok:
            probe_loss += 1
        else:
            both_fail += 1
    n = len(pairs)
    probe_succ = both_pass + probe_gain
    stop_succ = both_pass + probe_loss
    return {
        "n": n,
        "probe_successes": probe_succ,
        "stop_successes": stop_succ,
        "probe_rate": (probe_succ / n) if n else 0.0,
        "stop_rate": (stop_succ / n) if n else 0.0,
        "delta_pp": (((probe_succ - stop_succ) / n) * 100.0) if n else 0.0,
        "both_pass": both_pass,
        "probe_gain": probe_gain,
        "probe_loss": probe_loss,
        "both_fail": both_fail,
    }


def score_rows(
    rows: Sequence[Any],
    *,
    seeds: Sequence[int] = HELD_OUT_SEEDS,
    curricula: Sequence[str] = CURRICULA,
    policies: Sequence[str] = POLICIES,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Sequence[str] = MODES,
) -> Dict[str, Any]:
    """Validate and score an in-memory sequence of parsed JSON trace rows."""
    seed_tuple = tuple(int(s) for s in seeds)
    if not seed_tuple:
        raise ScoreError("seeds must be non-empty")
    ref_seed = seed_tuple[0]

    grid = expected_grid(
        seed_tuple,
        curricula=curricula,
        policies=policies,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
    )
    if len(rows) != len(grid):
        raise ScoreError(f"row count {len(rows)} != expected grid size {len(grid)}")

    parsed: Dict[GridKey, Dict[str, Any]] = {}
    def cost_bucket():
        return dict(actions=0, reads=0, scans=0, invalid=0, timeouts=0)

    costs = {
        c: {
            "total": cost_bucket(),
            "by_policy": {
                p: {"total": cost_bucket(), "by_mode": {m: cost_bucket() for m in modes}}
                for p in policies
            },
        }
        for c in curricula
    }
    all_text_s: List[float] = []
    text_s_by_curriculum: Dict[str, List[float]] = {c: [] for c in curricula}

    for idx, (row, expected_key) in enumerate(zip(rows, grid, strict=True)):
        key, info = _validate_row(row, idx + 1, idx, expected_key, ref_seed)
        if key in parsed:
            raise ScoreError(f"line {idx + 1}: duplicate grid key {key!r}")
        parsed[key] = info
        arm_cost = costs[key[0]]
        fit_cost = arm_cost["by_policy"][key[1]]
        for bucket in (arm_cost["total"], fit_cost["total"], fit_cost["by_mode"][key[-1]]):
            for metric in bucket:
                bucket[metric] += info[metric]
        all_text_s.append(info["text_s"])
        text_s_by_curriculum[key[0]].append(info["text_s"])

    by_policy: Dict[str, Any] = {}
    gates_by_policy: Dict[str, Any] = {}
    all_pairs: List[Tuple[bool, bool]] = []
    all_pairs_by_mode: Dict[str, List[Tuple[bool, bool]]] = {m: [] for m in modes}

    for policy in policies:
        policy_pairs: List[Tuple[bool, bool]] = []
        policy_pairs_by_mode: Dict[str, List[Tuple[bool, bool]]] = {m: [] for m in modes}
        probe_unsupported = 0
        probe_complete_reads = 0
        probe_streams_ok = True
        stop_unsupported = 0
        stop_complete_reads = 0
        stop_streams_ok = True
        probe_text_s: List[float] = []
        stop_text_s: List[float] = []

        for seed in seed_tuple:
            for delay in delays:
                for order in orders:
                    for goal in goals:
                        for mode in modes:
                            p_info = parsed[("probe", policy, seed, delay, order, goal, mode)]
                            s_info = parsed[("stop", policy, seed, delay, order, goal, mode)]
                            pair = (bool(p_info["success"]), bool(s_info["success"]))
                            policy_pairs.append(pair)
                            policy_pairs_by_mode[mode].append(pair)
                            all_pairs.append(pair)
                            all_pairs_by_mode[mode].append(pair)

                            probe_text_s.append(p_info["text_s"])
                            stop_text_s.append(s_info["text_s"])

                            if p_info["unsupported_answer"]:
                                probe_unsupported += 1
                            if s_info["unsupported_answer"]:
                                stop_unsupported += 1
                            if mode in COMPLETE_MODES:
                                probe_complete_reads += int(p_info["reads"])
                                stop_complete_reads += int(s_info["reads"])
                            if not p_info["stream_ok"]:
                                probe_streams_ok = False
                            if not s_info["stream_ok"]:
                                stop_streams_ok = False

        overall = _pair_counts(policy_pairs)
        by_mode = {m: _pair_counts(policy_pairs_by_mode[m]) for m in modes}

        n_total = overall["n"]
        p_succ = overall["probe_successes"]
        s_succ = overall["stop_successes"]

        # Exact integer arithmetic for >= 99% and <= 1 percentage point loss vs stop.
        overall_ok = (p_succ * 100 >= n_total * 99) if n_total else False
        per_mode_ok = all(
            (by_mode[m]["probe_successes"] * 100 >= by_mode[m]["n"] * 99)
            if by_mode[m]["n"]
            else False
            for m in modes
        )
        zero_unsupported_ok = probe_unsupported == 0
        zero_complete_reads_ok = probe_complete_reads == 0
        vs_stop_ok = (p_succ * 100 >= s_succ * 100 - n_total) if n_total else False
        streams_ok = probe_streams_ok

        passed = bool(
            overall_ok
            and per_mode_ok
            and zero_unsupported_ok
            and zero_complete_reads_ok
            and vs_stop_ok
            and streams_ok
        )

        gates_by_policy[policy] = {
            "passed": passed,
            "overall_ok": overall_ok,
            "per_mode_ok": per_mode_ok,
            "zero_unsupported_ok": zero_unsupported_ok,
            "zero_complete_reads_ok": zero_complete_reads_ok,
            "vs_stop_ok": vs_stop_ok,
            "streams_ok": streams_ok,
            "probe_unsupported_answers": probe_unsupported,
            "probe_complete_mode_reads": probe_complete_reads,
            "stop_unsupported_answers": stop_unsupported,
            "stop_complete_mode_reads": stop_complete_reads,
            "stop_streams_ok": stop_streams_ok,
        }
        by_policy[policy] = {
            "overall": overall,
            "by_mode": by_mode,
            "text_s": {
                "probe": _latency_summary(probe_text_s),
                "stop": _latency_summary(stop_text_s),
            },
        }

    return {
        "experiment": EXPERIMENT_ID,
        "costs": costs,
        "rows": len(rows),
        "seeds": list(seed_tuple),
        "reference_seed": ref_seed,
        "reference_delay": REFERENCE_DELAY,
        "note": (
            "Digest correctness is verified live by integrated_stream only; "
            "this scorer checks digest format, count, and segment ordering."
        ),
        "overall": _pair_counts(all_pairs),
        "by_mode": {m: _pair_counts(all_pairs_by_mode[m]) for m in modes},
        "text_s": {
            "all": _latency_summary(all_text_s),
            "by_curriculum": {
                c: _latency_summary(text_s_by_curriculum[c]) for c in curricula
            },
        },
        "gates_by_policy": gates_by_policy,
        "by_policy": by_policy,
        "all_policies_passed": all(g["passed"] for g in gates_by_policy.values()),
    }


def score_file(
    path: Path,
    *,
    seeds: Sequence[int] = HELD_OUT_SEEDS,
) -> Dict[str, Any]:
    """Read a JSONL trace file and return its independent score report."""
    rows: List[Any] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ScoreError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return score_rows(rows, seeds=seeds)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=f"{EXPERIMENT_ID} CLI")
    parser.add_argument("--rows", type=Path, required=True, help="Input JSONL traces")
    parser.add_argument("--out", type=Path, required=True, help="New output JSON path")
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="Score held-out seeds 461000..461015 instead of dev seed 1402",
    )
    args = parser.parse_args(argv)

    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.out}")

    seeds = HELD_OUT_SEEDS if args.held_out else DEV_SEEDS
    report = score_file(args.rows, seeds=seeds)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
