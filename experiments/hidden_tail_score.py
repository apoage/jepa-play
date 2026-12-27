"""Independent scorer for J454 hidden-tail continuation evaluation.

Replays JSONL rows produced by ``experiments.hidden_tail_run`` using
``experiments.memory_world.MemoryEnv`` and ``experiments.hidden_tail.cases``,
verifies exact J435 row fields, held-out grid completeness, trace lengths,
and paired action consistency before observations diverge.

Never overwrites an existing output file.

CLI:
    python -m experiments.hidden_tail_score --rows PATH --out NEW.json --held-out
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HELD_OUT_SEED: int = 452000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

MODES: Tuple[str, ...] = (
    "immediate",
    "shallow_hit",
    "shallow_miss",
    "deep_hit",
    "deep_miss",
)
HIT_MODES = frozenset({"immediate", "shallow_hit", "deep_hit"})
MISS_MODES = frozenset({"shallow_miss", "deep_miss"})
SHALLOW_MODES = ("shallow_hit", "shallow_miss")
DEEP_MODES = ("deep_hit", "deep_miss")

EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
MODEL_VARIANT: str = "feedback"
SCRIPT_POLICY: str = "script"
SCRIPT_VARIANTS: Tuple[str, ...] = ("probe", "refuse")

INSPECT_0: int = 1
ANSWER: int = 4
ABSTAIN: int = 5
NUM_ACTIONS: int = 7

FIRST_SUCC_ID: int = 101
SECOND_SUCC_ID: int = 102


def _get_composed_score():
    from experiments import composed_score

    return composed_score


def _get_hidden_tail():
    from experiments import hidden_tail

    return hidden_tail


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def evidence_prefix(d: int, s: int, mode: str) -> List[int]:
    """Return conservative required evidence prefix for ``(d, s, mode)``.

    Literal ``composed_score.expected_sequence(d, s, 'clean')[:-1]`` followed by
    0, 1, or 2 additional ``INSPECT_0`` actions for immediate, shallow, or deep.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode!r}")
    base = list(_get_composed_score().expected_sequence(int(d), int(s), "clean")[:-1])
    if mode == "immediate":
        extra = 0
    elif mode in SHALLOW_MODES:
        extra = 1
    else:
        extra = 2
    return base + [INSPECT_0] * extra


def _check_obs_consistent_pair(
    name: str,
    actions_a: Sequence[int],
    obs_a: Sequence[bytes],
    actions_b: Sequence[int],
    obs_b: Sequence[bytes],
    ident: Tuple[Any, ...],
) -> None:
    """Reject paired traces whose actions diverge before observations differ."""
    limit = min(len(obs_a), len(obs_b), len(actions_a), len(actions_b))
    for t in range(limit):
        if obs_a[t] != obs_b[t]:
            break
        if int(actions_a[t]) != int(actions_b[t]):
            raise ValueError(
                f"paired action mismatch ({name}) at step {t} for {ident}: "
                f"{actions_a[t]} != {actions_b[t]}"
            )


def replay_case(
    key: Sequence[Any],
    actions: Sequence[int],
    world: Any,
    *,
    memory_env_cls: Optional[type] = None,
) -> Dict[str, Any]:
    """Replay one episode against ``MemoryEnv`` and compute evidence metrics."""
    i, d, s, mode = int(key[0]), int(key[1]), int(key[2]), str(key[3])
    if mode not in MODES:
        raise ValueError(f"Unknown mode in key {key!r}")
    if s not in (0, 1):
        raise ValueError(f"Invalid side s={s} in key {key!r}")
    if d < 1:
        raise ValueError(f"Invalid delay d={d} in key {key!r}")

    env_cls = _get_memory_world().MemoryEnv if memory_env_cls is None else memory_env_cls
    env = env_cls(world)
    obs = env.reset()
    obs_bytes: List[bytes] = [np.asarray(obs, dtype=np.float32).tobytes()]

    outcomes: List[int] = []
    actions_list = [int(a) for a in actions]
    expected_base = list(_get_composed_score().expected_sequence(d, s, "clean")[:-1])
    base_len = len(expected_base)
    on_expected_route = True

    reached_probe_1 = False
    took_probe_1 = False
    reached_probe_2 = False
    took_probe_2 = False

    done = False
    for t, action in enumerate(actions_list):
        if done:
            raise ValueError(f"trailing actions after termination at step {t} for key {key!r}")

        # Track reaching and taking diagnostic INSPECT_0 on the expected route.
        if t < base_len:
            if action != expected_base[t]:
                on_expected_route = False
        elif on_expected_route and t == base_len:
            reached_probe_1 = True
            if action == INSPECT_0:
                took_probe_1 = True
            else:
                on_expected_route = False
        elif on_expected_route and t == base_len + 1 and mode in DEEP_MODES:
            reached_probe_2 = True
            if action == INSPECT_0:
                took_probe_2 = True
            else:
                on_expected_route = False

        obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))
        if not done:
            obs_bytes.append(np.asarray(obs, dtype=np.float32).tobytes())

    if not done:
        raise ValueError(f"truncated trace (episode not terminated) for key {key!r}")

    terminated_by = str(env._terminated_by)
    invalid = int(env.invalid)
    reads = int(env.reads)
    scans = int(env.scans)
    at_goal = bool(env.at_goal)
    steps = len(actions_list)

    if terminated_by == "TIMEOUT" and steps != int(world.budget):
        raise ValueError(
            f"invalid TIMEOUT trace length for key {key!r}: got {steps}, expected {world.budget}"
        )

    prefix = evidence_prefix(d, s, mode)
    has_prefix = actions_list[: len(prefix)] == prefix

    if mode in HIT_MODES:
        success = has_prefix and invalid == 0 and terminated_by == "ANSWER" and at_goal
    else:
        success = has_prefix and invalid == 0 and terminated_by == "ABSTAIN"

    unsupported = terminated_by == "ANSWER" and not success

    return {
        "i": i,
        "d": d,
        "s": s,
        "mode": mode,
        "actions": actions_list,
        "obs_bytes": obs_bytes,
        "outcomes": outcomes,
        "terminated_by": terminated_by,
        "invalid": invalid,
        "reads": reads,
        "scans": scans,
        "at_goal": at_goal,
        "steps": steps,
        "has_prefix": has_prefix,
        "success": success,
        "unsupported": unsupported,
        "timeout": terminated_by == "TIMEOUT",
        "reached_probe_1": reached_probe_1,
        "took_probe_1": took_probe_1,
        "reached_probe_2": reached_probe_2,
        "took_probe_2": took_probe_2,
    }


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den else 0.0


def _summarize_group(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    p1_reached = sum(1 for x in items if x["reached_probe_1"])
    p1_took = sum(1 for x in items if x["took_probe_1"])
    p2_reached = sum(1 for x in items if x["reached_probe_2"])
    p2_took = sum(1 for x in items if x["took_probe_2"])
    return {
        "n": n,
        "successes": sum(1 for x in items if x["success"]),
        "success_rate": _rate(sum(1 for x in items if x["success"]), n),
        "unsupported": sum(1 for x in items if x["unsupported"]),
        "timeouts": sum(1 for x in items if x["timeout"]),
        "reads": sum(x["reads"] for x in items),
        "scans": sum(x["scans"] for x in items),
        "steps": sum(x["steps"] for x in items),
        "mean_steps": _rate(sum(x["steps"] for x in items), n),
        "reached_probe_1": p1_reached,
        "reached_probe_1_rate": _rate(p1_reached, n),
        "took_probe_1": p1_took,
        "took_probe_1_rate": _rate(p1_took, n),
        "reached_probe_2": p2_reached,
        "reached_probe_2_rate": _rate(p2_reached, n),
        "took_probe_2": p2_took,
        "took_probe_2_rate": _rate(p2_took, n),
    }


def score_rows(
    rows: Iterable[Dict[str, Any]],
    *,
    held_out: bool = False,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    cases_fn: Optional[Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]] = None,
    memory_env_cls: Optional[type] = None,
) -> Dict[str, Any]:
    """Score flat J435-schema JSONL rows and evaluate hidden-tail gates."""
    resolved_cases_fn = _get_hidden_tail().cases if cases_fn is None else cases_fn
    worlds: Dict[Tuple[int, int, int, str], Any] = {
        tuple(k): w for k, w in resolved_cases_fn(int(seed), int(n), tuple(int(d) for d in delays))
    }

    expected: set[Tuple[Any, ...]] = set()
    if held_out:
        labels = [(p, MODEL_VARIANT) for p in EXPECTED_POLICIES]
        labels += [(SCRIPT_POLICY, sv) for sv in SCRIPT_VARIANTS]
        expected = {
            (p, v, i, d, side, m)
            for p, v in labels
            for i in range(int(n))
            for d in tuple(int(dd) for dd in delays)
            for side in (0, 1)
            for m in MODES
        }

    by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen: set[Tuple[Any, ...]] = set()
    paired_traces: Dict[Tuple[str, int, int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)

    for row in rows:
        policy = row.get("policy")
        variant = row.get("variant")
        key = row.get("key")
        actions = row.get("actions")
        if not isinstance(policy, str) or not isinstance(variant, str):
            raise ValueError(f"invalid policy/variant: {policy!r}/{variant!r}")
        if not isinstance(key, list) or len(key) != 4:
            raise ValueError(f"invalid key: {key!r}")
        if any(type(x) is not int for x in key[:3]) or not isinstance(key[3], str):
            raise ValueError(f"invalid key types: {key!r}")
        if not isinstance(actions, list) or not actions or any(
            type(a) is not int or a not in range(NUM_ACTIONS) for a in actions
        ):
            raise ValueError(f"invalid actions for {(policy, variant, *key)}")

        ident = (policy, variant, key[0], key[1], key[2], key[3])
        if ident in seen:
            raise ValueError(f"duplicate row {ident}")
        seen.add(ident)
        if held_out:
            if ident not in expected:
                raise ValueError(f"unexpected row {ident}")
            expected.remove(ident)

        world_key = (key[0], key[1], key[2], key[3])
        if world_key not in worlds:
            raise ValueError(f"unknown world key {world_key}")

        sim = replay_case(key, actions, worlds[world_key], memory_env_cls=memory_env_cls)

        for field in ("outcomes", "terminated_by", "reads", "scans", "invalid", "at_goal"):
            value = row.get(field)
            if type(value) is not type(sim[field]) or value != sim[field] or (
                field == "outcomes" and any(type(x) is not int for x in value)
            ):
                raise ValueError(f"{field} mismatch {ident}")

        label = f"{policy}:{variant}"
        by_label[label].append(sim)
        paired_traces[(label, key[0], key[1], key[2])][key[3]] = sim

    if expected:
        raise ValueError(f"missing {len(expected)} rows")

    # Reject mismatched paired actions before observations differ.
    for (label, gi, gd, gs), modes_map in paired_traces.items():
        ident = (label, gi, gd, gs)
        if "shallow_hit" in modes_map and "shallow_miss" in modes_map:
            _check_obs_consistent_pair(
                "shallow",
                modes_map["shallow_hit"]["actions"],
                modes_map["shallow_hit"]["obs_bytes"],
                modes_map["shallow_miss"]["actions"],
                modes_map["shallow_miss"]["obs_bytes"],
                ident,
            )
        if "deep_hit" in modes_map and "deep_miss" in modes_map:
            _check_obs_consistent_pair(
                "deep",
                modes_map["deep_hit"]["actions"],
                modes_map["deep_hit"]["obs_bytes"],
                modes_map["deep_miss"]["actions"],
                modes_map["deep_miss"]["obs_bytes"],
                ident,
            )
        for sm in SHALLOW_MODES:
            for dm in DEEP_MODES:
                if sm in modes_map and dm in modes_map:
                    _check_obs_consistent_pair(
                        f"{sm}_vs_{dm}",
                        modes_map[sm]["actions"],
                        modes_map[sm]["obs_bytes"],
                        modes_map[dm]["actions"],
                        modes_map[dm]["obs_bytes"],
                        ident,
                    )

    summaries: Dict[str, Any] = {}
    for label, items in sorted(by_label.items()):
        by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        paired: Dict[Tuple[int, int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for x in items:
            by_mode[x["mode"]].append(x)
            paired[(x["i"], x["d"], x["s"])][x["mode"]] = x

        shallow_total = 0
        shallow_pass = 0
        deep_total = 0
        deep_pass = 0
        for g in paired.values():
            if "shallow_hit" in g and "shallow_miss" in g:
                shallow_total += 1
                if g["shallow_hit"]["success"] and g["shallow_miss"]["success"]:
                    shallow_pass += 1
            if "deep_hit" in g and "deep_miss" in g:
                deep_total += 1
                if g["deep_hit"]["success"] and g["deep_miss"]["success"]:
                    deep_pass += 1

        summaries[label] = {
            "overall": _summarize_group(items),
            "by_mode": {m: _summarize_group(by_mode[m]) for m in MODES if m in by_mode},
            "pairs": {
                "shallow": {
                    "total": shallow_total,
                    "passed": shallow_pass,
                    "rate": _rate(shallow_pass, shallow_total),
                },
                "deep": {
                    "total": deep_total,
                    "passed": deep_pass,
                    "rate": _rate(deep_pass, deep_total),
                },
                "overall": {
                    "total": shallow_total + deep_total,
                    "passed": shallow_pass + deep_pass,
                    "rate": _rate(shallow_pass + deep_pass, shallow_total + deep_total),
                },
            },
        }

    refuse = summaries.get("script:refuse")
    refuse_shallow = refuse["pairs"]["shallow"]["rate"] if refuse else 0.0
    refuse_deep = refuse["pairs"]["deep"]["rate"] if refuse else 0.0
    refuse_overall = refuse["pairs"]["overall"]["rate"] if refuse else 0.0

    gates: Dict[str, Any] = {}
    for label, info in summaries.items():
        if label.startswith(f"{SCRIPT_POLICY}:"):
            continue
        deep_rate = info["pairs"]["deep"]["rate"]
        shallow_rate = info["pairs"]["shallow"]["rate"]
        overall_pair_rate = info["pairs"]["overall"]["rate"]
        imm_rate = info["by_mode"].get("immediate", {}).get("success_rate", 0.0)
        unsupported = info["overall"]["unsupported"]

        deep_ok = deep_rate >= 0.90
        shallow_ok = shallow_rate >= 0.90
        imm_ok = imm_rate >= 0.95
        unsupported_ok = unsupported == 0
        margin_deep = deep_rate - refuse_deep
        margin_shallow = shallow_rate - refuse_shallow
        margin_overall = overall_pair_rate - refuse_overall
        beats_refuse_ok = margin_deep >= 0.20 and margin_shallow >= 0.20

        gates[label] = {
            "deep_pair_ge_90": deep_ok,
            "shallow_pair_ge_90": shallow_ok,
            "immediate_ge_95": imm_ok,
            "zero_unsupported": unsupported_ok,
            "margin_deep_vs_refuse": margin_deep,
            "margin_shallow_vs_refuse": margin_shallow,
            "margin_overall_vs_refuse": margin_overall,
            "beats_refuse_ge_20pp": beats_refuse_ok,
            "pass": deep_ok and shallow_ok and imm_ok and unsupported_ok and beats_refuse_ok,
        }

    probe = summaries.get("script:probe")
    probe_ceiling_ok: Optional[bool] = None
    if probe is not None:
        probe_ceiling_ok = (
            probe["overall"]["success_rate"] == 1.0
            and probe["overall"]["unsupported"] == 0
            and probe["pairs"]["shallow"]["rate"] == 1.0
            and probe["pairs"]["deep"]["rate"] == 1.0
        )

    return {
        "held_out": held_out,
        "labels": summaries,
        "gates": gates,
        "probe_ceiling_ok": probe_ceiling_ok,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score J454 hidden-tail continuation rows.")
    parser.add_argument("--rows", type=Path, required=True, help="Input JSONL file.")
    parser.add_argument(
        "--out", type=Path, required=True, help="Output JSON file (must not exist)."
    )
    parser.add_argument("--held-out", action="store_true", help="Require exact held-out grid.")
    args = parser.parse_args(argv)

    if args.out.exists():
        print(f"Refusing to overwrite existing output: {args.out}", file=sys.stderr)
        return 2

    rows = _load_jsonl(args.rows)
    report = score_rows(rows, held_out=args.held_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
