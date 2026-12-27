"""J361-echo-circuit-eval: Closed-loop batched evaluator for authored echo circuit.

Evaluates an authored 7-action recurrent policy (``experiments.echo_circuit.build``),
its temporal-read-disconnected control (``build(disconnected=True)``), and two
observation-only baselines (``script`` on exact frame equality, ``fixed`` on 4th
observation) using ``jepa_play.read_action.step`` in highest-precision FP32.

Imports ``experiments.echo_circuit``, ``experiments.echo_world``, and
``experiments.branch_env`` lazily so this module can be imported and unit-tested
with mocks independently of circuit construction.

Outputs (written exclusively to ``OUT/``):
- ``meta.json``: config, seeds, delays, fingerprints before/after.
- ``traces.jsonl``: one JSON object per ``(policy, seed, d, order, goal, stress)``
  with exact keys ``policy, seed, d, order, goal, stress, actions, packets, margins``.
- ``summary.json``: coverage, replay verification, shared-prefix check,
  per-policy telemetry (normal and stress separated), joint groups, and gate result.

CLI:
    python -m experiments.echo_circuit_eval OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import read_action

EXPERIMENT_ID: str = "J361-echo-circuit-eval"
FRESH_SEEDS: Tuple[int, ...] = tuple(range(360000, 360128))  # 128 seeds
DELAYS: Tuple[int, ...] = (1, 2, 3, 6)
STRESS_DELAY: int = 2
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)

EXTRA_DISTRACTOR_SEED_OFFSET: int = 1000000
NUM_EXTRA_DISTRACTORS_D6: int = 3
ALIAS_NEGATE_START: int = 14
ALIAS_NEGATE_END: int = 32

ACTION_ADVANCE: int = 0
INSPECT_0: int = 1
INSPECT_1: int = 2
INSPECT_ACTIONS: Tuple[int, int] = (INSPECT_0, INSPECT_1)
VALID_ACTIONS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
FIXED_INSPECT_STEP: int = 3  # 4th observation (0-indexed)

GATE_MIN_GROUPS: int = 116
GATE_MIN_GAIN_VS_DISCONNECTED: int = 26
CASES_PER_GROUP: int = len(ORDERS) * len(GOALS)  # 4

TRACE_KEYS: Tuple[str, ...] = (
    "policy",
    "seed",
    "d",
    "order",
    "goal",
    "stress",
    "actions",
    "packets",
    "margins",
)

POLICY_NAMES: Tuple[str, ...] = ("authored", "disconnected", "script", "fixed")


def _load_echo_world() -> Any:
    from experiments import echo_world

    return echo_world


def _load_branch_env() -> Any:
    from experiments import branch_env

    return branch_env


def _load_echo_circuit_build() -> Callable[..., Mapping[str, jax.Array]]:
    from experiments import echo_circuit

    return echo_circuit.build


def _side_from_first_frame(first_obs: np.ndarray) -> int:
    """Return matching inspection action (1 or 2) from cue frame only."""
    left = first_obs[:32]
    req = first_obs[32:64]
    return INSPECT_0 if np.allclose(left, req, atol=1e-5) else INSPECT_1


def _target_inspect_action(order: int, goal: int) -> int:
    """Independent parity rule: order XOR goal -> 1 (0) or 2 (1)."""
    return INSPECT_0 if (int(order) ^ int(goal)) == 0 else INSPECT_1


def _build_frames(
    seed: int,
    d: int,
    order: int,
    goal: int,
    *,
    stress: bool,
    echo_world: Any,
    branch_env: Any,
) -> np.ndarray:
    """Construct the observation stream [d+2, 78] float32 for a case.

    For d=6, begins with ``echo_world.frames(seed, 3, order, goal)`` and inserts
    three extra distractors before the echo using ONE rng per seed:
    ``np.random.default_rng(seed + 1000000)`` with ``branch_env._unit_vec(rng, 32)``,
    replacing ``[:32]`` and preserving the goal slots. Echo copies the final distractor.

    For ``stress=True`` (d=2 only), replaces the second distractor with a copy of the
    first whose ``[:32]`` coordinates ``14..31`` are negated, and sets echo to copy it.
    """
    seed_i = int(seed)
    d_i = int(d)
    order_i = int(order)
    goal_i = int(goal)

    if stress:
        if d_i != STRESS_DELAY:
            raise ValueError(f"Alias stress is only defined for d={STRESS_DELAY}, got d={d_i}")
        base = np.asarray(echo_world.frames(seed_i, STRESS_DELAY, order_i, goal_i), dtype=np.float32).copy()
        d2 = base[1].copy()
        d2[ALIAS_NEGATE_START:ALIAS_NEGATE_END] = -d2[ALIAS_NEGATE_START:ALIAS_NEGATE_END]
        base[2] = d2
        base[3] = d2.copy()
        return base

    base = np.asarray(echo_world.frames(seed_i, min(d_i, 3), order_i, goal_i), dtype=np.float32).copy()
    if d_i <= 3:
        return base
    if d_i == 6:
        rng = np.random.default_rng(seed_i + EXTRA_DISTRACTOR_SEED_OFFSET)
        template = base[-2].copy()
        extras: List[np.ndarray] = []
        for _ in range(NUM_EXTRA_DISTRACTORS_D6):
            frame = template.copy()
            frame[:32] = np.asarray(branch_env._unit_vec(rng, 32), dtype=np.float32)
            extras.append(frame)
        echo_frame = extras[-1].copy()
        out = np.concatenate([base[:-1], np.stack(extras, axis=0), echo_frame[None, :]], axis=0)
        return out.astype(np.float32, copy=False)
    raise ValueError(f"Unsupported delay d={d_i}; expected one of {DELAYS}")


class _ClosedLoopEpisode:
    """Single closed-loop echo episode exposing only the current frame."""

    def __init__(self, frames: np.ndarray, d: int, order: int, goal: int) -> None:
        self._frames = frames
        self._echo_index = int(d) + 1
        self._target_action = _target_inspect_action(order, goal)
        self._index = 0
        self._done = False

    def start(self) -> np.ndarray:
        return self._frames[0].copy()

    def act(self, action: int) -> Tuple[int, Optional[np.ndarray]]:
        if self._done:
            raise RuntimeError("Episode already terminated")
        a_i = int(action)
        if self._index < self._echo_index:
            if a_i == ACTION_ADVANCE:
                self._index += 1
                return 1, self._frames[self._index].copy()
            self._done = True
            return 0, None
        self._done = True
        return (1 if a_i == self._target_action else 0), None


def _validate_trace_replay(trace: Mapping[str, Any]) -> None:
    """Independently verify exact keys, packet rules, and termination."""
    if tuple(trace.keys()) != TRACE_KEYS and set(trace.keys()) != set(TRACE_KEYS):
        raise RuntimeError(f"Trace key mismatch for {trace.get('policy')}: {sorted(trace.keys())}")

    d = int(trace["d"])
    order = int(trace["order"])
    goal = int(trace["goal"])
    actions = trace["actions"]
    packets = trace["packets"]
    margins = trace["margins"]
    max_calls = d + 2

    if not (1 <= len(actions) <= max_calls):
        raise RuntimeError(f"Invalid trace length {len(actions)} (max {max_calls}) for {trace['policy']}")
    if len(packets) != len(actions):
        raise RuntimeError(f"Packet/action length mismatch for {trace['policy']}")
    if not isinstance(margins, list) or len(margins) != len(actions):
        raise RuntimeError(f"Margin list length mismatch for {trace['policy']}")

    echo_step = d + 1
    target_inspect = _target_inspect_action(order, goal)

    for t, (a, p) in enumerate(zip(actions, packets)):
        a_int = int(a)
        p_int = int(p)
        if t < echo_step:
            expected_p = 1 if a_int == ACTION_ADVANCE else 0
            should_terminate = a_int != ACTION_ADVANCE
        else:
            expected_p = 1 if a_int == target_inspect else 0
            should_terminate = True

        if p_int != expected_p:
            raise RuntimeError(
                f"Replay packet mismatch for {trace['policy']} "
                f"(seed={trace['seed']}, d={d}, order={order}, goal={goal}, "
                f"stress={trace['stress']}, t={t}, a={a_int}): got {p_int}, expected {expected_p}"
            )
        is_last = t == len(actions) - 1
        if should_terminate and not is_last:
            raise RuntimeError(f"Episode failed to terminate at t={t} for {trace['policy']}")
        if not should_terminate and is_last:
            raise RuntimeError(f"Episode terminated early at t={t} for {trace['policy']}")


def _check_shared_prefix_actions(traces: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Verify identical actions on shared prefixes across normal delays."""
    grouped: Dict[Tuple[str, int, int, int], List[Mapping[str, Any]]] = {}
    for tr in traces:
        if tr["stress"]:
            continue
        key = (str(tr["policy"]), int(tr["seed"]), int(tr["order"]), int(tr["goal"]))
        grouped.setdefault(key, []).append(tr)

    violations = 0
    checked_pairs = 0
    for _key, group in grouped.items():
        group_sorted = sorted(group, key=lambda r: int(r["d"]))
        for i in range(len(group_sorted)):
            for j in range(i + 1, len(group_sorted)):
                t1, t2 = group_sorted[i], group_sorted[j]
                d1 = int(t1["d"])
                shared_steps = d1 + 1
                a1, a2 = t1["actions"], t2["actions"]
                limit = min(shared_steps, len(a1), len(a2))
                checked_pairs += 1
                for step_idx in range(limit):
                    if int(a1[step_idx]) != int(a2[step_idx]):
                        violations += 1
                        break

    return {
        "checked_pairs": checked_pairs,
        "violations": violations,
        "passed": violations == 0,
    }


def _run_neural_closed_loop(
    policy_name: str,
    params: Mapping[str, jax.Array],
    cases: Sequence[Tuple[int, int, int, int, bool, np.ndarray]],
) -> List[Dict[str, Any]]:
    """Run batched closed-loop episodes using only currently visible observations."""
    n = len(cases)
    episodes = [_ClosedLoopEpisode(frames, d, o, g) for (_s, d, o, g, _st, frames) in cases]
    obs_list = [ep.start() for ep in episodes]
    for obs in obs_list:
        if obs.shape != (read_action.OBS_DIM,):
            raise ValueError(f"Expected obs shape ({read_action.OBS_DIM},), got {obs.shape}")

    max_calls = max(int(c[1]) + 2 for c in cases)
    actions_acc: List[List[int]] = [[] for _ in range(n)]
    packets_acc: List[List[int]] = [[] for _ in range(n)]
    margins_acc: List[List[float]] = [[] for _ in range(n)]

    h0_single = jnp.asarray(params["h0"], dtype=jnp.float32)
    h_active = jnp.broadcast_to(h0_single, (n, read_action.STATE_DIM))
    active_idx = list(range(n))
    active_obs = np.stack(obs_list, axis=0)

    with jax.default_matmul_precision("highest"):
        for _step in range(max_calls):
            if not active_idx:
                break
            obs_jax = jnp.asarray(active_obs, dtype=jnp.float32)
            out = read_action.step(params, obs_jax, h_active)
            logits_np = np.asarray(out.logits, dtype=np.float32)
            actions_np = np.asarray(out.action, dtype=np.int32)
            margins_np = np.asarray(out.margin, dtype=np.float32)
            if not np.isfinite(logits_np).all() or not np.isfinite(margins_np).all():
                raise ValueError(f"Nonfinite policy output for {policy_name}")

            next_active_idx: List[int] = []
            next_active_obs: List[np.ndarray] = []
            keep_rows: List[int] = []

            for row, ep_i in enumerate(active_idx):
                a = int(actions_np[row])
                m = float(margins_np[row])
                packet, next_obs = episodes[ep_i].act(a)
                actions_acc[ep_i].append(a)
                packets_acc[ep_i].append(int(packet))
                margins_acc[ep_i].append(m)
                if next_obs is not None:
                    next_active_idx.append(ep_i)
                    next_active_obs.append(next_obs)
                    keep_rows.append(row)

            active_idx = next_active_idx
            if active_idx:
                active_obs = np.stack(next_active_obs, axis=0)
                h_active = out.state[jnp.asarray(keep_rows, dtype=jnp.int32)]

    traces: List[Dict[str, Any]] = []
    for i, (s, d, o, g, st, _frames) in enumerate(cases):
        tr = {
            "policy": policy_name,
            "seed": int(s),
            "d": int(d),
            "order": int(o),
            "goal": int(g),
            "stress": bool(st),
            "actions": actions_acc[i],
            "packets": packets_acc[i],
            "margins": margins_acc[i],
        }
        _validate_trace_replay(tr)
        traces.append(tr)
    return traces


def _run_script_closed_loop(
    policy_name: str,
    cases: Sequence[Tuple[int, int, int, int, bool, np.ndarray]],
    *,
    mode: str,
) -> List[Dict[str, Any]]:
    """Run script baseline seeing only frames returned so far."""
    traces: List[Dict[str, Any]] = []
    for s, d, o, g, st, frames in cases:
        ep = _ClosedLoopEpisode(frames, d, o, g)
        obs = ep.start()
        first_obs = obs
        prev_obs: Optional[np.ndarray] = None
        actions: List[int] = []
        packets: List[int] = []
        max_calls = int(d) + 2

        for step_idx in range(max_calls):
            if mode == "echo":
                is_echo = prev_obs is not None and np.array_equal(obs, prev_obs)
                action = _side_from_first_frame(first_obs) if is_echo else ACTION_ADVANCE
            elif mode == "fixed":
                action = (
                    _side_from_first_frame(first_obs)
                    if step_idx == FIXED_INSPECT_STEP
                    else ACTION_ADVANCE
                )
            else:
                raise ValueError(f"Unknown script mode: {mode!r}")

            packet, next_obs = ep.act(action)
            actions.append(int(action))
            packets.append(int(packet))
            if next_obs is None:
                break
            prev_obs = obs
            obs = next_obs

        tr = {
            "policy": policy_name,
            "seed": int(s),
            "d": int(d),
            "order": int(o),
            "goal": int(g),
            "stress": bool(st),
            "actions": actions,
            "packets": packets,
            "margins": [None] * len(actions),
        }
        _validate_trace_replay(tr)
        traces.append(tr)
    return traces


def _score_records(
    records: Sequence[Mapping[str, Any]],
    *,
    is_neural: bool,
) -> Dict[str, Any]:
    """Compute telemetry and group accuracy for a set of trace records."""
    by_seed: Dict[int, List[Mapping[str, Any]]] = {}
    early_stops = 0
    echo_errors = 0
    total_calls = 0
    invalid_actions = 0
    successes = 0
    min_top2_gap: Optional[float] = None

    for rec in records:
        seed = int(rec["seed"])
        d = int(rec["d"])
        order = int(rec["order"])
        goal = int(rec["goal"])
        actions = rec["actions"]
        packets = rec["packets"]
        margins = rec["margins"]
        echo_step = d + 1
        target_inspect = _target_inspect_action(order, goal)

        by_seed.setdefault(seed, []).append(rec)
        total_calls += len(actions)

        if all(int(p) == 1 for p in packets):
            successes += 1

        for t, a in enumerate(actions):
            a_int = int(a)
            if a_int not in VALID_ACTIONS:
                invalid_actions += 1
            if t < echo_step:
                if a_int != ACTION_ADVANCE:
                    early_stops += 1
            elif a_int != target_inspect:
                echo_errors += 1

        if is_neural:
            for m in margins:
                if m is not None:
                    mf = float(m)
                    if min_top2_gap is None or mf < min_top2_gap:
                        min_top2_gap = mf

    passed_groups = 0
    for _seed, group_recs in by_seed.items():
        if len(group_recs) == CASES_PER_GROUP and all(
            all(int(p) == 1 for p in r["packets"]) for r in group_recs
        ):
            passed_groups += 1

    return {
        "passed_groups": passed_groups,
        "total_groups": len(by_seed),
        "successes": successes,
        "total_cases": len(records),
        "early_stops": early_stops,
        "echo_errors": echo_errors,
        "calls": total_calls,
        "invalid_actions": invalid_actions,
        "min_top2_gap": min_top2_gap,
    }


def _count_joint_groups(
    traces: Sequence[Mapping[str, Any]],
    delays: Sequence[int],
) -> Tuple[int, int]:
    """Count seeds where all ``len(delays) * 4`` normal cases passed every step."""
    expected_per_seed = len(delays) * CASES_PER_GROUP
    by_seed: Dict[int, List[Mapping[str, Any]]] = {}
    for tr in traces:
        by_seed.setdefault(int(tr["seed"]), []).append(tr)
    joint = 0
    for _seed, recs in by_seed.items():
        if len(recs) == expected_per_seed and all(
            all(int(p) == 1 for p in r["packets"]) for r in recs
        ):
            joint += 1
    return joint, len(by_seed)


def _summarize_policy(
    traces: Sequence[Mapping[str, Any]],
    delays: Sequence[int],
    *,
    is_neural: bool,
) -> Dict[str, Any]:
    normal = [r for r in traces if not r["stress"]]
    stress = [r for r in traces if r["stress"]]

    by_delay: Dict[str, Dict[str, Any]] = {}
    for d in delays:
        d_recs = [r for r in normal if int(r["d"]) == int(d)]
        by_delay[str(d)] = _score_records(d_recs, is_neural=is_neural)

    joint_groups, total_seeds = _count_joint_groups(normal, delays)
    normal_min_gaps = [
        by_delay[str(d)]["min_top2_gap"]
        for d in delays
        if by_delay[str(d)]["min_top2_gap"] is not None
    ]
    return {
        "by_delay": by_delay,
        "joint_groups": joint_groups,
        "total_seeds": total_seeds,
        "calls": sum(len(r["actions"]) for r in normal),
        "invalid_actions": sum(by_delay[str(d)]["invalid_actions"] for d in delays),
        "min_top2_gap": min(normal_min_gaps) if normal_min_gaps else None,
        "stress": _score_records(stress, is_neural=is_neural),
    }


def evaluate(
    out: Path | str,
    seeds: Sequence[int] = FRESH_SEEDS,
    build: Optional[Callable[..., Mapping[str, jax.Array]]] = None,
    *,
    echo_world: Any = None,
    branch_env: Any = None,
) -> Dict[str, Any]:
    """Run closed-loop J361 evaluation and write ``meta.json``, ``traces.jsonl``, ``summary.json``."""
    seed_list = [int(s) for s in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be nonempty and unique")

    out_dir = Path(out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    build_fn = build if build is not None else _load_echo_circuit_build()
    ew = echo_world if echo_world is not None else _load_echo_world()
    be = branch_env if branch_env is not None else _load_branch_env()

    authored_params = build_fn(disconnected=False)
    disconnected_params = build_fn(disconnected=True)
    read_action.validate_params(authored_params)
    read_action.validate_params(disconnected_params)

    fingerprints_before = {
        "authored": read_action.param_fingerprint(authored_params),
        "disconnected": read_action.param_fingerprint(disconnected_params),
    }

    cases: List[Tuple[int, int, int, int, bool, np.ndarray]] = []
    for s in seed_list:
        for d in DELAYS:
            for o in ORDERS:
                for g in GOALS:
                    cases.append(
                        (s, d, o, g, False, _build_frames(s, d, o, g, stress=False, echo_world=ew, branch_env=be))
                    )
        for o in ORDERS:
            for g in GOALS:
                cases.append(
                    (
                        s,
                        STRESS_DELAY,
                        o,
                        g,
                        True,
                        _build_frames(s, STRESS_DELAY, o, g, stress=True, echo_world=ew, branch_env=be),
                    )
                )

    expected_cases_per_policy = len(cases)
    all_traces: List[Dict[str, Any]] = []
    policies_summary: Dict[str, Dict[str, Any]] = {}

    for name, params in (("authored", authored_params), ("disconnected", disconnected_params)):
        traces = _run_neural_closed_loop(name, params, cases)
        all_traces.extend(traces)
        policies_summary[name] = _summarize_policy(traces, DELAYS, is_neural=True)

    for name, mode in (("script", "echo"), ("fixed", "fixed")):
        traces = _run_script_closed_loop(name, cases, mode=mode)
        all_traces.extend(traces)
        policies_summary[name] = _summarize_policy(traces, DELAYS, is_neural=False)

    fingerprints_after = {
        "authored": read_action.param_fingerprint(authored_params),
        "disconnected": read_action.param_fingerprint(disconnected_params),
    }
    if fingerprints_after != fingerprints_before:
        raise RuntimeError("Parameter fingerprint changed during evaluation")

    # Coverage and uniqueness check.
    seen_keys = set()
    counts_by_policy: Dict[str, int] = {}
    for tr in all_traces:
        k = (tr["policy"], tr["seed"], tr["d"], tr["order"], tr["goal"], tr["stress"])
        if k in seen_keys:
            raise RuntimeError(f"Duplicate trace key: {k}")
        seen_keys.add(k)
        counts_by_policy[tr["policy"]] = counts_by_policy.get(tr["policy"], 0) + 1
    for pname in POLICY_NAMES:
        if counts_by_policy.get(pname, 0) != expected_cases_per_policy:
            raise RuntimeError(
                f"Coverage mismatch for {pname}: "
                f"{counts_by_policy.get(pname, 0)} != {expected_cases_per_policy}"
            )

    prefix_check = _check_shared_prefix_actions(all_traces)

    n_seeds = len(seed_list)
    gate_failures: List[str] = []
    auth = policies_summary["authored"]
    disc = policies_summary["disconnected"]
    for d in DELAYS:
        dk = str(d)
        ag = auth["by_delay"][dk]["passed_groups"]
        if ag < GATE_MIN_GROUPS:
            gate_failures.append(f"authored d={d}: passed_groups {ag} < {GATE_MIN_GROUPS}")
    if auth["joint_groups"] < GATE_MIN_GROUPS:
        gate_failures.append(f"authored: joint_groups {auth['joint_groups']} < {GATE_MIN_GROUPS}")
    gain = auth["joint_groups"] - disc["joint_groups"]
    if gain < GATE_MIN_GAIN_VS_DISCONNECTED:
        gate_failures.append(
            f"authored vs disconnected: joint gain {gain} < {GATE_MIN_GAIN_VS_DISCONNECTED}"
        )
    if policies_summary["script"]["joint_groups"] != n_seeds:
        gate_failures.append(
            f"script: expected {n_seeds} joint_groups, got {policies_summary['script']['joint_groups']}"
        )
    if policies_summary["script"]["stress"]["passed_groups"] != n_seeds:
        gate_failures.append(
            f"script stress: expected {n_seeds} passed_groups, got "
            f"{policies_summary['script']['stress']['passed_groups']}"
        )
    if policies_summary["fixed"]["joint_groups"] != 0:
        gate_failures.append(
            f"fixed: expected 0 joint_groups, got {policies_summary['fixed']['joint_groups']}"
        )
    if not prefix_check["passed"]:
        gate_failures.append(f"shared_prefix violations: {prefix_check['violations']}")

    meta: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "out_dir": str(out_dir),
        "seeds_count": n_seeds,
        "delays": [int(d) for d in DELAYS],
        "stress_delay": STRESS_DELAY,
        "expected_cases_per_policy": expected_cases_per_policy,
        "fingerprints_before": fingerprints_before,
        "fingerprints_after": fingerprints_after,
        "fingerprints_unchanged": True,
    }
    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seeds_count": n_seeds,
        "delays": [int(d) for d in DELAYS],
        "stress_delay": STRESS_DELAY,
        "expected_cases_per_policy": expected_cases_per_policy,
        "total_traces": len(all_traces),
        "fingerprints_unchanged": True,
        "shared_prefix_check": prefix_check,
        "policies": policies_summary,
        "gate_thresholds": {
            "min_groups_per_delay": GATE_MIN_GROUPS,
            "min_joint_groups": GATE_MIN_GROUPS,
            "min_gain_vs_disconnected": GATE_MIN_GAIN_VS_DISCONNECTED,
        },
        "joint_gain_vs_disconnected": gain,
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (out_dir / "traces.jsonl").open("w", encoding="utf-8") as f:
        for tr in all_traces:
            f.write(json.dumps(tr, sort_keys=True) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("out", type=Path, help="Exclusive output directory for evaluation artifacts")
    args = parser.parse_args(argv)
    evaluate(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
