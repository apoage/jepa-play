"""J356-echo-eval: Closed-loop batched evaluator for J354/J355 echo timing.

Evaluates frozen 7-action recurrent policies (``jepa_play.read_action``),
their reset-state controls (restoring ``h0`` before every frame), and two
observation-only baselines (``script`` on echo, ``fixed`` on 4th observation)
using ``experiments.echo_world.Episode``.

Imports ``experiments.echo_world`` and ``experiments.echo_fit`` lazily so this
module can be imported and unit-tested with mocks before those modules exist.

Outputs (written exclusively to ``OUT/``):
- ``meta.json``: config, seeds, delays, fit seeds, fingerprints before/after.
- ``traces.jsonl``: one JSON object per ``(policy, seed, d, order, goal)`` with
  exact keys ``policy, seed, d, order, goal, actions, packets, margins``.
- ``summary.json``: coverage, replay verification, shared-prefix check,
  per-policy telemetry, joint groups, and gate evaluation.

CLI:
    python -m experiments.echo_eval ROOT OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import read_action

EXPERIMENT_ID: str = "J356-echo-eval"
FRESH_SEEDS: Tuple[int, ...] = tuple(range(355800, 355928))  # 128 seeds
DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)

ACTION_ADVANCE: int = 0
INSPECT_0: int = 1
INSPECT_1: int = 2
INSPECT_ACTIONS: Tuple[int, int] = (INSPECT_0, INSPECT_1)
VALID_ACTIONS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
MAX_CALLS: int = 5
FIXED_INSPECT_STEP: int = 3  # 4th observation (0-indexed)

GATE_MIN_GROUPS: int = 116
GATE_MIN_MARGIN_VS_RESET: int = 26
GATE_MIN_JOINT_GROUPS: int = 116
CASES_PER_GROUP: int = len(ORDERS) * len(GOALS)  # 4

TRACE_KEYS: Tuple[str, ...] = (
    "policy",
    "seed",
    "d",
    "order",
    "goal",
    "actions",
    "packets",
    "margins",
)


def _load_echo_world() -> Any:
    from experiments import echo_world

    return echo_world


def _load_echo_fit() -> Any:
    from experiments import echo_fit

    return echo_fit


def _side_from_first_frame(first_obs: np.ndarray) -> int:
    """Return matching inspection action (1 or 2) from cue frame only."""
    left = first_obs[:32]
    req = first_obs[32:64]
    return INSPECT_0 if np.allclose(left, req, atol=1e-5) else INSPECT_1


def _target_inspect_action(order: int, goal: int) -> int:
    """Independent parity rule: order XOR goal -> 1 (0) or 2 (1)."""
    return INSPECT_0 if (int(order) ^ int(goal)) == 0 else INSPECT_1


def _validate_trace_replay(trace: Mapping[str, Any]) -> None:
    """Independently verify packet and termination rules from (d, order, goal, actions)."""
    d = int(trace["d"])
    order = int(trace["order"])
    goal = int(trace["goal"])
    actions = trace["actions"]
    packets = trace["packets"]
    margins = trace["margins"]

    if not (1 <= len(actions) <= MAX_CALLS):
        raise RuntimeError(f"Invalid trace length {len(actions)} for {trace['policy']}")
    if len(packets) != len(actions):
        raise RuntimeError(f"Packet/action length mismatch for {trace['policy']}")
    if margins is not None and len(margins) != len(actions):
        raise RuntimeError(f"Margin/action length mismatch for {trace['policy']}")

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
                f"(seed={trace['seed']}, d={d}, order={order}, goal={goal}, t={t}, a={a_int}): "
                f"got {p_int}, expected {expected_p}"
            )
        is_last = t == len(actions) - 1
        if should_terminate and not is_last:
            raise RuntimeError(
                f"Episode failed to terminate at t={t} for {trace['policy']}"
            )
        if not should_terminate and is_last:
            raise RuntimeError(
                f"Episode terminated early at t={t} for {trace['policy']}"
            )


def _check_shared_prefix_actions(traces: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Verify identical actions on shared prefixes across delays for each (policy, seed, order, goal)."""
    grouped: Dict[Tuple[str, int, int, int], List[Mapping[str, Any]]] = {}
    for tr in traces:
        key = (str(tr["policy"]), int(tr["seed"]), int(tr["order"]), int(tr["goal"]))
        grouped.setdefault(key, []).append(tr)

    violations = 0
    checked_pairs = 0
    for key, group in grouped.items():
        group_sorted = sorted(group, key=lambda r: int(r["d"]))
        for i in range(len(group_sorted)):
            for j in range(i + 1, len(group_sorted)):
                t1, t2 = group_sorted[i], group_sorted[j]
                d1 = int(t1["d"])
                # Frames 0..d1 are identical between delay d1 and any longer delay d2 > d1.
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
    episodes_meta: Sequence[Tuple[int, int, int, int]],
    echo_world: Any,
    *,
    reset_every_frame: bool = False,
) -> List[Dict[str, Any]]:
    """Run batched closed-loop episodes using only currently visible observations."""
    n = len(episodes_meta)
    episodes = [echo_world.Episode(s, d, o, g) for (s, d, o, g) in episodes_meta]
    obs_list = [np.asarray(ep.start(), dtype=np.float32) for ep in episodes]
    for obs in obs_list:
        if obs.shape != (read_action.OBS_DIM,):
            raise ValueError(f"Expected obs shape ({read_action.OBS_DIM},), got {obs.shape}")

    actions_acc: List[List[int]] = [[] for _ in range(n)]
    packets_acc: List[List[int]] = [[] for _ in range(n)]
    margins_acc: List[List[float]] = [[] for _ in range(n)]

    h0_single = jnp.asarray(params["h0"], dtype=jnp.float32)
    h_active = jnp.broadcast_to(h0_single, (n, read_action.STATE_DIM))
    active_idx = list(range(n))
    active_obs = np.stack(obs_list, axis=0)

    with jax.default_matmul_precision("highest"):
        for _step in range(MAX_CALLS):
            if not active_idx:
                break
            obs_jax = jnp.asarray(active_obs, dtype=jnp.float32)
            if reset_every_frame:
                state_in = jnp.broadcast_to(h0_single, (len(active_idx), read_action.STATE_DIM))
            else:
                state_in = h_active

            out = read_action.step(params, obs_jax, state_in)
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
                    next_obs_arr = np.asarray(next_obs, dtype=np.float32)
                    if next_obs_arr.shape != (read_action.OBS_DIM,):
                        raise ValueError(
                            f"Expected obs shape ({read_action.OBS_DIM},), got {next_obs_arr.shape}"
                        )
                    next_active_idx.append(ep_i)
                    next_active_obs.append(next_obs_arr)
                    keep_rows.append(row)

            active_idx = next_active_idx
            if active_idx:
                active_obs = np.stack(next_active_obs, axis=0)
                if not reset_every_frame:
                    h_active = out.state[jnp.asarray(keep_rows, dtype=jnp.int32)]

    traces: List[Dict[str, Any]] = []
    for i, (s, d, o, g) in enumerate(episodes_meta):
        tr = {
            "policy": policy_name,
            "seed": int(s),
            "d": int(d),
            "order": int(o),
            "goal": int(g),
            "actions": actions_acc[i],
            "packets": packets_acc[i],
            "margins": margins_acc[i],
        }
        _validate_trace_replay(tr)
        traces.append(tr)
    return traces


def _run_script_closed_loop(
    policy_name: str,
    episodes_meta: Sequence[Tuple[int, int, int, int]],
    echo_world: Any,
    *,
    mode: str,
) -> List[Dict[str, Any]]:
    """Run script baseline seeing only frames returned so far."""
    traces: List[Dict[str, Any]] = []
    for (s, d, o, g) in episodes_meta:
        ep = echo_world.Episode(s, d, o, g)
        obs = np.asarray(ep.start(), dtype=np.float32)
        first_obs = obs
        prev_obs: Optional[np.ndarray] = None
        actions: List[int] = []
        packets: List[int] = []

        for step_idx in range(MAX_CALLS):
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
            obs = np.asarray(next_obs, dtype=np.float32)

        tr = {
            "policy": policy_name,
            "seed": int(s),
            "d": int(d),
            "order": int(o),
            "goal": int(g),
            "actions": actions,
            "packets": packets,
            "margins": None,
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
    premature_non_advance = 0
    advance_on_echo = 0
    wrong_side_at_echo = 0
    other_actions_at_echo = 0
    total_calls = 0
    invalid_actions = 0
    correct_cases = 0
    all_margins: List[float] = []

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
            correct_cases += 1

        for t, a in enumerate(actions):
            a_int = int(a)
            if a_int not in VALID_ACTIONS:
                invalid_actions += 1
            if t < echo_step:
                if a_int != ACTION_ADVANCE:
                    premature_non_advance += 1
            else:
                if a_int == ACTION_ADVANCE:
                    advance_on_echo += 1
                elif a_int in INSPECT_ACTIONS and a_int != target_inspect:
                    wrong_side_at_echo += 1
                elif a_int not in INSPECT_ACTIONS:
                    other_actions_at_echo += 1

        if is_neural and margins is not None:
            all_margins.extend(float(m) for m in margins)

    passed_groups = 0
    for _seed, group_recs in by_seed.items():
        if len(group_recs) == CASES_PER_GROUP and all(
            all(int(p) == 1 for p in r["packets"]) for r in group_recs
        ):
            passed_groups += 1

    margin_summary: Optional[Dict[str, float]] = None
    if is_neural and all_margins:
        arr = np.asarray(all_margins, dtype=np.float64)
        margin_summary = {
            "mean": float(arr.mean()),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    return {
        "passed_groups": passed_groups,
        "total_groups": len(by_seed),
        "correct_cases": correct_cases,
        "total_cases": len(records),
        "premature_non_advance": premature_non_advance,
        "advance_on_echo": advance_on_echo,
        "wrong_side_at_echo": wrong_side_at_echo,
        "other_actions_at_echo": other_actions_at_echo,
        "total_calls": total_calls,
        "invalid_actions": invalid_actions,
        "decision_margins": margin_summary,
    }


def _count_joint_groups(
    traces: Sequence[Mapping[str, Any]],
    delays: Sequence[int],
) -> Tuple[int, int]:
    """Count seeds where all ``len(delays) * 4`` cases passed every step."""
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
    by_delay: Dict[str, Dict[str, Any]] = {}
    for d in delays:
        d_recs = [r for r in traces if int(r["d"]) == int(d)]
        by_delay[str(d)] = _score_records(d_recs, is_neural=is_neural)
    joint_groups, total_seeds = _count_joint_groups(traces, delays)
    return {
        "by_delay": by_delay,
        "joint_groups": joint_groups,
        "total_seeds": total_seeds,
        "total_calls": sum(len(r["actions"]) for r in traces),
        "invalid_actions": sum(
            by_delay[str(d)]["invalid_actions"] for d in delays
        ),
    }


def evaluate(
    root: Path,
    out_dir: Path,
    *,
    seeds: Sequence[int] = FRESH_SEEDS,
    delays: Sequence[int] = DELAYS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    echo_world: Any = None,
    echo_fit: Any = None,
) -> Dict[str, Any]:
    """Run closed-loop J356 evaluation and write ``meta.json``, ``traces.jsonl``, ``summary.json``."""
    for label, values in (("seeds", seeds), ("delays", delays), ("fit_seeds", fit_seeds)):
        if not len(values) or len(set(values)) != len(values):
            raise ValueError(f"{label} must be nonempty and unique")

    root = Path(root)
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    ew = echo_world if echo_world is not None else _load_echo_world()
    ef = echo_fit if echo_fit is not None else _load_echo_fit()

    loaded_params = ef.load_frozen(root)
    fingerprints_before: Dict[str, str] = {}
    for fs in fit_seeds:
        fs_int = int(fs)
        if fs_int not in loaded_params:
            raise KeyError(f"Missing fit_seed {fs_int} in loaded frozen params")
        fingerprints_before[f"fit-{fs_int}"] = read_action.param_fingerprint(loaded_params[fs_int])

    episodes_meta: List[Tuple[int, int, int, int]] = [
        (int(s), int(d), int(o), int(g))
        for s in seeds
        for d in delays
        for o in ORDERS
        for g in GOALS
    ]
    expected_cases_per_policy = len(episodes_meta)

    all_traces: List[Dict[str, Any]] = []
    policies_summary: Dict[str, Dict[str, Any]] = {}

    for fs in fit_seeds:
        fs_int = int(fs)
        fit_name = f"fit-{fs_int}"
        fit_traces = _run_neural_closed_loop(
            fit_name,
            loaded_params[fs_int],
            episodes_meta,
            ew,
            reset_every_frame=False,
        )
        all_traces.extend(fit_traces)
        policies_summary[fit_name] = _summarize_policy(fit_traces, delays, is_neural=True)

        reset_name = f"reset-{fs_int}"
        reset_traces = _run_neural_closed_loop(
            reset_name,
            loaded_params[fs_int],
            episodes_meta,
            ew,
            reset_every_frame=True,
        )
        all_traces.extend(reset_traces)
        policies_summary[reset_name] = _summarize_policy(reset_traces, delays, is_neural=True)

    for script_name, mode in (("script", "echo"), ("fixed", "fixed")):
        s_traces = _run_script_closed_loop(script_name, episodes_meta, ew, mode=mode)
        all_traces.extend(s_traces)
        policies_summary[script_name] = _summarize_policy(s_traces, delays, is_neural=False)

    # Verify parameter fingerprints unchanged.
    fingerprints_after: Dict[str, str] = {}
    for fs in fit_seeds:
        fs_int = int(fs)
        key = f"fit-{fs_int}"
        fp_after = read_action.param_fingerprint(loaded_params[fs_int])
        fingerprints_after[key] = fp_after
        if fp_after != fingerprints_before[key]:
            raise RuntimeError(f"Parameter fingerprint changed for {key}")

    # Verify exact coverage and uniqueness.
    seen_keys = set()
    counts_by_policy: Dict[str, int] = {}
    for tr in all_traces:
        k = (tr["policy"], tr["seed"], tr["d"], tr["order"], tr["goal"])
        if k in seen_keys:
            raise RuntimeError(f"Duplicate trace key: {k}")
        seen_keys.add(k)
        counts_by_policy[tr["policy"]] = counts_by_policy.get(tr["policy"], 0) + 1

    for pname in policies_summary:
        if counts_by_policy.get(pname, 0) != expected_cases_per_policy:
            raise RuntimeError(
                f"Coverage mismatch for {pname}: "
                f"{counts_by_policy.get(pname, 0)} != {expected_cases_per_policy}"
            )

    prefix_check = _check_shared_prefix_actions(all_traces)

    # Gate checks.
    gate_failures: List[str] = []
    n_seeds = len(seeds)
    for fs in fit_seeds:
        fs_int = int(fs)
        fit_name = f"fit-{fs_int}"
        reset_name = f"reset-{fs_int}"
        f_pol = policies_summary[fit_name]
        r_pol = policies_summary[reset_name]
        for d in delays:
            dk = str(d)
            fg = f_pol["by_delay"][dk]["passed_groups"]
            rg = r_pol["by_delay"][dk]["passed_groups"]
            if fg < GATE_MIN_GROUPS:
                gate_failures.append(f"{fit_name} d={d}: passed_groups {fg} < {GATE_MIN_GROUPS}")
            if fg - rg < GATE_MIN_MARGIN_VS_RESET:
                gate_failures.append(
                    f"{fit_name} d={d}: margin vs reset {fg - rg} < {GATE_MIN_MARGIN_VS_RESET}"
                )
        if f_pol["joint_groups"] < GATE_MIN_JOINT_GROUPS:
            gate_failures.append(
                f"{fit_name}: joint_groups {f_pol['joint_groups']} < {GATE_MIN_JOINT_GROUPS}"
            )
        if r_pol["joint_groups"] != 0:
            gate_failures.append(f"{reset_name}: expected 0 joint_groups, got {r_pol['joint_groups']}")

    if policies_summary["script"]["joint_groups"] != n_seeds:
        gate_failures.append(
            f"script: expected {n_seeds} joint_groups, got {policies_summary['script']['joint_groups']}"
        )
    if policies_summary["fixed"]["joint_groups"] != 0:
        gate_failures.append(
            f"fixed: expected 0 joint_groups, got {policies_summary['fixed']['joint_groups']}"
        )
    if not prefix_check["passed"]:
        gate_failures.append(f"shared_prefix violations: {prefix_check['violations']}")

    meta: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "root": str(root),
        "out_dir": str(out_dir),
        "seeds_count": n_seeds,
        "delays": [int(d) for d in delays],
        "fit_seeds": [int(fs) for fs in fit_seeds],
        "expected_cases_per_policy": expected_cases_per_policy,
        "fingerprints_before": fingerprints_before,
        "fingerprints_after": fingerprints_after,
        "fingerprints_unchanged": True,
    }

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seeds_count": n_seeds,
        "delays": [int(d) for d in delays],
        "fit_seeds": [int(fs) for fs in fit_seeds],
        "expected_cases_per_policy": expected_cases_per_policy,
        "total_traces": len(all_traces),
        "fingerprints_unchanged": True,
        "shared_prefix_check": prefix_check,
        "policies": policies_summary,
        "gate_thresholds": {
            "min_groups_per_delay": GATE_MIN_GROUPS,
            "min_margin_vs_reset": GATE_MIN_MARGIN_VS_RESET,
            "min_joint_groups": GATE_MIN_JOINT_GROUPS,
        },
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
    parser.add_argument("root", type=Path, help="Experiment root containing frozen checkpoints")
    parser.add_argument("out", type=Path, help="Exclusive output directory for evaluation artifacts")
    args = parser.parse_args(argv)
    evaluate(args.root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
