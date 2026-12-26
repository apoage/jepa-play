"""J347-sensor-eval: Evaluator for J345/J346 single-action sensor inspection.

Evaluates frozen 7-action recurrent policies (``jepa_play.read_action``),
their reset-state controls (starting from ``h0`` immediately before the final
frame), and two observation-only baselines (``script`` and fixed ``left``) on
``experiments.sensor_world``.

Imports ``experiments.sensor_world`` and ``experiments.sensor_fit`` lazily so
this module can be imported and unit-tested with mocks before those modules
exist.

Outputs (written exclusively to ``ROOT/eval/``):
- ``traces.jsonl``: one JSON object per ``(policy, seed, d, order, goal)``.
- ``summary.json``: fingerprints before/after, coverage verification, per-policy
  per-delay metrics, gate evaluation, and separate ``d3`` summary.

CLI:
    python -m experiments.sensor_eval ROOT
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

EXPERIMENT_ID: str = "J347-sensor-eval"
FRESH_SEEDS: Tuple[int, ...] = tuple(range(345800, 345928))  # 128 seeds
DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
ARMS: Tuple[str, ...] = ("observed", "shuffled")

INSPECT_0: int = 1
INSPECT_1: int = 2
INSPECT_ACTIONS: Tuple[int, int] = (INSPECT_0, INSPECT_1)

GATE_MIN_GROUPS: int = 116
GATE_MIN_MARGIN: int = 26
GATE_MAX_BRIER: float = 0.10
CASES_PER_GROUP: int = len(ORDERS) * len(GOALS)  # 4


def _load_sensor_world() -> Any:
    from experiments import sensor_world

    return sensor_world


def _load_sensor_fit() -> Any:
    from experiments import sensor_fit

    return sensor_fit


def _run_batch_final_step(
    params: Mapping[str, jax.Array],
    obs_batch: np.ndarray,
    *,
    reset_before_final: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batched recurrent policy over ``[B, T, 78]`` with highest precision.

    Returns ``(logits [B, 7], actions [B], margins [B])`` from the final frame
    without any action masking or search.
    """
    obs_jax = jnp.asarray(obs_batch, dtype=jnp.float32)
    batch_size = obs_jax.shape[0]
    h0 = jnp.broadcast_to(params["h0"], (batch_size, read_action.STATE_DIM))

    with jax.default_matmul_precision("highest"):
        if reset_before_final:
            out = read_action.step(params, obs_jax[:, -1, :], h0)
        else:
            obs_tm = jnp.swapaxes(obs_jax, 0, 1)

            def _scan_fn(state: jax.Array, obs_t: jax.Array):
                step_out = read_action.step(params, obs_t, state)
                return step_out.state, (step_out.logits, step_out.action, step_out.margin)

            _, (logits_tm, actions_tm, margins_tm) = jax.lax.scan(_scan_fn, h0, obs_tm)
            logits = logits_tm[-1]
            actions = actions_tm[-1]
            margins = margins_tm[-1]
            return (
                np.asarray(logits, dtype=np.float32),
                np.asarray(actions, dtype=np.int32),
                np.asarray(margins, dtype=np.float32),
            )

        return (
            np.asarray(out.logits, dtype=np.float32),
            np.asarray(out.action, dtype=np.int32),
            np.asarray(out.margin, dtype=np.float32),
        )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_f64 = np.asarray(x, dtype=np.float64)
    return np.where(
        x_f64 >= 0.0,
        1.0 / (1.0 + np.exp(-x_f64)),
        np.exp(x_f64) / (1.0 + np.exp(x_f64)),
    ).astype(np.float32)


def _build_delay_batch(
    sensor_world: Any,
    seeds: Sequence[int],
    d: int,
) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    """Build batched frames ``[N, d+2, 78]`` for all ``(seed, order, goal)`` at delay ``d``."""
    meta: List[Tuple[int, int, int, int]] = []
    frames_list: List[np.ndarray] = []
    for seed in seeds:
        for order in ORDERS:
            for goal in GOALS:
                fr = np.asarray(sensor_world.frames(int(seed), int(d), int(order), int(goal)), dtype=np.float32)
                expected_shape = (int(d) + 2, read_action.OBS_DIM)
                if fr.shape != expected_shape:
                    raise ValueError(
                        f"frames({seed}, {d}, {order}, {goal}) returned shape {fr.shape}, expected {expected_shape}"
                    )
                meta.append((int(seed), int(d), int(order), int(goal)))
                frames_list.append(fr)
    return meta, np.stack(frames_list, axis=0)


def _score_delay_records(
    records: Sequence[Mapping[str, Any]],
    sensor_world: Any,
    *,
    is_neural: bool,
) -> Dict[str, Any]:
    """Compute per-delay metrics from trace records."""
    by_seed: Dict[int, List[Mapping[str, Any]]] = {}
    invalid_choices = 0
    correct_cases = 0
    brier_terms: List[float] = []

    for rec in records:
        seed = int(rec["seed"])
        order = int(rec["order"])
        goal = int(rec["goal"])
        action = int(rec["action"])
        packet = int(rec["packet"])
        by_seed.setdefault(seed, []).append(rec)
        if action not in INSPECT_ACTIONS:
            invalid_choices += 1
        if packet == 1:
            correct_cases += 1
        if is_neural and rec["probs"] is not None:
            probs = rec["probs"]
            for a in INSPECT_ACTIONS:
                y_a = float(sensor_world.response(seed, order, goal, a))
                p_a = float(probs[a])
                brier_terms.append((p_a - y_a) ** 2)

    passed_groups = 0
    for seed, group_recs in by_seed.items():
        if len(group_recs) == CASES_PER_GROUP and all(int(r["packet"]) == 1 for r in group_recs):
            passed_groups += 1

    return {
        "passed_groups": passed_groups,
        "total_groups": len(by_seed),
        "correct_cases": correct_cases,
        "total_cases": len(records),
        "invalid_choices": invalid_choices,
        "brier": float(np.mean(brier_terms)) if brier_terms else None,
    }


def _evaluate_policy(
    policy_name: str,
    *,
    seeds: Sequence[int],
    delays: Sequence[int],
    delay_batches: Mapping[int, Tuple[List[Tuple[int, int, int, int]], np.ndarray]],
    sensor_world: Any,
    params: Optional[Mapping[str, jax.Array]] = None,
    reset_before_final: bool = False,
    script_fn: Optional[Callable[[np.ndarray], int]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Evaluate one policy across all delays without supplying targets during inference."""
    is_neural = params is not None
    all_traces: List[Dict[str, Any]] = []
    by_delay: Dict[str, Dict[str, Any]] = {}

    for d in delays:
        meta, obs_batch = delay_batches[int(d)]
        delay_traces: List[Dict[str, Any]] = []

        if is_neural:
            assert params is not None
            logits, actions, margins = _run_batch_final_step(
                params,
                obs_batch,
                reset_before_final=reset_before_final,
            )
            if not np.isfinite(logits).all() or not np.isfinite(margins).all():
                raise ValueError("Nonfinite policy output")
            probs = _sigmoid(logits)
            for idx, (seed, d_val, order, goal) in enumerate(meta):
                action = int(actions[idx])
                # Target observed strictly AFTER choice is made.
                packet = int(sensor_world.response(seed, order, goal, action))
                delay_traces.append(
                    {
                        "policy": policy_name,
                        "seed": seed,
                        "d": d_val,
                        "order": order,
                        "goal": goal,
                        "action": action,
                        "packet": packet,
                        "probs": [float(v) for v in probs[idx].tolist()],
                        "margin": float(margins[idx]),
                    }
                )
        else:
            assert script_fn is not None
            for idx, (seed, d_val, order, goal) in enumerate(meta):
                action = int(script_fn(obs_batch[idx]))
                packet = int(sensor_world.response(seed, order, goal, action))
                delay_traces.append(
                    {
                        "policy": policy_name,
                        "seed": seed,
                        "d": d_val,
                        "order": order,
                        "goal": goal,
                        "action": action,
                        "packet": packet,
                        "probs": None,
                        "margin": None,
                    }
                )

        by_delay[str(d)] = _score_delay_records(delay_traces, sensor_world, is_neural=is_neural)
        all_traces.extend(delay_traces)

    return all_traces, by_delay


def evaluate(
    root: Path,
    *,
    seeds: Sequence[int] = FRESH_SEEDS,
    delays: Sequence[int] = DELAYS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    sensor_world: Any = None,
    sensor_fit: Any = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full J347 evaluation and write ``summary.json`` and ``traces.jsonl``."""
    for label, values in (("seeds", seeds), ("delays", delays), ("fit_seeds", fit_seeds)):
        if not len(values) or len(set(values)) != len(values):
            raise ValueError(f"{label} must be nonempty and unique")
    root = Path(root)
    out_dir = Path(output_dir) if output_dir is not None else root / "eval"
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing eval directory: {out_dir}")

    sw = sensor_world if sensor_world is not None else _load_sensor_world()
    sf = sensor_fit if sensor_fit is not None else _load_sensor_fit()

    loaded: Dict[str, Dict[int, Mapping[str, jax.Array]]] = {}
    fingerprints_before: Dict[str, str] = {}
    for arm in ARMS:
        arm_params = sf.load_frozen(root, arm)
        loaded[arm] = {}
        for fs in fit_seeds:
            if int(fs) not in arm_params:
                raise KeyError(f"Missing fit_seed {fs} in arm {arm!r}")
            p = arm_params[int(fs)]
            fp = read_action.param_fingerprint(p)
            loaded[arm][int(fs)] = p
            fingerprints_before[f"{arm}-{fs}"] = fp

    delay_batches = {int(d): _build_delay_batch(sw, seeds, int(d)) for d in delays}
    expected_cases_per_policy = len(seeds) * len(delays) * len(ORDERS) * len(GOALS)

    all_traces: List[Dict[str, Any]] = []
    policies_summary: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for fs in fit_seeds:
        fs_int = int(fs)
        obs_name = f"observed-{fs_int}"
        traces, stats = _evaluate_policy(
            obs_name,
            seeds=seeds,
            delays=delays,
            delay_batches=delay_batches,
            sensor_world=sw,
            params=loaded["observed"][fs_int],
            reset_before_final=False,
        )
        all_traces.extend(traces)
        policies_summary[obs_name] = stats

        shuf_name = f"shuffled-{fs_int}"
        traces, stats = _evaluate_policy(
            shuf_name,
            seeds=seeds,
            delays=delays,
            delay_batches=delay_batches,
            sensor_world=sw,
            params=loaded["shuffled"][fs_int],
            reset_before_final=False,
        )
        all_traces.extend(traces)
        policies_summary[shuf_name] = stats

        reset_name = f"reset-{fs_int}"
        traces, stats = _evaluate_policy(
            reset_name,
            seeds=seeds,
            delays=delays,
            delay_batches=delay_batches,
            sensor_world=sw,
            params=loaded["observed"][fs_int],
            reset_before_final=True,
        )
        all_traces.extend(traces)
        policies_summary[reset_name] = stats

    for name, fn in (
        ("script", lambda fr: int(sw.script(fr))),
        ("left", lambda _fr: INSPECT_0),
    ):
        traces, stats = _evaluate_policy(
            name,
            seeds=seeds,
            delays=delays,
            delay_batches=delay_batches,
            sensor_world=sw,
            script_fn=fn,
        )
        all_traces.extend(traces)
        policies_summary[name] = stats

    # Verify parameter fingerprints unchanged.
    fingerprints_after: Dict[str, str] = {}
    for arm in ARMS:
        for fs in fit_seeds:
            key = f"{arm}-{int(fs)}"
            fp_after = read_action.param_fingerprint(loaded[arm][int(fs)])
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
                f"Coverage mismatch for {pname}: {counts_by_policy.get(pname, 0)} != {expected_cases_per_policy}"
            )

    # Gate checks per fit seed and delay.
    gate_failures: List[str] = []
    for fs in fit_seeds:
        fs_int = int(fs)
        obs_name = f"observed-{fs_int}"
        shuf_name = f"shuffled-{fs_int}"
        reset_name = f"reset-{fs_int}"
        for d in delays:
            dk = str(d)
            o_stat = policies_summary[obs_name][dk]
            s_stat = policies_summary[shuf_name][dk]
            r_stat = policies_summary[reset_name][dk]
            if o_stat["passed_groups"] < GATE_MIN_GROUPS:
                gate_failures.append(
                    f"{obs_name} d={d}: passed_groups {o_stat['passed_groups']} < {GATE_MIN_GROUPS}"
                )
            if o_stat["passed_groups"] - s_stat["passed_groups"] < GATE_MIN_MARGIN:
                gate_failures.append(
                    f"{obs_name} d={d}: margin vs shuffled {o_stat['passed_groups'] - s_stat['passed_groups']} < {GATE_MIN_MARGIN}"
                )
            if o_stat["passed_groups"] - r_stat["passed_groups"] < GATE_MIN_MARGIN:
                gate_failures.append(
                    f"{obs_name} d={d}: margin vs reset {o_stat['passed_groups'] - r_stat['passed_groups']} < {GATE_MIN_MARGIN}"
                )
            if o_stat["brier"] is None or o_stat["brier"] > GATE_MAX_BRIER:
                gate_failures.append(
                    f"{obs_name} d={d}: brier {o_stat['brier']} > {GATE_MAX_BRIER}"
                )

    for d in delays:
        for policy, expected in [("script", len(seeds)), ("left", 0)] + [
            (f"reset-{fs}", 0) for fs in fit_seeds
        ]:
            if policies_summary[policy][str(d)]["passed_groups"] != expected:
                gate_failures.append(f"{policy} d={d}: expected {expected} groups")

    d3_summary: Dict[str, Dict[str, Any]] = {}
    if "3" in {str(d) for d in delays}:
        for pname, stats in policies_summary.items():
            d3_summary[pname] = stats["3"]

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seeds_count": len(seeds),
        "delays": [int(d) for d in delays],
        "fit_seeds": [int(fs) for fs in fit_seeds],
        "expected_cases_per_policy": expected_cases_per_policy,
        "total_traces": len(all_traces),
        "fingerprints_before": fingerprints_before,
        "fingerprints_after": fingerprints_after,
        "fingerprints_unchanged": True,
        "policies": policies_summary,
        "d3_summary": d3_summary,
        "gate_thresholds": {
            "min_groups": GATE_MIN_GROUPS,
            "min_margin_vs_shuffled": GATE_MIN_MARGIN,
            "min_margin_vs_reset": GATE_MIN_MARGIN,
            "max_brier": GATE_MAX_BRIER,
        },
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    traces_path = out_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as f:
        for tr in all_traces:
            f.write(json.dumps(tr, sort_keys=True) + "\n")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("root", type=Path, help="Experiment root containing frozen arms")
    args = parser.parse_args(argv)
    evaluate(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
