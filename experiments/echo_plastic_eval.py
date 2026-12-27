"""J364-plastic-eval: Closed-loop evaluator for plastic echo circuit fits.

Evaluates trained ``connected`` and ``disconnected`` fits (J363 ``load_frozen``),
their matched untrained initializations (J362 ``initial`` / ``assemble``),
the authored J360 circuit (``build(disconnected=False)``), and observation-only
baselines (``script``, ``fixed``) by reusing J361 (``experiments.echo_circuit_eval``)
for frames, closed-loop rollout, script baselines, trace replay validation,
shared-prefix checks, and scoring.

Imports ``experiments.echo_plastic``, ``experiments.echo_plastic_fit``,
``experiments.echo_circuit``, ``experiments.echo_world``, and
``experiments.branch_env`` lazily so this module can be imported and unit-tested
with mocks independently of sibling lanes.

Outputs (written exclusively to ``OUT/``):
- ``meta.json``: config, seeds, fit seeds, delays, fingerprints before/after.
- ``traces.jsonl``: one JSON object per ``(policy, seed, d, order, goal, stress)``
  matching the J361 trace schema.
- ``summary.json``: coverage, shared-prefix check, per-policy telemetry
  (normal and stress separated), per-fit joint gains, and gate result.

CLI:
    python -m experiments.echo_plastic_eval ROOT OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import echo_circuit_eval as j361
from jepa_play import read_action

EXPERIMENT_ID: str = "J364-plastic-eval"
FRESH_SEEDS: Tuple[int, ...] = tuple(range(362000, 362128))  # 128 seeds
FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
ARMS: Tuple[str, str] = ("connected", "disconnected")

DELAYS: Tuple[int, ...] = j361.DELAYS
STRESS_DELAY: int = j361.STRESS_DELAY
ORDERS: Tuple[int, ...] = j361.ORDERS
GOALS: Tuple[int, ...] = j361.GOALS
TRACE_KEYS: Tuple[str, ...] = j361.TRACE_KEYS

GATE_MIN_GROUPS: int = j361.GATE_MIN_GROUPS  # 116
GATE_MIN_GAIN: int = j361.GATE_MIN_GAIN_VS_DISCONNECTED  # 26


def _load_echo_plastic_initial() -> Callable[[int], np.ndarray]:
    from experiments import echo_plastic

    return echo_plastic.initial


def _load_echo_plastic_assemble() -> Callable[..., Mapping[str, jax.Array]]:
    from experiments import echo_plastic

    return echo_plastic.assemble


def _load_echo_plastic_fit_load_frozen() -> Callable[[Path | str], Mapping[Tuple[str, int], Mapping[str, jax.Array]]]:
    from experiments import echo_plastic_fit

    return echo_plastic_fit.load_frozen


def _policy_name(arm: str, fit_seed: int, *, initial: bool = False) -> str:
    prefix = "initial-" if initial else ""
    return f"{prefix}{arm}-{int(fit_seed)}"


def evaluate(
    root: Path | str,
    out: Path | str,
    seeds: Sequence[int] = FRESH_SEEDS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    *,
    load_frozen: Optional[Callable[[Path | str], Mapping[Tuple[str, int], Mapping[str, jax.Array]]]] = None,
    initial_fn: Optional[Callable[[int], np.ndarray]] = None,
    assemble_fn: Optional[Callable[..., Mapping[str, jax.Array]]] = None,
    build: Optional[Callable[..., Mapping[str, jax.Array]]] = None,
    echo_world: Any = None,
    branch_env: Any = None,
) -> Dict[str, Any]:
    """Run closed-loop J364 evaluation and write ``meta.json``, ``traces.jsonl``, ``summary.json``."""
    seed_list = [int(s) for s in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be nonempty and unique")

    fit_seed_list = [int(fs) for fs in fit_seeds]
    if not fit_seed_list or len(set(fit_seed_list)) != len(fit_seed_list):
        raise ValueError("fit_seeds must be nonempty and unique")

    out_dir = Path(out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    root_path = Path(root)
    load_frozen_fn = load_frozen if load_frozen is not None else _load_echo_plastic_fit_load_frozen()
    init_fn = initial_fn if initial_fn is not None else _load_echo_plastic_initial()
    asm_fn = assemble_fn if assemble_fn is not None else _load_echo_plastic_assemble()
    build_fn = build if build is not None else j361._load_echo_circuit_build()
    ew = echo_world if echo_world is not None else j361._load_echo_world()
    be = branch_env if branch_env is not None else j361._load_branch_env()

    frozen = load_frozen_fn(root_path)
    if not isinstance(frozen, Mapping):
        raise ValueError("load_frozen(root) must return a mapping of (arm, seed) -> params")

    neural_policies: List[Tuple[str, Mapping[str, jax.Array]]] = []
    for fs in fit_seed_list:
        for arm in ARMS:
            key = (arm, fs)
            if key not in frozen:
                raise KeyError(f"Missing frozen parameters for {key!r} in {root_path}")
            params = frozen[key]
            read_action.validate_params(params)
            neural_policies.append((_policy_name(arm, fs, initial=False), params))

    for fs in fit_seed_list:
        theta0 = init_fn(fs)
        for arm in ARMS:
            is_disc = arm == "disconnected"
            params0 = asm_fn(theta0, disconnected=is_disc)
            read_action.validate_params(params0)
            neural_policies.append((_policy_name(arm, fs, initial=True), params0))

    authored_params = build_fn(disconnected=False)
    read_action.validate_params(authored_params)
    neural_policies.append(("authored", authored_params))

    fingerprints_before = {
        name: read_action.param_fingerprint(params) for name, params in neural_policies
    }

    cases: List[Tuple[int, int, int, int, bool, np.ndarray]] = []
    for s in seed_list:
        for d in DELAYS:
            for o in ORDERS:
                for g in GOALS:
                    cases.append(
                        (
                            s,
                            d,
                            o,
                            g,
                            False,
                            j361._build_frames(s, d, o, g, stress=False, echo_world=ew, branch_env=be),
                        )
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
                        j361._build_frames(s, STRESS_DELAY, o, g, stress=True, echo_world=ew, branch_env=be),
                    )
                )

    expected_cases_per_policy = len(cases)
    expected_policy_names: List[str] = [name for name, _ in neural_policies] + ["script", "fixed"]
    all_traces: List[Dict[str, Any]] = []
    policies_summary: Dict[str, Dict[str, Any]] = {}

    for name, params in neural_policies:
        traces = j361._run_neural_closed_loop(name, params, cases)
        all_traces.extend(traces)
        policies_summary[name] = j361._summarize_policy(traces, DELAYS, is_neural=True)

    for name, mode in (("script", "echo"), ("fixed", "fixed")):
        traces = j361._run_script_closed_loop(name, cases, mode=mode)
        all_traces.extend(traces)
        policies_summary[name] = j361._summarize_policy(traces, DELAYS, is_neural=False)

    fingerprints_after = {
        name: read_action.param_fingerprint(params) for name, params in neural_policies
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
    for pname in expected_policy_names:
        if counts_by_policy.get(pname, 0) != expected_cases_per_policy:
            raise RuntimeError(
                f"Coverage mismatch for {pname}: "
                f"{counts_by_policy.get(pname, 0)} != {expected_cases_per_policy}"
            )

    prefix_check = j361._check_shared_prefix_actions(all_traces)

    n_seeds = len(seed_list)
    gate_failures: List[str] = []
    fit_gates: Dict[str, Dict[str, Any]] = {}

    for fs in fit_seed_list:
        c_name = _policy_name("connected", fs, initial=False)
        d_name = _policy_name("disconnected", fs, initial=False)
        ic_name = _policy_name("connected", fs, initial=True)
        id_name = _policy_name("disconnected", fs, initial=True)

        c_sum = policies_summary[c_name]
        d_sum = policies_summary[d_name]
        ic_sum = policies_summary[ic_name]
        id_sum = policies_summary[id_name]

        gain_vs_disc = c_sum["joint_groups"] - d_sum["joint_groups"]
        gain_vs_init_conn = c_sum["joint_groups"] - ic_sum["joint_groups"]

        failures: List[str] = []
        for d in DELAYS:
            dk = str(d)
            cg = c_sum["by_delay"][dk]["passed_groups"]
            if cg < GATE_MIN_GROUPS:
                failures.append(f"{c_name} d={d}: passed_groups {cg} < {GATE_MIN_GROUPS}")
        if c_sum["joint_groups"] < GATE_MIN_GROUPS:
            failures.append(f"{c_name}: joint_groups {c_sum['joint_groups']} < {GATE_MIN_GROUPS}")
        if gain_vs_disc < GATE_MIN_GAIN:
            failures.append(
                f"{c_name} vs {d_name}: joint gain {gain_vs_disc} < {GATE_MIN_GAIN}"
            )
        if gain_vs_init_conn < GATE_MIN_GAIN:
            failures.append(
                f"{c_name} vs {ic_name}: joint gain {gain_vs_init_conn} < {GATE_MIN_GAIN}"
            )

        fit_gates[str(fs)] = {
            "connected_joint_groups": c_sum["joint_groups"],
            "disconnected_joint_groups": d_sum["joint_groups"],
            "initial_connected_joint_groups": ic_sum["joint_groups"],
            "initial_disconnected_joint_groups": id_sum["joint_groups"],
            "gain_vs_disconnected": gain_vs_disc,
            "gain_vs_initial_connected": gain_vs_init_conn,
            "passed": len(failures) == 0,
            "failures": failures,
        }
        gate_failures.extend(failures)

    auth_joint = policies_summary["authored"]["joint_groups"]
    if auth_joint < GATE_MIN_GROUPS:
        gate_failures.append(f"authored: joint_groups {auth_joint} < {GATE_MIN_GROUPS}")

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
        "root_dir": str(root_path),
        "out_dir": str(out_dir),
        "seeds_count": n_seeds,
        "fit_seeds": fit_seed_list,
        "policy_names": expected_policy_names,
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
        "fit_seeds": fit_seed_list,
        "policy_names": expected_policy_names,
        "delays": [int(d) for d in DELAYS],
        "stress_delay": STRESS_DELAY,
        "expected_cases_per_policy": expected_cases_per_policy,
        "total_traces": len(all_traces),
        "fingerprints_unchanged": True,
        "shared_prefix_check": prefix_check,
        "policies": policies_summary,
        "fit_gates": fit_gates,
        "gate_thresholds": {
            "min_groups_per_delay": GATE_MIN_GROUPS,
            "min_joint_groups": GATE_MIN_GROUPS,
            "min_gain_vs_disconnected": GATE_MIN_GAIN,
            "min_gain_vs_initial_connected": GATE_MIN_GAIN,
            "authored_min_joint_groups": GATE_MIN_GROUPS,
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
    parser.add_argument("root", type=Path, help="Input directory containing frozen J363 fits")
    parser.add_argument("out", type=Path, help="Exclusive output directory for evaluation artifacts")
    args = parser.parse_args(argv)
    evaluate(args.root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
