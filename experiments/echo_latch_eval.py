"""J367-latch-eval: Closed-loop evaluator for latch echo circuit fits.

Reuses J364 (``experiments.echo_plastic_eval.evaluate``) via injected
``load_frozen``, ``initial_fn``, and ``assemble_fn`` hooks with explicit fresh
seeds (``365000..365127``), writing J364 outputs into a temporary directory
before re-labeling metadata for J367, separating the absolute and relative
gates, removing stale J364 gate fields, and writing exclusively to ``OUT/``.

Imports ``experiments.echo_latch`` and ``experiments.echo_latch_fit`` lazily
so this module can be imported and unit-tested with mocks independently of
sibling lanes.

Outputs (written exclusively to ``OUT/``):
- ``meta.json``: J367 config, disconnection meaning, seeds, fit seeds, delays,
  policy names, and parameter fingerprints before/after.
- ``traces.jsonl``: one JSON object per ``(policy, seed, d, order, goal, stress)``
  matching the J361 trace schema.
- ``summary.json``: coverage, shared-prefix check, per-policy telemetry
  (normal and stress separated), per-fit metrics, and distinct
  ``absolute_gate`` and ``relative_gate`` results.

CLI:
    python -m experiments.echo_latch_eval ROOT OUT
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import echo_circuit_eval as j361
from experiments import echo_plastic_eval as j364

EXPERIMENT_ID: str = "J367-latch-eval"
FRESH_SEEDS: Tuple[int, ...] = tuple(range(365000, 365128))  # 128 seeds
FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
ARMS: Tuple[str, str] = ("connected", "disconnected")

DELAYS: Tuple[int, ...] = j361.DELAYS
STRESS_DELAY: int = j361.STRESS_DELAY
ORDERS: Tuple[int, ...] = j361.ORDERS
GOALS: Tuple[int, ...] = j361.GOALS
TRACE_KEYS: Tuple[str, ...] = j361.TRACE_KEYS

GATE_MIN_GROUPS: int = j361.GATE_MIN_GROUPS  # 116
GATE_MIN_GAIN: int = j361.GATE_MIN_GAIN_VS_DISCONNECTED  # 26

DISCONNECTION_MEANING: str = (
    "disconnected=True zeros only w1[30, 78+14] so the side update gate "
    "cannot see the started flag; temporal rows are unchanged and the "
    "started flag still feeds the readout in both arms."
)

STALE_SUMMARY_KEYS: Tuple[str, ...] = (
    "fit_gates",
    "gate_thresholds",
    "gate_passed",
    "gate_failures",
)


def _load_echo_latch_initial() -> Callable[[int], np.ndarray]:
    from experiments import echo_latch

    return echo_latch.initial


def _load_echo_latch_assemble() -> Callable[..., Mapping[str, jax.Array]]:
    from experiments import echo_latch

    return echo_latch.assemble


def _load_echo_latch_fit_load_frozen() -> Callable[[Path | str], Mapping[Tuple[str, int], Mapping[str, jax.Array]]]:
    from experiments import echo_latch_fit

    return echo_latch_fit.load_frozen


def _policy_name(arm: str, fit_seed: int, *, initial: bool = False) -> str:
    prefix = "initial-" if initial else ""
    return f"{prefix}{arm}-{int(fit_seed)}"


def _compute_gates(
    policies_summary: Mapping[str, Mapping[str, Any]],
    fit_seed_list: Sequence[int],
    n_seeds: int,
    prefix_check: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Compute distinct absolute and relative gates plus per-fit metrics."""
    fit_results: Dict[str, Dict[str, Any]] = {}
    abs_failures: List[str] = []
    rel_failures: List[str] = []

    for fs in fit_seed_list:
        c_name = _policy_name("connected", fs, initial=False)
        d_name = _policy_name("disconnected", fs, initial=False)
        ic_name = _policy_name("connected", fs, initial=True)
        id_name = _policy_name("disconnected", fs, initial=True)

        c_sum = policies_summary[c_name]
        d_sum = policies_summary[d_name]
        ic_sum = policies_summary[ic_name]
        id_sum = policies_summary[id_name]

        gain_vs_init_conn = c_sum["joint_groups"] - ic_sum["joint_groups"]
        gain_vs_disc = c_sum["joint_groups"] - d_sum["joint_groups"]

        fit_abs_failures: List[str] = []
        for d in DELAYS:
            dk = str(d)
            cg = c_sum["by_delay"][dk]["passed_groups"]
            if cg < GATE_MIN_GROUPS:
                fit_abs_failures.append(f"{c_name} d={d}: passed_groups {cg} < {GATE_MIN_GROUPS}")
        if c_sum["joint_groups"] < GATE_MIN_GROUPS:
            fit_abs_failures.append(
                f"{c_name}: joint_groups {c_sum['joint_groups']} < {GATE_MIN_GROUPS}"
            )
        if gain_vs_init_conn < GATE_MIN_GAIN:
            fit_abs_failures.append(
                f"{c_name} vs {ic_name}: joint gain {gain_vs_init_conn} < {GATE_MIN_GAIN}"
            )

        fit_rel_failures: List[str] = []
        if gain_vs_disc < GATE_MIN_GAIN:
            fit_rel_failures.append(
                f"{c_name} vs {d_name}: joint gain {gain_vs_disc} < {GATE_MIN_GAIN}"
            )

        fit_results[str(fs)] = {
            "connected_joint_groups": c_sum["joint_groups"],
            "disconnected_joint_groups": d_sum["joint_groups"],
            "initial_connected_joint_groups": ic_sum["joint_groups"],
            "initial_disconnected_joint_groups": id_sum["joint_groups"],
            "gain_vs_initial_connected": gain_vs_init_conn,
            "gain_vs_disconnected": gain_vs_disc,
            "absolute_passed": len(fit_abs_failures) == 0,
            "absolute_failures": fit_abs_failures,
            "relative_passed": len(fit_rel_failures) == 0,
            "relative_failures": fit_rel_failures,
        }
        abs_failures.extend(fit_abs_failures)
        rel_failures.extend(fit_rel_failures)

    # Shared control checks belong to the absolute gate.
    auth_joint = policies_summary["authored"]["joint_groups"]
    if auth_joint < GATE_MIN_GROUPS:
        abs_failures.append(f"authored: joint_groups {auth_joint} < {GATE_MIN_GROUPS}")

    script_joint = policies_summary["script"]["joint_groups"]
    if script_joint != n_seeds:
        abs_failures.append(f"script: expected {n_seeds} joint_groups, got {script_joint}")

    script_stress = policies_summary["script"]["stress"]["passed_groups"]
    if script_stress != n_seeds:
        abs_failures.append(
            f"script stress: expected {n_seeds} passed_groups, got {script_stress}"
        )

    fixed_joint = policies_summary["fixed"]["joint_groups"]
    if fixed_joint != 0:
        abs_failures.append(f"fixed: expected 0 joint_groups, got {fixed_joint}")

    if not prefix_check["passed"]:
        abs_failures.append(f"shared_prefix violations: {prefix_check['violations']}")

    absolute_gate: Dict[str, Any] = {
        "passed": len(abs_failures) == 0,
        "failures": abs_failures,
        "thresholds": {
            "min_groups_per_delay": GATE_MIN_GROUPS,
            "min_joint_groups": GATE_MIN_GROUPS,
            "min_gain_vs_initial_connected": GATE_MIN_GAIN,
            "authored_min_joint_groups": GATE_MIN_GROUPS,
            "script_requires_perfect_normal_and_stress": True,
            "fixed_max_joint_groups": 0,
        },
    }
    relative_gate: Dict[str, Any] = {
        "passed": len(rel_failures) == 0,
        "failures": rel_failures,
        "thresholds": {
            "min_gain_vs_disconnected": GATE_MIN_GAIN,
        },
    }
    return absolute_gate, relative_gate, fit_results


def _audit_records(path, policies, seeds):
    """Check the complete case set and split terminal errors by action."""
    conditions = [(d, False) for d in DELAYS] + [(STRESS_DELAY, True)]
    missing = {(p, k, d, b, o, g) for p in policies for k in seeds
               for d, b in conditions for o in ORDERS for g in GOALS}
    counts = {p: {("stress" if b else str(d)): dict(advance=0, wrong_side=0, other=0)
                  for d, b in conditions} for p in policies}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            j361._validate_trace_replay(row)
            key = tuple(row[x] for x in ("policy", "seed", "d", "stress", "order", "goal"))
            if key not in missing:
                raise ValueError(f"Unexpected or duplicate trace {key}")
            missing.remove(key)
            if len(row["actions"]) == row["d"] + 2 and not row["packets"][-1]:
                a = row["actions"][-1]
                category = "advance" if a == 0 else "wrong_side" if a in (1, 2) else "other"
                bucket = "stress" if row["stress"] else str(row["d"])
                counts[row["policy"]][bucket][category] += 1
    if missing:
        raise ValueError(f"Missing {len(missing)} traces")
    return counts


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
    """Run closed-loop J367 evaluation and write ``meta.json``, ``traces.jsonl``, ``summary.json``."""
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
    load_frozen_fn = load_frozen if load_frozen is not None else _load_echo_latch_fit_load_frozen()
    init_fn = initial_fn if initial_fn is not None else _load_echo_latch_initial()
    asm_fn = assemble_fn if assemble_fn is not None else _load_echo_latch_assemble()

    with tempfile.TemporaryDirectory(prefix="j367_latch_eval_") as tmp:
        tmp_out = Path(tmp) / "j364_out"
        j364.evaluate(
            root_path,
            tmp_out,
            seeds=seed_list,
            fit_seeds=fit_seed_list,
            load_frozen=load_frozen_fn,
            initial_fn=init_fn,
            assemble_fn=asm_fn,
            build=build,
            echo_world=echo_world,
            branch_env=branch_env,
        )

        raw_meta = json.loads((tmp_out / "meta.json").read_text(encoding="utf-8"))
        raw_summary = json.loads((tmp_out / "summary.json").read_text(encoding="utf-8"))

        # Re-label metadata for J367 protocol.
        meta: Dict[str, Any] = dict(raw_meta)
        meta["experiment_id"] = EXPERIMENT_ID
        meta["out_dir"] = str(out_dir)
        meta["disconnection_meaning"] = DISCONNECTION_MEANING
        meta["trainable_slots"] = 293
        meta["seeds"] = seed_list

        # Remove stale J364 gate fields and replace with distinct absolute/relative gates.
        summary: Dict[str, Any] = {
            k: v for k, v in raw_summary.items() if k not in STALE_SUMMARY_KEYS
        }
        summary["experiment_id"] = EXPERIMENT_ID
        summary["disconnection_meaning"] = DISCONNECTION_MEANING

        absolute_gate, relative_gate, fit_results = _compute_gates(
            summary["policies"],
            fit_seed_list,
            len(seed_list),
            summary["shared_prefix_check"],
        )
        summary["terminal_errors"] = _audit_records(
            tmp_out / "traces.jsonl", summary["policy_names"], seed_list
        )
        summary["fit_results"] = fit_results
        summary["absolute_gate"] = absolute_gate
        summary["relative_gate"] = relative_gate

        out_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(tmp_out / "traces.jsonl", out_dir / "traces.jsonl")
        (out_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("root", type=Path, help="Input directory containing frozen J366 fits")
    parser.add_argument("out", type=Path, help="Exclusive output directory for evaluation artifacts")
    args = parser.parse_args(argv)
    evaluate(args.root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
