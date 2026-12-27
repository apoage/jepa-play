"""J371-gate-start-eval: Paired closed-loop evaluator for gate-start initialization.

Reuses J367 (``experiments.echo_latch_eval.evaluate``) twice with identical fresh
seeds (``370000..370127``):
- ``OUT/structured/``: J370 fits with structured gate initialization
  (``theta[291]=-8``, ``theta[292]=4``)
- ``OUT/random/``: J366 baseline fits with original random initialization

Removes stale local gate fields from both subdirectory summaries and writes a
top-level ``OUT/summary.json`` containing the combined ``primary_gate``,
``secondary_gate``, per-fit counts/gains, controls, and stress diagnostics.

Imports ``experiments.gate_start``, ``experiments.echo_latch``, and
``experiments.echo_latch_fit`` lazily so this module can be imported and
unit-tested with mocks independently of sibling lanes.

CLI:
    python -m experiments.gate_start_eval ROOT BASELINE OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import echo_latch_eval as j367

EXPERIMENT_ID: str = "J371-gate-start-eval"
FRESH_SEEDS: Tuple[int, ...] = tuple(range(370000, 370128))  # 128 seeds
FIT_SEEDS: Tuple[int, ...] = j367.FIT_SEEDS
DELAYS: Tuple[int, ...] = j367.DELAYS
STRESS_DELAY: int = j367.STRESS_DELAY

GATE_MIN_GROUPS: int = j367.GATE_MIN_GROUPS  # 116
GATE_MIN_GAIN: int = j367.GATE_MIN_GAIN  # 26

SUBDIR_REMOVED_GATE_KEYS: Tuple[str, ...] = (
    "absolute_gate",
    "relative_gate",
    "fit_results",
)

DISCONNECTION_MEANING: str = j367.DISCONNECTION_MEANING


def _load_gate_start_initial() -> Callable[[int], np.ndarray]:
    from experiments import gate_start

    return gate_start.initial


def _load_gate_start_load_frozen() -> Callable[[Path | str], Mapping[Tuple[str, int], Mapping[str, jax.Array]]]:
    from experiments import gate_start

    return gate_start.load_frozen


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


def _strip_subdir_gates(subdir: Path, role: str) -> Dict[str, Any]:
    """Remove local gate pass/fail fields from a subdirectory summary.json."""
    summary_path = subdir / "summary.json"
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    cleaned: Dict[str, Any] = {
        k: v for k, v in raw.items() if k not in SUBDIR_REMOVED_GATE_KEYS
    }
    cleaned["parent_experiment_id"] = EXPERIMENT_ID
    cleaned["subeval_role"] = role
    cleaned["gate_scope"] = "removed_see_top_level_summary_json"
    summary_path.write_text(
        json.dumps(cleaned, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return cleaned


def _compute_combined_gates(
    structured_summary: Mapping[str, Any],
    random_summary: Mapping[str, Any],
    fit_seed_list: Sequence[int],
    n_seeds: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Compute primary (paired) and secondary (mechanistic) gates plus per-fit metrics."""
    s_pol = structured_summary["policies"]
    r_pol = random_summary["policies"]

    fit_results: Dict[str, Dict[str, Any]] = {}
    primary_failures: List[str] = []
    secondary_failures: List[str] = []

    for fs in fit_seed_list:
        c_name = _policy_name("connected", fs, initial=False)
        d_name = _policy_name("disconnected", fs, initial=False)
        ic_name = _policy_name("connected", fs, initial=True)
        id_name = _policy_name("disconnected", fs, initial=True)

        sc = s_pol[c_name]
        sd = s_pol[d_name]
        sic = s_pol[ic_name]
        sid = s_pol[id_name]

        rc = r_pol[c_name]
        rd = r_pol[d_name]
        ric = r_pol[ic_name]
        rid = r_pol[id_name]

        gain_vs_s_init = sc["joint_groups"] - sic["joint_groups"]
        gain_vs_r_conn = sc["joint_groups"] - rc["joint_groups"]
        gain_vs_s_disc = sc["joint_groups"] - sd["joint_groups"]

        fit_pri_failures: List[str] = []
        for d in DELAYS:
            dk = str(d)
            cg = sc["by_delay"][dk]["passed_groups"]
            if cg < GATE_MIN_GROUPS:
                fit_pri_failures.append(
                    f"structured {c_name} d={d}: passed_groups {cg} < {GATE_MIN_GROUPS}"
                )
        if sc["joint_groups"] < GATE_MIN_GROUPS:
            fit_pri_failures.append(
                f"structured {c_name}: joint_groups {sc['joint_groups']} < {GATE_MIN_GROUPS}"
            )
        if gain_vs_s_init < GATE_MIN_GAIN:
            fit_pri_failures.append(
                f"structured {c_name} vs structured {ic_name}: joint gain {gain_vs_s_init} < {GATE_MIN_GAIN}"
            )
        if gain_vs_r_conn < GATE_MIN_GAIN:
            fit_pri_failures.append(
                f"structured {c_name} vs random {c_name}: joint gain {gain_vs_r_conn} < {GATE_MIN_GAIN}"
            )

        fit_sec_failures: List[str] = []
        if gain_vs_s_disc < GATE_MIN_GAIN:
            fit_sec_failures.append(
                f"structured {c_name} vs structured {d_name}: joint gain {gain_vs_s_disc} < {GATE_MIN_GAIN}"
            )

        fit_results[str(fs)] = {
            "structured_connected_joint_groups": sc["joint_groups"],
            "structured_disconnected_joint_groups": sd["joint_groups"],
            "structured_initial_connected_joint_groups": sic["joint_groups"],
            "structured_initial_disconnected_joint_groups": sid["joint_groups"],
            "random_connected_joint_groups": rc["joint_groups"],
            "random_disconnected_joint_groups": rd["joint_groups"],
            "random_initial_connected_joint_groups": ric["joint_groups"],
            "random_initial_disconnected_joint_groups": rid["joint_groups"],
            "gain_vs_structured_initial_connected": gain_vs_s_init,
            "gain_vs_random_connected": gain_vs_r_conn,
            "gain_vs_structured_disconnected": gain_vs_s_disc,
            "primary_passed": len(fit_pri_failures) == 0,
            "primary_failures": fit_pri_failures,
            "secondary_passed": len(fit_sec_failures) == 0,
            "secondary_failures": fit_sec_failures,
        }
        primary_failures.extend(fit_pri_failures)
        secondary_failures.extend(fit_sec_failures)

    # Shared control checks belong to the primary gate.
    for role, summary in (("structured", structured_summary), ("random", random_summary)):
        pol = summary["policies"]
        auth_joint = pol["authored"]["joint_groups"]
        if auth_joint < GATE_MIN_GROUPS:
            primary_failures.append(
                f"{role} authored: joint_groups {auth_joint} < {GATE_MIN_GROUPS}"
            )
        script_joint = pol["script"]["joint_groups"]
        if script_joint != n_seeds:
            primary_failures.append(
                f"{role} script: expected {n_seeds} joint_groups, got {script_joint}"
            )
        script_stress = pol["script"]["stress"]["passed_groups"]
        if script_stress != n_seeds:
            primary_failures.append(
                f"{role} script stress: expected {n_seeds} passed_groups, got {script_stress}"
            )
        fixed_joint = pol["fixed"]["joint_groups"]
        if fixed_joint != 0:
            primary_failures.append(
                f"{role} fixed: expected 0 joint_groups, got {fixed_joint}"
            )
        prefix_check = summary["shared_prefix_check"]
        if not prefix_check["passed"]:
            primary_failures.append(
                f"{role} shared_prefix violations: {prefix_check['violations']}"
            )

    primary_gate: Dict[str, Any] = {
        "passed": len(primary_failures) == 0,
        "failures": primary_failures,
        "thresholds": {
            "min_groups_per_delay": GATE_MIN_GROUPS,
            "min_joint_groups": GATE_MIN_GROUPS,
            "min_gain_vs_structured_initial_connected": GATE_MIN_GAIN,
            "min_gain_vs_random_connected": GATE_MIN_GAIN,
            "authored_min_joint_groups": GATE_MIN_GROUPS,
            "script_requires_perfect_normal_and_stress": True,
            "fixed_max_joint_groups": 0,
        },
    }
    secondary_gate: Dict[str, Any] = {
        "passed": len(secondary_failures) == 0,
        "failures": secondary_failures,
        "thresholds": {
            "min_gain_vs_structured_disconnected": GATE_MIN_GAIN,
        },
    }
    return primary_gate, secondary_gate, fit_results


def evaluate(
    root: Path | str,
    baseline: Path | str,
    out: Path | str,
    seeds: Sequence[int] = FRESH_SEEDS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    *,
    structured_load_frozen: Optional[
        Callable[[Path | str], Mapping[Tuple[str, int], Mapping[str, jax.Array]]]
    ] = None,
    structured_initial_fn: Optional[Callable[[int], np.ndarray]] = None,
    random_load_frozen: Optional[
        Callable[[Path | str], Mapping[Tuple[str, int], Mapping[str, jax.Array]]]
    ] = None,
    random_initial_fn: Optional[Callable[[int], np.ndarray]] = None,
    assemble_fn: Optional[Callable[..., Mapping[str, jax.Array]]] = None,
    build: Optional[Callable[..., Mapping[str, jax.Array]]] = None,
    echo_world: Any = None,
    branch_env: Any = None,
) -> Dict[str, Any]:
    """Run paired J371 evaluation into ``OUT/structured``, ``OUT/random``, and ``OUT/summary.json``."""
    seed_list = [int(s) for s in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be nonempty and unique")

    fit_seed_list = [int(fs) for fs in fit_seeds]
    if not fit_seed_list or len(set(fit_seed_list)) != len(fit_seed_list):
        raise ValueError("fit_seeds must be nonempty and unique")

    out_dir = Path(out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    s_load = (
        structured_load_frozen
        if structured_load_frozen is not None
        else _load_gate_start_load_frozen()
    )
    s_init = (
        structured_initial_fn
        if structured_initial_fn is not None
        else _load_gate_start_initial()
    )
    r_load = (
        random_load_frozen
        if random_load_frozen is not None
        else _load_echo_latch_fit_load_frozen()
    )
    r_init = (
        random_initial_fn
        if random_initial_fn is not None
        else _load_echo_latch_initial()
    )
    asm_fn = assemble_fn if assemble_fn is not None else _load_echo_latch_assemble()

    structured_dir = out_dir / "structured"
    random_dir = out_dir / "random"
    out_dir.mkdir(parents=True, exist_ok=False)

    j367.evaluate(
        Path(root),
        structured_dir,
        seeds=seed_list,
        fit_seeds=fit_seed_list,
        load_frozen=s_load,
        initial_fn=s_init,
        assemble_fn=asm_fn,
        build=build,
        echo_world=echo_world,
        branch_env=branch_env,
    )
    structured_summary = _strip_subdir_gates(structured_dir, "structured")

    j367.evaluate(
        Path(baseline),
        random_dir,
        seeds=seed_list,
        fit_seeds=fit_seed_list,
        load_frozen=r_load,
        initial_fn=r_init,
        assemble_fn=asm_fn,
        build=build,
        echo_world=echo_world,
        branch_env=branch_env,
    )
    random_summary = _strip_subdir_gates(random_dir, "random")

    primary_gate, secondary_gate, fit_results = _compute_combined_gates(
        structured_summary,
        random_summary,
        fit_seed_list,
        len(seed_list),
    )

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "disconnection_meaning": DISCONNECTION_MEANING,
        "seeds": seed_list,
        "fit_seeds": fit_seed_list,
        "delays": list(DELAYS),
        "stress_delay": STRESS_DELAY,
        "structured_root": str(root),
        "random_baseline": str(baseline),
        "structured_summary_path": str(structured_dir / "summary.json"),
        "random_summary_path": str(random_dir / "summary.json"),
        "fingerprints_unchanged": bool(
            structured_summary.get("fingerprints_unchanged")
            and random_summary.get("fingerprints_unchanged")
        ),
        "controls": {
            "structured": {
                name: structured_summary["policies"][name]["joint_groups"]
                for name in ("authored", "script", "fixed")
            },
            "random": {
                name: random_summary["policies"][name]["joint_groups"]
                for name in ("authored", "script", "fixed")
            },
        },
        "stress_diagnostic": {
            "structured": {
                name: data["stress"]
                for name, data in structured_summary["policies"].items()
            },
            "random": {
                name: data["stress"]
                for name, data in random_summary["policies"].items()
            },
        },
        "fit_results": fit_results,
        "primary_gate": primary_gate,
        "secondary_gate": secondary_gate,
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("root", type=Path, help="Input directory containing frozen J370 fits")
    parser.add_argument("baseline", type=Path, help="Input directory containing frozen J366 baseline fits")
    parser.add_argument("out", type=Path, help="Exclusive output directory for evaluation artifacts")
    args = parser.parse_args(argv)
    evaluate(args.root, args.baseline, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
