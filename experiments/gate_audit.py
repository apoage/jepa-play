"""J320-gate-audit: Supplied-prefix acquisition gate for J319 gate-prior arms.

Evaluates frozen J319 policies (``arm -> fit_seed -> params``) on training seeds
(313000..313031) with delays ``(1, 2)`` full product, both goals, both preview
orders, and modes ``("flip", "keep")`` under teacher-prefix replay through fork
landmark ``e0`` only. No closed-loop or fresh worlds are run here.

Decision rule (integer boundaries, no selection, no multiple comparisons):
- Each ``closed`` fit must solve ``>= 231/256`` complete quartets
  (equivalently ``correct * 10 >= 9 * total``).
- Pooled ``closed`` total must exceed EACH control arm (``aligned``, ``neutral``,
  ``open``) by ``>= 77/768`` net quartets (equivalently
  ``(closed - control) * 10 >= total_pooled``).

CLI (exclusive output directory):
    python -m experiments.gate_audit --data-dir .data/j319/first --output .data/j319/audit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from experiments import fork_audit as j317
from experiments import gate_prior
from experiments import revision_eval as j315
from experiments import revision_world as j313
from jepa_play import read_action

EXPERIMENT_ID: str = "J320-gate-audit"
TRAIN_SEEDS: Tuple[int, ...] = j317.TRAIN_SEEDS
DELAYS: Tuple[int, ...] = j317.DELAYS
GOALS: Tuple[int, ...] = j317.GOALS
ORDERS: Tuple[int, ...] = j317.ORDERS
AUDIT_MODES: Tuple[str, ...] = j317.AUDIT_MODES
ARMS: Tuple[str, ...] = gate_prior.ARMS
CONTROLS: Tuple[str, ...] = ("aligned", "neutral", "open")
TARGET_ARM: str = "closed"


def _margin_top_two(logits: Any) -> float:
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Expected at least 2 logits, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite logits encountered during audit")
    top2 = np.partition(arr, -2)[-2:]
    return float(top2[1] - top2[0])


def _validate_fits_mapping(
    fits_by_arm: Mapping[str, Mapping[int, Mapping[str, Any]]],
    *,
    required_arms: Sequence[str] = ARMS,
) -> Dict[str, List[int]]:
    if not fits_by_arm:
        raise ValueError("fits_by_arm must be non-empty")
    arm_keys = tuple(fits_by_arm.keys())
    if set(arm_keys) != set(required_arms):
        raise ValueError(
            f"Expected exact arms {list(required_arms)}, got {sorted(arm_keys)}"
        )

    seeds_by_arm: Dict[str, List[int]] = {}
    ref_seeds: Optional[List[int]] = None
    for arm in required_arms:
        arm_fits = fits_by_arm[arm]
        if not arm_fits:
            raise ValueError(f"Arm {arm!r} has no fits")
        seeds = sorted(int(k) for k in arm_fits.keys())
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Arm {arm!r} has duplicate fit seeds")
        if ref_seeds is None:
            ref_seeds = seeds
        elif seeds != ref_seeds:
            raise ValueError(
                f"Unequal fit coverage: arm {arm!r} has {seeds}, expected {ref_seeds}"
            )
        seeds_by_arm[arm] = seeds
    return seeds_by_arm


def _evaluate_gate(
    per_arm: Mapping[str, Mapping[str, Any]],
    total_quartets_per_fit: int,
    num_fits: int,
    *,
    target_arm: str = TARGET_ARM,
    controls: Sequence[str] = CONTROLS,
) -> Dict[str, Any]:
    if total_quartets_per_fit <= 0 or num_fits <= 0:
        raise ValueError("total_quartets_per_fit and num_fits must be positive")
    total_pooled = total_quartets_per_fit * num_fits
    min_per_fit = (9 * total_quartets_per_fit + 9) // 10
    min_net_gain = (total_pooled + 9) // 10

    failures: List[str] = []
    closed_fits = per_arm[target_arm]["fits"]
    per_fit_pass: Dict[str, bool] = {}
    for fit_key, stats in sorted(closed_fits.items()):
        q = int(stats["correct_quartets"])
        ok = q * 10 >= 9 * total_quartets_per_fit
        per_fit_pass[fit_key] = ok
        if not ok:
            failures.append(
                f"{target_arm}:{fit_key} quartets {q}/{total_quartets_per_fit} < {min_per_fit}"
            )

    closed_pooled = int(per_arm[target_arm]["total_correct_quartets"])
    net_vs_controls: Dict[str, int] = {}
    control_pass: Dict[str, bool] = {}
    for ctrl in controls:
        ctrl_pooled = int(per_arm[ctrl]["total_correct_quartets"])
        net = closed_pooled - ctrl_pooled
        ok = net * 10 >= total_pooled
        net_vs_controls[ctrl] = net
        control_pass[ctrl] = ok
        if not ok:
            failures.append(
                f"net {target_arm} - {ctrl} = {net}/{total_pooled} < {min_net_gain}"
            )

    passed = len(failures) == 0
    return {
        "passed": passed,
        "target_arm": target_arm,
        "controls": list(controls),
        "total_quartets_per_fit": total_quartets_per_fit,
        "total_pooled_quartets": total_pooled,
        "min_per_fit_quartets": min_per_fit,
        "min_net_gain_quartets": min_net_gain,
        "per_fit_pass": per_fit_pass,
        "closed_pooled_quartets": closed_pooled,
        "net_vs_controls": net_vs_controls,
        "control_pass": control_pass,
        "failures": failures,
    }


def _check_traces_integrity(
    traces_path: Path,
    expected_count: int,
) -> None:
    seen: set[Tuple[str, int, int, int, int, int, int, str]] = set()
    count = 0
    with traces_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (
                str(row["arm"]),
                int(row["fit"]),
                int(row["seed"]),
                int(row["d1"]),
                int(row["d2"]),
                int(row["goal"]),
                int(row["order"]),
                str(row["mode"]),
            )
            if key in seen:
                raise RuntimeError(f"Duplicate trace key detected: {key}")
            seen.add(key)
            count += 1
    if count != expected_count:
        raise RuntimeError(f"Trace count mismatch: got {count}, expected {expected_count}")


def run_audit(
    fits_by_arm: Mapping[str, Mapping[int, Mapping[str, Any]]],
    output_dir: Path | str,
    *,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    make_world_fn: Optional[Callable[..., Any]] = None,
    jitted_step_fn: Optional[Callable[..., Any]] = None,
    required_arms: Sequence[str] = ARMS,
    controls: Sequence[str] = CONTROLS,
) -> Dict[str, Any]:
    """Run J320 supplied-prefix gate audit and write ``traces.jsonl`` and ``summary.json``."""
    if not train_seeds:
        raise ValueError("train_seeds must be non-empty")
    if len(set(train_seeds)) != len(train_seeds):
        raise ValueError("train_seeds must be unique")

    seeds_by_arm = _validate_fits_mapping(fits_by_arm, required_arms=required_arms)
    fit_seeds = seeds_by_arm[required_arms[0]]

    out_dir = Path(output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be exclusive/empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    wm_fn = j313.make_world if make_world_fn is None else make_world_fn
    step_fn = j315._make_jitted_step() if jitted_step_fn is None else jitted_step_fn

    fp_before: Dict[str, Dict[str, str]] = {
        arm: {
            str(fs): read_action.param_fingerprint(fits_by_arm[arm][fs])
            for fs in fit_seeds
        }
        for arm in required_arms
    }

    # Precompute teacher prefixes once per quartet across all arms and fits.
    quartet_keys: List[Tuple[int, int, int, int]] = [
        (int(seed), int(d1), int(d2), int(goal))
        for seed in train_seeds
        for d1 in DELAYS
        for d2 in DELAYS
        for goal in GOALS
    ]
    total_quartets_per_fit = len(quartet_keys)
    total_choices_per_fit = total_quartets_per_fit * len(ORDERS) * len(AUDIT_MODES)

    prefixes: Dict[Tuple[int, int, int, int], Dict[Tuple[int, str], List[np.ndarray]]] = {}
    invariance_checked = 0
    for seed, d1, d2, goal in quartet_keys:
        prefix_by_case: Dict[Tuple[int, str], List[np.ndarray]] = {}
        for order in ORDERS:
            for mode in AUDIT_MODES:
                world = wm_fn(seed, d1, d2, order, goal, mode)
                demo = j313.demo_actions(d1, d2, order, goal, mode)
                prefix_by_case[(order, mode)] = j317._replay_teacher_prefix(world, demo)
        j317._verify_paired_prefix_invariance(prefix_by_case)
        invariance_checked += 1
        prefixes[(seed, d1, d2, goal)] = prefix_by_case

    traces_path = out_dir / "traces.jsonl"
    per_arm: Dict[str, Dict[str, Any]] = {}
    seen_keys: set[Tuple[str, int, int, int, int, int, int, str]] = set()

    with traces_path.open("w", encoding="utf-8") as fh:
        for arm in required_arms:
            arm_fits_out: Dict[str, Dict[str, Any]] = {}
            arm_total_quartets = 0
            arm_total_choices = 0

            for fs in fit_seeds:
                params = fits_by_arm[arm][fs]
                fit_key = f"fit_{fs}"
                fit_correct_quartets = 0
                fit_correct_choices = 0

                for seed, d1, d2, goal in quartet_keys:
                    prefix_by_case = prefixes[(seed, d1, d2, goal)]
                    quartet_ok = True

                    for order in ORDERS:
                        for mode in AUDIT_MODES:
                            tkey = (arm, fs, seed, d1, d2, goal, order, mode)
                            if tkey in seen_keys:
                                raise RuntimeError(f"Duplicate trace key: {tkey}")
                            seen_keys.add(tkey)

                            prefix_obs = prefix_by_case[(order, mode)]
                            state = jnp.asarray(params["h0"], dtype=jnp.float32)
                            last_logits = None
                            choice = 0
                            for obs in prefix_obs:
                                out = step_fn(
                                    params,
                                    jnp.asarray(obs, dtype=jnp.float32),
                                    state,
                                )
                                state = out.state
                                last_logits = out.logits
                                choice = int(jnp.argmax(last_logits))

                            margin = _margin_top_two(last_logits)
                            expected = j317._expected_fork_action(order, goal, mode)
                            correct = bool(choice == expected)
                            if correct:
                                fit_correct_choices += 1
                            else:
                                quartet_ok = False

                            fh.write(
                                json.dumps(
                                    {
                                        "arm": arm,
                                        "fit": fs,
                                        "seed": seed,
                                        "d1": d1,
                                        "d2": d2,
                                        "goal": goal,
                                        "order": order,
                                        "mode": mode,
                                        "choice": choice,
                                        "correct": correct,
                                        "margin": margin,
                                    }
                                )
                                + "\n"
                            )

                    if quartet_ok:
                        fit_correct_quartets += 1

                arm_total_quartets += fit_correct_quartets
                arm_total_choices += fit_correct_choices
                arm_fits_out[fit_key] = {
                    "fit_seed": fs,
                    "correct_quartets": fit_correct_quartets,
                    "total_quartets": total_quartets_per_fit,
                    "correct_choices": fit_correct_choices,
                    "total_choices": total_choices_per_fit,
                }

            per_arm[arm] = {
                "fits": arm_fits_out,
                "total_correct_quartets": arm_total_quartets,
                "total_quartets": total_quartets_per_fit * len(fit_seeds),
                "total_correct_choices": arm_total_choices,
                "total_choices": total_choices_per_fit * len(fit_seeds),
            }

    fp_after: Dict[str, Dict[str, str]] = {
        arm: {
            str(fs): read_action.param_fingerprint(fits_by_arm[arm][fs])
            for fs in fit_seeds
        }
        for arm in required_arms
    }
    fingerprints_unchanged = fp_before == fp_after
    if not fingerprints_unchanged:
        raise RuntimeError("Frozen weights mutated during audit")

    expected_traces = len(required_arms) * len(fit_seeds) * total_choices_per_fit
    _check_traces_integrity(traces_path, expected_traces)

    gate = _evaluate_gate(
        per_arm,
        total_quartets_per_fit,
        len(fit_seeds),
        target_arm=TARGET_ARM,
        controls=controls,
    )

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "train_seeds": [int(s) for s in train_seeds],
        "delays": list(DELAYS),
        "orders": list(ORDERS),
        "goals": list(GOALS),
        "modes": list(AUDIT_MODES),
        "arms": list(required_arms),
        "fit_seeds": list(fit_seeds),
        "invariance_quartets_checked": invariance_checked,
        "fingerprints": {
            "before": fp_before,
            "after": fp_after,
            "unchanged": fingerprints_unchanged,
        },
        "per_arm": per_arm,
        "gate": gate,
        "failures": gate["failures"],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--data-dir", type=Path, default=Path(".data/j319/first"))
    parser.add_argument("--output", type=Path, default=Path(".data/j319/audit"))
    args = parser.parse_args(argv)

    from experiments import gate_fit

    fits_by_arm = gate_fit.load_frozen(args.data_dir)
    summary = run_audit(fits_by_arm, args.output)
    return 0 if summary["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
