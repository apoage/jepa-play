"""J393-stability-eval: Closed-loop evaluator for Gate B recurrent stability fits.

Lazy sibling imports only (no top-level imports of sibling ``experiments.*``
modules) so tests can substitute mocks cleanly:
  - ``experiments.chain_preview.cases(seed, n, *, train: bool)``
  - ``experiments.chain_fit.load_frozen(root: Path, arm: str, seed: int)``
  - ``experiments.chain_stability_fit.load_all(root: Path) -> dict[str, params]``
  - ``experiments.chain_rollout`` (rollout_case, _check_input_invariants, stats helpers, expected_keys, _make_jit_step)
  - ``experiments.chain_errors.find_first_error(rec)``
  - ``experiments.memory_fit.init_memory_params(fit_seed: int)``
  - ``experiments.branch_clock.pack(obs)``
  - ``experiments.rearm_world.pack_next(obs)``
  - ``experiments.branch_env`` (BranchEnv, BranchWorld, constants)

CLI:
  python -m experiments.chain_stability_eval --root NEW_FITS --baseline J385_ROOT --out NEW_DIR
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import read_action

EXPERIMENT_ID: str = "J393-stability-eval"

DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
NEURAL_ARMS: Tuple[str, ...] = ("plain", "weighted", "stable")
SCHEDULES: Tuple[Tuple[int, int], ...] = ((2, 1), (3, 3))

HELD_OUT_SEED: int = 393000
HELD_OUT_N: int = 32
DEV_SEED: int = 1402
DEV_N: int = 2

MIN_COMPLETE_GROUPS_32: int = 29
MIN_GAIN_PP: float = 5.0
MAX_LOSS_21_PP: float = 2.0

CaseKey = Tuple[int, int, int, int, int, int, int]


def _load_chain_preview() -> Any:
    return importlib.import_module("experiments.chain_preview")


def _load_chain_fit() -> Any:
    return importlib.import_module("experiments.chain_fit")


def _load_chain_stability_fit() -> Any:
    return importlib.import_module("experiments.chain_stability_fit")


def _load_chain_rollout() -> Any:
    return importlib.import_module("experiments.chain_rollout")


def _load_chain_errors() -> Any:
    return importlib.import_module("experiments.chain_errors")


def _load_memory_fit() -> Any:
    return importlib.import_module("experiments.memory_fit")


def _load_branch_clock() -> Any:
    return importlib.import_module("experiments.branch_clock")


def _load_rearm_world() -> Any:
    return importlib.import_module("experiments.rearm_world")


def _load_branch_env() -> Any:
    return importlib.import_module("experiments.branch_env")


def _validate_and_fingerprint_models(
    root: Path,
    baseline: Path,
    fit_seeds: Sequence[int],
    *,
    load_frozen_fn: Optional[Callable[[Path, str, int], Dict[str, Any]]] = None,
    load_all_fn: Optional[Callable[[Path], Dict[str, Dict[str, Any]]]] = None,
    init_params_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
    memory_fit_mod: Optional[Any] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], Dict[str, str]]:
    """Load, validate, and verify matched initializations for all 9 neural models."""
    if load_frozen_fn is None:
        load_frozen_fn = _load_chain_fit().load_frozen
    if load_all_fn is None:
        load_all_fn = _load_chain_stability_fit().load_all
    if init_params_fn is None:
        if memory_fit_mod is None:
            memory_fit_mod = _load_memory_fit()
        init_params_fn = memory_fit_mod.init_memory_params

    verify_frozen_fn = (
        getattr(memory_fit_mod, "verify_frozen_rows_byte_equal", None)
        if memory_fit_mod is not None
        else getattr(_load_memory_fit(), "verify_frozen_rows_byte_equal", None)
    )

    loaded_new = load_all_fn(Path(root))
    expected_new_keys = {
        f"{arm}_{int(seed)}" for arm in ("weighted", "stable") for seed in fit_seeds
    }
    if not expected_new_keys.issubset(set(loaded_new.keys())):
        missing = sorted(expected_new_keys - set(loaded_new.keys()))
        raise ValueError(f"Missing stability fit checkpoints: {missing}")

    models: Dict[str, Dict[str, Any]] = {}
    fingerprints: Dict[str, str] = {}
    init_fingerprints: Dict[str, str] = {}

    for fseed in fit_seeds:
        seed_i = int(fseed)
        init_params = init_params_fn(seed_i)
        read_action.validate_params(init_params)
        init_fp = read_action.param_fingerprint(init_params)
        init_fingerprints[str(seed_i)] = init_fp

        plain_params = load_frozen_fn(Path(baseline), "carry", seed_i)
        weighted_params = loaded_new[f"weighted_{seed_i}"]
        stable_params = loaded_new[f"stable_{seed_i}"]

        for arm, params in (
            ("plain", plain_params),
            ("weighted", weighted_params),
            ("stable", stable_params),
        ):
            name = f"{arm}_{seed_i}"
            read_action.validate_params(params)
            if verify_frozen_fn is not None and not verify_frozen_fn(init_params, params):
                raise ValueError(f"Frozen rows mismatch initial params for {name}")
            models[name] = params
            fingerprints[name] = read_action.param_fingerprint(params)

    return models, fingerprints, init_fingerprints


def _score_preregistered_criteria(
    arms_summary: Dict[str, Any],
    delay_errors_by_arm_sched: Dict[str, Dict[str, int]],
    fit_seeds: Sequence[int],
    n: int,
) -> Dict[str, Any]:
    """Evaluate exact preregistered J393 criteria and reliability metrics."""
    min_groups = (
        MIN_COMPLETE_GROUPS_32
        if n == 32
        else int(np.ceil(MIN_COMPLETE_GROUPS_32 / 32 * n))
    )

    script_ok = False
    if "script" in arms_summary:
        script_ok = all(
            v["accuracy"] == 1.0 for v in arms_summary["script"]["by_schedule"].values()
        )

    def _arm_reliability(arm_name: str) -> Dict[str, Any]:
        if arm_name not in arms_summary:
            return {"present": False, "reliable": False}
        a = arms_summary[arm_name]
        zero_errors = (
            a["read_failed"] == 0
            and a["invalid"] == 0
            and a["unsupported_answer"] == 0
            and a["replay_failures"] == 0
        )
        groups_ok = (
            all(v["complete_groups"] >= min_groups for v in a["by_schedule"].values())
            and all(v["complete_groups"] >= min_groups for v in a["unseen_s1m1"].values())
        )
        divergent_ok = (
            a["divergent_eligible"] == n * 8 and a["divergent_ok"] == a["divergent_eligible"]
        )
        return {
            "present": True,
            "zero_errors": zero_errors,
            "groups_ok": groups_ok,
            "min_groups_required": min_groups,
            "divergent_ok": divergent_ok,
            "reliable": bool(zero_errors and groups_ok and divergent_ok),
        }

    per_seed: Dict[str, Any] = {}
    all_stable_pass = True
    all_weighted_pass = True

    for fseed in fit_seeds:
        seed_i = int(fseed)
        p_name = f"plain_{seed_i}"
        w_name = f"weighted_{seed_i}"
        s_name = f"stable_{seed_i}"
        if any(name not in arms_summary for name in (p_name, w_name, s_name)):
            all_stable_pass = False
            all_weighted_pass = False
            per_seed[str(seed_i)] = {"present": False}
            continue

        p = arms_summary[p_name]
        w = arms_summary[w_name]
        s = arms_summary[s_name]

        p_33 = p["by_schedule"].get("3,3", {}).get("accuracy", 0.0) * 100.0
        w_33 = w["by_schedule"].get("3,3", {}).get("accuracy", 0.0) * 100.0
        s_33 = s["by_schedule"].get("3,3", {}).get("accuracy", 0.0) * 100.0

        p_21 = p["by_schedule"].get("2,1", {}).get("accuracy", 0.0) * 100.0
        w_21 = w["by_schedule"].get("2,1", {}).get("accuracy", 0.0) * 100.0
        s_21 = s["by_schedule"].get("2,1", {}).get("accuracy", 0.0) * 100.0

        p_delay_33 = delay_errors_by_arm_sched.get(p_name, {}).get("3,3", 0)
        w_delay_33 = delay_errors_by_arm_sched.get(w_name, {}).get("3,3", 0)
        s_delay_33 = delay_errors_by_arm_sched.get(s_name, {}).get("3,3", 0)

        stable_gain_vs_plain_33 = s_33 - p_33
        stable_gain_vs_weighted_33 = s_33 - w_33
        stable_diff_21_vs_plain = s_21 - p_21
        stable_halves_delay = (s_delay_33 * 2 <= p_delay_33) if p_delay_33 > 0 else False
        stable_unsupported_le_plain = s["by_schedule"]["3,3"]["unsupported_answer"] <= p["by_schedule"]["3,3"]["unsupported_answer"]
        stable_zero_invalid_read = (s["invalid"] == 0 and s["read_failed"] == 0)

        stable_ok = bool(
            stable_gain_vs_plain_33 >= MIN_GAIN_PP
            and stable_gain_vs_weighted_33 >= MIN_GAIN_PP
            and stable_halves_delay
            and stable_unsupported_le_plain
            and stable_zero_invalid_read
            and stable_diff_21_vs_plain >= -MAX_LOSS_21_PP
        )

        weighted_gain_vs_plain_33 = w_33 - p_33
        weighted_diff_21_vs_plain = w_21 - p_21
        weighted_halves_delay = (w_delay_33 * 2 <= p_delay_33) if p_delay_33 > 0 else False
        weighted_unsupported_le_plain = w["by_schedule"]["3,3"]["unsupported_answer"] <= p["by_schedule"]["3,3"]["unsupported_answer"]
        weighted_zero_invalid_read = (w["invalid"] == 0 and w["read_failed"] == 0)

        weighted_ok = bool(
            weighted_gain_vs_plain_33 >= MIN_GAIN_PP
            and weighted_halves_delay
            and weighted_unsupported_le_plain
            and weighted_zero_invalid_read
            and weighted_diff_21_vs_plain >= -MAX_LOSS_21_PP
        )

        if not stable_ok:
            all_stable_pass = False
        if not weighted_ok:
            all_weighted_pass = False

        per_seed[str(seed_i)] = {
            "present": True,
            "stable": {
                "passed": stable_ok,
                "gain_vs_plain_33_pp": stable_gain_vs_plain_33,
                "gain_vs_weighted_33_pp": stable_gain_vs_weighted_33,
                "diff_21_vs_plain_pp": stable_diff_21_vs_plain,
                "delay_first_errors_33": s_delay_33,
                "plain_delay_first_errors_33": p_delay_33,
                "halves_delay_errors_33": stable_halves_delay,
                "unsupported_le_plain": stable_unsupported_le_plain,
                "zero_invalid_read": stable_zero_invalid_read,
                "reliability": _arm_reliability(s_name),
            },
            "weighted": {
                "passed": weighted_ok,
                "gain_vs_plain_33_pp": weighted_gain_vs_plain_33,
                "diff_21_vs_plain_pp": weighted_diff_21_vs_plain,
                "delay_first_errors_33": w_delay_33,
                "plain_delay_first_errors_33": p_delay_33,
                "halves_delay_errors_33": weighted_halves_delay,
                "unsupported_le_plain": weighted_unsupported_le_plain,
                "zero_invalid_read": weighted_zero_invalid_read,
                "reliability": _arm_reliability(w_name),
            },
            "plain": {
                "delay_first_errors_33": p_delay_33,
                "reliability": _arm_reliability(p_name),
            },
        }

    if script_ok and all_stable_pass and len(per_seed) == len(fit_seeds):
        decision = "keep_stability"
    elif script_ok and all_weighted_pass and len(per_seed) == len(fit_seeds):
        decision = "prefer_weighted"
    else:
        decision = "no_adoption"

    return {
        "script_perfect": script_ok,
        "all_stable_pass": bool(all_stable_pass and len(per_seed) == len(fit_seeds)),
        "all_weighted_pass": bool(all_weighted_pass and len(per_seed) == len(fit_seeds)),
        "decision": decision,
        "min_gain_pp": MIN_GAIN_PP,
        "max_loss_21_pp": MAX_LOSS_21_PP,
        "min_complete_groups": min_groups,
        "per_seed": per_seed,
    }


def run_evaluation(
    root: Path,
    baseline: Path,
    out_dir: Path,
    *,
    seed: int = DEV_SEED,
    n: int = DEV_N,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    cases_iter: Optional[Iterable[Tuple[CaseKey, Any, Any]]] = None,
    load_frozen_fn: Optional[Callable[[Path, str, int], Dict[str, Any]]] = None,
    load_all_fn: Optional[Callable[[Path], Dict[str, Dict[str, Any]]]] = None,
    init_params_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
    memory_fit_mod: Optional[Any] = None,
    pack_fn: Optional[Callable[[Any], np.ndarray]] = None,
    pack_next_fn: Optional[Callable[[Any], np.ndarray]] = None,
    branch_env_mod: Optional[Any] = None,
    held_out: bool = False,
) -> Dict[str, Any]:
    """Run closed-loop J393 evaluation and write traces.jsonl.gz, inputs.json.gz, summary.json."""
    out_dir = Path(out_dir)
    if not held_out and (seed, n) != (DEV_SEED, DEV_N):
        raise ValueError("use held_out=True for scoring")
    if held_out and (
        (seed, n, tuple(fit_seeds)) != (HELD_OUT_SEED, HELD_OUT_N, DEFAULT_FIT_SEEDS)
        or any(
            x is not None
            for x in (
                cases_iter,
                load_frozen_fn,
                load_all_fn,
                init_params_fn,
                memory_fit_mod,
                pack_fn,
                pack_next_fn,
                branch_env_mod,
            )
        )
    ):
        raise ValueError("noncanonical held-out evaluation")

    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    cr = _load_chain_rollout()
    ce = _load_chain_errors()

    if branch_env_mod is None:
        branch_env_mod = _load_branch_env()
    if pack_fn is None:
        pack_fn = _load_branch_clock().pack
    if pack_next_fn is None:
        pack_next_fn = _load_rearm_world().pack_next

    # Preload, validate, and verify matched initializations before creating output / holding out.
    models, fingerprints, init_fingerprints = _validate_and_fingerprint_models(
        Path(root),
        Path(baseline),
        fit_seeds,
        load_frozen_fn=load_frozen_fn,
        load_all_fn=load_all_fn,
        init_params_fn=init_params_fn,
        memory_fit_mod=memory_fit_mod,
    )

    out_dir.mkdir(parents=True, exist_ok=False)
    traces_path = out_dir / "traces.jsonl.gz"
    inputs_path = out_dir / "inputs.json.gz"
    summary_path = out_dir / "summary.json"

    policy_specs: List[Dict[str, Any]] = []
    for fseed in fit_seeds:
        seed_i = int(fseed)
        for arm in NEURAL_ARMS:
            name = f"{arm}_{seed_i}"
            params = models[name]
            step_fn = cr._make_jit_step(params)
            h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
            policy_specs.append(
                {
                    "arm": name,
                    "is_neural": True,
                    "jit_step": step_fn,
                    "h0": h0,
                    "reset_before_e2": False,
                    "reset_before_fork": False,
                }
            )

    policy_specs.extend(
        [
            {
                "arm": "script",
                "is_neural": False,
                "jit_step": None,
                "h0": None,
                "reset_before_e2": False,
                "reset_before_fork": False,
            },
            {
                "arm": "fixed",
                "is_neural": False,
                "jit_step": None,
                "h0": None,
                "reset_before_e2": False,
                "reset_before_fork": False,
            },
        ]
    )

    if cases_iter is None:
        cases_iter = _load_chain_preview().cases(seed, n, train=False)
    cases_list = list(cases_iter)
    if len(cases_list) != n * 32 or {k for k, _, _ in cases_list} != cr.expected_keys(n):
        raise ValueError("incomplete case grid")

    input_checks = cr._check_input_invariants(
        cases_list, pack_fn, pack_next_fn, branch_env_mod, inputs_path
    )
    inputs_ok = all(input_checks.values())
    if held_out and not inputs_ok:
        raise ValueError(input_checks)

    stats_by_arm: Dict[str, Dict[str, Any]] = {
        spec["arm"]: cr._new_arm_stats() for spec in policy_specs
    }
    delay_errors_by_arm_sched: Dict[str, Dict[str, int]] = {
        spec["arm"]: {f"{d1},{d2}": 0 for d1, d2 in SCHEDULES}
        for spec in policy_specs
        if spec["is_neural"]
    }

    per_schedule = {arm: {k: cr._new_arm_stats() for k in ("2,1", "3,3")}
                    for arm in stats_by_arm}
    with gzip.open(traces_path, "wt", encoding="utf-8") as gz_out:
        for key, world1, world2 in cases_list:
            _, d1, d2, _, _, _, _ = key
            sched = f"{d1},{d2}"
            for spec in policy_specs:
                rec = cr.rollout_case(
                    spec["arm"],
                    key,
                    world1,
                    world2,
                    jit_step=spec["jit_step"],
                    h0=spec["h0"],
                    reset_before_e2=spec["reset_before_e2"],
                    reset_before_fork=spec["reset_before_fork"],
                    pack_fn=pack_fn,
                    pack_next_fn=pack_next_fn,
                    branch_env_mod=branch_env_mod,
                )
                gz_out.write(json.dumps(rec, separators=(",", ":")) + "\n")
                cr._update_arm_stats(stats_by_arm[spec["arm"]], rec)

                cr._update_arm_stats(per_schedule[spec["arm"]][sched], rec)
                if spec["is_neural"]:
                    first_err = ce.find_first_error(rec)
                    if first_err is not None and first_err.get("phase") == "delay":
                        delay_errors_by_arm_sched[spec["arm"]][sched] += 1

    arms_summary = {arm: cr._finalize_arm_stats(st) for arm, st in stats_by_arm.items()}
    for arm, counts in per_schedule.items():
        for sched, stats in counts.items():
            for field in ("unsupported_answer", "invalid", "read_failed", "replay_failures",
                          "divergent_ok", "divergent_eligible"):
                arms_summary[arm]["by_schedule"][sched][field] = stats[field]
    for arm, dmap in delay_errors_by_arm_sched.items():
        for sched, count in dmap.items():
            if sched in arms_summary[arm]["by_schedule"]:
                arms_summary[arm]["by_schedule"][sched]["delay_first_errors"] = count

    replay_ok = all(a["replay_failures"] == 0 for a in arms_summary.values())
    criteria = _score_preregistered_criteria(
        arms_summary, delay_errors_by_arm_sched, fit_seeds, n
    )
    criteria["inputs_ok"] = bool(inputs_ok)
    criteria["replay_ok"] = bool(replay_ok)
    if not (inputs_ok and replay_ok):
        criteria["decision"] = "invalid_eval"

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "held_out": bool(held_out),
        "fit_seeds": [int(s) for s in fit_seeds],
        "num_cases": len(cases_list),
        "fingerprints": fingerprints,
        "init_fingerprints": init_fingerprints,
        "input_checks": input_checks,
        "arms": arms_summary,
        "delay_first_errors": delay_errors_by_arm_sched,
        "criteria": criteria,
        "traces_path": str(traces_path),
        "inputs_path": str(inputs_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J393 closed-loop stability evaluator")
    parser.add_argument("--root", type=Path, required=True, help="Directory with weighted/stable fits")
    parser.add_argument("--baseline", type=Path, required=True, help="J385 baseline directory with plain carry fits")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--held-out", action="store_true", required=True,
                        help="Run canonical frozen comparison")
    args = parser.parse_args(argv)
    seed, n, fit_seeds = HELD_OUT_SEED, HELD_OUT_N, DEFAULT_FIT_SEEDS
    jax.config.update("jax_default_matmul_precision", "highest")
    run_evaluation(
        args.root,
        args.baseline,
        args.out,
        seed=seed,
        n=n,
        fit_seeds=fit_seeds,
        held_out=bool(args.held_out),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
