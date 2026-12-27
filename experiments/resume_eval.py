"""J382-resume-eval: Held-out and DEV evaluation for learned branch resumption fits.

Reuses J379 (``experiments.rearm_rollout``) ``_run_case_for_arm`` (with existing
internal roles), ``_summarize_arm``, and ``compute_gates``. Saved traces use
unique policy IDs and are streamed directly to ``traces.jsonl.gz`` so all
policies' traces are not held in RAM at once.

The fit loader (``experiments.resume_fit.load_frozen``) and J379 sibling modules
are imported lazily only when no mock/injected callable is supplied.

CLI:
    python -m experiments.resume_eval --root FIT_DIR --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import gzip
import re
import hashlib
import importlib
import json
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from jepa_play import read_action
from experiments import branch_clock
from experiments import rearm_rollout as j379
from experiments.branch_env import (
    INSPECT_0,
    MAX_OPS,
    SAVE,
    BranchEnv,
    BranchWorld,
    Observation,
)

EXPERIMENT_ID: str = "J382-resume-eval"
DEV_SEED: int = j379.DEV_SEED  # 1402
DEV_N: int = j379.DEV_N  # 2
HELD_OUT_SEED: int = 382000
HELD_OUT_PARTNER_SEED: int = 383000
HELD_OUT_N: int = 32
FIT_SEEDS: Tuple[int, ...] = (2801, 2802, 2803)
GAIN_THRESHOLD: int = 7

LoaderFn = Callable[..., Mapping[str, Any]]

REQUIRED_SUMMARY_KEYS: Tuple[str, ...] = (
    "experiment_id",
    "protocol",
    "seed",
    "partner_seed",
    "n",
    "cases_per_arm",
    "fit_seeds",
    "policy_fingerprints",
    "alias_vectors",
    "controls",
    "controls_gates",
    "fits",
    "all_primary_passed",
)

REQUIRED_ARM_KEYS: Tuple[str, ...] = (
    "cases",
    "groups_total",
    "groups_all_correct",
    "joint_correct",
    "joint_rate",
    "invalid_ops",
    "unsupported_answers",
    "read_failures",
    "alias_matched",
    "alias_all_matched",
    "replay_ok",
    "replay_all_ok",
    "total_ops",
    "by_stratum",
    "by_terminal_t1",
    "by_terminal_t2",
)


def _default_load_frozen(
    root: Path,
    arm: str,
    seed: int,
    *,
    initial: bool = False,
) -> Mapping[str, Any]:
    """Lazily import ``experiments.resume_fit.load_frozen``."""
    mod = importlib.import_module("experiments.resume_fit")
    return mod.load_frozen(root, arm, seed, initial=initial)


def _load_branch_rearm() -> Any:
    return j379._load_branch_rearm()


def _load_rearm_world() -> Any:
    return j379._load_rearm_world()


def _validate_params(params: Mapping[str, Any], label: str) -> Dict[str, np.ndarray]:
    """Validate and copy a frozen parameter dict as float32 numpy arrays."""
    if not isinstance(params, Mapping) or not params:
        raise ValueError(f"Params for {label} must be a non-empty mapping")
    read_action.validate_params(params)
    out: Dict[str, np.ndarray] = {}
    for k in sorted(params.keys()):
        arr = np.asarray(params[k], dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite value in params[{k!r}] for {label}")
        out[str(k)] = arr.copy()
    if "h0" not in out:
        raise ValueError(f"Params for {label} missing required key 'h0'")
    return out


def fingerprint_params(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute a deterministic SHA-256 fingerprint and shape metadata for params."""
    h = hashlib.sha256()
    shapes: Dict[str, List[int]] = {}
    dtypes: Dict[str, str] = {}
    for k in sorted(params.keys()):
        arr = np.ascontiguousarray(np.asarray(params[k], dtype=np.float32))
        h.update(str(k).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"\x00")
        h.update(arr.tobytes())
        shapes[str(k)] = list(arr.shape)
        dtypes[str(k)] = str(arr.dtype)
    return {
        "sha256": h.hexdigest(),
        "shapes": shapes,
        "dtypes": dtypes,
    }


def _derive_alias_vectors(
    key: Tuple[Any, ...],
    world1: BranchWorld,
    world2: BranchWorld,
    pack_next_fn: Callable[[Observation], np.ndarray],
) -> Dict[str, Any]:
    """Derive both packed alias input vectors directly from the actual worlds.

    tree1 vector: packed observation after SAVE, INSPECT_0 in world1.
    tree2 vector: pack_next(env2.reset()) in world2.
    """
    env1 = BranchEnv(world1, max_ops=MAX_OPS)
    env1.reset()
    env1.step(SAVE)
    obs1_after_inspect, _, _ = env1.step(INSPECT_0)
    t1_vec = np.asarray(branch_clock.pack(obs1_after_inspect), dtype=np.float32)

    env2 = BranchEnv(world2, max_ops=MAX_OPS)
    obs2_init = env2.reset()
    t2_vec = np.asarray(pack_next_fn(obs2_init), dtype=np.float32)

    matched = bool(np.array_equal(t1_vec, t2_vec))
    return {
        "key": list(key),
        "tree1_after_save_inspect0": t1_vec.tolist(),
        "tree2_root_pack_next": t2_vec.tolist(),
        "exact_match": matched,
    }


def _validate_case_grid(
    cases_list: Sequence[Tuple[Tuple[Any, ...], BranchWorld, BranchWorld]],
    n: int,
) -> None:
    expected = set(product(range(n), ("direct", "deep", "return_challenge"), *[(0, 1)] * 4))
    keys = [k for k, _, _ in cases_list]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(
            f"Incomplete or duplicated branch case grid: got {len(keys)} cases, expected {len(expected)}"
        )


def _validate_arm_summary(arm_name: str, entry: Mapping[str, Any]) -> None:
    for k in REQUIRED_ARM_KEYS:
        if k not in entry:
            raise ValueError(f"Malformed summary for {arm_name}: missing key {k!r}")
    cases = int(entry["cases"])
    groups_total = int(entry["groups_total"])
    groups_ok = int(entry["groups_all_correct"])
    joint_ok = int(entry["joint_correct"])
    if cases < 0 or groups_total < 0 or groups_ok < 0 or joint_ok < 0:
        raise ValueError(f"Malformed summary for {arm_name}: negative count")
    if groups_ok > groups_total:
        raise ValueError(f"Malformed summary for {arm_name}: groups_all_correct > groups_total")
    if joint_ok > cases:
        raise ValueError(f"Malformed summary for {arm_name}: joint_correct > cases")
    rate = float(entry["joint_rate"])
    if not np.isfinite(rate) or rate < 0.0 or rate > 1.0:
        raise ValueError(f"Malformed summary for {arm_name}: invalid joint_rate {rate}")


    for k in ("invalid_ops", "unsupported_answers", "read_failures", "alias_matched",
              "replay_ok", "total_ops", "reached_both_alias_steps"):
        if type(entry.get(k)) is not int or entry[k] < 0:
            raise ValueError(f"{arm_name}: invalid {k}")
    if cases != 48 * groups_total or not cases or rate != joint_ok / cases:
        raise ValueError("Inconsistent counts or rate")
    if not groups_ok * 48 <= joint_ok <= cases - (groups_total - groups_ok):
        raise ValueError("Impossible group count")
    for field, flag in (("alias_matched", "alias_all_matched"), ("replay_ok", "replay_all_ok")):
        if entry[field] > cases or entry[flag] is not (entry[field] == cases):
            raise ValueError(f"Inconsistent {field}")
    strata = entry["by_stratum"]
    if set(strata) != {"direct", "deep", "return_challenge"} or any(
        v["cases"] != groups_total * 16 or not 0 <= v["joint_correct"] <= v["cases"]
        for v in strata.values()
    ) or sum(v["joint_correct"] for v in strata.values()) != joint_ok:
        raise ValueError("Invalid stratum totals")
    for terminal in ("by_terminal_t1", "by_terminal_t2"):
        counts = entry[terminal]
        if (set(counts) - {"ANSWER", "ABSTAIN", "READ", "SKIPPED", "TIMEOUT"}
                or sum(counts.values()) != cases
                or any(type(v) is not int or v < 0 for v in counts.values())):
            raise ValueError("Invalid terminal counts")


def validate_summary(summary: Mapping[str, Any]) -> None:
    """Check policy coverage and recompute decisions from the arm counts."""
    for k in REQUIRED_SUMMARY_KEYS:
        if k not in summary:
            raise ValueError(f"Malformed summary: missing top-level key {k!r}")
    n, seeds = summary["n"], summary["fit_seeds"]
    held = summary["protocol"]["held_out"]
    if (type(held) is not bool or summary["experiment_id"] != EXPERIMENT_ID
            or not seeds or len(set(seeds)) != len(seeds)
            or n <= 0 or summary["cases_per_arm"] != n * 48
            or summary["partner_seed"] != summary["seed"] + 1000
            or (held and (n, tuple(seeds), summary["seed"]) != (HELD_OUT_N, FIT_SEEDS, HELD_OUT_SEED))
            or summary["protocol"] != _protocol(held, seeds)):
        raise ValueError("Invalid protocol")
    controls, fits = summary["controls"], summary["fits"]
    if set(controls) != set(j379.ARMS) or set(fits) != set(map(str, seeds)):
        raise ValueError("Incomplete controls or fits")
    aliases = summary["alias_vectors"]
    if (aliases["total_cases"] != n * 48 or len(aliases["cases"]) != n * 48
            or aliases["exact_match_count"] != n * 48 or not aliases["all_exact_match"]
            or any(not v["exact_match"] or len(v["tree2_root_pack_next"]) != 78
                   or v["tree1_after_save_inspect0"] != v["tree2_root_pack_next"]
                   for v in aliases["cases"])):
        raise ValueError("Invalid alias evidence")
    policies = dict(controls)
    names = ("true", "initial", "shuffled", "true_return_reset")
    for seed, fit in fits.items():
        if fit["fit_seed"] != int(seed) or not set(names) <= fit.keys():
            raise ValueError("Incomplete fit")
        policies.update({f"fit_{seed}_{name}": fit[name] for name in names})
    if set(summary["policy_fingerprints"]) != set(policies) - {"scripted", "fixed_left"}:
        raise ValueError("Incomplete policy fingerprints")
    _validate_case_grid([(tuple(v["key"]), None, None) for v in aliases["cases"]], n)
    expected_shapes = {k: list(shape) for k, shape in read_action.PARAM_SHAPES.items()}
    expected_dtypes = dict.fromkeys(expected_shapes, "float32")
    for policy, record in summary["policy_fingerprints"].items():
        if (not isinstance(record, Mapping)
                or not isinstance(record.get("sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])
                or record.get("shapes") != expected_shapes
                or record.get("dtypes") != expected_dtypes):
            raise ValueError(f"Malformed policy fingerprint for {policy}")
    for name, arm in policies.items():
        _validate_arm_summary(name, arm)
        if arm["policy_id"] != name or arm["groups_total"] != n:
            raise ValueError("Inconsistent policy or group count")
    gates = j379.compute_gates(controls)
    if summary["controls_gates"] != gates:
        raise ValueError("Inconsistent control gates")
    passed = gates["passed"]
    for fit in fits.values():
        sub = j379.compute_gates(dict(controls, edited=fit["true"],
                                      edited_return_reset=fit["true_return_reset"]))
        ok = gates["passed"] and sub["passed"]
        for other in ("initial", "shuffled"):
            gain = fit["true"]["groups_all_correct"] - fit[other]["groups_all_correct"]
            if fit[f"gain_vs_{other}_groups"] != gain:
                raise ValueError("Incorrect comparison")
            ok = ok and gain >= GAIN_THRESHOLD
        if fit["j379_gates_substituted"] != sub or fit["primary_passed"] is not ok:
            raise ValueError("Inconsistent fit verdict")
        passed = passed and ok
    if summary["all_primary_passed"] is not passed:
        raise ValueError("Incorrect overall verdict")


def _protocol(held_out, fit_seed_list):
    return {
        "held_out": bool(held_out),
        "fit_seeds": list(fit_seed_list),
        "gain_threshold_groups": GAIN_THRESHOLD,
        "max_ops": MAX_OPS,
        "unmasked_actions": 7,
        "fp32": True,
        "no_external_resets_for_primary": True,
    }


def _run_and_stream_policy(
    *,
    policy_id: str,
    internal_role: str,
    cases_list: Sequence[Tuple[Tuple[Any, ...], BranchWorld, BranchWorld]],
    pack_next_fn: Callable[[Observation], np.ndarray],
    trace_file: Any,
    jit_step: Optional[Callable[[jnp.ndarray, jnp.ndarray], Any]] = None,
    h0: Optional[jnp.ndarray] = None,
) -> Dict[str, Any]:
    """Run one policy over all cases, streaming traces to ``trace_file``, returning its summary."""
    records: List[Dict[str, Any]] = []
    reached_both_alias = 0
    for key, world1, world2 in cases_list:
        rec = j379._run_case_for_arm(
            arm=internal_role,
            key=key,
            world1=world1,
            world2=world2,
            pack_next_fn=pack_next_fn,
            jit_step=jit_step,
            h0=h0,
        )
        # Rename saved arm to unique policy ID while keeping internal_role metadata.
        rec["arm"] = policy_id
        rec["internal_role"] = internal_role
        if not rec["tree2_skipped"] and rec["tree1_ops"] >= 3 and rec["tree2_ops"] >= 1:
            reached_both_alias += 1
        trace_file.write(json.dumps(rec) + "\n")
        records.append(rec)

    summary = j379._summarize_arm(records)
    summary["policy_id"] = policy_id
    summary["internal_role"] = internal_role
    summary["reached_both_alias_steps"] = reached_both_alias
    return summary


def evaluate(
    root: Path | str,
    out: Path | str,
    *,
    held_out: bool = False,
    loader: Optional[LoaderFn] = None,
    seed: Optional[int] = None,
    n: Optional[int] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    branch_rearm_mod: Any = None,
    rearm_world_mod: Any = None,
) -> Dict[str, Any]:
    """Evaluate frozen true/shuffled fits against J379 controls.

    Caches and validates the complete parameter set before generating any cases.
    Writes ``summary.json`` and streamed ``traces.jsonl.gz`` inside ``out``.
    Refuses to overwrite an existing ``out`` directory.
    """
    out_dir = Path(out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    if held_out:
        if seed is not None or n is not None:
            raise ValueError("held-out protocol disallows seed/n overrides")
        eval_seed = HELD_OUT_SEED
        eval_n = HELD_OUT_N
    else:
        eval_seed = DEV_SEED if seed is None else int(seed)
        eval_n = DEV_N if n is None else int(n)

    root_path = Path(root)
    load_fn = loader if loader is not None else _default_load_frozen
    fit_seed_list = tuple(int(s) for s in fit_seeds)
    if held_out and fit_seed_list != FIT_SEEDS:
        raise ValueError("All three fits required")
    if not fit_seed_list:
        raise ValueError("fit_seeds must be non-empty")

    # 1. Cache and validate complete frozen parameter set before generating cases.
    frozen: Dict[Tuple[str, int, bool], Dict[str, np.ndarray]] = {}
    for fs in fit_seed_list:
        for arm_name, initial in (("true", True), ("true", False), ("shuffled", False)):
            raw = load_fn(root_path, arm_name, fs, initial=initial)
            frozen[(arm_name, fs, initial)] = _validate_params(
                raw, f"{arm_name}(seed={fs}, initial={initial})"
            )

    br = branch_rearm_mod if branch_rearm_mod is not None else _load_branch_rearm()
    rw = rearm_world_mod if rearm_world_mod is not None else _load_rearm_world()

    edited_params = _validate_params(br.build(edited=True), "control_edited")
    orig_params = _validate_params(br.build(edited=False), "control_original")

    # 2. Generate and strictly validate the full case grid.
    cases_list = list(rw.cases(eval_seed, eval_n))
    _validate_case_grid(cases_list, eval_n)

    # 3. Derive both packed alias input vectors from the actual worlds before scoring.
    alias_vectors = [
        _derive_alias_vectors(key, w1, w2, rw.pack_next)
        for key, w1, w2 in cases_list
    ]
    alias_summary = {
        "total_cases": len(alias_vectors),
        "exact_match_count": sum(1 for a in alias_vectors if a["exact_match"]),
        "all_exact_match": bool(
            len(alias_vectors) > 0 and all(a["exact_match"] for a in alias_vectors)
        ),
        "cases": alias_vectors,
    }

    # 4. Compute parameter fingerprints for all policies.
    policy_fingerprints: Dict[str, Any] = {
        "edited": fingerprint_params(edited_params),
        "original": fingerprint_params(orig_params),
        "external_reset": fingerprint_params(orig_params),
        "edited_return_reset": fingerprint_params(edited_params),
    }
    for fs in fit_seed_list:
        policy_fingerprints[f"fit_{fs}_initial"] = fingerprint_params(frozen[("true", fs, True)])
        policy_fingerprints[f"fit_{fs}_true"] = fingerprint_params(frozen[("true", fs, False)])
        policy_fingerprints[f"fit_{fs}_shuffled"] = fingerprint_params(frozen[("shuffled", fs, False)])
        policy_fingerprints[f"fit_{fs}_true_return_reset"] = fingerprint_params(frozen[("true", fs, False)])

    # 5. Stream rollouts to traces.jsonl.gz policy-by-policy.
    out_dir.mkdir(parents=True, exist_ok=False)
    traces_path = out_dir / "traces.jsonl.gz"

    edited_step = j379._make_jit_step(edited_params)
    orig_step = j379._make_jit_step(orig_params)
    edited_h0 = jnp.asarray(edited_params["h0"], dtype=jnp.float32)
    orig_h0 = jnp.asarray(orig_params["h0"], dtype=jnp.float32)

    controls: Dict[str, Dict[str, Any]] = {}
    fits_out: Dict[str, Dict[str, Any]] = {}

    with gzip.open(traces_path, "wt", encoding="utf-8") as tf:
        for arm in j379.ARMS:
            if arm in ("edited", "edited_return_reset"):
                jstep, h0 = edited_step, edited_h0
            elif arm in ("original", "external_reset"):
                jstep, h0 = orig_step, orig_h0
            else:
                jstep, h0 = None, None
            controls[arm] = _run_and_stream_policy(
                policy_id=arm,
                internal_role=arm,
                cases_list=cases_list,
                pack_next_fn=rw.pack_next,
                trace_file=tf,
                jit_step=jstep,
                h0=h0,
            )

        controls_gates = j379.compute_gates(controls)

        for fs in fit_seed_list:
            init_p = frozen[("true", fs, True)]
            true_p = frozen[("true", fs, False)]
            shuf_p = frozen[("shuffled", fs, False)]

            init_step = j379._make_jit_step(init_p)
            true_step = j379._make_jit_step(true_p)
            shuf_step = j379._make_jit_step(shuf_p)

            init_h0 = jnp.asarray(init_p["h0"], dtype=jnp.float32)
            true_h0 = jnp.asarray(true_p["h0"], dtype=jnp.float32)
            shuf_h0 = jnp.asarray(shuf_p["h0"], dtype=jnp.float32)

            init_sum = _run_and_stream_policy(
                policy_id=f"fit_{fs}_initial",
                internal_role="edited",
                cases_list=cases_list,
                pack_next_fn=rw.pack_next,
                trace_file=tf,
                jit_step=init_step,
                h0=init_h0,
            )
            true_sum = _run_and_stream_policy(
                policy_id=f"fit_{fs}_true",
                internal_role="edited",
                cases_list=cases_list,
                pack_next_fn=rw.pack_next,
                trace_file=tf,
                jit_step=true_step,
                h0=true_h0,
            )
            shuf_sum = _run_and_stream_policy(
                policy_id=f"fit_{fs}_shuffled",
                internal_role="edited",
                cases_list=cases_list,
                pack_next_fn=rw.pack_next,
                trace_file=tf,
                jit_step=shuf_step,
                h0=shuf_h0,
            )
            rr_sum = _run_and_stream_policy(
                policy_id=f"fit_{fs}_true_return_reset",
                internal_role="edited_return_reset",
                cases_list=cases_list,
                pack_next_fn=rw.pack_next,
                trace_file=tf,
                jit_step=true_step,
                h0=true_h0,
            )

            substituted = dict(controls)
            substituted["edited"] = true_sum
            substituted["edited_return_reset"] = rr_sum
            sub_gates = j379.compute_gates(substituted)

            true_groups = int(true_sum["groups_all_correct"])
            init_groups = int(init_sum["groups_all_correct"])
            shuf_groups = int(shuf_sum["groups_all_correct"])
            gain_vs_initial = true_groups - init_groups
            gain_vs_shuffled = true_groups - shuf_groups

            primary_passed = bool(
                sub_gates["passed"]
                and gain_vs_initial >= GAIN_THRESHOLD
                and gain_vs_shuffled >= GAIN_THRESHOLD
                and controls_gates["passed"]
            )

            fits_out[str(fs)] = {
                "fit_seed": fs,
                "initial": init_sum,
                "true": true_sum,
                "shuffled": shuf_sum,
                "true_return_reset": rr_sum,
                "j379_gates_substituted": sub_gates,
                "gain_vs_initial_groups": gain_vs_initial,
                "gain_vs_shuffled_groups": gain_vs_shuffled,
                "primary_passed": primary_passed,
            }

    all_primary_passed = bool(
        controls_gates["passed"]
        and all(f["primary_passed"] for f in fits_out.values())
    )

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "protocol": _protocol(held_out, fit_seed_list),
        "seed": int(eval_seed),
        "partner_seed": int(eval_seed + 1000),
        "n": int(eval_n),
        "cases_per_arm": len(cases_list),
        "fit_seeds": list(fit_seed_list),
        "policy_fingerprints": policy_fingerprints,
        "alias_vectors": alias_summary,
        "controls": controls,
        "controls_gates": controls_gates,
        "fits": fits_out,
        "all_primary_passed": all_primary_passed,
    }

    validate_summary(summary)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J382 resume_eval for learned branch resumption")
    parser.add_argument("--root", required=True, help="Directory with frozen resume_fit checkpoints")
    parser.add_argument("--out", required=True, help="New output directory for summary.json and traces.jsonl.gz")
    parser.add_argument("--held-out", action="store_true", help="Use held-out protocol (seed 382000, n=32)")
    parser.add_argument("--seed", type=int, default=None, help="Override seed (DEV only)")
    parser.add_argument("--n", type=int, default=None, help="Override group count n (DEV only)")
    args = parser.parse_args(argv)

    evaluate(
        root=Path(args.root),
        out=Path(args.out),
        held_out=bool(args.held_out),
        seed=args.seed,
        n=args.n,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
