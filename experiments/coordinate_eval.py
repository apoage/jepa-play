"""J426-coordinate-eval: Frozen evaluation for archived feedback vs rotated fits.

Compares archived J421 feedback policies (``feedback_2901..2903``) against
J425 rotated policies (``rotated_2901..2903``) on identical fresh held-out
grids:
  - Memory seeds: 426000..426031 (all J415 factors)
  - Forced pair seeds: 426100..426131 (all J418 factors)
  - Revision seed: 426200, n=32, delays=(1, 2, 3)

Uses only feedback fits (no ``hidden`` dummy fits). Both arms are routed under
internal ``feedback_2901..2903`` keys so encoders see feedback in all cases.
Original-to-internal key mappings and parameter fingerprints are recorded in
both ``revision/summary.json`` and top-level ``manifest.json``.

All sibling ``experiments.*`` imports are lazy so tests can substitute mocks.

CLI:
  python -m experiments.coordinate_eval --baseline BASE_J421 --root NEW_FIT --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax.numpy as jnp

from jepa_play import read_action

EXPERIMENT_ID: str = "J426-coordinate-eval"
INTERNAL_PREFIX: str = "feedback"
ROTATED_PREFIX: str = "rotated"
FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)

MEMORY_HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(426000, 426032))
PAIRS_HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(426100, 426132))
REVISION_HELD_OUT_SEED: int = 426200
REVISION_HELD_OUT_N: int = 32
REVISION_HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

CaseKey = Tuple[int, int, int, int]  # (i, d, s, kind)


def _load_feedback_fit() -> Any:
    return importlib.import_module("experiments.feedback_fit")


def _load_coordinate_fit() -> Any:
    return importlib.import_module("experiments.coordinate_fit")


def _load_feedback_eval() -> Any:
    return importlib.import_module("experiments.feedback_eval")


def _load_revise_eval() -> Any:
    return importlib.import_module("experiments.revise_eval")


def _load_revise_world() -> Any:
    return importlib.import_module("experiments.revise_world")


def _load_branch_clock() -> Any:
    return importlib.import_module("experiments.branch_clock")


def _load_branch_env() -> Any:
    return importlib.import_module("experiments.branch_env")


def _load_chain_rollout() -> Any:
    return importlib.import_module("experiments.chain_rollout")


def _load_memory_fit() -> Any:
    return importlib.import_module("experiments.memory_fit")


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def remap_feedback_only(
    fits: Mapping[str, Mapping[str, Any]],
    *,
    source_prefix: str,
    fit_seeds: Sequence[int] = FIT_SEEDS,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Select only ``{source_prefix}_{seed}`` fits and map to ``feedback_{seed}``.

    Returns ``(internal_fits, key_mapping)`` where ``key_mapping`` maps each
    internal key (e.g. ``"feedback_2901"``) to its original key (e.g.
    ``"rotated_2901"`` or ``"feedback_2901"``).
    """
    internal_fits: Dict[str, Dict[str, Any]] = {}
    key_mapping: Dict[str, str] = {}
    for seed in fit_seeds:
        src_key = f"{source_prefix}_{int(seed)}"
        if src_key not in fits:
            raise ValueError(
                f"Missing required fit key {src_key!r}; available keys: {sorted(fits.keys())}"
            )
        dst_key = f"{INTERNAL_PREFIX}_{int(seed)}"
        internal_fits[dst_key] = dict(fits[src_key])
        key_mapping[dst_key] = src_key
    return internal_fits, key_mapping


def evaluate_revision(
    fits: Mapping[str, Mapping[str, Any]],
    *,
    seed: int = REVISION_HELD_OUT_SEED,
    n: int = REVISION_HELD_OUT_N,
    delays: Sequence[int] = REVISION_HELD_OUT_DELAYS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
) -> Dict[str, Any]:
    """Run revision evaluation for internal ``feedback_*`` keys only.

    Reuses ``revise_eval._rollout_neural_policy``, ``_validate_cases``, and
    ``_summarize_records`` without requiring ``hidden_*`` dummy fits.
    """
    revise_eval_mod = _load_revise_eval()
    revise_world_mod = _load_revise_world()
    branch_clock_mod = _load_branch_clock()
    branch_env_mod = _load_branch_env()
    chain_rollout_mod = _load_chain_rollout()
    memory_fit_mod = _load_memory_fit()

    expected_keys = tuple(f"{INTERNAL_PREFIX}_{int(s)}" for s in fit_seeds)
    if set(fits.keys()) != set(expected_keys):
        raise ValueError(
            f"Expected internal fit keys {expected_keys}, got {tuple(sorted(fits.keys()))}"
        )

    raw_cases = list(revise_world_mod.cases(seed, n, tuple(delays)))
    cases_list = revise_eval_mod._validate_cases(raw_cases, n, delays)

    expert_by_key: Dict[CaseKey, Tuple[int, ...]] = {
        key: tuple(int(a) for a in revise_world_mod.expert_actions(key[1], key[2], key[3]))
        for key, _ in cases_list
    }

    records: List[Dict[str, Any]] = []
    records_by_policy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for fseed in fit_seeds:
        fit_key = f"{INTERNAL_PREFIX}_{int(fseed)}"
        params = fits[fit_key]
        jit_step = chain_rollout_mod._make_jit_step(params)
        if "h0" in params:
            h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
        else:
            init_p = memory_fit_mod.init_memory_params(int(fseed))
            h0 = jnp.asarray(init_p["h0"], dtype=jnp.float32)

        for key, world in cases_list:
            _, d, _, kind = key
            res = revise_eval_mod._rollout_neural_policy(
                world,
                d,
                kind,
                jit_step,
                h0,
                branch_clock_mod,
                branch_env_mod,
                expert_by_key[key],
                reset_after_return=False,
            )
            rec = {
                "policy": fit_key,
                "arm": INTERNAL_PREFIX,
                "fit_seed": int(fseed),
                "key": list(key),
                "expert": list(expert_by_key[key]),
                "actions": res["actions"],
                "outcomes": res["outcomes"],
                "ops": res["ops"],
                "budget": res["budget"],
                "raw_success": res["raw_success"],
                "efficient_success": res["efficient_success"],
                "rejected_answer": res["rejected_answer"],
                "invalid": res["invalid"],
                "read_failed": res["read_failed"],
                "timed_out": res["timed_out"],
                "exact": res["exact"],
                "first_deviation": res["first_deviation"],
                "replay_ok": res["replay_ok"],
            }
            records_by_policy[fit_key].append(rec)
            records.append(rec)

    policies: Dict[str, Dict[str, Any]] = {
        pol: revise_eval_mod._summarize_records(recs, delays, n)
        for pol, recs in records_by_policy.items()
    }

    if any(v["replay_ok"] != v["total"] for v in policies.values()):
        raise ValueError("action replay mismatch")

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": [int(d) for d in delays],
        "fit_seeds": [int(s) for s in fit_seeds],
        "cases_count": len(cases_list),
        "fit_keys": list(expected_keys),
        "policies": policies,
    }
    return {
        "summary": summary,
        "records": records,
    }


def _write_revision_outputs(rev_dir: Path, result: Dict[str, Any]) -> None:
    _refuse_overwrite(rev_dir)
    rev_dir.mkdir(parents=True, exist_ok=True)
    (rev_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (rev_dir / "revision.jsonl").open("x", encoding="utf-8") as fh:
        for row in result["records"]:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def _run_arm(
    arm_name: str,
    internal_fits: Mapping[str, Mapping[str, Any]],
    *,
    key_mapping: Mapping[str, str],
    fingerprints: Mapping[str, str],
    out_dir: Path,
    memory_seeds: Iterable[int],
    pairs_seeds: Iterable[int],
    revision_seed: int,
    revision_n: int,
    delays: Sequence[int],
    fit_seeds: Sequence[int],
) -> Dict[str, Any]:
    eval_dir = out_dir / "eval"
    rev_dir = out_dir / "revision"
    _refuse_overwrite(eval_dir)
    _refuse_overwrite(rev_dir)

    feedback_eval_mod = _load_feedback_eval()
    eval_counts = feedback_eval_mod.run_eval(
        internal_fits,
        out_dir=eval_dir,
        memory_seeds=memory_seeds,
        pairs_seeds=pairs_seeds,
        delays=delays,
    )

    rev_result = evaluate_revision(
        internal_fits,
        seed=revision_seed,
        n=revision_n,
        delays=delays,
        fit_seeds=fit_seeds,
    )
    rev_result["summary"]["arm"] = arm_name
    rev_result["summary"]["key_mapping"] = dict(key_mapping)
    rev_result["summary"]["param_fingerprints"] = dict(fingerprints)
    _write_revision_outputs(rev_dir, rev_result)

    return {
        "arm": arm_name,
        "key_mapping": dict(key_mapping),
        "param_fingerprints": dict(fingerprints),
        "eval_counts": eval_counts,
        "revision_cases": rev_result["summary"]["cases_count"],
    }


def run_coordinate_eval(
    baseline_fits: Mapping[str, Mapping[str, Any]],
    rotated_fits: Mapping[str, Mapping[str, Any]],
    *,
    out_dir: Path | str,
    memory_seeds: Iterable[int] = MEMORY_HELD_OUT_SEEDS,
    pairs_seeds: Iterable[int] = PAIRS_HELD_OUT_SEEDS,
    revision_seed: int = REVISION_HELD_OUT_SEED,
    revision_n: int = REVISION_HELD_OUT_N,
    delays: Sequence[int] = REVISION_HELD_OUT_DELAYS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    fingerprint_fn: Any = None,
) -> Dict[str, Any]:
    """Run baseline vs rotated evaluations and write structured outputs."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    fp_fn = read_action.param_fingerprint if fingerprint_fn is None else fingerprint_fn

    base_internal, base_map = remap_feedback_only(
        baseline_fits, source_prefix=INTERNAL_PREFIX, fit_seeds=fit_seeds
    )
    rot_internal, rot_map = remap_feedback_only(
        rotated_fits, source_prefix=ROTATED_PREFIX, fit_seeds=fit_seeds
    )

    base_fps = {k: fp_fn(p) for k, p in base_internal.items()}
    rot_fps = {k: fp_fn(p) for k, p in rot_internal.items()}

    mem_seeds = [int(s) for s in memory_seeds]
    pair_seeds = [int(s) for s in pairs_seeds]
    delays_tuple = tuple(int(d) for d in delays)
    seeds_tuple = tuple(int(s) for s in fit_seeds)

    baseline_meta = _run_arm(
        "baseline",
        base_internal,
        key_mapping=base_map,
        fingerprints=base_fps,
        out_dir=out_path / "baseline",
        memory_seeds=mem_seeds,
        pairs_seeds=pair_seeds,
        revision_seed=int(revision_seed),
        revision_n=int(revision_n),
        delays=delays_tuple,
        fit_seeds=seeds_tuple,
    )
    rotated_meta = _run_arm(
        "rotated",
        rot_internal,
        key_mapping=rot_map,
        fingerprints=rot_fps,
        out_dir=out_path / "rotated",
        memory_seeds=mem_seeds,
        pairs_seeds=pair_seeds,
        revision_seed=int(revision_seed),
        revision_n=int(revision_n),
        delays=delays_tuple,
        fit_seeds=seeds_tuple,
    )

    manifest: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "fit_seeds": [int(s) for s in seeds_tuple],
        "memory_seeds": mem_seeds,
        "pairs_seeds": pair_seeds,
        "revision_seed": int(revision_seed),
        "revision_n": int(revision_n),
        "delays": list(delays_tuple),
        "arms": {
            "baseline": baseline_meta,
            "rotated": rotated_meta,
        },
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.coordinate_eval",
        description=f"{EXPERIMENT_ID}: evaluate archived feedback vs rotated fits.",
    )
    parser.add_argument(
        "--baseline", type=Path, required=True, help="Directory with archived J421 fits."
    )
    parser.add_argument(
        "--root", type=Path, required=True, help="Directory with J425 rotated fits."
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New output directory (no overwrites)."
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help=(
            "Confirm held-out evaluation on memory 426000..426031, "
            "pairs 426100..426131, revision seed 426200 n=32."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)

    import jax

    jax.config.update("jax_default_matmul_precision", "highest")

    baseline_fits = _load_feedback_fit().load_all(args.baseline)
    rotated_fits = _load_coordinate_fit().load_all(args.root)
    manifest = run_coordinate_eval(
        baseline_fits,
        rotated_fits,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs for {sorted(manifest['arms'].keys())} to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
