"""J431-integrated-revision: Frozen revision evaluation for J425 rotated fits across answer_skip variants.

Reuses ``experiments.revise_eval._rollout_neural_policy`` and original scoring
with J425 coordinate-fit keys (``rotated_2901..2903``) across variants
``("control", "constant", "aligned")`` via ``experiments.answer_skip.step``.

Uses ``jax.jit`` with ``params`` as a dynamic argument (never closed over as
static). Uses raw ``branch_clock.pack(obs)`` with no feedback encoding, no
external store access, and offline READ guard handled by
``revise_eval._rollout_neural_policy``.

Lazy sibling imports only so tests can substitute mocks cleanly:
  - ``experiments.coordinate_fit``: ``load_all(root: Path) -> dict[str, params]``
  - ``experiments.answer_skip``: ``step(params, obs, state, *, variant)``, ``validate_alignment(params)``
  - ``experiments.revise_eval``: ``_rollout_neural_policy``, ``_validate_cases``, ``_summarize_records``
  - ``experiments.revise_world``: ``cases(seed, n, delays)``, ``expert_actions(d, s, kind)``
  - ``experiments.branch_clock``: ``pack(obs)``
  - ``experiments.branch_env``: ``BranchEnv``
  - ``experiments.memory_fit``: ``init_memory_params(fit_seed: int)``

CLI:
  python -m experiments.integrated_revision --root FIT_DIR --out NEW_JSONL --held-out
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp

EXPERIMENT_ID: str = "J431-integrated-revision"

POLICY_PREFIX: str = "rotated"
DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
VARIANTS: Tuple[str, ...] = ("control", "constant", "aligned")
HELD_OUT_SEED: int = 431000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)
DEV_SEED: int = 1402
DEV_N: int = 2

CaseKey = Tuple[int, int, int, int]  # (i, d, s, kind)


def _load_coordinate_fit() -> Any:
    return importlib.import_module("experiments.coordinate_fit")


def _load_answer_skip() -> Any:
    return importlib.import_module("experiments.answer_skip")


def _load_revise_eval() -> Any:
    return importlib.import_module("experiments.revise_eval")


def _load_revise_world() -> Any:
    return importlib.import_module("experiments.revise_world")


def _load_branch_clock() -> Any:
    return importlib.import_module("experiments.branch_clock")


def _load_branch_env() -> Any:
    return importlib.import_module("experiments.branch_env")


def _load_memory_fit() -> Any:
    return importlib.import_module("experiments.memory_fit")


def _expected_fit_keys(seeds: Sequence[int] = DEFAULT_FIT_SEEDS) -> Tuple[str, ...]:
    return tuple(f"{POLICY_PREFIX}_{int(seed)}" for seed in seeds)


def _make_dynamic_jit_step(
    answer_skip_mod: Any, variant: str
) -> Callable[[Any, jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """Compile a FP32 jit step with ``params`` as a dynamic argument."""

    @jax.jit
    def _jit_step(params: Any, obs: jnp.ndarray, state: jnp.ndarray):
        out = answer_skip_mod.step(params, obs, state, variant=variant)
        return out.state, out.action, out.margin

    return _jit_step


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Output path already exists (no overwrites): {path}")


def evaluate(
    *,
    fits: Dict[str, Dict[str, Any]],
    seed: int = DEV_SEED,
    n: int = DEV_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    variants: Sequence[str] = VARIANTS,
) -> Dict[str, Any]:
    """Run J431 frozen revision evaluation across all variants in memory."""
    answer_skip_mod = _load_answer_skip()
    revise_eval_mod = _load_revise_eval()
    revise_world_mod = _load_revise_world()
    branch_clock_mod = _load_branch_clock()
    branch_env_mod = _load_branch_env()
    memory_fit_mod = _load_memory_fit()

    expected_keys = _expected_fit_keys(fit_seeds)
    if set(fits.keys()) != set(expected_keys):
        raise ValueError(
            f"Expected fit keys {expected_keys}, got {tuple(sorted(fits.keys()))}"
        )

    for fit_key in expected_keys:
        answer_skip_mod.validate_alignment(fits[fit_key])

    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(f"Unsupported variant: {variant!r}; expected one of {VARIANTS}")

    raw_cases = list(revise_world_mod.cases(seed, n, tuple(delays)))
    cases_list = revise_eval_mod._validate_cases(raw_cases, n, delays)

    expert_by_key: Dict[CaseKey, Tuple[int, ...]] = {
        key: tuple(int(a) for a in revise_world_mod.expert_actions(key[1], key[2], key[3]))
        for key, _ in cases_list
    }

    jit_step_by_variant = {
        variant: _make_dynamic_jit_step(answer_skip_mod, variant)
        for variant in variants
    }

    records: List[Dict[str, Any]] = []
    records_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for variant in variants:
        jit_step_fn = jit_step_by_variant[variant]
        for fseed in fit_seeds:
            fit_key = f"{POLICY_PREFIX}_{int(fseed)}"
            params = fits[fit_key]
            if "h0" in params:
                h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
            else:
                init_p = memory_fit_mod.init_memory_params(int(fseed))
                h0 = jnp.asarray(init_p["h0"], dtype=jnp.float32)

            def _bound_step(obs: jnp.ndarray, state: jnp.ndarray):
                return jit_step_fn(params, obs, state)

            for key, world in cases_list:
                _, d, _, kind = key
                res = revise_eval_mod._rollout_neural_policy(
                    world,
                    d,
                    kind,
                    _bound_step,
                    h0,
                    branch_clock_mod,
                    branch_env_mod,
                    expert_by_key[key],
                    reset_after_return=False,
                )
                rec = {
                    "policy": fit_key,
                    "variant": variant,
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
                records_by_key[(fit_key, variant)].append(rec)
                records.append(rec)

    summaries: Dict[str, Dict[str, Any]] = {
        f"{pol}:{var}": revise_eval_mod._summarize_records(recs, delays, n)
        for (pol, var), recs in records_by_key.items()
    }

    if any(v["replay_ok"] != v["total"] for v in summaries.values()):
        raise ValueError("action replay mismatch")

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": [int(d) for d in delays],
        "fit_seeds": [int(s) for s in fit_seeds],
        "variants": list(variants),
        "cases_count": len(cases_list),
        "fit_keys": list(expected_keys),
        "policies": summaries,
    }
    return {
        "summary": summary,
        "records": records,
    }


def _write_jsonl(out_path: Path, records: Sequence[Dict[str, Any]]) -> None:
    _refuse_overwrite(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--root", type=Path, required=True, help="Directory with J425 fitted params")
    parser.add_argument("--out", type=Path, required=True, help="New output JSONL file")
    parser.add_argument("--held-out", action="store_true", required=True)
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)

    jax.config.update("jax_default_matmul_precision", "highest")
    from experiments.integrated_memory import _validate_manifest_identity_false
    _validate_manifest_identity_false(args.root)
    fits = _load_coordinate_fit().load_all(args.root)
    result = evaluate(
        fits=fits,
        seed=HELD_OUT_SEED,
        n=HELD_OUT_N,
        delays=HELD_OUT_DELAYS,
    )
    _write_jsonl(args.out, result["records"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
