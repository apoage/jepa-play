"""J423-feedback-revision: Held-out revision evaluation for feedback vs hidden arms.

Reuses ``experiments.revise_eval._rollout_neural_policy`` and original scoring
with J421 fit keys (``hidden_2901..2903``, ``feedback_2901..2903``) on
unmodified J408 revision inputs (seed 423000, n=32, delays 1, 2, 3).

Lazy sibling imports only (no top-level imports of sibling ``experiments.*``
modules) so tests can substitute mocks cleanly:
  - ``experiments.feedback_fit``: ``load_all(root: Path) -> dict[str, params]``
  - ``experiments.revise_eval``: ``_rollout_neural_policy``, ``_validate_cases``, ``_summarize_records``
  - ``experiments.revise_world``: ``cases(seed, n, delays)``, ``expert_actions(d, s, kind)``
  - ``experiments.branch_clock``: ``pack(obs)``
  - ``experiments.branch_env``: ``BranchEnv``
  - ``experiments.chain_rollout``: ``_make_jit_step(params)``
  - ``experiments.memory_fit``: ``init_memory_params(fit_seed: int)``

CLI:
  python -m experiments.feedback_revision --root FIT_DIR --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax.numpy as jnp

from jepa_play import read_action

EXPERIMENT_ID: str = "J423-feedback-revision"

ARMS: Tuple[str, ...] = ("hidden", "feedback")
DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
HELD_OUT_SEED: int = 423000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)
DEV_SEED: int = 1402
DEV_N: int = 2

CaseKey = Tuple[int, int, int, int]  # (i, d, s, kind)


def _load_feedback_fit() -> Any:
    return importlib.import_module("experiments.feedback_fit")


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


def _expected_fit_keys(seeds: Sequence[int] = DEFAULT_FIT_SEEDS) -> Tuple[str, ...]:
    return tuple(f"{arm}_{int(seed)}" for arm in ARMS for seed in seeds)


def evaluate(
    *,
    fits: Dict[str, Dict[str, Any]],
    seed: int = DEV_SEED,
    n: int = DEV_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Any]:
    """Run J423 revision evaluation in memory using revise_eval helpers."""
    revise_eval_mod = _load_revise_eval()
    revise_world_mod = _load_revise_world()
    branch_clock_mod = _load_branch_clock()
    branch_env_mod = _load_branch_env()
    chain_rollout_mod = _load_chain_rollout()
    memory_fit_mod = _load_memory_fit()

    expected_keys = _expected_fit_keys(fit_seeds)
    if set(fits.keys()) != set(expected_keys):
        raise ValueError(
            f"Expected fit keys {expected_keys}, got {tuple(sorted(fits.keys()))}"
        )

    raw_cases = list(revise_world_mod.cases(seed, n, tuple(delays)))
    cases_list = revise_eval_mod._validate_cases(raw_cases, n, delays)

    expert_by_key: Dict[CaseKey, Tuple[int, ...]] = {
        key: tuple(int(a) for a in revise_world_mod.expert_actions(key[1], key[2], key[3]))
        for key, _ in cases_list
    }

    records: List[Dict[str, Any]] = []
    records_by_policy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for arm in ARMS:
        for fseed in fit_seeds:
            fit_key = f"{arm}_{int(fseed)}"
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
                    "arm": arm,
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

    summary = {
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


def _write_outputs(out_dir: Path, result: Dict[str, Any]) -> None:
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    (out_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "revision.jsonl").open("w", encoding="utf-8") as fh:
        for row in result["records"]:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--root", type=Path, required=True, help="Directory with fitted params")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--held-out", action="store_true", required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {args.out}")

    import jax

    jax.config.update("jax_default_matmul_precision", "highest")
    fits = _load_feedback_fit().load_all(args.root)
    hashes = {k: read_action.param_fingerprint(p) for k, p in fits.items()}
    result = evaluate(
        fits=fits,
        seed=HELD_OUT_SEED,
        n=HELD_OUT_N,
        delays=HELD_OUT_DELAYS,
    )
    result["summary"]["param_fingerprints"] = hashes
    _write_outputs(args.out, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
