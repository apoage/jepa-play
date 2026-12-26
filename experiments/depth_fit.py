"""J343-depth-fit: Repeated-read vs equal-budget timing fit and evaluation harness.

Compares two arms (``mixed`` and ``timing``) initialized from J334 ``plastic``
(J330 ``transfer`` init, J273 comparison rows frozen, ``h0`` projection,
fits ``2501..2503``, FP32, Adam 0.003, 16 epochs, batch 64).

Lazily imports ``experiments.depth_batch`` inside ``fit`` and ``evaluate``.

CLI:
    python -m experiments.depth_fit fit ROOT
    python -m experiments.depth_fit evaluate ROOT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import control_traces as j264
from experiments import live_policy, protect_operation, revision_eval, revision_fit
from jepa_play import read_action

EXPERIMENT_ID: str = "J343-depth-fit"
ARMS: Tuple[str, ...] = ("mixed", "timing")
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(342000, 342028))
FRESH_SEEDS: Tuple[int, ...] = tuple(range(342100, 342132))
J313_COUNT: int = 1536
LIVE_CASES_PER_SEED: int = 128
LIVE_CASES_PER_GROUP: int = live_policy.CASES_PER_GROUP  # 32


def _import_depth_batch() -> Any:
    from experiments import depth_batch

    return depth_batch


def config(arm: str) -> Dict[str, Any]:
    """Return ``revision_fit`` kwargs for ``arm``."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    cfg = protect_operation.config("plastic")
    cfg["experiment_id"] = f"J343-{arm}"
    cfg["train_seeds"] = TRAIN_SEEDS
    cfg["train_modes"] = ("j313", arm)
    return cfg


def precheck_live_first_seed(
    params: Mapping[str, jax.Array],
    batch: j264.TrainingBatch,
    *,
    offset: int = J313_COUNT,
    cases_per_seed: int = LIVE_CASES_PER_SEED,
    cases_per_group: int = LIVE_CASES_PER_GROUP,
) -> int:
    """Count complete teacher-forced exact groups on the first live seed in ``batch``."""
    end = offset + cases_per_seed
    n_examples = int(batch.observations.shape[0])
    if offset < 0 or cases_per_seed <= 0 or cases_per_group <= 0 or end > n_examples:
        raise ValueError(
            f"Invalid precheck slice [{offset}:{end}] for batch of {n_examples} examples"
        )
    if cases_per_seed % cases_per_group != 0:
        raise ValueError(
            f"cases_per_seed ({cases_per_seed}) must be divisible by "
            f"cases_per_group ({cases_per_group})"
        )

    obs = jnp.asarray(batch.observations[offset:end], dtype=jnp.float32)
    actions = np.asarray(batch.actions[offset:end], dtype=np.int32)
    valid = np.asarray(batch.valid[offset:end], dtype=bool)
    num_steps = obs.shape[1]

    def _scan_step(state: jax.Array, obs_t: jax.Array) -> Tuple[jax.Array, jax.Array]:
        out = jax.vmap(lambda o, s: read_action.step(params, o, s))(obs_t, state)
        return out.state, jnp.argmax(out.logits, axis=-1)

    h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
    init_state = jnp.broadcast_to(h0[None, :], (cases_per_seed, h0.shape[0]))
    _, preds_t = jax.lax.scan(_scan_step, init_state, jnp.swapaxes(obs, 0, 1))
    preds = np.asarray(jnp.swapaxes(preds_t, 0, 1))

    exact = np.all(np.where(valid, preds == actions, True), axis=1)
    num_groups = cases_per_seed // cases_per_group
    grouped = exact.reshape(num_groups, cases_per_group)
    return int(np.sum(np.all(grouped, axis=1)))


def fit(
    root: Path,
    *,
    batch_fn: Optional[Callable[[str], j264.TrainingBatch]] = None,
    fit_seeds: Sequence[int] = revision_fit.FIT_SEEDS,
    epochs: int = revision_fit.DEFAULT_EPOCHS,
    batch_size: int = revision_fit.DEFAULT_BATCH_SIZE,
    lr: float = revision_fit.DEFAULT_LR,
    precheck_offset: int = J313_COUNT,
    precheck_cases_per_seed: int = LIVE_CASES_PER_SEED,
    precheck_cases_per_group: int = LIVE_CASES_PER_GROUP,
) -> Dict[str, Any]:
    """Precheck initial states, verify shared fingerprints, and fit both arms."""
    root = Path(root)
    if batch_fn is None:
        batch_fn = _import_depth_batch().training_batch

    batches: Dict[str, j264.TrainingBatch] = {arm: batch_fn(arm) for arm in ARMS}
    if not np.array_equal(batches["mixed"].valid, batches["timing"].valid):
        raise ValueError("Mismatched episode lengths between training arms")
    batch_hashes: Dict[str, str] = {
        arm: revision_fit.batch_hash(batches[arm]) for arm in ARMS
    }
    root.mkdir(exist_ok=False, parents=True)

    counts: Dict[str, Dict[int, int]] = {}
    fingerprints: Dict[str, Dict[int, str]] = {}
    for arm in ARMS:
        init_fn = config(arm)["initializer"]
        arm_counts: Dict[int, int] = {}
        arm_fps: Dict[int, str] = {}
        for seed in fit_seeds:
            params = init_fn(int(seed))
            arm_counts[int(seed)] = precheck_live_first_seed(
                params,
                batches[arm],
                offset=precheck_offset,
                cases_per_seed=precheck_cases_per_seed,
                cases_per_group=precheck_cases_per_group,
            )
            arm_fps[int(seed)] = read_action.param_fingerprint(params)
        counts[arm] = arm_counts
        fingerprints[arm] = arm_fps

    ref_fps = fingerprints[ARMS[0]]
    for arm in ARMS[1:]:
        if fingerprints[arm] != ref_fps:
            raise RuntimeError(
                f"Initial fingerprint mismatch between {ARMS[0]!r} and {arm!r}"
            )

    initial_payload: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "batch_hashes": batch_hashes,
        "counts": {
            arm: {str(k): v for k, v in vals.items()} for arm, vals in counts.items()
        },
        "initial_fingerprints": {
            arm: {str(k): v for k, v in vals.items()}
            for arm, vals in fingerprints.items()
        },
    }
    (root / "initial.json").write_text(
        json.dumps(initial_payload, indent=2) + "\n", encoding="utf-8"
    )
    if any(n for values in counts.values() for n in values.values()):
        raise RuntimeError("Initial complete group, aborting before fitting")

    manifests: Dict[str, Any] = {}
    for arm in ARMS:
        manifests[arm] = revision_fit.run_fit(
            root / arm,
            batch=batches[arm],
            fit_seeds=fit_seeds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            **config(arm),
        )
    return manifests


def evaluate(
    root: Path,
    *,
    batch_fn: Optional[Callable[[str], j264.TrainingBatch]] = None,
    seeds: Sequence[int] = FRESH_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = revision_eval.ALL_DELAY_PAIRS,
    double_eval_fn: Optional[Callable[..., Any]] = None,
    single_eval_fn: Optional[Callable[..., Any]] = None,
) -> None:
    """Load verified checkpoints for both arms and run double and single evaluations."""
    root = Path(root)
    if batch_fn is None:
        batch_fn = _import_depth_batch().training_batch
    if double_eval_fn is None:
        double_eval_fn = live_policy.run_evaluation
    if single_eval_fn is None:
        single_eval_fn = revision_eval.run_evaluation

    for arm in ARMS:
        b_hash = revision_fit.batch_hash(batch_fn(arm))
        fits = revision_fit.load_frozen(
            root / arm,
            expected_batch_hash=b_hash,
            **config(arm),
        )
        double_eval_fn(fits, root / f"double-{arm}", seeds=seeds)
        single_eval_fn(
            fits,
            root / f"single-{arm}",
            seeds=seeds,
            delay_pairs=delay_pairs,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    with jax.default_matmul_precision("highest"):
        if args.phase == "fit":
            fit(args.root)
        else:
            evaluate(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
