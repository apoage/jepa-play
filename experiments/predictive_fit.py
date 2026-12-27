"""Training script for action-conditioned JEPA vs supervised baseline (J600).

Trains both ``jepa`` and ``supervised`` arms from the same initialized
parameter tree and identical minibatch stream on the canonical training split.
Sibling modules ``jepa_play.predictive`` and ``experiments.predictive_world``
are imported lazily so unit tests can mock them via package attributes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax

ARMS: tuple[str, ...] = ("jepa", "supervised")
DEFAULT_SEEDS: tuple[int, ...] = (11, 12, 13)
DEFAULT_WIDTH: int = 112
DEFAULT_STEPS: int = 1500
DEFAULT_BATCH_SIZE: int = 128
DEFAULT_LR: float = 0.001
DEFAULT_EMA_DECAY: float = 0.99
DEFAULT_REPORT_STEPS: tuple[int, ...] = (0, 100, 500, 1500)
DEFAULT_TRAIN_SEED_START: int = 598000
DEFAULT_TRAIN_SEED_END: int = 598511
DEFAULT_TRAIN_DELAYS: tuple[int, ...] = (1, 2)
DEFAULT_TRAIN_LAYOUTS: tuple[int, ...] = (0,)
FIXED_SUBSET_SIZE: int = 256


def _get_predictive():
    return importlib.import_module("jepa_play.predictive")


def _get_world():
    return importlib.import_module("experiments.predictive_world")


def _parse_int_list(raw: str) -> tuple[int, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError(f"Expected non-empty comma-separated int list, got {raw!r}")
    return tuple(int(item) for item in items)


def _count_params(tree: Mapping[str, Any]) -> int:
    return int(sum(int(np.asarray(v).size) for v in jax.tree_util.tree_leaves(tree)))


def _all_finite(tree: Mapping[str, Any]) -> bool:
    for leaf in jax.tree_util.tree_leaves(tree):
        if not bool(jnp.all(jnp.isfinite(leaf))):
            return False
    return True


def _slice_batch(data: Mapping[str, jnp.ndarray], indices: jnp.ndarray) -> dict[str, jnp.ndarray]:
    return {k: v[indices] for k, v in data.items()}


def _batch_hash(seed: int, n_train: int, steps: int, batch_size: int) -> str:
    """Deterministic SHA-256 hash of the minibatch index stream for a seed."""
    h = hashlib.sha256()
    root_key = jax.random.PRNGKey(seed + 1000)
    for step in range(steps):
        step_key = jax.random.fold_in(root_key, step)
        batch_key = step_key
        idx = np.asarray(
            jax.random.randint(batch_key, (batch_size,), 0, n_train),
            dtype=np.int32,
        )
        h.update(idx.tobytes())
    return h.hexdigest()


def _to_jax_dataset(raw: Mapping[str, Any]) -> dict[str, jnp.ndarray]:
    keys = ("x", "mask", "future", "goals", "labels", "seed", "delay", "layout", "order")
    return {k: jnp.asarray(raw[k]) for k in keys if k in raw}


def _make_fixed_subset(data: Mapping[str, jnp.ndarray], max_rows: int = FIXED_SUBSET_SIZE) -> dict[str, jnp.ndarray]:
    n_rows = int(data["x"].shape[0])
    size = min(n_rows, max_rows)
    return {k: v[:size] for k, v in data.items()}


def _save_npz(path: Path, params: Mapping[str, Any], target: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for k, v in params.items():
        arrays[f"p__{k}"] = np.asarray(v)
    for k, v in target.items():
        arrays[f"t__{k}"] = np.asarray(v)
    np.savez(path, **arrays)


def _checkpoint_steps(steps: int, report_steps: Sequence[int]) -> list[int]:
    pts = sorted({s for s in report_steps if 0 <= s <= steps} | {0, steps})
    return pts


def fit_single(
    *,
    arm: str,
    seed: int,
    width: int,
    data: Mapping[str, jnp.ndarray],
    subset: Mapping[str, jnp.ndarray],
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    ema_decay: float = DEFAULT_EMA_DECAY,
    report_steps: Sequence[int] = DEFAULT_REPORT_STEPS,
    predictive=None,
) -> dict[str, Any]:
    """Train one arm for one seed using JIT-compiled ``jax.lax.scan`` chunks."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    if predictive is None:
        predictive = _get_predictive()

    jax.config.update("jax_default_matmul_precision", "highest")

    n_train = int(data["x"].shape[0])
    if n_train <= 0:
        raise ValueError("Training dataset is empty")

    init_key = jax.random.PRNGKey(seed)
    params = predictive.init(init_key, width=width)
    target = predictive.initial_target(params)

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(params)

    root_key = jax.random.PRNGKey(seed + 1000)
    eval_key = jax.random.PRNGKey(seed + 2000)

    def eval_loss(p, t):
        return predictive.loss(p, t, subset, eval_key, arm=arm)

    eval_loss_jit = jax.jit(eval_loss)

    def step_fn(carry, step_idx):
        p, t, o_state = carry
        step_key = jax.random.fold_in(root_key, step_idx)
        batch_key, loss_key = step_key, jax.random.fold_in(step_key, 1)
        idx = jax.random.randint(batch_key, (batch_size,), 0, n_train)
        batch = _slice_batch(data, idx)

        def loss_fn(curr_p):
            return predictive.loss(curr_p, t, batch, loss_key, arm=arm)

        _, grads = jax.value_and_grad(loss_fn)(p)
        updates, new_o_state = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        new_t = predictive.update_target(t, new_p, decay=ema_decay)
        return (new_p, new_t, new_o_state), None

    def run_chunk(p, t, o_state, step_ids):
        (new_p, new_t, new_o_state), _ = jax.lax.scan(step_fn, (p, t, o_state), step_ids)
        return new_p, new_t, new_o_state

    run_chunk_jit = jax.jit(run_chunk)

    pts = _checkpoint_steps(steps, report_steps)
    losses: dict[str, float] = {}
    loss_0 = float(eval_loss_jit(params, target))
    if not np.isfinite(loss_0):
        raise FloatingPointError(f"Non-finite initial loss for arm={arm} seed={seed}: {loss_0}")
    losses["0"] = loss_0

    for start_step, end_step in zip(pts[:-1], pts[1:]):
        if end_step > start_step:
            step_ids = jnp.arange(start_step, end_step, dtype=jnp.int32)
            params, target, opt_state = run_chunk_jit(params, target, opt_state, step_ids)
        cur_loss = float(eval_loss_jit(params, target))
        if not np.isfinite(cur_loss):
            raise FloatingPointError(
                f"Non-finite loss at step={end_step} for arm={arm} seed={seed}: {cur_loss}"
            )
        losses[str(end_step)] = cur_loss

    params_finite = _all_finite(params)
    target_finite = _all_finite(target)
    if not (params_finite and target_finite):
        raise FloatingPointError(
            f"Non-finite weights after training arm={arm} seed={seed}: "
            f"params_finite={params_finite} target_finite={target_finite}"
        )

    return {
        "arm": arm,
        "seed": int(seed),
        "width": int(width),
        "params": params,
        "target": target,
        "losses": losses,
        "finite": True,
        "param_count": _count_params(params),
        "target_param_count": _count_params(target),
        "n_train": n_train,
    }


def run_fit(
    out_dir: str | Path,
    *,
    width: int = DEFAULT_WIDTH,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    arms: Sequence[str] = ARMS,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    ema_decay: float = DEFAULT_EMA_DECAY,
    train_seed_start: int = DEFAULT_TRAIN_SEED_START,
    train_seed_end: int = DEFAULT_TRAIN_SEED_END,
    train_delays: Sequence[int] = DEFAULT_TRAIN_DELAYS,
    train_layouts: Sequence[int] = DEFAULT_TRAIN_LAYOUTS,
    report_steps: Sequence[int] = DEFAULT_REPORT_STEPS,
    predictive=None,
    world=None,
) -> dict[str, Any]:
    """Build training world, fit both arms across seeds, and save outputs without overwrite."""
    out_path = Path(out_dir)
    metrics_path = out_path / "metrics.json"
    if metrics_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing metrics: {metrics_path}")
    for arm in arms:
        for seed in seeds:
            ckpt_path = out_path / arm / f"{seed}.npz"
            if ckpt_path.exists():
                raise FileExistsError(f"Refusing to overwrite existing checkpoint: {ckpt_path}")

    if predictive is None:
        predictive = _get_predictive()
    if world is None:
        world = _get_world()

    train_seeds = list(range(train_seed_start, train_seed_end + 1))
    raw_train = world.build(train_seeds, list(train_delays), list(train_layouts))
    data = _to_jax_dataset(raw_train)
    subset = _make_fixed_subset(data, FIXED_SUBSET_SIZE)
    n_train = int(data["x"].shape[0])

    batch_hashes = {
        str(seed): _batch_hash(seed, n_train, steps, batch_size)
        for seed in seeds
    }

    runs: dict[str, dict[str, Any]] = {arm: {} for arm in arms}
    for arm in arms:
        for seed in seeds:
            result = fit_single(
                arm=arm,
                seed=seed,
                width=width,
                data=data,
                subset=subset,
                steps=steps,
                batch_size=batch_size,
                lr=lr,
                ema_decay=ema_decay,
                report_steps=report_steps,
                predictive=predictive,
            )
            ckpt_path = out_path / arm / f"{seed}.npz"
            _save_npz(ckpt_path, result["params"], result["target"])
            runs[arm][str(seed)] = {
                "seed": int(seed),
                "width": int(width),
                "losses": result["losses"],
                "finite": result["finite"],
                "batch_hash": batch_hashes[str(seed)],
                "param_count": result["param_count"],
                "target_param_count": result["target_param_count"],
                "n_train": result["n_train"],
                "checkpoint": str(ckpt_path),
            }

    metrics: dict[str, Any] = {
        "config": {
            "width": int(width),
            "seeds": [int(s) for s in seeds],
            "arms": list(arms),
            "steps": int(steps),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "ema_decay": float(ema_decay),
            "precision": "highest",
            "report_steps": list(_checkpoint_steps(steps, report_steps)),
            "train_seed_start": int(train_seed_start),
            "train_seed_end": int(train_seed_end),
            "train_delays": [int(d) for d in train_delays],
            "train_layouts": [int(l) for l in train_layouts],
            "fixed_subset_size": int(subset["x"].shape[0]),
        },
        "n_train": n_train,
        "batch_hashes": batch_hashes,
        "runs": runs,
    }

    out_path.mkdir(parents=True, exist_ok=True)
    if metrics_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing metrics: {metrics_path}")
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit JEPA and supervised arms (J600).")
    parser.add_argument("--out", required=True, help="Output directory for checkpoints and metrics.json")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Model width (default: 112)")
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated training seeds (default: 11,12,13)",
    )
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Optimizer steps per arm/seed")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Minibatch size")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Adam learning rate")
    parser.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY, help="EMA target decay")
    parser.add_argument("--train-seed-start", type=int, default=DEFAULT_TRAIN_SEED_START)
    parser.add_argument("--train-seed-end", type=int, default=DEFAULT_TRAIN_SEED_END)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_fit(
        out_dir=args.out,
        width=args.width,
        seeds=_parse_int_list(args.seeds),
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        ema_decay=args.ema_decay,
        train_seed_start=args.train_seed_start,
        train_seed_end=args.train_seed_end,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
