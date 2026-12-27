"""J682-peak-fit: Peak-aware supervised fine-tuning on the compact JEPA core.

Reuses the J678 compact predictor+EMA swap via
``breadth_fit._load_compact_bundle`` and matches ``timing_fit.train_policy``
exactly (optimizer, initialization, batch order, frozen rows, h0 clipping,
precision) except for the learning objective:

    loss = 0.5 * mean_ce + 0.5 * peak_ce

where ``mean_ce`` is the original masked token mean cross-entropy and
``peak_ce`` is the mean over valid episodes (episodes with at least one valid
token) of the maximum valid token cross-entropy per episode.

Trains only the ``wide`` condition (seeds ``640000..640127`` x 2 epochs) for
``rotated_2901``, ``rotated_2902``, ``rotated_2903``.
Writes ``OUT/wide/<name>.npz`` and ``OUT/metrics.json``.

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.peak_fit \\
        --base DIR --predictive DIR --fit DIR --compact J674_OUT --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

EXPERIMENT_ID: str = "J682-peak-fit"
FAMILY: str = "visibility"
ARM: str = "normal"
COMPACT_SOURCE: str = "augmented"
CONDITION: str = "wide"
PEAK_WEIGHT: float = 0.5

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
WIDE_SEEDS: Tuple[int, ...] = tuple(range(640000, 640128))
WIDE_EPOCHS: int = 2
BATCH_SIZE: int = 64
LEARNING_RATE: float = 3e-4
COMPACT_STATE_SIZE: int = 71
H0_CLIP: float = 1.0


def _get_breadth_fit() -> Any:
    from experiments import breadth_fit

    return breadth_fit


def _get_timing_fit() -> Any:
    from experiments import timing_fit

    return timing_fit


def _get_timing_batch() -> Any:
    from experiments import timing_batch

    return timing_batch


def _get_visibility_cell() -> Any:
    from experiments import visibility_cell

    return visibility_cell


def peak_masked_loss(
    logits_bt: jax.Array,
    act_b: jax.Array,
    valid_b: jax.Array,
    *,
    peak_weight: float = PEAK_WEIGHT,
) -> jax.Array:
    """Compute ``(1 - peak_weight) * mean_ce + peak_weight * peak_ce``.

    Padded positions (``~valid_b``) and entirely masked episodes are ignored,
    with finite zero gradients on masked positions.
    """
    token_ce = optax.softmax_cross_entropy_with_integer_labels(logits_bt, act_b)
    mask = valid_b.astype(jnp.float32)
    mean_ce = jnp.sum(token_ce * mask) / jnp.maximum(jnp.sum(mask), 1.0)

    if peak_weight == 0.0:
        return mean_ce

    # Cross-entropy is >= 0, so -1.0 is strictly below every valid token CE
    # and keeps gradients finite without -inf.
    safe_ce = jnp.where(valid_b, token_ce, -1.0)
    ep_max = jnp.max(safe_ce, axis=1)
    ep_valid = jnp.any(valid_b, axis=1).astype(jnp.float32)
    ep_max_valid = jnp.where(ep_valid > 0.0, ep_max, 0.0)
    peak_ce = jnp.sum(ep_max_valid * ep_valid) / jnp.maximum(jnp.sum(ep_valid), 1.0)

    return (1.0 - peak_weight) * mean_ce + peak_weight * peak_ce


def train_policy(
    bundle: Mapping[str, Any],
    batch: Mapping[str, Any],
    *,
    fit_seed: int,
    epochs: int = WIDE_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    peak_weight: float = PEAK_WEIGHT,
) -> Tuple[Dict[str, jax.Array], jax.Array, Dict[str, Any]]:
    """Fine-tune ``bundle['base']`` and ``bundle['read_map']`` on ``batch``.

    Matches ``timing_fit.train_policy`` exactly (optimizer, initialization,
    batch order, frozen rows, h0 clipping, highest precision) except for
    the peak-aware objective ``peak_masked_loss``.
    """
    tf = _get_timing_fit()
    cell = _get_visibility_cell()
    obs_np, act_np, valid_np = tf._validate_batch(batch)
    n_examples, seq_len, _ = obs_np.shape

    base_init = {
        k: jnp.asarray(v, dtype=jnp.float32) for k, v in bundle["base"].items()
    }
    pred_params = {
        k: jnp.asarray(v, dtype=jnp.float32) for k, v in bundle["params"].items()
    }
    target_params = {
        k: jnp.asarray(v, dtype=jnp.float32) for k, v in bundle["target"].items()
    }
    read_map_init = jnp.asarray(bundle["read_map"], dtype=jnp.float32)

    trainable = {"base": base_init, "read_map": read_map_init}
    optimizer = optax.adam(learning_rate=learning_rate)
    opt_state = optimizer.init(trainable)

    def _loss_fn(
        tr: Dict[str, Any],
        obs_b: jax.Array,
        act_b: jax.Array,
        valid_b: jax.Array,
    ) -> jax.Array:
        b_size = obs_b.shape[0]
        h0 = cell.initial_state(tr["base"], pred_params)
        init_state = jnp.broadcast_to(h0[None, :], (b_size, h0.shape[0]))

        def _scan_step(
            state: jax.Array, obs_t: jax.Array
        ) -> Tuple[jax.Array, jax.Array]:
            step_out = cell.step(
                tr["base"],
                pred_params,
                target_params,
                tr["read_map"],
                obs_t,
                state,
                arm=ARM,
            )
            return step_out.state, step_out.logits

        obs_tb = jnp.swapaxes(obs_b, 0, 1)  # [T, B, D]
        _, logits_tb = jax.lax.scan(_scan_step, init_state, obs_tb)
        logits_bt = jnp.swapaxes(logits_tb, 0, 1)  # [B, T, C]
        return peak_masked_loss(logits_bt, act_b, valid_b, peak_weight=peak_weight)

    @jax.jit
    def _update(
        tr: Dict[str, Any],
        o_state: optax.OptState,
        obs_b: jax.Array,
        act_b: jax.Array,
        valid_b: jax.Array,
    ) -> Tuple[Dict[str, Any], optax.OptState, jax.Array]:
        loss, grads = jax.value_and_grad(_loss_fn)(tr, obs_b, act_b, valid_b)
        grads = {
            "base": tf._zero_frozen_base_grads(grads["base"]),
            "read_map": grads["read_map"],
        }
        updates, new_o_state = optimizer.update(grads, o_state, tr)
        new_tr = optax.apply_updates(tr, updates)
        if "h0" in new_tr["base"]:
            new_base = dict(new_tr["base"])
            new_base["h0"] = jnp.clip(new_base["h0"], -H0_CLIP, H0_CLIP)
            new_tr = {"base": new_base, "read_map": new_tr["read_map"]}
        return new_tr, new_o_state, loss

    rng = np.random.default_rng(10000 + int(fit_seed))
    epoch_losses = []
    total_steps = 0
    total_valid_tokens = 0

    with jax.default_matmul_precision("highest"):
        for _epoch in range(int(epochs)):
            perm = rng.permutation(n_examples)
            loss_sum = 0.0
            valid_sum = 0
            for start in range(0, n_examples, int(batch_size)):
                idx = perm[start : start + int(batch_size)]
                obs_b = jnp.asarray(obs_np[idx], dtype=jnp.float32)
                act_b = jnp.asarray(act_np[idx], dtype=jnp.int32)
                valid_b = jnp.asarray(valid_np[idx], dtype=bool)
                trainable, opt_state, loss = _update(
                    trainable, opt_state, obs_b, act_b, valid_b
                )
                n_val = int(valid_np[idx].sum())
                loss_sum += float(loss) * n_val
                valid_sum += n_val
                total_steps += 1
            total_valid_tokens += valid_sum
            epoch_losses.append(loss_sum / max(valid_sum, 1))

    metrics: Dict[str, Any] = {
        "fit_seed": int(fit_seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "peak_weight": float(peak_weight),
        "n_examples": int(n_examples),
        "seq_len": int(seq_len),
        "total_steps": int(total_steps),
        "total_valid_tokens": int(total_valid_tokens),
        "epoch_losses": epoch_losses,
        "final_loss": float(epoch_losses[-1]) if epoch_losses else None,
    }
    return trainable["base"], trainable["read_map"], metrics


def run_peak_fit(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    compact_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    wide_seeds: Sequence[int] = WIDE_SEEDS,
    wide_epochs: int = WIDE_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    peak_weight: float = PEAK_WEIGHT,
    compact_source: str = COMPACT_SOURCE,
    expected_h0_size: int = COMPACT_STATE_SIZE,
) -> Dict[str, Any]:
    """Run J682 peak-aware fine-tuning (wide condition only) for all policies."""
    bf = _get_breadth_fit()
    tf = _get_timing_fit()
    tb = _get_timing_batch()

    out_path = Path(out_dir)
    bf._refuse_overwrite(out_path)

    seeds_tuple = tuple(int(s) for s in wide_seeds)
    batch = tb.build(seeds=seeds_tuple)

    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / CONDITION).mkdir(parents=True, exist_ok=True)

    policies_summary: Dict[str, Dict[str, Any]] = {CONDITION: {}}
    saved_paths: Dict[str, Dict[str, str]] = {CONDITION: {}}
    compact_h0_sizes: Dict[str, int] = {}

    for name in expected_names:
        name_str = str(name)
        fit_seed = tf._fit_seed_from_name(name_str)
        bundle, h0_size = bf._load_compact_bundle(
            base_dir,
            predictive_dir,
            fit_dir,
            compact_dir,
            name_str,
            compact_source=compact_source,
            expected_h0_size=expected_h0_size,
        )
        compact_h0_sizes[name_str] = h0_size

        trained_base, trained_rm, metrics = train_policy(
            bundle,
            batch,
            fit_seed=fit_seed,
            epochs=wide_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            peak_weight=peak_weight,
        )
        metrics["compact_source"] = compact_source
        metrics["compact_h0_size"] = h0_size
        metrics["n_seeds"] = len(seeds_tuple)
        npz_path = out_path / CONDITION / f"{name_str}.npz"
        tf._save_policy_npz(npz_path, trained_base, trained_rm)
        policies_summary[CONDITION][name_str] = metrics
        saved_paths[CONDITION][name_str] = str(npz_path)

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "family": FAMILY,
        "compact_source": compact_source,
        "expected_h0_size": int(expected_h0_size),
        "compact_h0_sizes": compact_h0_sizes,
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "peak_weight": float(peak_weight),
        "conditions": {
            CONDITION: {
                "n_seeds": len(seeds_tuple),
                "seed_start": int(seeds_tuple[0]) if seeds_tuple else None,
                "seed_end": int(seeds_tuple[-1]) if seeds_tuple else None,
                "epochs": int(wide_epochs),
            }
        },
        "policies": policies_summary,
        "paths": saved_paths,
    }
    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.peak_fit",
        description=f"{EXPERIMENT_ID} peak-aware fine-tuning (wide condition).",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _get_breadth_fit()._refuse_overwrite(args.out)
    result = run_peak_fit(
        args.base,
        args.predictive,
        args.fit,
        args.compact,
        out_dir=args.out,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
