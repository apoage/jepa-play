"""Replay a shared latent operator on unfamiliar targets (J871 / J868)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import role_fit
from experiments import role_operator as op
from jepa_play import predictive

SLOTS = (3, 5, 8)
DEPTHS = (1, 2, 4, 8, 16)
SEEDS = (11, 12, 13)
FITTED_ARMS = ("jepa", "shuffled", "supervised", "authored-jepa")
CONTROL_ARMS = ("random", "authored")
ALL_ARMS = FITTED_ARMS + CONTROL_ARMS


def load_online_params(path: Path) -> dict[str, jnp.ndarray]:
    """Load online parameter arrays from a fit .npz file (excluding ema_* and losses)."""
    with np.load(path) as data:
        return {
            k: jnp.asarray(data[k], dtype=jnp.float32)
            for k in data.files
            if k != "losses" and not k.startswith("ema_")
        }


def make_control_params(seed: int) -> dict[str, dict[str, jnp.ndarray]]:
    """Reproduce frozen random and authored scorer controls on the seed's encoder."""
    k_init = jax.random.split(jax.random.PRNGKey(seed))[0]
    random_params = op.init(k_init)
    authored_params = role_fit.authored(random_params)
    return {"random": random_params, "authored": authored_params}


def _cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity [B, N, N] between row vectors of a and b."""
    an = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    bn = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    return np.einsum("bid,bjd->bij", an, bn)


def eval_arm_world(
    params: dict[str, jnp.ndarray],
    x: np.ndarray,
    flags: np.ndarray,
    correct: np.ndarray,
    depths: tuple[int, ...] = DEPTHS,
) -> dict[int, dict[str, np.ndarray | float | int | bool]]:
    """Roll out params without reset and evaluate assignment, action, and error at depths."""
    x_j = jnp.asarray(x, dtype=jnp.float32)
    b, n, _ = x.shape
    z0_j = predictive.encode(params, x_j)
    z0 = np.asarray(z0_j, dtype=np.float32)
    ch_std = z0.reshape(-1, z0.shape[-1]).std(axis=0).astype(np.float32)

    max_depth = max(depths)
    depth_set = set(depths)
    z_j = z0_j
    results: dict[int, dict[str, np.ndarray | float | int | bool]] = {}

    for t in range(max_depth):
        f_j = jnp.asarray(flags[t], dtype=jnp.float32)
        z_j = op.step(params, z_j, f_j)
        depth = t + 1
        if depth not in depth_set:
            continue

        z = np.asarray(z_j, dtype=np.float32)
        truth = np.asarray(correct[t], dtype=np.int32)  # [B, N]

        # Assignment by cosine similarity to initial online codes z0.
        cos_assign = _cosine_matrix(z, z0)
        pred_assign = np.argmax(cos_assign, axis=-1).astype(np.int32)
        assign_ok = np.all(pred_assign == truth, axis=-1)

        # Relative latent L2 error over all slots per world vs permuted true codes.
        z_true = z0[np.arange(b)[:, None], truth]
        diff_norm = np.linalg.norm((z - z_true).reshape(b, -1), axis=-1)
        true_norm = np.maximum(np.linalg.norm(z_true.reshape(b, -1), axis=-1), 1e-12)
        rel_err = (diff_norm / true_norm).astype(np.float32)

        # Action test: candidate 0 is STOP (identity, NOT a no-op step).
        # Candidate k (1..N-1) exchanges slot 0 with slot k via one operator step.
        cand_slot0 = [z[:, 0]]
        for k in range(1, n):
            f_swap = np.zeros((b, n), dtype=np.float32)
            f_swap[:, 0] = 1.0
            f_swap[:, k] = 1.0
            z_swap = np.asarray(op.step(params, z_j, jnp.asarray(f_swap)), dtype=np.float32)
            cand_slot0.append(z_swap[:, 0])
        cands = np.stack(cand_slot0, axis=1)  # [B, N, D]

        # Score candidate actions [B, N] for each goal object j [B, N].
        # scores[b, j, a] = cosine(cands[b, a], z0[b, j]).
        scores = _cosine_matrix(z0, cands)  # [B, N_goal, N_action]
        selected_action = np.argmax(scores, axis=-1).astype(np.int32)  # [B, N]
        # True action for goal j is the slot currently holding object j (0 == STOP).
        true_action = np.argsort(truth, axis=-1).astype(np.int32)
        action_ok = np.all(selected_action == true_action, axis=-1)

        wins = assign_ok & action_ok
        nonfinite = bool(
            not (
                np.isfinite(z0).all()
                and np.isfinite(z).all()
                and np.isfinite(ch_std).all()
                and np.isfinite(rel_err).all()
                and np.isfinite(scores).all()
            )
        )

        results[depth] = {
            "pred_assign": pred_assign,
            "selected_action": selected_action,
            "truth": truth,
            "true_action": true_action,
            "rel_err": rel_err,
            "ch_std": ch_std,
            "assign_ok": assign_ok,
            "action_ok": action_ok,
            "wins": wins,
            "assign_correct": int(assign_ok.sum()),
            "action_correct": int(action_ok.sum()),
            "win_count": int(wins.sum()),
            "batch": int(b),
            "median_rel_err": float(np.median(rel_err)),
            "mean_ch_std": float(np.mean(ch_std)),
            "nonfinite": nonfinite,
        }
    return results


def evaluate(
    fits_dir: Path,
    out_dir: Path,
    dev: bool = False,
    seeds: tuple[int, ...] = SEEDS,
    slots_list: tuple[int, ...] = SLOTS,
    depths: tuple[int, ...] = DEPTHS,
) -> dict:
    """Run full replay evaluation and write summary JSON and raw NPZ to out_dir."""
    if out_dir.exists():
        raise FileExistsError(f"Output path already exists: {out_dir}")

    batch = 4 if dev else 128
    max_depth = max(depths)
    rng = np.random.default_rng(11 if dev else 868500)

    datasets = {
        slots: role_fit.worlds(rng, batch, slots, max_depth)
        for slots in slots_list
    }

    summary: dict = {
        "dev": dev,
        "rng_seed": 11 if dev else 868500,
        "batch": batch,
        "slots": list(slots_list),
        "depths": list(depths),
        "seeds": list(seeds),
        "cells": {},
        "gates": {},
    }
    raw_arrays: dict[str, np.ndarray] = {}

    for seed in seeds:
        controls = make_control_params(seed)
        arm_params: dict[str, dict[str, jnp.ndarray]] = {}
        for arm in FITTED_ARMS:
            fit_path = fits_dir / f"{arm}-{seed}.npz"
            arm_params[arm] = load_online_params(fit_path)
        arm_params.update(controls)

        for arm, params in arm_params.items():
            for slots in slots_list:
                x, flags, correct = datasets[slots]
                cell_res = eval_arm_world(params, x, flags, correct, depths=depths)
                for depth, r in cell_res.items():
                    key = f"{arm}-s{seed}-n{slots}-d{depth}"
                    summary["cells"][key] = {
                        "arm": arm,
                        "seed": seed,
                        "slots": slots,
                        "depth": depth,
                        "batch": r["batch"],
                        "assign_correct": r["assign_correct"],
                        "action_correct": r["action_correct"],
                        "win_count": r["win_count"],
                        "median_rel_err": r["median_rel_err"],
                        "mean_ch_std": r["mean_ch_std"],
                        "nonfinite": r["nonfinite"],
                    }
                    raw_arrays[f"{key}__pred_assign"] = r["pred_assign"]
                    raw_arrays[f"{key}__selected_action"] = r["selected_action"]
                    raw_arrays[f"{key}__truth"] = r["truth"]
                    raw_arrays[f"{key}__true_action"] = r["true_action"]
                    raw_arrays[f"{key}__rel_err"] = r["rel_err"]
                    raw_arrays[f"{key}__ch_std"] = r["ch_std"]
                    raw_arrays[f"{key}__wins"] = r["wins"].astype(np.int32)

    # Evaluate J868 gates for JEPA arm.
    for seed in seeds:
        for slots in slots_list:
            for depth in depths:
                jepa_key = f"jepa-s{seed}-n{slots}-d{depth}"
                if jepa_key not in summary["cells"]:
                    continue
                jepa_cell = summary["cells"][jepa_key]
                gate = {
                    "zero_nonfinite": not jepa_cell["nonfinite"],
                    "mean_ch_std_gt_0_1": jepa_cell["mean_ch_std"] > 0.1,
                    "median_rel_err_lt_0_1": jepa_cell["median_rel_err"] < 0.1,
                    "wins_ge_122": jepa_cell["win_count"] >= 122,
                }
                if depth == 16:
                    for ctrl in ("shuffled", "random"):
                        ctrl_key = f"{ctrl}-s{seed}-n{slots}-d{depth}"
                        if ctrl_key in summary["cells"]:
                            diff = jepa_cell["win_count"] - summary["cells"][ctrl_key]["win_count"]
                            gate[f"margin_vs_{ctrl}_ge_25"] = diff >= 25
                            gate[f"margin_vs_{ctrl}"] = diff
                summary["gates"][jepa_key] = gate

    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (out_dir / "raw.npz").open("xb") as f:
        np.savez(f, **raw_arrays)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args(argv)
    with jax.default_matmul_precision("highest"):
        evaluate(args.fits, args.out, dev=args.dev)


if __name__ == "__main__":
    main()
