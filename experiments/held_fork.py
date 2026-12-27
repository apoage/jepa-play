"""J564-held-fork: Forced-prefix fork-choice audit for J555 delayed-goal fits.

Evaluates final J555/J556 checkpoints (joint and detached arms, three fits each)
at d=1 on forced expert prefixes t=0..4 (strictly no post-fork inputs) for:
  - train seeds 555000..555063 (64 identities)
  - test seeds 556000..556031 (32 identities)
  - orders (0, 1), goals (0, 1), variants ("early", "late")

Also runs a fixed-goal control on variant="late" that replaces each goal=1
observation vector at t=4 with the matching goal=0 vector within the same
(seed, order) pair, verifying identical t=4 logits across goals and zero
both-goal pair solves.

All 7 logits are unmasked. Uses highest FP32 matmul precision via
``reveal_fit.scan_policy`` and loads checkpoints via
``reveal_eval.load_arm_policies``.

CLI:
    python -m experiments.held_fork --fit FIT --out NEWDIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import reveal_batch, reveal_eval, reveal_fit
from experiments.branch_env import INSPECT_0, INSPECT_1

EXPERIMENT_ID: str = "J564-held-fork"
ARMS: Tuple[str, ...] = reveal_eval.ARMS
POLICIES: Tuple[str, ...] = reveal_eval.POLICIES
TRAIN_SEEDS: Tuple[int, ...] = tuple(reveal_batch.DEFAULT_SEEDS)
TEST_SEEDS: Tuple[int, ...] = tuple(reveal_eval.TEST_SEEDS)
ORDERS: Tuple[int, ...] = reveal_batch.ORDERS
GOALS: Tuple[int, ...] = reveal_batch.GOALS
ALL_VARIANTS: Tuple[str, ...] = reveal_batch.VARIANTS
VARIANTS: Tuple[str, ...] = ("early", "late")
FORK_TIME: int = reveal_batch.FORK_TIME  # 4
PREFIX_LEN: int = FORK_TIME + 1  # 5 (t=0..4 inclusive; no post-fork inputs)
NUM_ACTIONS: int = 7


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def build_variant_slices(
    seeds: Sequence[int],
    *,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build forced-prefix slices from ``reveal_batch.build`` and verify ordering.

    Returns a mapping ``variant -> dict`` for ``"early"`` and ``"late"`` with keys:
      - ``obs_prefix``: float32[N, 5, 78] (t=0..4 only)
      - ``target``: int32[N] (fork action at t=4)
      - ``seeds``: int32[N]
      - ``orders``: int32[N]
      - ``goals``: int32[N]
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    batch = reveal_batch.build(seed_list)
    obs = batch["obs"]
    actions = batch["actions"]
    valid = batch["valid"]

    n_all_variants = len(ALL_VARIANTS)
    expected_total = len(seed_list) * len(orders) * len(goals) * n_all_variants
    if obs.shape[0] != expected_total:
        raise ValueError(
            f"Unexpected batch size {obs.shape[0]}, expected {expected_total}"
        )

    slices: Dict[str, Dict[str, np.ndarray]] = {}
    for variant in VARIANTS:
        v_idx = ALL_VARIANTS.index(variant)
        indices = []
        meta_seeds = []
        meta_orders = []
        meta_goals = []

        for s_i, seed in enumerate(seed_list):
            for o_i, order in enumerate(orders):
                for g_i, goal in enumerate(goals):
                    idx = (
                        ((s_i * len(orders) + o_i) * len(goals) + g_i) * n_all_variants
                        + v_idx
                    )
                    expected_action = INSPECT_0 if (order == goal) else INSPECT_1
                    if not bool(valid[idx, FORK_TIME]):
                        raise ValueError(
                            f"Invalid fork step at idx={idx} seed={seed} order={order} "
                            f"goal={goal} variant={variant}"
                        )
                    actual_action = int(actions[idx, FORK_TIME])
                    if actual_action != expected_action:
                        raise ValueError(
                            f"Ordering mismatch at idx={idx} seed={seed} order={order} "
                            f"goal={goal} variant={variant}: action={actual_action} "
                            f"!= expected={expected_action}"
                        )
                    indices.append(idx)
                    meta_seeds.append(seed)
                    meta_orders.append(order)
                    meta_goals.append(goal)

        idx_arr = np.asarray(indices, dtype=np.int64)
        obs_prefix = np.array(obs[idx_arr, :PREFIX_LEN, :], dtype=np.float32, copy=True)
        target = np.array(actions[idx_arr, FORK_TIME], dtype=np.int32, copy=True)

        slices[variant] = {
            "obs_prefix": obs_prefix,
            "target": target,
            "seeds": np.asarray(meta_seeds, dtype=np.int32),
            "orders": np.asarray(meta_orders, dtype=np.int32),
            "goals": np.asarray(meta_goals, dtype=np.int32),
        }

    return slices


def build_late_control(late_slice: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Replace goal=1 t=4 observation with matching goal=0 vector within each (seed, order)."""
    obs_prefix = np.array(late_slice["obs_prefix"], dtype=np.float32, copy=True)
    target = np.array(late_slice["target"], dtype=np.int32, copy=True)
    seeds = late_slice["seeds"]
    orders = late_slice["orders"]
    goals = late_slice["goals"]

    pair_to_g0: Dict[Tuple[int, int], int] = {}
    for i in range(obs_prefix.shape[0]):
        if int(goals[i]) == 0:
            pair_to_g0[(int(seeds[i]), int(orders[i]))] = i

    for i in range(obs_prefix.shape[0]):
        if int(goals[i]) == 1:
            g0_i = pair_to_g0[(int(seeds[i]), int(orders[i]))]
            obs_prefix[i, FORK_TIME, :] = obs_prefix[g0_i, FORK_TIME, :]
            if not np.array_equal(obs_prefix[i], obs_prefix[g0_i]):
                raise ValueError(
                    f"Late control prefix mismatch for seed={int(seeds[i])} "
                    f"order={int(orders[i])}"
                )

    return {
        "obs_prefix": obs_prefix,
        "target": target,
        "seeds": np.array(seeds, dtype=np.int32, copy=True),
        "orders": np.array(orders, dtype=np.int32, copy=True),
        "goals": np.array(goals, dtype=np.int32, copy=True),
    }


def eval_prefix_logits(
    params: Mapping[str, jax.Array],
    obs_prefix: np.ndarray,
) -> np.ndarray:
    """Scan policy on prefix t=0..4 only under highest FP32 precision.

    Returns unmasked t=4 logits as float32[N, 7].
    """
    if obs_prefix.shape[1] != PREFIX_LEN:
        raise ValueError(
            f"obs_prefix must have length {PREFIX_LEN} (no post-fork inputs), "
            f"got {obs_prefix.shape[1]}"
        )
    obs_j = jnp.asarray(obs_prefix, dtype=jnp.float32)
    with jax.default_matmul_precision("highest"):
        _, logits = reveal_fit.scan_policy(params, obs_j)
    t4_logits = np.asarray(logits[:, FORK_TIME, :], dtype=np.float32)
    if t4_logits.shape != (obs_prefix.shape[0], NUM_ACTIONS):
        raise ValueError(
            f"Unexpected t4_logits shape {t4_logits.shape}, "
            f"expected {(obs_prefix.shape[0], NUM_ACTIONS)}"
        )
    if not bool(np.all(np.isfinite(t4_logits))):
        raise ValueError("Non-finite t4_logits encountered")
    return t4_logits


def score_fork_logits(
    t4_logits: np.ndarray,
    slice_data: Mapping[str, np.ndarray],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute per-case and both-goal pair-flip metrics from unmasked t=4 logits."""
    target = slice_data["target"]
    seeds = slice_data["seeds"]
    orders = slice_data["orders"]
    goals = slice_data["goals"]

    pred = np.argmax(t4_logits, axis=-1).astype(np.int32)
    correct = pred == target
    n_cases = int(target.shape[0])
    n_correct = int(np.sum(correct))

    pair_results: Dict[Tuple[int, int], Dict[int, Tuple[bool, np.ndarray]]] = {}
    for i in range(n_cases):
        key = (int(seeds[i]), int(orders[i]))
        pair_results.setdefault(key, {})[int(goals[i])] = (
            bool(correct[i]),
            t4_logits[i],
        )

    n_pairs = len(pair_results)
    n_pairs_both = 0
    all_logits_identical = True
    for key, goal_map in pair_results.items():
        if 0 not in goal_map or 1 not in goal_map:
            raise ValueError(f"Incomplete goal pair for {key}")
        c0, l0 = goal_map[0]
        c1, l1 = goal_map[1]
        if c0 and c1:
            n_pairs_both += 1
        if not np.array_equal(l0, l1):
            all_logits_identical = False

    metrics: Dict[str, Any] = {
        "n_cases": n_cases,
        "n_correct": n_correct,
        "acc": float(n_correct / n_cases) if n_cases else 0.0,
        "n_pairs": n_pairs,
        "n_pairs_both_correct": n_pairs_both,
        "pair_both_acc": float(n_pairs_both / n_pairs) if n_pairs else 0.0,
        "identical_goal_logits": bool(all_logits_identical),
    }
    artifact = {
        "logits": t4_logits.astype(np.float32, copy=False),
        "pred": pred,
        "target": target.astype(np.int32, copy=False),
        "correct": correct.astype(bool, copy=False),
        "seeds": seeds.astype(np.int32, copy=False),
        "orders": orders.astype(np.int32, copy=False),
        "goals": goals.astype(np.int32, copy=False),
    }
    return metrics, artifact


def run_held_fork(
    fit_dir: Path | str,
    out_dir: Path | str,
    *,
    arms: Sequence[str] = ARMS,
    policy_names: Sequence[str] = POLICIES,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    test_seeds: Sequence[int] = TEST_SEEDS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
) -> Dict[str, Any]:
    """Run J564 forced-prefix fork-choice audit and save NPZ + metrics.json."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    loaded: Dict[str, Dict[str, Dict[str, jax.Array]]] = {
        arm: reveal_eval.load_arm_policies(fit_dir, arm, policy_names=policy_names)
        for arm in arms
    }

    split_slices: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        "train": build_variant_slices(train_seeds, orders=orders, goals=goals),
        "test": build_variant_slices(test_seeds, orders=orders, goals=goals),
    }
    split_controls: Dict[str, Dict[str, np.ndarray]] = {
        "train": build_late_control(split_slices["train"]["late"]),
        "test": build_late_control(split_slices["test"]["late"]),
    }

    out_path.mkdir(parents=True, exist_ok=True)
    arms_metrics: Dict[str, Any] = {}
    all_controls_valid = True

    for arm in arms:
        arm_dict: Dict[str, Any] = {}
        for fit_name in policy_names:
            params = loaded[arm][fit_name]
            fit_dict: Dict[str, Any] = {}
            for split_name in ("train", "test"):
                split_dict: Dict[str, Any] = {}
                save_dir = out_path / arm / fit_name / split_name
                save_dir.mkdir(parents=True, exist_ok=True)

                for variant in VARIANTS:
                    s_data = split_slices[split_name][variant]
                    t4_logits = eval_prefix_logits(params, s_data["obs_prefix"])
                    m, artifact = score_fork_logits(t4_logits, s_data)
                    np.savez(save_dir / f"{variant}_t4_logits.npz", **artifact)
                    split_dict[variant] = m

                ctrl_data = split_controls[split_name]
                ctrl_logits = eval_prefix_logits(params, ctrl_data["obs_prefix"])
                ctrl_m, ctrl_artifact = score_fork_logits(ctrl_logits, ctrl_data)
                if not ctrl_m["identical_goal_logits"]:
                    raise RuntimeError(
                        f"Late control failed identical logits check: "
                        f"arm={arm} fit={fit_name} split={split_name}"
                    )
                if ctrl_m["n_pairs_both_correct"] != 0:
                    raise RuntimeError(
                        f"Late control solved both goals: "
                        f"arm={arm} fit={fit_name} split={split_name} "
                        f"count={ctrl_m['n_pairs_both_correct']}"
                    )
                ctrl_ok = (
                    ctrl_m["identical_goal_logits"]
                    and ctrl_m["n_pairs_both_correct"] == 0
                )
                all_controls_valid = all_controls_valid and ctrl_ok
                np.savez(save_dir / "late_control_t4_logits.npz", **ctrl_artifact)
                split_dict["late_control"] = ctrl_m

                fit_dict[split_name] = split_dict
            arm_dict[fit_name] = fit_dict
        arms_metrics[arm] = arm_dict

    payload: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "arms": list(arms),
        "policies": list(policy_names),
        "train_seeds": [int(s) for s in train_seeds],
        "test_seeds": [int(s) for s in test_seeds],
        "orders": [int(o) for o in orders],
        "goals": [int(g) for g in goals],
        "variants": list(VARIANTS),
        "fork_time": FORK_TIME,
        "prefix_len": PREFIX_LEN,
        "controls_valid": all_controls_valid,
        "results": arms_metrics,
    }

    metrics_path = out_path / "metrics.json"
    with metrics_path.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")

    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.held_fork",
        description=f"{EXPERIMENT_ID} forced-prefix fork-choice audit.",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Directory containing joint/ and detached/ rotated_290{1,2,3}.npz (J556 output).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for auditable t4 logits NPZ and metrics.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    payload = run_held_fork(args.fit, args.out)
    print(
        f"wrote metrics.json (controls_valid={payload['controls_valid']}) "
        f"to {args.out / 'metrics.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
