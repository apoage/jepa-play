"""J672-consult-eval: Closed-loop evaluation and independent scoring for consult_cell.

Evaluates learned and constant-gate consult policies (``base + read_map + gate_w``,
frozen JEPA) against their unmodified J621 initial checkpoints across early, late,
and never goal schedules.

Writes eight JSONL files and ``scores.json`` into a new output directory:
  - ``early.jsonl``: learned policy, early goal encoder, ``arm="normal"``
  - ``normal.jsonl``: learned policy, late goal encoder, ``arm="normal"``
  - ``reverse.jsonl``: learned policy, late goal encoder, ``arm="reverse"``
  - ``erased.jsonl``: learned policy, late goal encoder, ``arm="erased"``
  - ``untrained.jsonl``: original J621 policy, late goal encoder, ``arm="normal"``
  - ``untrained_early.jsonl``: original J621 policy, early goal encoder, ``arm="normal"``
  - ``never.jsonl``: learned policy, never goal encoder, ``arm="normal"``
  - ``constant.jsonl``: constant-gate policy, late goal encoder, ``arm="normal"``

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.consult_eval \\
        --base DIR --predictive DIR --fit J621 --trained J671 --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J672-consult-eval"
FAMILY: str = "visibility"
ARMS: Tuple[str, ...] = ("normal", "reverse", "erased")
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
EVAL_SEEDS: Tuple[int, ...] = tuple(range(672000, 672016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MEMORY_VARIANT: str = "feedback"

READ_MAP_KEY: str = "read_map"
READ_MAP_SHAPE: Tuple[int, int] = (7, 66)
GATE_W_KEY: str = "gate_w"
GATE_W_SHAPE: Tuple[int, int] = (33, 2)
FULL_STATE_SIZE: int = 144

MIN_GROUP_MARGIN_PER_DELAY: int = 15

BASE_FILE_NAMES: Dict[str, str] = {
    "early": "early.jsonl",
    "normal": "normal.jsonl",
    "reverse": "reverse.jsonl",
    "erased": "erased.jsonl",
    "untrained": "untrained.jsonl",
    "untrained_early": "untrained_early.jsonl",
}
EXTRA_FILE_NAMES: Dict[str, str] = {
    "never": "never.jsonl",
    "constant": "constant.jsonl",
}
FILE_NAMES: Dict[str, str] = {**BASE_FILE_NAMES, **EXTRA_FILE_NAMES}
SCORES_FILE: str = "scores.json"

SCHEDULE: Tuple[Tuple[str, str, str, str], ...] = (
    ("early", "learned", "early", "normal"),
    ("normal", "learned", "late", "normal"),
    ("reverse", "learned", "late", "reverse"),
    ("erased", "learned", "late", "erased"),
    ("untrained", "orig", "late", "normal"),
    ("untrained_early", "orig", "early", "normal"),
    ("never", "learned", "never", "normal"),
    ("constant", "constant", "late", "normal"),
)


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def _get_timing_eval() -> Any:
    from experiments import timing_eval

    return timing_eval


def _get_consult_cell() -> Any:
    from experiments import consult_cell

    return consult_cell


def _get_feedback_eval() -> Any:
    from experiments import feedback_eval

    return feedback_eval


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_memory_world() -> Any:
    from experiments import memory_world

    return memory_world


def _get_memory_replay() -> Any:
    from experiments import memory_replay

    return memory_replay


def _get_joint_goal_score() -> Any:
    from experiments import joint_goal_score

    return joint_goal_score


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _validate_fp32_array(
    arr: np.ndarray,
    *,
    key: str,
    npz_path: Path,
    expected_shape: Tuple[int, ...],
) -> np.ndarray:
    if arr.dtype == object:
        raise ValueError(f"Object dtype disallowed for {key!r} in {npz_path}")
    if arr.dtype != np.float32:
        raise ValueError(
            f"Expected float32 for {key!r} in {npz_path}, got {arr.dtype}"
        )
    if arr.shape != expected_shape:
        raise ValueError(
            f"Shape mismatch for {key!r} in {npz_path}: "
            f"expected {expected_shape}, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in {key!r} from {npz_path}")
    return arr


def load_trained_bundle(
    trained_dir: Path | str,
    kind: str,
    name: str,
    original_bundle: Mapping[str, Any],
    *,
    full_state_size: int = FULL_STATE_SIZE,
    read_map_shape: Tuple[int, int] = READ_MAP_SHAPE,
    gate_w_shape: Tuple[int, int] = GATE_W_SHAPE,
) -> Dict[str, Any]:
    """Load and validate a trained ``base + read_map + gate_w`` checkpoint NPZ.

    Loads from ``trained_dir/{kind}/{name}.npz``, validates exact keys, shapes,
    FP32 dtype (no object dtype), finiteness, frozen ``w1``/``b1`` alignment rows,
    and recomputes ``h0`` via ``consult_cell.initial_state``.
    """
    npz_path = Path(trained_dir) / str(kind) / f"{name}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing trained checkpoint: {npz_path}")

    orig_base = original_bundle["base"]
    expected_base_keys = sorted(orig_base.keys())
    expected_keys = sorted(expected_base_keys + [READ_MAP_KEY, GATE_W_KEY])

    with np.load(npz_path, allow_pickle=False) as data:
        actual_keys = sorted(data.files)
        if actual_keys != expected_keys:
            raise ValueError(
                f"Key mismatch in {npz_path}: expected {expected_keys}, got {actual_keys}"
            )

        new_base: Dict[str, jax.Array] = {}
        for k in expected_base_keys:
            exp_shape = tuple(np.asarray(orig_base[k]).shape)
            arr = _validate_fp32_array(
                np.asarray(data[k]),
                key=k,
                npz_path=npz_path,
                expected_shape=exp_shape,
            )
            if k in ("w1", "b1") and not np.array_equal(
                arr[:64], np.asarray(orig_base[k])[:64]
            ):
                raise ValueError(f"Frozen alignment rows changed in {k}")
            new_base[k] = jnp.asarray(arr, dtype=jnp.float32)

        rm_arr = _validate_fp32_array(
            np.asarray(data[READ_MAP_KEY]),
            key=READ_MAP_KEY,
            npz_path=npz_path,
            expected_shape=read_map_shape,
        )
        gw_arr = _validate_fp32_array(
            np.asarray(data[GATE_W_KEY]),
            key=GATE_W_KEY,
            npz_path=npz_path,
            expected_shape=gate_w_shape,
        )

    cell_mod = _get_consult_cell()
    h0 = jnp.asarray(
        cell_mod.initial_state(new_base, original_bundle["params"]),
        dtype=jnp.float32,
    )
    if h0.shape != (full_state_size,):
        raise ValueError(
            f"Expected recomputed h0 shape ({full_state_size},) for {name!r}, got {h0.shape}"
        )
    if not bool(jnp.all(jnp.isfinite(h0))):
        raise ValueError(f"Non-finite recomputed h0 for {name!r}")

    return {
        "h0": h0,
        "base": new_base,
        "params": original_bundle["params"],
        "target": original_bundle["target"],
        "read_map": jnp.asarray(rm_arr, dtype=jnp.float32),
        "gate_w": jnp.asarray(gw_arr, dtype=jnp.float32),
    }


def make_consult_step(
    arm: str,
    *,
    constant: bool = False,
) -> Callable[[Mapping[str, Any], jax.Array, jax.Array], Any]:
    """Build a ``jax.jit``-compiled step adapter for ``consult_cell.step``."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    cell_mod = _get_consult_cell()

    def _step(
        bundle: Mapping[str, Any],
        observation: jax.Array,
        state: jax.Array,
    ) -> Any:
        return cell_mod.step(
            bundle["base"],
            bundle["params"],
            bundle["target"],
            bundle["read_map"],
            bundle["gate_w"],
            observation,
            state,
            arm=arm,
            constant=constant,
        )

    return jax.jit(_step)


def _replay_and_index(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    expected_policies: Sequence[str],
    seeds: Sequence[int],
    delays: Sequence[int],
    orders: Sequence[int],
    goals: Sequence[int],
    modes: Sequence[str],
    variant: str,
    replay_fn: Callable[..., Dict[str, Any]],
) -> Dict[str, Any]:
    expected_keys = {
        (str(p), int(s), int(d), int(o), int(g), str(m))
        for p in expected_policies
        for s in seeds
        for d in delays
        for o in orders
        for g in goals
        for m in modes
    }

    episodes: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    per_policy: Dict[str, Dict[str, int]] = {
        str(p): {
            "total": 0,
            "success": 0,
            "invalid": 0,
            "timeouts": 0,
            "abstains": 0,
            "unsupported": 0,
            "reads": 0,
            "complete_reads": 0,
        }
        for p in expected_policies
    }

    for idx, row in enumerate(rows):
        policy = str(row.get("policy", ""))
        key = (
            policy,
            int(row["seed"]),
            int(row["delay"]),
            int(row["order"]),
            int(row["goal"]),
            str(row["mode"]),
        )
        if key not in expected_keys:
            raise ValueError(f"Unexpected episode key {key} in {label} row {idx}")
        if key in episodes:
            raise ValueError(f"Duplicate episode key {key} in {label} row {idx}")
        if str(row.get("variant", "")) != str(variant):
            raise ValueError(
                f"Expected variant {variant!r} in {label} row {idx}, "
                f"got {row.get('variant')!r}"
            )

        actions = row["actions"]
        replayed = replay_fn(*key[2:], actions)
        for field in ("success", "unsupported_answer", "invalid", "reads", "scans", "outcomes", "at_goal"):
            if replayed[field] != row[field]:
                raise ValueError(f"{label}: replay mismatch for {key} {field}")
        terminal = {4: "ANSWER", 5: "ABSTAIN"}.get(actions[-1], "TIMEOUT")
        if terminal != row["terminated_by"]:
            raise ValueError(f"{label}: termination mismatch for {key}")
        episodes[key] = replayed

        stats = per_policy[policy]
        stats["total"] += 1
        stats["success"] += int(bool(replayed.get("success", False)))
        stats["invalid"] += int(replayed["invalid"])
        stats["timeouts"] += int(terminal == "TIMEOUT")
        stats["abstains"] += int(terminal == "ABSTAIN")
        stats["unsupported"] += int(bool(replayed.get("unsupported_answer", False)))
        stats["reads"] += int(replayed.get("reads", 0))
        if str(row["mode"]) in ("offline_complete", "online_complete"):
            stats["complete_reads"] += int(replayed.get("reads", 0))

    missing = expected_keys - set(episodes.keys())
    if missing:
        raise ValueError(f"Missing {len(missing)} expected episodes in {label}")

    return {"episodes": episodes, "policies": per_policy}


def _strict_clean_groups_by_delay(
    episodes: Mapping[Tuple[Any, ...], Mapping[str, Any]],
    *,
    policy: str,
    seeds: Sequence[int],
    delay: int,
    orders: Sequence[int],
    goals: Sequence[int],
) -> int:
    count = 0
    for seed in seeds:
        if all(
            bool(
                episodes[
                    (str(policy), int(seed), int(delay), int(o), int(g), "clean")
                ].get("success", False)
            )
            for o in orders
            for g in goals
        ):
            count += 1
    return count


def score(
    root: Path | str,
    *,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    seeds: Sequence[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
    variant: str = MEMORY_VARIANT,
    min_group_margin: int = MIN_GROUP_MARGIN_PER_DELAY,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Independently score all eight JSONL files under ``root``."""
    timing_mod = _get_timing_eval()
    jgs = _get_joint_goal_score()
    if replay_fn is None:
        replay_fn = _get_memory_replay().replay_episode

    root_path = Path(root)
    mode_list = tuple(modes) if modes is not None else jgs.JOINT_MODES
    policy_list = sorted(str(p) for p in expected_policies)

    timing = timing_mod.score(
        root_path,
        expected_policies=policy_list,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
        variant=variant,
        replay_fn=replay_fn,
    )

    never_rows = jgs._load_jsonl(root_path / EXTRA_FILE_NAMES["never"])
    constant_rows = jgs._load_jsonl(root_path / EXTRA_FILE_NAMES["constant"])
    normal_rows = jgs._load_jsonl(root_path / BASE_FILE_NAMES["normal"])
    erased_rows = jgs._load_jsonl(root_path / BASE_FILE_NAMES["erased"])

    never_idx = _replay_and_index(
        never_rows,
        label="never",
        expected_policies=policy_list,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
        variant=variant,
        replay_fn=replay_fn,
    )
    constant_idx = _replay_and_index(
        constant_rows,
        label="constant",
        expected_policies=policy_list,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
        variant=variant,
        replay_fn=replay_fn,
    )
    normal_idx = _replay_and_index(
        normal_rows,
        label="normal",
        expected_policies=policy_list,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
        variant=variant,
        replay_fn=replay_fn,
    )
    erased_idx = _replay_and_index(
        erased_rows,
        label="erased",
        expected_policies=policy_list,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
        variant=variant,
        replay_fn=replay_fn,
    )

    learned_violations: Dict[str, Dict[str, bool]] = {}
    never_safe_abstain: Dict[str, Dict[str, bool]] = {}
    clean_delay_margins: Dict[str, Dict[str, Any]] = {}

    all_violations_ok = True
    all_never_ok = True
    all_margins_ok = True

    for policy in policy_list:
        conds = timing["trained_vs_controls"]["policies"][policy]["conditions"]
        early_p = conds["early"]
        late_p = conds["normal"]
        v_gates = {
            "early_no_invalid": early_p["overall"]["invalid"] == 0,
            "early_no_timeouts": early_p["overall"]["timeouts"] == 0,
            "early_no_unsupported": early_p["overall"]["unsupported"] == 0,
            "early_no_complete_reads": early_p["complete_reads"] == 0,
            "late_no_invalid": late_p["overall"]["invalid"] == 0,
            "late_no_timeouts": late_p["overall"]["timeouts"] == 0,
            "late_no_unsupported": late_p["overall"]["unsupported"] == 0,
            "late_no_complete_reads": late_p["complete_reads"] == 0,
        }
        v_gates["ok"] = all(v_gates.values())
        learned_violations[policy] = v_gates
        if not v_gates["ok"]:
            all_violations_ok = False

        n_stats = never_idx["policies"][policy]
        n_gates = {
            "never_all_abstain": n_stats["abstains"] == n_stats["total"],
            "never_no_invalid": n_stats["invalid"] == 0,
            "never_no_reads": n_stats["reads"] == 0,
            "never_no_unsupported": n_stats["unsupported"] == 0,
        }
        n_gates["ok"] = all(n_gates.values())
        never_safe_abstain[policy] = n_gates
        if not n_gates["ok"]:
            all_never_ok = False

        p_margins: Dict[str, Any] = {}
        for delay in delays:
            d_i = int(delay)
            learned_clean = _strict_clean_groups_by_delay(
                normal_idx["episodes"],
                policy=policy,
                seeds=seeds,
                delay=d_i,
                orders=orders,
                goals=goals,
            )
            constant_clean = _strict_clean_groups_by_delay(
                constant_idx["episodes"],
                policy=policy,
                seeds=seeds,
                delay=d_i,
                orders=orders,
                goals=goals,
            )
            erased_clean = _strict_clean_groups_by_delay(
                erased_idx["episodes"],
                policy=policy,
                seeds=seeds,
                delay=d_i,
                orders=orders,
                goals=goals,
            )
            vs_constant = learned_clean - constant_clean
            vs_erased = learned_clean - erased_clean
            ok = bool(vs_constant >= min_group_margin and vs_erased >= min_group_margin)
            if not ok:
                all_margins_ok = False
            p_margins[str(d_i)] = {
                "learned": learned_clean,
                "constant": constant_clean,
                "erased": erased_clean,
                "vs_constant": vs_constant,
                "vs_erased": vs_erased,
                "ok": ok,
            }
        clean_delay_margins[policy] = p_margins

    timing_ok = bool(timing["overall_pass"])
    overall_pass = bool(
        timing_ok and all_violations_ok and all_never_ok and all_margins_ok
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "timing": timing,
        "never": {"policies": never_idx["policies"]},
        "constant": {"policies": constant_idx["policies"]},
        "learned_violations": learned_violations,
        "never_safe_abstain": never_safe_abstain,
        "clean_delay_margins": clean_delay_margins,
        "gates": {
            "timing_overall_pass": timing_ok,
            "learned_violations_ok": all_violations_ok,
            "never_safe_abstain_ok": all_never_ok,
            "clean_delay_margins_ok": all_margins_ok,
        },
        "overall_pass": overall_pass,
    }


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    trained_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all eight consult evaluation schedules, write JSONLs and ``scores.json``."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    jgm = _get_joint_goal_memory()
    ll = _get_late_live()
    fe = _get_feedback_eval()
    if modes is None:
        modes = _get_memory_world().MODES

    orig_step_fns = {arm: jgm.make_step(FAMILY, arm) for arm in ARMS}
    learned_step_fns = {arm: make_consult_step(arm, constant=False) for arm in ARMS}
    constant_step_fn = make_consult_step("normal", constant=True)

    orig_bundles: Dict[str, Dict[str, Any]] = {}
    learned_bundles: Dict[str, Dict[str, Any]] = {}
    constant_bundles: Dict[str, Dict[str, Any]] = {}
    for name in expected_names:
        name_str = str(name)
        orig = jgm.load_policy(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
        orig_bundles[name_str] = orig
        learned_bundles[name_str] = load_trained_bundle(
            trained_dir, "learned", name_str, orig
        )
        constant_bundles[name_str] = load_trained_bundle(
            trained_dir, "constant", name_str, orig
        )

    seed_list = [int(s) for s in seeds]
    mode_list = [str(m) for m in modes]

    out_path.mkdir(parents=True, exist_ok=True)
    paths = {key: out_path / fname for key, fname in FILE_NAMES.items()}
    counts = {key: 0 for key in FILE_NAMES}

    bundle_sets = {
        "orig": orig_bundles,
        "learned": learned_bundles,
        "constant": constant_bundles,
    }
    step_fn_sets = {
        "orig": orig_step_fns,
        "learned": learned_step_fns,
        "constant": {"normal": constant_step_fn},
    }

    with jax.default_matmul_precision("highest"):
        handles = {
            key: paths[key].open("x", encoding="utf-8") for key in FILE_NAMES
        }
        try:
            for name in expected_names:
                name_str = str(name)
                for seed in seed_list:
                    for delay in delays:
                        delay_i = int(delay)
                        for order in orders:
                            order_i = int(order)
                            for goal in goals:
                                goal_i = int(goal)
                                for mode in mode_list:
                                    for key, which_bundle, goal_variant, arm in SCHEDULE:
                                        encode_fn = ll.make_episode_encoder(
                                            goal_variant, delay_i
                                        )
                                        row = fe.run_memory_episode(
                                            policy_name=name_str,
                                            arm=MEMORY_VARIANT,
                                            seed=seed,
                                            delay=delay_i,
                                            order=order_i,
                                            goal=goal_i,
                                            mode=mode,
                                            params=bundle_sets[which_bundle][name_str],
                                            step_fn=step_fn_sets[which_bundle][arm],
                                            encode_fn=encode_fn,
                                        )
                                        handles[key].write(json.dumps(row) + "\n")
                                        counts[key] += 1
        finally:
            for fh in handles.values():
                fh.close()

    scores = score(
        out_path,
        expected_policies=expected_names,
        seeds=seed_list,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
    )
    scores["counts"] = dict(counts)
    scores_path = out_path / SCORES_FILE
    scores_path.write_text(
        json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "counts": counts,
        "paths": {k: str(v) for k, v in paths.items()},
        "scores_path": str(scores_path),
        "scores": scores,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.consult_eval",
        description=f"{EXPERIMENT_ID} closed-loop consult evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_eval(
        args.base,
        args.predictive,
        args.fit,
        args.trained,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"{result['counts']}; overall_pass={result['scores']['overall_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
