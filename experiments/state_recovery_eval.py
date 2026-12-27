"""J636-resume-eval: Paired late-state intervention evaluation on frozen J621.

Evaluates the J635 state-map intervention on J621 visibility policies with
fresh late/early goal schedules across 7 memory modes, 3 fits, seeds
636000..636015, delays (1, 3), orders (0, 1), and goals (0, 1).

Writes 7 JSONL files to ``--out``:
  - ``early.jsonl``: early goal schedule, resume_cell arm="normal", normal map
  - ``normal.jsonl``: late goal schedule, resume_cell arm="normal", normal map
  - ``reverse.jsonl``: late goal schedule, resume_cell arm="reverse", normal map
  - ``erased.jsonl``: late goal schedule, resume_cell arm="erased", normal map
  - ``zero.jsonl``: late goal schedule, unmodified J621 normal step, original bundle
  - ``shuffled.jsonl``: late goal schedule, resume_cell arm="normal", shuffled map
  - ``early_zero.jsonl``: early goal schedule, unmodified J621 normal step, original bundle

Also writes ``scores.json`` using ``joint_goal_score.score_joint_goal`` twice
(for ``(reverse, erased)`` and ``(zero, shuffled)``) plus exact paired early
action parity between ``early.jsonl`` and ``early_zero.jsonl``.

CLI:
    python -m experiments.state_recovery_eval \\
        --base DIR --predictive DIR --fit DIR --maps DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J636-resume-eval"
FAMILY: str = "visibility"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TEST_SEEDS: Tuple[int, ...] = tuple(range(636000, 636016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MEMORY_VARIANT: str = "feedback"

STATE_MAP_KEY: str = "state_map"
STATE_MAP_SHAPE: Tuple[int, int] = (32, 72)

FILE_NAMES: Dict[str, str] = {
    "early": "early.jsonl",
    "normal": "normal.jsonl",
    "reverse": "reverse.jsonl",
    "erased": "erased.jsonl",
    "zero": "zero.jsonl",
    "shuffled": "shuffled.jsonl",
    "early_zero": "early_zero.jsonl",
}


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def _get_joint_goal_score() -> Any:
    from experiments import joint_goal_score

    return joint_goal_score


def _get_resume_cell() -> Any:
    from experiments import resume_cell

    return resume_cell


def _get_visibility_eval() -> Any:
    from experiments import visibility_eval

    return visibility_eval


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_feedback_eval() -> Any:
    from experiments import feedback_eval

    return feedback_eval


def _get_memory_world() -> Any:
    from experiments import memory_world

    return memory_world


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def load_state_map(maps_dir: Path | str, kind: str, name: str) -> jax.Array:
    """Load and validate a J635 state_map NPZ archive."""
    path = Path(maps_dir) / kind / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing state_map file: {path}")
    with np.load(path, allow_pickle=False) as data:
        if list(data.files) != [STATE_MAP_KEY]:
            raise ValueError(
                f"Expected keys [{STATE_MAP_KEY!r}] in {path}, got {list(data.files)!r}"
            )
        arr = data[STATE_MAP_KEY]
        if arr.dtype != np.float32:
            raise ValueError(
                f"Expected dtype float32 for {STATE_MAP_KEY!r} in {path}, got {arr.dtype}"
            )
        if arr.shape != STATE_MAP_SHAPE:
            raise ValueError(
                f"Expected shape {STATE_MAP_SHAPE} for {STATE_MAP_KEY!r} in {path}, got {arr.shape}"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite values in {STATE_MAP_KEY!r} in {path}")
        return jnp.asarray(arr, dtype=jnp.float32)


def _row_key(row: Mapping[str, Any]) -> Tuple[str, int, int, int, int, str]:
    return (
        str(row["policy"]),
        int(row["seed"]),
        int(row["delay"]),
        int(row["order"]),
        int(row["goal"]),
        str(row["mode"]),
    )


def compare_early_parity(
    early_rows: Iterable[Mapping[str, Any]],
    early_zero_rows: Iterable[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compare exact action sequences between paired early and early_zero rows."""
    def unique(rows):
        result = {}
        for row in rows:
            key = _row_key(row)
            if key in result:
                raise ValueError("Duplicate early episode")
            result[key] = row
        if not result:
            raise ValueError("Empty early grid")
        return result

    by_early = unique(early_rows)
    by_zero = unique(early_zero_rows)
    keys_early = set(by_early.keys())
    keys_zero = set(by_zero.keys())
    key_mismatch = keys_early != keys_zero

    mismatches: List[Dict[str, Any]] = []
    common_keys = sorted(keys_early & keys_zero)
    for key in common_keys:
        a_early = [int(a) for a in by_early[key].get("actions", ())]
        a_zero = [int(a) for a in by_zero[key].get("actions", ())]
        if a_early != a_zero:
            if len(mismatches) < 10:
                mismatches.append(
                    {
                        "key": list(key),
                        "early_actions": a_early,
                        "early_zero_actions": a_zero,
                    }
                )

    mismatched_count = sum(
        1
        for key in common_keys
        if [int(a) for a in by_early[key].get("actions", ())]
        != [int(a) for a in by_zero[key].get("actions", ())]
    )
    return {
        "pass": (not key_mismatch) and (mismatched_count == 0),
        "total_paired": len(common_keys),
        "mismatched": mismatched_count,
        "key_mismatch": key_mismatch,
        "missing_in_early": len(keys_zero - keys_early),
        "missing_in_early_zero": len(keys_early - keys_zero),
        "first_mismatches": mismatches,
    }


def score(
    root: Path | str,
    *,
    seeds: Optional[Sequence[int]] = None,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Replay and score J636 JSONL outputs in ``root``."""
    jgs = _get_joint_goal_score()
    root_path = Path(root)
    seed_seq = tuple(int(s) for s in (TEST_SEEDS if seeds is None else seeds))
    mode_seq = tuple(jgs.JOINT_MODES if modes is None else modes)

    rows = {key: jgs._load_jsonl(root_path / fname) for key, fname in FILE_NAMES.items()}

    controls_contrast = jgs.score_joint_goal(
        rows["early"],
        rows["normal"],
        rows["reverse"],
        rows["erased"],
        expected_policies=expected_policies,
        seeds=seed_seq,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_seq,
        variant=MEMORY_VARIANT,
        replay_fn=replay_fn,
    )
    controls_state = jgs.score_joint_goal(
        # Replay the baseline early log too, before comparing paired actions.
        rows["early_zero"],
        rows["normal"],
        rows["zero"],
        rows["shuffled"],
        expected_policies=expected_policies,
        seeds=seed_seq,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_seq,
        variant=MEMORY_VARIANT,
        replay_fn=replay_fn,
    )
    early_parity = compare_early_parity(rows["early"], rows["early_zero"])
    overall_pass = bool(
        controls_contrast["overall_pass"]
        and controls_state["overall_pass"]
        and early_parity["pass"]
    )
    return {
        "experiment_id": EXPERIMENT_ID,
        "controls_contrast": controls_contrast,
        "controls_state": controls_state,
        "early_parity": early_parity,
        "overall_pass": overall_pass,
    }


def _make_resume_step(arm: str) -> Callable[[Mapping[str, Any], jax.Array, jax.Array], Any]:
    rc = _get_resume_cell()

    @jax.jit
    def _step(bundle: Mapping[str, Any], observation: jax.Array, state: jax.Array) -> Any:
        return rc.step(bundle, observation, state, arm=arm)

    return _step


def run_state_recovery_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    maps_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = TEST_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run all 7 J636 evaluation arms and write JSONLs plus ``scores.json``."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    jgm = _get_joint_goal_memory()
    ve = _get_visibility_eval()
    ll = _get_late_live()
    fe = _get_feedback_eval()
    if modes is None:
        modes = _get_memory_world().MODES

    step_fns = {
        "resume_normal": _make_resume_step("normal"),
        "resume_reverse": _make_resume_step("reverse"),
        "resume_erased": _make_resume_step("erased"),
        "base_normal": ve.make_arm_step("normal"),
    }

    bundles: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for name in expected_names:
        name_str = str(name)
        orig_bundle = jgm.load_policy(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
        normal_map = load_state_map(maps_dir, "normal", name_str)
        shuffled_map = load_state_map(maps_dir, "shuffled", name_str)
        bundles[name_str] = {
            "orig": orig_bundle,
            "normal": {**orig_bundle, STATE_MAP_KEY: normal_map},
            "shuffled": {**orig_bundle, STATE_MAP_KEY: shuffled_map},
        }

    seed_list = [int(s) for s in seeds]
    mode_list = [str(m) for m in modes]

    out_path.mkdir(parents=True, exist_ok=True)
    paths = {key: out_path / fname for key, fname in FILE_NAMES.items()}
    counts = {key: 0 for key in FILE_NAMES}

    schedule: Tuple[Tuple[str, str, str, str], ...] = (
        ("early", "early", "resume_normal", "normal"),
        ("normal", "late", "resume_normal", "normal"),
        ("reverse", "late", "resume_reverse", "normal"),
        ("erased", "late", "resume_erased", "normal"),
        ("zero", "late", "base_normal", "orig"),
        ("shuffled", "late", "resume_normal", "shuffled"),
        ("early_zero", "early", "base_normal", "orig"),
    )

    with jax.default_matmul_precision("highest"):
        handles = {
            key: paths[key].open("x", encoding="utf-8") for key in FILE_NAMES
        }
        try:
            for name in expected_names:
                name_str = str(name)
                policy_bundles = bundles[name_str]
                for seed in seed_list:
                    for delay in delays:
                        delay_i = int(delay)
                        for order in orders:
                            order_i = int(order)
                            for goal in goals:
                                goal_i = int(goal)
                                for mode in mode_list:
                                    for key, goal_variant, step_key, bundle_key in schedule:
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
                                            params=policy_bundles[bundle_key],
                                            step_fn=step_fns[step_key],
                                            encode_fn=encode_fn,
                                        )
                                        handles[key].write(json.dumps(row) + "\n")
                                        counts[key] += 1
        finally:
            for fh in handles.values():
                fh.close()

    scores_report = score(
        out_path,
        seeds=seed_list,
        expected_policies=tuple(str(n) for n in expected_names),
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
        replay_fn=replay_fn,
    )
    scores_path = out_path / "scores.json"
    with scores_path.open("x", encoding="utf-8") as fh:
        json.dump(scores_report, fh, indent=2, sort_keys=True)
        fh.write("\n")

    return {
        "experiment_id": EXPERIMENT_ID,
        "counts": counts,
        "paths": {k: str(v) for k, v in paths.items()},
        "scores_path": str(scores_path),
        "overall_pass": scores_report["overall_pass"],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.state_recovery_eval",
        description=f"{EXPERIMENT_ID} paired late-state intervention evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_state_recovery_eval(
        args.base,
        args.predictive,
        args.fit,
        args.maps,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} JSONL + scores.json to {args.out}: "
        f"counts={result['counts']} overall_pass={result['overall_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
