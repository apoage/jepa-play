"""J691-goal-pulse: Closed-loop goal-pulse retention evaluation for frozen J678 wide.

Tests whether frozen J678 wide (``rotated_2901..3`` via
``visible_bridge.load_bundle`` and ``visible_bridge.step(..., arm="zero")``)
changes its plan when a short correction pulse replaces an initial goal and
then disappears.

Writes six JSONL files into a new output directory (refusing overwrite):
  - ``pulse_retain.jsonl``, ``pulse_revise.jsonl``
  - ``sustained_retain.jsonl``, ``sustained_revise.jsonl``
  - ``erased_retain.jsonl``, ``erased_revise.jsonl``

Then lazily imports ``experiments.pulse_score.score`` and writes
``scores.json``. Does not implement scoring logic itself.

Schedules applied ONLY to ``encoded[32:64]`` after ``feedback_batch.encode``:
  - ``t in (0, 1)``: initial goal vector (derived from twin
    ``memory_world.make_world``; equals final for ``retain``, opposite for
    ``revise``).
  - ``t == 2``: final goal vector for ``pulse`` and ``sustained``; zeroed for
    ``erased``.
  - ``t > 2``: final goal vector for ``sustained``; zeroed for ``pulse`` and
    ``erased``.

CLI:
    python -m experiments.goal_pulse \\
        --base BASE --predictive PRED --fit FIT --compact COMPACT \\
        --trained TRAINED --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple

import jax
import numpy as np

EXPERIMENT_ID: str = "J691-goal-pulse"
MEMORY_VARIANT: str = "feedback"
MODE: str = "offline_complete"
ZERO_STEP_ARM: str = "zero"

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
EVAL_SEEDS: Tuple[int, ...] = tuple(range(691000, 691032))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)

SCHEDULES: Tuple[str, ...] = ("pulse", "sustained", "erased")
RELATIONS: Tuple[str, ...] = ("retain", "revise")
SCHEDULE: Tuple[Tuple[str, str, str], ...] = tuple(
    (f"{sched}_{rel}", sched, rel)
    for sched in SCHEDULES
    for rel in RELATIONS
)
FILE_NAMES: Dict[str, str] = {key: f"{key}.jsonl" for key, *_ in SCHEDULE}
SCORES_FILE: str = "scores.json"

GOAL_START: int = 32
GOAL_END: int = 64
GOAL_DIM: int = GOAL_END - GOAL_START


def _get_visible_bridge() -> Any:
    """Lazy import of ``experiments.visible_bridge`` for mock testing."""
    from experiments import visible_bridge

    return visible_bridge


def _get_feedback_eval() -> Any:
    """Lazy import of ``experiments.feedback_eval`` for mock testing."""
    from experiments import feedback_eval

    return feedback_eval


def _get_feedback_batch() -> Any:
    """Lazy import of ``experiments.feedback_batch`` for mock testing."""
    from experiments import feedback_batch

    return feedback_batch


def _get_memory_world() -> Any:
    """Lazy import of ``experiments.memory_world`` for mock testing."""
    from experiments import memory_world

    return memory_world


def _get_pulse_score() -> Any:
    """Lazy import of ``experiments.pulse_score`` for scoring."""
    from experiments import pulse_score

    return pulse_score


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def initial_goal_for(relation: str, final_goal: int) -> int:
    """Return initial goal index for ``retain`` (same) or ``revise`` (opposite)."""
    if relation not in RELATIONS:
        raise ValueError(
            f"Unknown relation {relation!r}; expected one of {RELATIONS}"
        )
    goal_i = int(final_goal)
    if goal_i not in GOALS:
        raise ValueError(f"Expected final_goal in {GOALS}, got {goal_i!r}")
    return goal_i if relation == "retain" else (1 - goal_i)


def make_episode_encoder(
    schedule: str,
    initial_goal_vec: np.ndarray,
    *,
    base_encode: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    change_tick: int = 2,
) -> Callable[[np.ndarray, Optional[int], str], np.ndarray]:
    """Create a fresh stateful per-episode encoder modifying ONLY ``encoded[32:64]``.

    - ``t < change_tick``: emit ``initial_goal_vec``.
    - ``t == change_tick``: emit unmodified final goal for ``pulse``/``sustained``, zero for ``erased``.
    - ``t > change_tick``: emit unmodified final goal for ``sustained``, zero for ``pulse``/``erased``.
    """
    if schedule not in SCHEDULES:
        raise ValueError(
            f"Unknown schedule {schedule!r}; expected one of {SCHEDULES}"
        )
    if type(change_tick) is not int or change_tick not in (1, 2, 3):
        raise ValueError(
            f"Expected change_tick in (1, 2, 3), got {change_tick!r}"
        )
    init_vec = np.array(initial_goal_vec, dtype=np.float32, copy=True)
    if init_vec.shape != (GOAL_DIM,):
        raise ValueError(
            f"Expected initial_goal_vec shape ({GOAL_DIM},), got {init_vec.shape}"
        )
    encode_base = base_encode if base_encode is not None else _get_feedback_batch().encode
    step_idx = 0

    def encode(
        obs: np.ndarray,
        previous_action: Optional[int],
        arm: str,
    ) -> np.ndarray:
        nonlocal step_idx
        enc = np.array(
            encode_base(obs, previous_action, arm), dtype=np.float32, copy=True
        )
        if step_idx < change_tick:
            enc[GOAL_START:GOAL_END] = init_vec
        elif step_idx == change_tick:
            if schedule == "erased":
                enc[GOAL_START:GOAL_END] = 0.0
        else:
            if schedule in ("pulse", "erased"):
                enc[GOAL_START:GOAL_END] = 0.0
        step_idx += 1
        return enc

    return encode


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    compact_dir: Path | str,
    trained_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    mode: str = MODE,
) -> Dict[str, Any]:
    """Run all six goal-pulse schedules, write JSONLs, then score via ``pulse_score``."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    vb = _get_visible_bridge()
    fe = _get_feedback_eval()
    fb = _get_feedback_batch()
    mw = _get_memory_world()

    step_fn = jax.jit(
        lambda b, obs, state: vb.step(b, obs, state, arm=ZERO_STEP_ARM)
    )

    bundles: Dict[str, Dict[str, Any]] = {}
    for name in expected_names:
        name_str = str(name)
        bundles[name_str] = vb.load_bundle(
            base_dir, predictive_dir, fit_dir, compact_dir, trained_dir, name_str
        )

    seed_list = [int(s) for s in seeds]
    out_path.mkdir(parents=True, exist_ok=True)
    paths = {key: out_path / fname for key, fname in FILE_NAMES.items()}
    counts = {key: 0 for key in FILE_NAMES}

    with jax.default_matmul_precision("highest"):
        handles = {
            key: paths[key].open("x", encoding="utf-8") for key in FILE_NAMES
        }
        try:
            for name in expected_names:
                name_str = str(name)
                params = bundles[name_str]
                for seed in seed_list:
                    for delay in delays:
                        delay_i = int(delay)
                        for order in orders:
                            order_i = int(order)
                            for goal in goals:
                                goal_i = int(goal)
                                init_vecs: Dict[str, np.ndarray] = {}
                                for rel in RELATIONS:
                                    init_g = initial_goal_for(rel, goal_i)
                                    twin = mw.make_world(
                                        seed=seed,
                                        delay=delay_i,
                                        order=order_i,
                                        goal=init_g,
                                        mode=mode,
                                    )
                                    init_vecs[rel] = np.array(
                                        twin.goal_vec, dtype=np.float32, copy=True
                                    )
                                for key, sched, rel in SCHEDULE:
                                    encode_fn = make_episode_encoder(
                                        sched,
                                        init_vecs[rel],
                                        base_encode=fb.encode,
                                    )
                                    row = fe.run_memory_episode(
                                        policy_name=name_str,
                                        arm=MEMORY_VARIANT,
                                        seed=seed,
                                        delay=delay_i,
                                        order=order_i,
                                        goal=goal_i,
                                        mode=mode,
                                        params=params,
                                        step_fn=step_fn,
                                        encode_fn=encode_fn,
                                    )
                                    handles[key].write(json.dumps(row) + "\n")
                                    counts[key] += 1
        finally:
            for fh in handles.values():
                fh.close()

    ps = _get_pulse_score()
    scores = ps.score(out_path, seeds=tuple(seed_list))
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
        prog="python -m experiments.goal_pulse",
        description=f"{EXPERIMENT_ID} goal-pulse retention live evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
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
        args.compact,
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
