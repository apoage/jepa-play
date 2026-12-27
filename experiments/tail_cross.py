"""J459-tail-cross: Causal state-vs-vector swap diagnostic for hidden-tail inspection reuse.

Runs frozen J457 ``tail_fit`` probe policies (``rotated_2901``..``rotated_2903``)
on fresh ``hidden_tail.cases(459000, 32, (1, 2, 3))`` ``deep_hit`` episodes only,
with ``feedback_transfer.encode_feedback`` (``"feedback"`` arm) and
``composed_run.make_variant_step_fn("aligned")`` in highest-precision FP32.

For eligible natural episodes whose action prefix matches
``composed_score.expected_sequence(d, s, "clean")[:-1] + [INSPECT_0]``, performs
offline single-step swaps at ``t = d + 8`` (first mismatch) and ``t + 1``
(distractor): ``h1x1``, ``h2x2``, ``h1x2``, ``h2x1``, and ``h0x2`` (where
``h0 = params["h0"]``). No altered actions are executed.

Writes exclusive JSONL with keys ``policy``, ``key``, ``actions``, ``outcomes``,
and ``cells`` (``null`` if ineligible, else dict of 5 keys each holding 7 finite
raw FP32 logits as JSON numbers). No state tensors are saved.

CLI:
    python -m experiments.tail_cross --root FIT_DIR --out NEW_JSONL --held-out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import composed_run
from experiments import composed_score
from experiments import feedback_transfer
from experiments import hidden_tail
from experiments.branch_env import INSPECT_0

EXPERIMENT_ID: str = "J459-tail-cross"
HELD_OUT_SEED: int = 459000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)
TARGET_MODE: str = "deep_hit"
FEEDBACK_ARM: str = "feedback"
MODEL_VARIANT: str = "aligned"
FIT_KIND: str = "probe"
NUM_ACTIONS: int = 7
EXPECTED_POLICIES: Tuple[str, ...] = composed_run.EXPECTED_POLICIES
CELL_NAMES: Tuple[str, ...] = ("h1x1", "h2x2", "h1x2", "h2x1", "h0x2")


def _get_tail_fit():
    from experiments import tail_fit

    return tail_fit


def _refuse_overwrite(out_path: Path) -> None:
    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")


def required_prefix(d: int, s: int) -> List[int]:
    """Literal action prefix required through the first extra inspection at ``t = d + 8``."""
    return composed_score.expected_sequence(int(d), int(s), "clean")[:-1] + [INSPECT_0]


def _extract_logits(out: Any, cell_name: str) -> List[float]:
    raw = np.asarray(jax.device_get(out.logits), dtype=np.float32)
    if raw.shape != (NUM_ACTIONS,):
        raise ValueError(
            f"Cell {cell_name!r} logits shape mismatch: expected ({NUM_ACTIONS},), got {raw.shape}"
        )
    if not bool(np.all(np.isfinite(raw))):
        raise ValueError(f"Cell {cell_name!r} produced non-finite logits: {raw!r}")
    return [float(v) for v in raw]


def run_episode(
    *,
    policy_name: str,
    key: Sequence[Any],
    world: Any,
    params: Mapping[str, jax.Array],
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    memory_env_cls: Optional[type] = None,
) -> Dict[str, Any]:
    """Trace one natural ``deep_hit`` episode and compute offline swap cells if eligible."""
    i, d, s, mode = int(key[0]), int(key[1]), int(key[2]), str(key[3])
    if mode != TARGET_MODE:
        raise ValueError(f"Expected mode {TARGET_MODE!r}, got {mode!r}")

    env_cls = (
        composed_run._get_memory_world().MemoryEnv
        if memory_env_cls is None
        else memory_env_cls
    )
    env = env_cls(world)
    obs = np.asarray(
        feedback_transfer.encode_feedback(env.reset(), None, FEEDBACK_ARM),
        dtype=np.float32,
    )
    h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
    state = h0

    actions: List[int] = []
    outcomes: List[int] = []
    pre_obs: List[np.ndarray] = []
    pre_states: List[jax.Array] = []

    done = False
    while not done:
        pre_obs.append(obs.copy())
        pre_states.append(state)
        out = step_fn(params, jnp.asarray(obs, dtype=jnp.float32), state)
        action = int(jax.device_get(out.action))
        state = out.state
        raw_obs, outcome, done = env.step(action)
        obs = np.asarray(
            feedback_transfer.encode_feedback(raw_obs, action, FEEDBACK_ARM),
            dtype=np.float32,
        )
        actions.append(action)
        outcomes.append(int(outcome))

    t = d + 8
    prefix = required_prefix(d, s)
    eligible = (
        len(actions) > t + 1
        and actions[: len(prefix)] == prefix
    )

    cells: Optional[Dict[str, List[float]]] = None
    if eligible:
        x1_np = pre_obs[t]
        x2_np = pre_obs[t + 1]
        if x1_np[32:].tobytes() != x2_np[32:].tobytes():
            raise ValueError(
                f"Tail parity failed for {policy_name} {key}: x1[32:] != x2[32:]"
            )
        if np.array_equal(x1_np[:32], x2_np[:32]):
            raise ValueError(
                f"Current vector did not change for {policy_name} {key}: x1[:32] == x2[:32]"
            )

        h1 = pre_states[t]
        h2 = pre_states[t + 1]
        x1 = jnp.asarray(x1_np, dtype=jnp.float32)
        x2 = jnp.asarray(x2_np, dtype=jnp.float32)

        cell_inputs = (
            ("h1x1", h1, x1),
            ("h2x2", h2, x2),
            ("h1x2", h1, x2),
            ("h2x1", h2, x1),
            ("h0x2", h0, x2),
        )
        outputs: Dict[str, Any] = {}
        cells = {}
        for name, h_in, x_in in cell_inputs:
            out_cell = step_fn(params, x_in, h_in)
            outputs[name] = out_cell
            cells[name] = _extract_logits(out_cell, name)

        replay_a1 = int(jax.device_get(outputs["h1x1"].action))
        replay_a2 = int(jax.device_get(outputs["h2x2"].action))
        if replay_a1 != actions[t]:
            raise AssertionError(
                f"h1x1 replay action {replay_a1} != live action {actions[t]} at t={t}"
            )
        if replay_a2 != actions[t + 1]:
            raise AssertionError(
                f"h2x2 replay action {replay_a2} != live action {actions[t + 1]} at t={t + 1}"
            )

    return {
        "policy": str(policy_name),
        "key": [i, d, s, mode],
        "actions": [int(a) for a in actions],
        "outcomes": [int(o) for o in outcomes],
        "cells": cells,
    }


def run_eval(
    policies: Mapping[str, Mapping[str, jax.Array]],
    *,
    out_path: Path | str,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    cases_fn: Optional[Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]] = None,
    step_fn_factory: Optional[
        Callable[[str], Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]]
    ] = None,
    memory_env_cls: Optional[type] = None,
) -> int:
    """Evaluate policies on ``deep_hit`` hidden-tail cases and write exclusive JSONL."""
    if not policies:
        raise ValueError("policies must be non-empty")
    if expected_policies is not None:
        if set(policies.keys()) != set(expected_policies):
            raise ValueError(
                f"Policy keys mismatch; expected {sorted(expected_policies)}, got {sorted(policies.keys())}"
            )

    out_file = Path(out_path)
    _refuse_overwrite(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    resolved_cases_fn = hidden_tail.cases if cases_fn is None else cases_fn
    cases = [
        (key, world)
        for key, world in resolved_cases_fn(int(seed), int(n), tuple(int(d) for d in delays))
        if str(key[3]) == TARGET_MODE
    ]

    if step_fn_factory is None:
        step_fn = composed_run.make_variant_step_fn(MODEL_VARIANT)
    else:
        step_fn = step_fn_factory(MODEL_VARIANT)

    rows_written = 0
    with jax.default_matmul_precision("highest"):
        with out_file.open("x", encoding="utf-8") as f_out:
            for policy_name in sorted(policies.keys()):
                params = policies[policy_name]
                for key, world in cases:
                    row = run_episode(
                        policy_name=policy_name,
                        key=key,
                        world=world,
                        params=params,
                        step_fn=step_fn,
                        memory_env_cls=memory_env_cls,
                    )
                    f_out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    rows_written += 1

    return rows_written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.tail_cross",
        description=f"{EXPERIMENT_ID} offline state-vs-vector swap diagnostic runner.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory containing J457 tail_fit probe checkpoints.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output JSONL file path (refuses overwrite).",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Confirm held-out evaluation on hidden_tail seed 459000, n=32, delays=(1,2,3), deep_hit.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    policies = _get_tail_fit().load_all(Path(args.root), FIT_KIND)
    count = run_eval(policies, out_path=args.out)
    print(f"wrote {count} tail-cross rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
