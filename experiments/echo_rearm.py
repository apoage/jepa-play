"""J372-rearm: Two-request echo memory-rearming construction and rollout.

Tests whether a fixed authored recurrent circuit in the unchanged J360
``read_action`` schema can reopen memory for a second echo request with no
external reset.

Arms (exact order):
  - ``baseline``: unchanged J360 (``echo_circuit.build(disconnected=False)``)
  - ``rearm``: J360 with ONLY ``w1[30, 78+14]=0.0`` and ``w1[30, 78+16]=1.0``
  - ``reset``: unchanged J360, restoring ``h0`` before request two
  - ``equality``: script comparing first cue to request and detecting exact
    consecutive duplicate current vectors (32 coords)
  - ``repeat``: equality timing, but repeats first request's side on request two

CLI:
    python -m experiments.echo_rearm --out NEW_DIR [--held-out]

Default runs DEV seed pair (1402, 2402). ``--held-out`` runs 128 seed pairs
``s=372000..372127`` with partner ``s+1000``.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import echo_circuit
from experiments import echo_circuit_eval as j361
from jepa_play import read_action

EXPERIMENT_ID: str = "J372-rearm"
DEV_SEEDS: Tuple[int, ...] = (1402,)
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(372000, 372128))
PARTNER_OFFSET: int = 1000

SCHEDULES: Tuple[Tuple[int, int], ...] = ((1, 3), (3, 1), (2, 6), (6, 2))
BINARY_PAIRS: Tuple[Tuple[int, int, int, int], ...] = tuple(
    itertools.product((0, 1), repeat=4)
)

ARMS: Tuple[str, ...] = ("baseline", "rearm", "reset", "equality", "repeat")
NEURAL_ARMS: Tuple[str, ...] = ("baseline", "rearm", "reset")
SCRIPT_ARMS: Tuple[str, ...] = ("equality", "repeat")

TRACE_KEYS: Tuple[str, ...] = ("arm", "s", "d1", "d2", "o1", "g1", "o2", "g2", "actions")

ACTION_ADVANCE: int = 0
INSPECT_0: int = 1
INSPECT_1: int = 2

HIDDEN_FLAG_ROW: int = echo_circuit.HIDDEN_FLAG  # 30
STATE_FLAG_COL: int = echo_circuit.STATE_OFFSET + echo_circuit.STATE_FLAG  # 78 + 14 = 92
STATE_TIMING_COL: int = echo_circuit.STATE_OFFSET + echo_circuit.STATE_TIMING  # 78 + 16 = 94


def _load_echo_world() -> Any:
    from experiments import echo_world

    return echo_world


def _load_branch_env() -> Any:
    from experiments import branch_env

    return branch_env


def build_baseline_params() -> Dict[str, jnp.ndarray]:
    """Return unchanged J360 authored FP32 parameters."""
    return echo_circuit.build(disconnected=False)


def build_rearm_params() -> Dict[str, jnp.ndarray]:
    """Return J360 with ONLY ``w1[30, 78+14]=0.0`` and ``w1[30, 78+16]=1.0``."""
    base = build_baseline_params()
    w1 = np.array(base["w1"], dtype=np.float32, copy=True)
    w1[HIDDEN_FLAG_ROW, STATE_FLAG_COL] = np.float32(0.0)
    w1[HIDDEN_FLAG_ROW, STATE_TIMING_COL] = np.float32(1.0)
    params = dict(base)
    params["w1"] = jnp.asarray(w1, dtype=jnp.float32)
    read_action.validate_params(params)
    return params


def _target_action(order: int, goal: int) -> int:
    return INSPECT_0 if (int(order) ^ int(goal)) == 0 else INSPECT_1


def _side_from_first_obs(obs: np.ndarray) -> int:
    left = obs[:32]
    req = obs[32:64]
    return INSPECT_0 if np.allclose(left, req, atol=1e-5) else INSPECT_1


def _build_pair_frames(
    s: int,
    d1: int,
    d2: int,
    o1: int,
    g1: int,
    o2: int,
    g2: int,
    *,
    echo_world: Any,
    branch_env: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    f1 = j361._build_frames(
        int(s), int(d1), int(o1), int(g1),
        stress=False, echo_world=echo_world, branch_env=branch_env,
    )
    f2 = j361._build_frames(
        int(s) + PARTNER_OFFSET, int(d2), int(o2), int(g2),
        stress=False, echo_world=echo_world, branch_env=branch_env,
    )
    return f1, f2


def _run_script_arm(
    arm: str,
    frames1: np.ndarray,
    frames2: np.ndarray,
    o1: int,
    g1: int,
    o2: int,
    g2: int,
) -> List[int]:
    """Run ``equality`` or ``repeat`` script control on one pair with early termination."""
    if arm not in SCRIPT_ARMS:
        raise ValueError(f"Unknown script arm: {arm}")

    actions: List[int] = []
    first_side: Optional[int] = None

    for req_idx, (frames, order, goal) in enumerate(
        ((frames1, o1, g1), (frames2, o2, g2))
    ):
        target = _target_action(order, goal)
        last_t = frames.shape[0] - 1
        prev_vec: Optional[np.ndarray] = None
        side = _side_from_first_obs(frames[0])
        if req_idx == 0:
            first_side = side
        elif arm == "repeat":
            assert first_side is not None
            side = first_side

        for t in range(frames.shape[0]):
            obs = frames[t]
            curr_vec = obs[:32]
            if prev_vec is not None and np.array_equal(curr_vec, prev_vec):
                act = side
            else:
                act = ACTION_ADVANCE
            prev_vec = curr_vec
            actions.append(int(act))

            expected = target if t == last_t else ACTION_ADVANCE
            if act != expected:
                return actions

    return actions


def _make_batched_step(params: Mapping[str, jax.Array]) -> Callable[[jax.Array, jax.Array], Tuple[jax.Array, jax.Array]]:
    """Return a JIT-compiled batched ``(obs, state) -> (next_state, action)``."""
    vmap_step = jax.vmap(lambda obs, st: read_action.step(params, obs, st), in_axes=(0, 0))

    @jax.jit
    def _step(obs_batch: jax.Array, state_batch: jax.Array) -> Tuple[jax.Array, jax.Array]:
        out = vmap_step(obs_batch, state_batch)
        return out.state, out.action

    return _step


def run_neural_pair_single(
    params: Mapping[str, jax.Array],
    frames1: np.ndarray,
    frames2: np.ndarray,
    o1: int,
    g1: int,
    o2: int,
    g2: int,
    *,
    reset_between: bool = False,
    step_fn: Optional[Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = None,
) -> List[int]:
    """Run one neural arm on a single pair, stopping immediately on first error."""
    fn = step_fn if step_fn is not None else read_action.step
    state = params["h0"]
    actions: List[int] = []

    for req_idx, (frames, order, goal) in enumerate(
        ((frames1, o1, g1), (frames2, o2, g2))
    ):
        if req_idx == 1 and reset_between:
            state = params["h0"]
        target = _target_action(order, goal)
        last_t = frames.shape[0] - 1
        for t in range(frames.shape[0]):
            obs = jnp.asarray(frames[t], dtype=jnp.float32)
            out = fn(params, obs, state)
            state = out.state
            act = int(out.action)
            actions.append(act)
            expected = target if t == last_t else ACTION_ADVANCE
            if act != expected:
                return actions

    return actions


def _run_neural_schedule_batch(
    arm: str,
    params: Mapping[str, jax.Array],
    cases: Sequence[Tuple[int, int, int, int, int, int, int, np.ndarray, np.ndarray]],
    *,
    reset_between: bool,
) -> List[Dict[str, Any]]:
    """Run one neural arm batched over all cases sharing a ``(d1, d2)`` schedule."""
    n = len(cases)
    if n == 0:
        return []

    step_fn = _make_batched_step(params)
    h0_np = np.asarray(params["h0"], dtype=np.float32)
    h0_batch = np.broadcast_to(h0_np, (n, h0_np.shape[0])).copy()

    l1 = cases[0][7].shape[0]
    l2 = cases[0][8].shape[0]
    f1_stack = np.stack([c[7] for c in cases], axis=0)  # (N, L1, 78)
    f2_stack = np.stack([c[8] for c in cases], axis=0)  # (N, L2, 78)

    t1 = np.array([_target_action(c[3], c[4]) for c in cases], dtype=np.int32)
    t2 = np.array([_target_action(c[5], c[6]) for c in cases], dtype=np.int32)

    actions_list: List[List[int]] = [[] for _ in range(n)]
    live = np.arange(n)
    state = jnp.asarray(h0_batch, dtype=jnp.float32)
    for request, (frames, targets, length) in enumerate(
        ((f1_stack, t1, l1), (f2_stack, t2, l2))
    ):
        if request and reset_between:
            state = jnp.asarray(h0_batch[live])
        for t in range(length):
            if not live.size:
                break
            state, actions = step_fn(jnp.asarray(frames[live, t]), state)
            actions = np.asarray(actions)
            for i, action in zip(live, actions, strict=True):
                actions_list[i].append(int(action))
            expected = targets[live] if t == length - 1 else ACTION_ADVANCE
            keep = actions == expected
            if not keep.all():
                state = state[np.flatnonzero(keep)]
                live = live[keep]

    rows: List[Dict[str, Any]] = []
    for i, c in enumerate(cases):
        s, d1, d2, o1, g1, o2, g2, _, _ = c
        rows.append(
            {
                "arm": arm,
                "s": int(s),
                "d1": int(d1),
                "d2": int(d2),
                "o1": int(o1),
                "g1": int(g1),
                "o2": int(o2),
                "g2": int(g2),
                "actions": actions_list[i],
            }
        )
    return rows


def run_rollout(
    out: Path | str,
    *,
    seeds: Sequence[int] = DEV_SEEDS,
    schedules: Sequence[Tuple[int, int]] = SCHEDULES,
    echo_world: Any = None,
    branch_env: Any = None,
) -> Path:
    """Run all five arms over ``seeds x schedules x 16 binary pairs`` and write ``traces.jsonl``."""
    out_dir = Path(out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    ew = echo_world if echo_world is not None else _load_echo_world()
    be = branch_env if branch_env is not None else _load_branch_env()

    baseline_params = build_baseline_params()
    rearm_params = build_rearm_params()

    all_rows: List[Dict[str, Any]] = []
    for d1, d2 in schedules:
        cases: List[Tuple[int, int, int, int, int, int, int, np.ndarray, np.ndarray]] = []
        for s in seeds:
            for o1, g1, o2, g2 in BINARY_PAIRS:
                f1, f2 = _build_pair_frames(
                    s, d1, d2, o1, g1, o2, g2, echo_world=ew, branch_env=be
                )
                cases.append((int(s), int(d1), int(d2), o1, g1, o2, g2, f1, f2))

        all_rows.extend(
            _run_neural_schedule_batch("baseline", baseline_params, cases, reset_between=False)
        )
        all_rows.extend(
            _run_neural_schedule_batch("rearm", rearm_params, cases, reset_between=False)
        )
        all_rows.extend(
            _run_neural_schedule_batch("reset", baseline_params, cases, reset_between=True)
        )

        for arm in SCRIPT_ARMS:
            for s, d1_i, d2_i, o1, g1, o2, g2, f1, f2 in cases:
                acts = _run_script_arm(arm, f1, f2, o1, g1, o2, g2)
                all_rows.append(
                    {
                        "arm": arm,
                        "s": int(s),
                        "d1": int(d1_i),
                        "d2": int(d2_i),
                        "o1": int(o1),
                        "g1": int(g1),
                        "o2": int(o2),
                        "g2": int(g2),
                        "actions": acts,
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=False)
    traces_path = out_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    return traces_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="Run the 128 held-out seed pairs (372000..372127); default is DEV seed 1402.",
    )
    args = parser.parse_args(argv)
    seeds = HELD_OUT_SEEDS if args.held_out else DEV_SEEDS
    run_rollout(args.out, seeds=seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
