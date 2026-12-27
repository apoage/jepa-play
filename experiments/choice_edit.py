"""J472-choice-edit: Additive recurrent state editing diagnostic.

Tests whether one action choice (side OR availability) can be changed while
preserving the other by adding a recurrent state difference measured in a
matched donor pair.

Reuses state_carry._run_prefix_with_obs, state_carry._run_post_prefix, and
persistence_fit.load_all without altering those modules.

CLI:
    python -m experiments.choice_edit --root FIT_DIR --out NEW.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import state_carry

EXPERIMENT_ID: str = "J472-choice-edit"
EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
RECIPIENT_SEEDS: Tuple[int, ...] = tuple(range(472000, 472016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("offline_gap", "clean")
AXES: Tuple[str, ...] = ("side", "availability")
ARMS: Tuple[str, ...] = (
    "natural",
    "side_plus",
    "side_minus",
    "side_whole",
    "availability_plus",
    "availability_minus",
    "availability_whole",
)
NON_NATURAL_ARMS: Tuple[str, ...] = tuple(a for a in ARMS if a != "natural")

DONOR_SEED_OFFSET: int = 1000
PREFIX_LEN: int = 3
PREFIX_ACTION: int = 1
INSPECT_0: int = 1
INSPECT_1: int = 2
ABSTAIN: int = 5
READ: int = 6
STATE_DIM: int = 32
PACK_DIM: int = 78
FEEDBACK_ARM: str = "feedback"
VARIANT: str = "aligned"

EXPECTED_ROW_FIELDS: Tuple[str, ...] = (
    "policy",
    "seed",
    "delay",
    "order",
    "goal",
    "mode",
    "arm",
    "actions",
    "inputs",
    "receiver",
    "source",
    "destination",
    "used",
    "source_actions",
    "destination_actions",
)
EXPECTED_ROW_FIELD_SET: frozenset[str] = frozenset(EXPECTED_ROW_FIELDS)

SpecKey = Tuple[int, int, int, int, str]
RowKey = Tuple[str, int, int, int, int, str, str]


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_integrated_memory():
    from experiments import integrated_memory

    return integrated_memory


def _get_persistence_fit():
    from experiments import persistence_fit

    return persistence_fit


def _refuse_overwrite(out_path: Path) -> None:
    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")


def winning_side(order: int, goal: int) -> int:
    return int(order) ^ int(goal)


def availability_bit(mode: str) -> int:
    if mode not in MODES:
        raise ValueError(f"Invalid mode: {mode!r}")
    return int(mode == "clean")


def _mode_from_bit(avail: int) -> str:
    return "clean" if int(avail) == 1 else "offline_gap"


def split_arm(arm: str) -> Tuple[Optional[str], str]:
    if arm == "natural":
        return None, "natural"
    if arm not in NON_NATURAL_ARMS:
        raise ValueError(f"Invalid arm: {arm!r}")
    axis, op = arm.split("_", 1)
    return axis, op


def _spec_from_bits(seed: int, delay: int, goal: int, side_b: int, avail_a: int) -> SpecKey:
    d_order = int(side_b) ^ int(goal)
    d_mode = _mode_from_bit(avail_a)
    return (int(seed), int(delay), d_order, int(goal), d_mode)


def donor_pair_specs(
    seed: int, delay: int, order: int, goal: int, mode: str, axis: str
) -> Tuple[SpecKey, SpecKey]:
    """Return ``(source_spec, destination_spec)`` for the given edit axis."""
    if axis not in AXES:
        raise ValueError(f"Invalid axis: {axis!r}")
    b = winning_side(order, goal)
    a = availability_bit(mode)
    d_seed = int(seed) + DONOR_SEED_OFFSET
    d_delay = int(delay)
    d_goal = 1 - int(goal)
    if axis == "side":
        src = _spec_from_bits(d_seed, d_delay, d_goal, b, 1 - a)
        dst = _spec_from_bits(d_seed, d_delay, d_goal, 1 - b, 1 - a)
    else:
        src = _spec_from_bits(d_seed, d_delay, d_goal, 1 - b, a)
        dst = _spec_from_bits(d_seed, d_delay, d_goal, 1 - b, 1 - a)
    return src, dst


def _state_to_list(arr: Optional[np.ndarray]) -> Optional[List[float]]:
    if arr is None:
        return None
    vec = np.asarray(arr, dtype=np.float32)
    if vec.shape != (STATE_DIM,) or not np.isfinite(vec).all():
        raise ValueError(f"Expected finite float32 state shape ({STATE_DIM},), got {vec.shape}")
    return [float(x) for x in vec]


def _compute_used_state(
    op: str,
    receiver: Optional[np.ndarray],
    source: Optional[np.ndarray],
    destination: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    if receiver is None:
        return None
    r = np.asarray(receiver, dtype=np.float32)
    if op == "natural":
        return r
    if source is None or destination is None:
        return None
    s = np.asarray(source, dtype=np.float32)
    d = np.asarray(destination, dtype=np.float32)
    if op == "whole":
        return d
    delta = d - s
    if op == "plus":
        return (r + delta).astype(np.float32)
    if op == "minus":
        return (r - delta).astype(np.float32)
    raise ValueError(f"Invalid op: {op!r}")


def run_eval(
    policies: Mapping[str, Mapping[str, jax.Array]],
    out_path: Path | str,
    *,
    seeds: Sequence[int] = RECIPIENT_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Sequence[str] = MODES,
    arms: Sequence[str] = ARMS,
    step_fn: Optional[Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = None,
    make_world_fn: Optional[Callable[..., Any]] = None,
    env_cls: Optional[Callable[..., Any]] = None,
    encode_fn: Optional[Callable[..., np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    """Run J472 choice-edit diagnostic and write JSONL rows to out_path."""
    out_path = Path(out_path)
    _refuse_overwrite(out_path)

    if make_world_fn is None or env_cls is None:
        mw = _get_memory_world()
        make_world_fn = mw.make_world if make_world_fn is None else make_world_fn
        env_cls = mw.MemoryEnv if env_cls is None else env_cls
    if encode_fn is None:
        encode_fn = _get_feedback_batch().encode
    if step_fn is None:
        step_fn = _get_integrated_memory().make_variant_step_fn(VARIANT)

    donor_cache: Dict[
        Tuple[str, SpecKey],
        Tuple[bool, List[int], Optional[np.ndarray]],
    ] = {}
    rows: List[Dict[str, Any]] = []

    def _get_donor(
        policy_name: str,
        policy_params: Mapping[str, jax.Array],
        spec: SpecKey,
    ) -> Tuple[bool, List[int], Optional[np.ndarray]]:
        key = (policy_name, spec)
        if key not in donor_cache:
            d_seed, d_delay, d_order, d_goal, d_mode = spec
            d_ok, d_actions, _d_inputs, d_state, _d_env, _d_obs, _d_prev = (
                state_carry._run_prefix_with_obs(
                    policy_params,
                    step_fn,
                    d_seed,
                    d_delay,
                    d_order,
                    d_goal,
                    d_mode,
                    make_world_fn=make_world_fn,
                    env_cls=env_cls,
                    encode_fn=encode_fn,
                )
            )
            donor_cache[key] = (d_ok, d_actions, d_state if d_ok else None)
        return donor_cache[key]

    with jax.default_matmul_precision("highest"):
        for policy_name in sorted(policies.keys()):
            policy_params = policies[policy_name]
            for seed in seeds:
                for delay in delays:
                    for order in orders:
                        for goal in goals:
                            for mode in modes:
                                for arm in arms:
                                    axis, op = split_arm(str(arm))
                                    # Always run receiver prefix from scratch.
                                    r_ok, r_actions, r_inputs, r_state, r_env, r_obs, r_prev = (
                                        state_carry._run_prefix_with_obs(
                                            policy_params,
                                            step_fn,
                                            int(seed),
                                            int(delay),
                                            int(order),
                                            int(goal),
                                            str(mode),
                                            make_world_fn=make_world_fn,
                                            env_cls=env_cls,
                                            encode_fn=encode_fn,
                                        )
                                    )
                                    recv_vec = r_state if (r_ok and r_state is not None) else None

                                    src_actions: List[int] = []
                                    dst_actions: List[int] = []
                                    src_vec: Optional[np.ndarray] = None
                                    dst_vec: Optional[np.ndarray] = None

                                    if axis is not None:
                                        # Obtain both donor prefixes even if receiver fails.
                                        src_spec, dst_spec = donor_pair_specs(
                                            int(seed), int(delay), int(order), int(goal), str(mode), axis
                                        )
                                        s_ok, s_acts, s_state = _get_donor(policy_name, policy_params, src_spec)
                                        d_ok, d_acts, d_state = _get_donor(policy_name, policy_params, dst_spec)
                                        src_actions = list(s_acts)
                                        dst_actions = list(d_acts)
                                        src_vec = s_state if s_ok else None
                                        dst_vec = d_state if d_ok else None

                                    used_vec = _compute_used_state(op, recv_vec, src_vec, dst_vec)

                                    if (
                                        r_ok
                                        and used_vec is not None
                                        and r_env is not None
                                        and r_obs is not None
                                        and r_prev is not None
                                    ):
                                        post_actions, post_inputs = state_carry._run_post_prefix(
                                            policy_params,
                                            step_fn,
                                            r_env,
                                            r_obs,
                                            r_prev,
                                            used_vec,
                                            int(delay),
                                            encode_fn=encode_fn,
                                        )
                                        r_actions.extend(post_actions)
                                        r_inputs.extend(post_inputs)

                                    rows.append(
                                        {
                                            "policy": str(policy_name),
                                            "seed": int(seed),
                                            "delay": int(delay),
                                            "order": int(order),
                                            "goal": int(goal),
                                            "mode": str(mode),
                                            "arm": str(arm),
                                            "actions": r_actions,
                                            "inputs": r_inputs,
                                            "receiver": _state_to_list(recv_vec),
                                            "source": _state_to_list(src_vec),
                                            "destination": _state_to_list(dst_vec),
                                            "used": _state_to_list(used_vec),
                                            "source_actions": src_actions,
                                            "destination_actions": dst_actions,
                                        }
                                    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return rows


# ---------------------------------------------------------------------------
# Validation & Scoring
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J472 choice-edit diagnostic runner.")
    parser.add_argument("--root", type=Path, required=True, help="J465 fit directory")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path (must not exist)")
    args = parser.parse_args(argv)

    _refuse_overwrite(args.out)
    policies = _get_persistence_fit().load_all(args.root)
    run_eval(policies, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
