"""J469-state-carry: Cross-world recurrent state transplantation diagnostic.

Evaluates whether the 32-float recurrent state carries a reusable choice of
branch AND later lookup decision between unrelated worlds.

CLI:
    python -m experiments.state_carry --root FIT_DIR --out NEW.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J469-state-carry"
EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
RECIPIENT_SEEDS: Tuple[int, ...] = tuple(range(469000, 469016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("offline_gap", "clean")
ARMS: Tuple[str, ...] = ("natural", "h0", "same", "side", "availability", "both")
DONOR_ARMS: Tuple[str, ...] = ("same", "side", "availability", "both")
DONOR_SEED_OFFSET: int = 1000
FEEDBACK_ARM: str = "feedback"
VARIANT: str = "aligned"
STATE_DIM: int = 32
PACK_DIM: int = 78
PREFIX_LEN: int = 3
PREFIX_ACTION: int = 1
FORK_ACTIONS: Tuple[int, int] = (1, 2)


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


def _hash_f32(arr: np.ndarray, expected_len: int) -> str:
    vec = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
    if vec.shape != (expected_len,):
        raise ValueError(f"Expected float32 shape ({expected_len},), got {vec.shape}")
    return hashlib.sha256(vec.tobytes()).hexdigest()


def _extract_action_and_state(out: Any) -> Tuple[int, np.ndarray]:
    if isinstance(out, Mapping):
        logits = out["logits"]
        next_state = out["state"]
    elif hasattr(out, "logits") and hasattr(out, "state"):
        logits = out.logits
        next_state = out.state
    elif isinstance(out, (tuple, list)) and len(out) >= 2:
        logits, next_state = out[0], out[1]
    else:
        raise TypeError(f"Unsupported step output type: {type(out)!r}")

    logits = np.asarray(logits)
    if logits.shape != (7,) or not np.isfinite(logits).all() or not np.isfinite(next_state).all():
        raise ValueError("Invalid seven-action step output")
    action = int(np.argmax(logits))
    state = np.ascontiguousarray(np.asarray(next_state, dtype=np.float32))
    if state.shape != (STATE_DIM,):
        raise ValueError(f"Expected state shape ({STATE_DIM},), got {state.shape}")
    return action, state


def _donor_spec(
    seed: int, delay: int, order: int, goal: int, mode: str, arm: str
) -> Tuple[int, int, int, int, str]:
    if arm not in DONOR_ARMS:
        raise ValueError(f"Expected donor arm in {DONOR_ARMS}, got {arm!r}")
    donor_seed = int(seed) + DONOR_SEED_OFFSET
    donor_delay = int(delay)
    donor_goal = 1 - int(goal)
    recipient_side = int(order) ^ int(goal)
    donor_side = (1 - recipient_side) if arm in ("side", "both") else recipient_side
    donor_order = donor_side ^ donor_goal
    if arm in ("availability", "both"):
        donor_mode = "clean" if mode == "offline_gap" else "offline_gap"
    else:
        donor_mode = mode
    return donor_seed, donor_delay, donor_order, donor_goal, donor_mode


def _run_post_prefix(
    policy_params: Mapping[str, jax.Array],
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    env: Any,
    obs: np.ndarray,
    prev_action: int,
    init_state: np.ndarray,
    delay: int,
    *,
    encode_fn: Callable[..., np.ndarray],
) -> Tuple[List[int], List[str]]:
    """Run unforced rollout from t=3 through gap decision at t=delay+5."""
    actions: List[int] = []
    input_hashes: List[str] = []
    state = init_state
    cur_obs = obs
    cur_prev: Optional[int] = prev_action

    # Schedule of steps starting at t=3:
    # - delay steps: must be INSPECT_0 (1)
    # - 1 step (fork at t=delay+3): must be 1 or 2
    # - 1 step (U at t=delay+4): must be 1
    # - 1 step (gap at t=delay+5): log decision without executing it
    total_post = delay + 3
    for idx in range(total_post):
        encoded = encode_fn(cur_obs, cur_prev, FEEDBACK_ARM)
        input_hashes.append(_hash_f32(encoded, PACK_DIM))
        out = step_fn(policy_params, jnp.asarray(encoded, dtype=jnp.float32), jnp.asarray(state, dtype=jnp.float32))
        action, next_state = _extract_action_and_state(out)
        actions.append(action)
        state = next_state

        if idx < delay:
            if action != PREFIX_ACTION:
                break
        elif idx == delay:
            if action not in FORK_ACTIONS:
                break
        elif idx == delay + 1:
            if action != PREFIX_ACTION:
                break
        else:
            # t = delay + 5: log gap decision without executing it.
            break

        cur_obs, _outcome, _done = env.step(action)
        cur_prev = action

    return actions, input_hashes


def _run_prefix_with_obs(
    policy_params: Mapping[str, jax.Array],
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    *,
    make_world_fn: Callable[..., Any],
    env_cls: Callable[..., Any],
    encode_fn: Callable[..., np.ndarray],
) -> Tuple[bool, List[int], List[str], Optional[np.ndarray], Optional[Any], Optional[np.ndarray], Optional[int]]:
    """Run unforced 3-step prefix from h0 and also return the post-prefix obs."""
    world = make_world_fn(seed, delay, order, goal, mode)
    env = env_cls(world)
    obs = env.reset()
    state = np.asarray(policy_params["h0"], dtype=np.float32)
    prev_action: Optional[int] = None
    actions: List[int] = []
    input_hashes: List[str] = []

    for _ in range(PREFIX_LEN):
        encoded = encode_fn(obs, prev_action, FEEDBACK_ARM)
        input_hashes.append(_hash_f32(encoded, PACK_DIM))
        out = step_fn(policy_params, jnp.asarray(encoded, dtype=jnp.float32), jnp.asarray(state, dtype=jnp.float32))
        action, next_state = _extract_action_and_state(out)
        actions.append(action)
        state = next_state
        if action != PREFIX_ACTION:
            return False, actions, input_hashes, None, None, None, None
        obs, _outcome, _done = env.step(action)
        prev_action = action

    return True, actions, input_hashes, state, env, obs, prev_action


def run_state_carry(
    policies: Mapping[str, Mapping[str, jax.Array]],
    out_path: Path,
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
    """Run the J469 state-carry diagnostic and write JSONL rows to out_path."""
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
        Tuple[str, int, int, int, int, str],
        Tuple[bool, List[int], Optional[np.ndarray], Optional[str]],
    ] = {}
    rows: List[Dict[str, Any]] = []

    def _get_donor(
        policy_name: str,
        policy_params: Mapping[str, jax.Array],
        d_seed: int,
        d_delay: int,
        d_order: int,
        d_goal: int,
        d_mode: str,
    ) -> Tuple[bool, List[int], Optional[np.ndarray], Optional[str]]:
        key = (policy_name, d_seed, d_delay, d_order, d_goal, d_mode)
        if key not in donor_cache:
            d_ok, d_actions, _d_inputs, d_state, _d_env, _d_obs, _d_prev = _run_prefix_with_obs(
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
            d_state_hash = _hash_f32(d_state, STATE_DIM) if (d_ok and d_state is not None) else None
            donor_cache[key] = (d_ok, d_actions, d_state, d_state_hash)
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
                                    r_ok, r_actions, r_inputs, r_state, r_env, r_obs, r_prev = _run_prefix_with_obs(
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
                                    r_state_hash = (
                                        _hash_f32(r_state, STATE_DIM)
                                        if (r_ok and r_state is not None)
                                        else None
                                    )

                                    donor_actions: List[int] = []
                                    donor_state_hash: Optional[str] = None
                                    used_state_hash: Optional[str] = None
                                    inject_state: Optional[np.ndarray] = None

                                    if arm == "natural":
                                        if r_ok and r_state is not None:
                                            inject_state = r_state
                                            used_state_hash = r_state_hash
                                    elif arm == "h0":
                                        if r_ok:
                                            inject_state = np.asarray(policy_params["h0"], dtype=np.float32)
                                            used_state_hash = _hash_f32(inject_state, STATE_DIM)
                                    else:
                                        d_seed, d_delay, d_order, d_goal, d_mode = _donor_spec(
                                            int(seed), int(delay), int(order), int(goal), str(mode), arm
                                        )
                                        d_ok, d_actions, d_state, d_state_hash = _get_donor(
                                            policy_name,
                                            policy_params,
                                            d_seed,
                                            d_delay,
                                            d_order,
                                            d_goal,
                                            d_mode,
                                        )
                                        donor_actions = list(d_actions)
                                        donor_state_hash = d_state_hash
                                        if r_ok and d_ok and d_state is not None:
                                            inject_state = d_state
                                            used_state_hash = d_state_hash

                                    if r_ok and inject_state is not None and r_env is not None and r_obs is not None and r_prev is not None:
                                        post_actions, post_inputs = _run_post_prefix(
                                            policy_params,
                                            step_fn,
                                            r_env,
                                            r_obs,
                                            r_prev,
                                            inject_state,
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
                                            "receiver_state": r_state_hash,
                                            "donor_actions": donor_actions,
                                            "donor_state": donor_state_hash,
                                            "used_state": used_state_hash,
                                        }
                                    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J469 cross-world state-carry runner.")
    parser.add_argument("--root", type=Path, required=True, help="J465 fit directory")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path (must not exist)")
    args = parser.parse_args(argv)

    _refuse_overwrite(args.out)
    policies = _get_persistence_fit().load_all(args.root)
    run_state_carry(policies, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
