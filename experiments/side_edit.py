"""J509-side-edit: Cross-task causal state edit diagnostic.

Compares whether the same 32-float recurrent state difference encodes matched
preview side or next physical branch action across:
  - old offline revision (revise_world, KIND_DIRECT, prefix = 2x INSPECT_0)
  - offline complete memory (memory_world, goal=0, mode=offline_complete,
    prefix = 3x INSPECT_0)

Does not score results or select signs post hoc. Writes raw JSONL rows.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J509-side-edit"
FAMILIES: Tuple[str, ...] = ("old", "memory")
DELAYS: Tuple[int, ...] = (1, 2)
SIDES: Tuple[int, ...] = (0, 1)
ARMS: Tuple[str, ...] = (
    "intact",
    "zero",
    "within_plus",
    "within_minus",
    "cross_plus",
    "cross_minus",
    "reset",
)
DONOR_SEED_OFFSET: int = 2000
OLD_SEED: int = 509000
MEMORY_SEED: int = 510000
STATE_DIM: int = 32
PACK_DIM: int = 78
FEEDBACK_ARM: str = "feedback"
INSPECT_0: int = 1
INSPECT_1: int = 2
from experiments.branch_env import SAVE

EXPECTED_ROW_FIELDS: Tuple[str, ...] = (
    "policy",
    "family",
    "i",
    "delay",
    "side",
    "arm",
    "prefix",
    "donor_ok",
    "tail",
    "hashes",
    "r",
    "used",
    "h_side",
    "h_other",
    "h0",
)

DonorKey = Tuple[str, str, int, int, int]  # (policy, family, i, delay, side)


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _get_branch_clock():
    from experiments import branch_clock

    return branch_clock


def _get_revise_world():
    from experiments import revise_world

    return revise_world


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_policy_step():
    from jepa_play import policy_step

    return policy_step


def _refuse_overwrite(out_path: Path) -> None:
    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")


def _hash_obs(obs: np.ndarray) -> str:
    vec = np.ascontiguousarray(np.asarray(obs, dtype=np.float32))
    if vec.shape != (PACK_DIM,) or not np.isfinite(vec).all():
        raise ValueError(f"Expected finite float32 obs shape ({PACK_DIM},), got {vec.shape}")
    return hashlib.sha256(vec.tobytes()).hexdigest()


def _state_to_list(arr: Optional[np.ndarray]) -> Optional[List[float]]:
    if arr is None:
        return None
    vec = np.asarray(arr, dtype=np.float32)
    if vec.shape != (STATE_DIM,) or not np.isfinite(vec).all():
        raise ValueError(f"Expected finite float32 state shape ({STATE_DIM},), got {vec.shape}")
    return [float(x) for x in vec]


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

    logits_arr = np.asarray(logits)
    state_arr = np.ascontiguousarray(np.asarray(next_state, dtype=np.float32))
    if logits_arr.shape != (7,) or not np.isfinite(logits_arr).all():
        raise ValueError(f"Invalid 7-action logits shape/values: {logits_arr.shape}")
    if state_arr.shape != (STATE_DIM,) or not np.isfinite(state_arr).all():
        raise ValueError(f"Invalid state shape/values: {state_arr.shape}")
    return int(np.argmax(logits_arr)), state_arr


def _pack_obs(family: str, obs: Any) -> np.ndarray:
    if family == "old":
        return np.asarray(_get_branch_clock().pack(obs), dtype=np.float32)
    return np.asarray(obs, dtype=np.float32)


def _prefix_len(family: str) -> int:
    return 2 if family == "old" else 3


def _tail_required(family: str, delay: int) -> Tuple[int, ...]:
    if family == "old":
        return (INSPECT_0,) * int(delay) + (SAVE,)
    return (INSPECT_0,) * int(delay)


def _make_env(family: str, world: Any, delay: int) -> Any:
    if family == "old":
        be = _get_branch_env()
        rw = _get_revise_world()
        fork_id = rw.fork_node_for_delay(int(delay))
        return be.BranchEnv(
            world,
            max_ops=rw.budget_for_delay(int(delay)),
            extra_forks=frozenset({fork_id}),
        )
    return _get_memory_world().MemoryEnv(world)


def _build_old_worlds(seed: int, n: int, delays: Sequence[int]) -> Dict[Tuple[int, int, int], Any]:
    rw = _get_revise_world()
    out: Dict[Tuple[int, int, int], Any] = {}
    for (i, d, s, kind), world in rw.cases(seed=int(seed), n=int(n), delays=tuple(delays)):
        if kind == rw.KIND_DIRECT:
            out[(int(i), int(d), int(s))] = world
    return out


def _build_memory_world(seed: int, i: int, delay: int, side: int) -> Any:
    return _get_memory_world().make_world(
        int(seed) + int(i),
        int(delay),
        int(side),
        0,
        "offline_complete",
    )


def _run_prefix(
    policy_params: Any,
    step_fn: Callable[[Any, jax.Array, jax.Array], Any],
    encode_fn: Callable[[np.ndarray, Optional[int], str], np.ndarray],
    family: str,
    world: Any,
    delay: int,
    h0: np.ndarray,
) -> Tuple[bool, List[int], Optional[np.ndarray], Any, Any, Optional[int]]:
    """Run prefix from h0 requiring INSPECT_0 * (2 if old else 3)."""
    env = _make_env(family, world, delay)
    obs = env.reset()
    prev_action: Optional[int] = None
    state = np.array(h0, dtype=np.float32, copy=True)
    prefix_actions: List[int] = []
    need = _prefix_len(family)

    for _ in range(need):
        packed = _pack_obs(family, obs)
        enc = np.asarray(encode_fn(packed, prev_action, FEEDBACK_ARM), dtype=np.float32)
        out = step_fn(policy_params, jnp.asarray(enc, dtype=jnp.float32), jnp.asarray(state, dtype=jnp.float32))
        action, next_state = _extract_action_and_state(out)
        prefix_actions.append(int(action))
        if int(action) != INSPECT_0:
            return False, prefix_actions, None, None, None, None
        obs, _outcome, _done = env.step(int(action))
        prev_action = int(action)
        state = next_state

    return True, prefix_actions, state, env, obs, prev_action


def _run_tail(
    policy_params: Any,
    step_fn: Callable[[Any, jax.Array, jax.Array], Any],
    encode_fn: Callable[[np.ndarray, Optional[int], str], np.ndarray],
    family: str,
    env: Any,
    obs: Any,
    prev_action: Optional[int],
    used_state: np.ndarray,
    delay: int,
) -> Tuple[List[int], List[str]]:
    """Run post-preview tail through first branch proposal without executing it."""
    state = np.array(used_state, dtype=np.float32, copy=True)
    cur_obs = obs
    cur_prev = prev_action
    required = _tail_required(family, delay)
    tail: List[int] = []
    hashes: List[str] = []

    for req_action in required:
        packed = _pack_obs(family, cur_obs)
        enc = np.asarray(encode_fn(packed, cur_prev, FEEDBACK_ARM), dtype=np.float32)
        hashes.append(_hash_obs(enc))
        out = step_fn(policy_params, jnp.asarray(enc, dtype=jnp.float32), jnp.asarray(state, dtype=jnp.float32))
        action, next_state = _extract_action_and_state(out)
        tail.append(int(action))
        if int(action) != int(req_action):
            return tail, hashes
        cur_obs, _outcome, _done = env.step(int(action))
        cur_prev = int(action)
        state = next_state

    # First branch proposal: record hash and action, stop before execution.
    packed = _pack_obs(family, cur_obs)
    enc = np.asarray(encode_fn(packed, cur_prev, FEEDBACK_ARM), dtype=np.float32)
    hashes.append(_hash_obs(enc))
    out = step_fn(policy_params, jnp.asarray(enc, dtype=jnp.float32), jnp.asarray(state, dtype=jnp.float32))
    action, _next_state = _extract_action_and_state(out)
    tail.append(int(action))
    return tail, hashes


def _compute_used(
    arm: str,
    r: np.ndarray,
    h0: np.ndarray,
    h_side: Optional[np.ndarray],
    h_other: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    if arm == "intact":
        return np.array(r, dtype=np.float32, copy=True)
    if arm == "reset":
        return np.array(h0, dtype=np.float32, copy=True)
    if h_side is None or h_other is None:
        return None
    if arm == "zero":
        return (r + (h_side - h_side)).astype(np.float32)
    if arm in ("within_plus", "cross_plus"):
        return (r + (h_other - h_side)).astype(np.float32)
    if arm in ("within_minus", "cross_minus"):
        return (r - (h_other - h_side)).astype(np.float32)
    raise ValueError(f"Unknown arm: {arm!r}")


def run(
    policies: Mapping[str, Any],
    out_path: Path | str,
    *,
    old_seed: int = OLD_SEED,
    memory_seed: int = MEMORY_SEED,
    n: int = 32,
    step_fn: Optional[Callable[[Any, jax.Array, jax.Array], Any]] = None,
) -> List[Dict[str, Any]]:
    """Run J509 side-edit diagnostic and write raw JSONL rows to ``out_path``."""
    out_path = Path(out_path)
    _refuse_overwrite(out_path)

    if step_fn is None:
        step_fn = _get_policy_step().step
    encode_fn = _get_feedback_batch().encode

    old_recv_worlds = _build_old_worlds(old_seed, n, DELAYS)
    old_donor_worlds = _build_old_worlds(old_seed + DONOR_SEED_OFFSET, n, DELAYS)

    donor_cache: Dict[DonorKey, Tuple[bool, Optional[np.ndarray]]] = {}

    def _get_donor(policy_name: str, policy_params: Any, family: str, i: int, delay: int, side: int) -> Tuple[bool, Optional[np.ndarray]]:
        key: DonorKey = (policy_name, family, int(i), int(delay), int(side))
        if key not in donor_cache:
            if family == "old":
                d_world = old_donor_worlds[(int(i), int(delay), int(side))]
            else:
                d_world = _build_memory_world(memory_seed + DONOR_SEED_OFFSET, i, delay, side)
            d_ok, _d_prefix, d_state, _env, _obs, _prev = _run_prefix(
                policy_params, step_fn, encode_fn, family, d_world, delay, h0
            )
            donor_cache[key] = (d_ok, d_state if d_ok else None)
        return donor_cache[key]

    rows: List[Dict[str, Any]] = []
    with jax.default_matmul_precision("highest"):
        for policy_name in sorted(policies.keys()):
            policy_params = policies[policy_name]
            h0 = np.asarray(policy_params["h0"], dtype=np.float32)
            if h0.shape != (STATE_DIM,) or not np.isfinite(h0).all():
                raise ValueError("Invalid initial state")
            for family in FAMILIES:
                other_family = "memory" if family == "old" else "old"
                for i in range(int(n)):
                    for delay in DELAYS:
                        for side in SIDES:
                            if family == "old":
                                r_world = old_recv_worlds[(i, delay, side)]
                            else:
                                r_world = _build_memory_world(memory_seed, i, delay, side)

                            for arm in ARMS:
                                r_ok, prefix_actions, r_state, r_env, r_obs, r_prev = _run_prefix(
                                    policy_params, step_fn, encode_fn, family, r_world, delay, h0
                                )

                                donor_ok = True
                                h_side_vec: Optional[np.ndarray] = None
                                h_other_vec: Optional[np.ndarray] = None
                                used_vec: Optional[np.ndarray] = None
                                tail: List[int] = []
                                hashes: List[str] = []

                                if r_ok and r_state is not None:
                                    if arm in ("intact", "reset"):
                                        used_vec = _compute_used(arm, r_state, h0, None, None)
                                    else:
                                        d_family = other_family if arm.startswith("cross_") else family
                                        ok_s, vec_s = _get_donor(policy_name, policy_params, d_family, i, delay, side)
                                        ok_o, vec_o = _get_donor(policy_name, policy_params, d_family, i, delay, 1 - side)
                                        if arm == "zero":
                                            donor_ok = bool(ok_s and ok_o and vec_s is not None and vec_o is not None)
                                        else:
                                            donor_ok = bool(ok_s and ok_o and vec_s is not None and vec_o is not None)
                                        if donor_ok and vec_s is not None and vec_o is not None:
                                            h_side_vec = vec_s
                                            h_other_vec = vec_o
                                            used_vec = _compute_used(arm, r_state, h0, h_side_vec, h_other_vec)

                                    if used_vec is not None and r_env is not None and r_obs is not None:
                                        tail, hashes = _run_tail(
                                            policy_params,
                                            step_fn,
                                            encode_fn,
                                            family,
                                            r_env,
                                            r_obs,
                                            r_prev,
                                            used_vec,
                                            delay,
                                        )

                                row = {
                                    "policy": str(policy_name),
                                    "family": str(family),
                                    "i": int(i),
                                    "delay": int(delay),
                                    "side": int(side),
                                    "arm": str(arm),
                                    "prefix": prefix_actions,
                                    "donor_ok": bool(donor_ok),
                                    "tail": tail,
                                    "hashes": hashes,
                                    "r": _state_to_list(r_state if r_ok else None),
                                    "used": _state_to_list(used_vec),
                                    "h_side": _state_to_list(h_side_vec),
                                    "h_other": _state_to_list(h_other_vec),
                                    "h0": _state_to_list(h0),
                                }
                                rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return rows
