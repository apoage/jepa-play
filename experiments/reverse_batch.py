"""J500-reverse-batch: Replace task0 revision rows with opposite-first reverse rollouts.

Starts from ``investigate_batch.training_batch()`` (or an injected ``base`` dict)
and replaces only ``task == 0``, ``i in 0..n-1``, ``d in (1, 2)``, ``s in (0, 1)``,
``kind in (0, 1, 2)`` revision rows with real ``BranchEnv`` rollouts of
``reverse_route.make_policy("reverse")`` using ``revise_world.cases(seed, n, (1, 2))``.

Preserves all keys, row order, resets, dtypes, and unaffected rows without
mutating ``base``. Validates full expected replacement key coverage, old row
alignment, successful terminal rollouts, and zero-padded inactive tails.

All sibling ``experiments.*`` imports are lazy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

EXPERIMENT_ID: str = "J500-reverse-batch"

TASK_REVISION: int = 0
DEFAULT_SEED: int = 406000
DEFAULT_N: int = 112
DELAYS: Tuple[int, ...] = (1, 2)
SIDES: Tuple[int, ...] = (0, 1)
KINDS: Tuple[int, ...] = (0, 1, 2)
PACK_DIM: int = 78

REQUIRED_KEYS: Tuple[str, ...] = ("obs", "actions", "valid", "reset", "keys")


def _get_investigate_batch():
    from experiments import investigate_batch

    return investigate_batch


def _get_revise_world():
    from experiments import revise_world

    return revise_world


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _get_branch_clock():
    from experiments import branch_clock

    return branch_clock


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_reverse_route():
    from experiments import reverse_route

    return reverse_route


def _copy_base(base: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    for name in REQUIRED_KEYS:
        if name not in base:
            raise ValueError(f"Base batch missing required key: {name!r}")

    out: Dict[str, np.ndarray] = {
        name: np.array(base[name], copy=True) for name in REQUIRED_KEYS
    }
    n_rows = out["obs"].shape[0]
    if out["obs"].ndim != 3:
        raise ValueError(f"Expected obs ndim=3, got shape {out['obs'].shape}")
    if out["obs"].shape[2] != PACK_DIM:
        raise ValueError(
            f"Expected obs last dim {PACK_DIM}, got {out['obs'].shape[2]}"
        )
    max_len = out["obs"].shape[1]
    if out["actions"].shape != (n_rows, max_len):
        raise ValueError(
            f"Expected actions shape {(n_rows, max_len)}, got {out['actions'].shape}"
        )
    if out["valid"].shape != (n_rows, max_len):
        raise ValueError(
            f"Expected valid shape {(n_rows, max_len)}, got {out['valid'].shape}"
        )
    if out["reset"].shape != (n_rows, max_len):
        raise ValueError(
            f"Expected reset shape {(n_rows, max_len)}, got {out['reset'].shape}"
        )
    if out["keys"].ndim != 2 or out["keys"].shape[0] != n_rows or out["keys"].shape[1] != 7:
        raise ValueError(
            f"Expected keys shape ({n_rows}, 7), got {out['keys'].shape}"
        )
    return out


def _expected_case_keys(n: int) -> set[Tuple[int, int, int, int]]:
    return {
        (int(i), int(d), int(s), int(kind))
        for i in range(int(n))
        for d in DELAYS
        for s in SIDES
        for kind in KINDS
    }


def _find_replacement_rows(
    keys: np.ndarray,
    expected: set[Tuple[int, int, int, int]],
) -> Dict[Tuple[int, int, int, int], int]:
    row_by_case: Dict[Tuple[int, int, int, int], int] = {}
    for row_idx in range(keys.shape[0]):
        task = int(keys[row_idx, 0])
        if task != TASK_REVISION:
            continue
        case_key = (
            int(keys[row_idx, 1]),
            int(keys[row_idx, 2]),
            int(keys[row_idx, 3]),
            int(keys[row_idx, 4]),
        )
        if case_key not in expected:
            continue
        if case_key in row_by_case:
            raise ValueError(
                f"Duplicate replacement key {case_key} at rows "
                f"{row_by_case[case_key]} and {row_idx}"
            )
        row_by_case[case_key] = row_idx

    if set(row_by_case.keys()) != expected:
        missing = sorted(expected - set(row_by_case.keys()))
        raise ValueError(
            f"Replacement key coverage mismatch: missing={missing[:5]} "
            f"(total missing {len(missing)})"
        )
    return row_by_case


def _validate_old_row(
    obs_row: np.ndarray,
    act_row: np.ndarray,
    val_row: np.ndarray,
    rst_row: np.ndarray,
    case_key: Tuple[int, int, int, int],
) -> None:
    if val_row.shape != act_row.shape or rst_row.shape != act_row.shape:
        raise ValueError(f"Old row shape mismatch for {case_key}")
    if not np.any(val_row):
        raise ValueError(f"Old row has no active steps for {case_key}")
    if np.any(act_row[~val_row] != 0):
        raise ValueError(f"Old row has nonzero padded actions for {case_key}")
    if np.any(obs_row[~val_row] != 0):
        raise ValueError(f"Old row has nonzero padded obs for {case_key}")


def _rollout_reverse_case(
    case_key: Tuple[int, int, int, int],
    world: Any,
    max_len: int,
    *,
    be: Any,
    bc: Any,
    rw: Any,
    fb: Any,
    rr: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    i, d, s, kind = case_key
    fork_id = rw.fork_node_for_delay(d)
    max_ops = rw.budget_for_delay(d)
    env = be.BranchEnv(world, max_ops=max_ops, extra_forks=frozenset({fork_id}))
    controller = rr.make_policy("reverse")

    obs = env.reset()
    prev_action: Optional[int] = None
    obs_list: List[np.ndarray] = []
    act_list: List[int] = []
    done = False

    while not done:
        packed = np.asarray(bc.pack(obs), dtype=np.float32)
        obs78 = np.asarray(fb.encode(packed, prev_action, "feedback"), dtype=np.float32)
        action = int(controller.act(obs78))
        obs_list.append(obs78)
        act_list.append(action)
        obs, _outcome, done = env.step(action)
        prev_action = action
        if len(act_list) > max_ops:
            raise RuntimeError(
                f"Reverse rollout exceeded budget {max_ops} for {case_key}"
            )

    ep_len = len(act_list)
    if ep_len == 0:
        raise RuntimeError(f"Empty reverse rollout for {case_key}")
    if ep_len > max_len:
        raise ValueError(
            f"Reverse rollout length {ep_len} exceeds max_len={max_len} for {case_key}"
        )

    correct, premature = env.score()
    invalid_ops = int(env._invalid_ops)
    term_by = str(env._terminated_by).lower()
    last_action = act_list[-1]
    expected_term = be.ABSTAIN if kind == 2 else be.ANSWER
    timeout = term_by == "timeout" or (
        term_by not in ("answer", "abstain") and ep_len >= max_ops
    )
    if (
        not bool(correct)
        or bool(premature)
        or invalid_ops != 0
        or timeout
        or last_action != expected_term
    ):
        raise RuntimeError(
            f"Reverse rollout failed terminal validation for {case_key}: "
            f"correct={correct} premature={premature} invalid_ops={invalid_ops} "
            f"timeout={timeout} last_action={last_action} expected={expected_term}"
        )

    obs_pad = np.zeros((max_len, PACK_DIM), dtype=np.float32)
    act_pad = np.zeros((max_len,), dtype=np.int32)
    val_pad = np.zeros((max_len,), dtype=bool)
    obs_pad[:ep_len] = np.asarray(obs_list, dtype=np.float32)
    act_pad[:ep_len] = np.asarray(act_list, dtype=np.int32)
    val_pad[:ep_len] = True
    return obs_pad, act_pad, val_pad


def training_batch(
    *,
    base: Optional[Mapping[str, np.ndarray]] = None,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
) -> Dict[str, np.ndarray]:
    """Return a copy of ``base`` with task0 revision rows replaced by reverse rollouts."""
    if base is None:
        base = _get_investigate_batch().training_batch()

    out = _copy_base(base)
    max_len = out["obs"].shape[1]
    expected = _expected_case_keys(int(n))
    row_by_case = _find_replacement_rows(out["keys"], expected)

    rw = _get_revise_world()
    be = _get_branch_env()
    bc = _get_branch_clock()
    fb = _get_feedback_batch()
    rr = _get_reverse_route()

    worlds: Dict[Tuple[int, int, int, int], Any] = {}
    for key, world in rw.cases(seed=int(seed), n=int(n), delays=DELAYS):
        norm_key = (int(key[0]), int(key[1]), int(key[2]), int(key[3]))
        if norm_key in worlds:
            raise ValueError(f"Duplicate revise_world key: {norm_key}")
        worlds[norm_key] = world

    if set(worlds.keys()) != expected:
        missing = sorted(expected - set(worlds.keys()))
        extra = sorted(set(worlds.keys()) - expected)
        raise ValueError(
            f"revise_world key coverage mismatch: missing={missing[:5]} extra={extra[:5]}"
        )

    for case_key in sorted(expected):
        row_idx = row_by_case[case_key]
        _validate_old_row(
            out["obs"][row_idx],
            out["actions"][row_idx],
            out["valid"][row_idx],
            out["reset"][row_idx],
            case_key,
        )
        if not np.array_equal(out["keys"][row_idx], (TASK_REVISION, *case_key, 0, 0)):
            raise ValueError(f"Noncanonical revision key {case_key}")
        route = rw.expert_actions(*case_key[1:])
        if not np.array_equal(out["valid"][row_idx], np.arange(max_len) < len(route)):
            raise ValueError(f"Old validity mismatch for {case_key}")
        if not np.array_equal(out["actions"][row_idx, :len(route)], route):
            raise ValueError(f"Old action mismatch for {case_key}")
        packed = rw.expert_inputs(case_key, worlds[case_key])
        for t, observation in enumerate(packed):
            encoded = fb.encode(observation, route[t - 1] if t else None, "feedback")
            if not np.array_equal(out["obs"][row_idx, t], encoded):
                raise ValueError(f"Old input mismatch for {case_key} at {t}")
        obs_pad, act_pad, val_pad = _rollout_reverse_case(
            case_key,
            worlds[case_key],
            max_len,
            be=be,
            bc=bc,
            rw=rw,
            fb=fb,
            rr=rr,
        )
        # Validate zero-padded inactive tails after active steps.
        if np.any(act_pad[~val_pad] != 0) or np.any(obs_pad[~val_pad] != 0):
            raise RuntimeError(f"Nonzero padding produced for {case_key}")

        out["obs"][row_idx] = obs_pad.astype(out["obs"].dtype, copy=False)
        out["actions"][row_idx] = act_pad.astype(out["actions"].dtype, copy=False)
        out["valid"][row_idx] = val_pad.astype(out["valid"].dtype, copy=False)

    return out
