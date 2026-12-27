"""J490-prefix-collision: Analytical CPU witness for prefix collision.

Checks whether the older offline switch demonstration (``revise_world.KIND_SWITCH``
on ``BranchEnv`` with budget ``d + 7``) and the newer offline investigation
demonstration (``revisit_world`` ``branch_hit`` with ``memory=None`` on
``MemoryEnv`` with budget ``d + 13``) produce byte-identical FP32 78-float
pre-action feedback histories and identical executed actions through
observation index ``d + 4`` (0-based), while requiring different next actions
(``RETURN`` vs ``INSPECT_0``).

Also checks historical training rows (``task == 0, kind == 1, index < 112``)
from an actual ``investigate_batch.training_batch()`` (or an injected DEV
mini-batch with the same key schema) against freshly constructed offline
``branch_hit`` counterparts using the same seed and index.

All outputs are JSON-safe aggregates only. No model scores, training, or GPU.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments import budget_view
from jepa_play.read_action import MEM_AVAILABLE_SLOT

EXPERIMENT_ID: str = "J490-prefix-collision"

DEFAULT_SEED: int = 490000
DEFAULT_N: int = 32
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2)
DEFAULT_SIDES: Tuple[int, ...] = (0, 1)

HISTORICAL_SEED: int = 406000
HISTORICAL_N: int = 112

PACK_DIM: int = 78
TASK_REVISION: int = 0
KIND_SWITCH: int = 1


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _get_branch_clock():
    from experiments import branch_clock

    return branch_clock


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_revise_world():
    from experiments import revise_world

    return revise_world


def _get_revisit_world():
    from experiments import revisit_world

    return revisit_world


def _get_revisit_score():
    from experiments import revisit_score

    return revisit_score


def _get_investigate_batch():
    from experiments import investigate_batch

    return investigate_batch


def _decision_index(d: int) -> int:
    """Zero-based observation index of the first action mismatch: ``d + 4``."""
    return int(d) + 4


def _rollout_old_switch(
    key: Tuple[int, int, int, int],
    world: object,
    be,
    bc,
    fb,
    revise_world,
) -> Dict[str, Any]:
    """Roll out ``revise_world`` ``KIND_SWITCH`` on real ``BranchEnv``."""
    _i, d, s, kind = key
    actions = tuple(int(a) for a in revise_world.expert_actions(d, s, kind))
    fork_id = revise_world.fork_node_for_delay(d)
    budget = revise_world.budget_for_delay(d)
    env = be.BranchEnv(world, max_ops=budget, extra_forks=frozenset({fork_id}))
    obs = env.reset()

    packed_obs: List[np.ndarray] = []
    remaining_budgets: List[int] = []
    prev: Optional[int] = None
    done = False

    for t, action in enumerate(actions):
        raw = np.asarray(bc.pack(obs), dtype=np.float32)
        enc = fb.encode(raw, prev, "feedback")
        packed_obs.append(enc)
        remaining_budgets.append(int(budget - t))
        obs, _out, done = env.step(action)
        prev = action

    correct, premature = env.score()
    valid_terminal = bool(
        done
        and correct
        and not premature
        and getattr(env, "_invalid_ops", 0) == 0
    )

    return {
        "obs": np.stack(packed_obs, axis=0).astype(np.float32, copy=False),
        "actions": np.asarray(actions, dtype=np.int32),
        "budget": int(budget),
        "cost": int(len(actions)),
        "remaining_budgets": remaining_budgets,
        "done": bool(done),
        "correct": bool(correct),
        "premature": bool(premature),
        "valid_terminal": valid_terminal,
    }


def _rollout_new_branch_hit(
    world: object,
    d: int,
    s: int,
    *,
    offline: bool,
    fb,
    mw,
    revisit_score,
    revisit_world,
) -> Dict[str, Any]:
    """Roll out ``revisit_world`` ``branch_hit`` on real ``MemoryEnv``."""
    use_world = replace(world, memory=None) if offline else world
    actions = tuple(int(a) for a in revisit_score.expected_route(d, s, "branch_hit"))
    budget = int(revisit_world.budget_for_delay(d))
    env = mw.MemoryEnv(use_world)
    obs = env.reset()

    packed_obs: List[np.ndarray] = []
    remaining_budgets: List[int] = []
    prev: Optional[int] = None
    done = False
    invalid_step = False

    for t, action in enumerate(actions):
        enc = fb.encode(obs, prev, "feedback")
        packed_obs.append(enc)
        remaining_budgets.append(int(budget - t))
        obs, outcome, done = env.step(action)
        if outcome == mw.OUTCOME_INVALID or env.invalid > 0:
            invalid_step = True
        prev = action

    valid_terminal = bool(
        done and env.at_goal and actions[-1] == mw.ANSWER
        and not invalid_step and env.invalid == 0 and env.budget == budget
    )

    return {
        "obs": np.stack(packed_obs, axis=0).astype(np.float32, copy=False),
        "actions": np.asarray(actions, dtype=np.int32),
        "budget": int(budget),
        "cost": int(len(actions)),
        "remaining_budgets": remaining_budgets,
        "done": bool(done),
        "valid_terminal": valid_terminal,
    }


def _check_pair(
    d: int,
    old_run: Dict[str, Any],
    new_run: Dict[str, Any],
    new_online_run: Optional[Dict[str, Any]],
    be,
) -> Dict[str, Any]:
    """Compare one old ``KIND_SWITCH`` vs new offline ``branch_hit`` pair."""
    dec = _decision_index(d)
    prefix_len = dec + 1  # inclusive of observation d+4

    old_obs = old_run["obs"]
    new_obs = new_run["obs"]
    old_acts = old_run["actions"]
    new_acts = new_run["actions"]

    has_prefix = (
        old_obs.shape[0] >= prefix_len
        and new_obs.shape[0] >= prefix_len
        and old_acts.shape[0] >= prefix_len
        and new_acts.shape[0] >= prefix_len
    )
    if not has_prefix:
        return {
            "byte_identical_prefix": False,
            "identical_prefix_actions": False,
            "expected_mismatch": False,
            "both_terminal_valid": False,
            "full_collision": False,
            "budget_distinguishes": False,
            "memory_flag_distinguishes": False,
            "online_breaks_equality": False,
        }

    byte_identical = bool(
        old_obs[:prefix_len].tobytes() == new_obs[:prefix_len].tobytes()
    )
    identical_prefix_actions = bool(
        np.array_equal(old_acts[:dec], new_acts[:dec])
    )
    expected_mismatch = bool(
        int(old_acts[dec]) == int(be.RETURN)
        and int(new_acts[dec]) == int(be.INSPECT_0)
    )
    both_terminal_valid = bool(
        old_run["valid_terminal"] and new_run["valid_terminal"]
    )
    full_collision = bool(
        byte_identical
        and identical_prefix_actions
        and expected_mismatch
        and both_terminal_valid
    )

    views = [
        budget_view.encode(run["obs"][dec], int(run["actions"][dec-1]),
                           run["remaining_budgets"][dec])
        for run in (old_run, new_run)
    ]
    budget_distinguishes = bool(views[0][-1] != views[1][-1])
    memory_flag_distinguishes = not np.array_equal(
        old_obs[:prefix_len, MEM_AVAILABLE_SLOT], new_obs[:prefix_len, MEM_AVAILABLE_SLOT]
    )
    online_breaks_equality = False
    if new_online_run is not None and new_online_run["valid_terminal"]:
        control = new_obs[:prefix_len].copy()
        control[0, MEM_AVAILABLE_SLOT] = 1.0
        online_breaks_equality = bool(
            new_obs[0, MEM_AVAILABLE_SLOT] == 0.0
            and control.tobytes() == new_online_run["obs"][:prefix_len].tobytes()
        )

    return {
        "byte_identical_prefix": byte_identical,
        "identical_prefix_actions": identical_prefix_actions,
        "expected_mismatch": expected_mismatch,
        "both_terminal_valid": both_terminal_valid,
        "full_collision": full_collision,
        "budget_distinguishes": budget_distinguishes,
        "memory_flag_distinguishes": memory_flag_distinguishes,
        "online_breaks_equality": online_breaks_equality,
    }


def _aggregate_pair_results(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    if total == 0:
        return {
            "total": 0,
            "byte_identical_prefix_count": 0,
            "identical_prefix_actions_count": 0,
            "expected_mismatch_count": 0,
            "both_terminal_valid_count": 0,
            "full_collision_count": 0,
            "all_collide": False,
            "controls": {
                "budget_distinguishes_count": 0,
                "budget_distinguishes_rate": 0.0,
                "memory_flag_distinguishes_count": 0,
                "memory_flag_distinguishes_rate": 0.0,
                "online_breaks_equality_count": 0,
                "online_breaks_equality_rate": 0.0,
            },
        }

    def _cnt(key: str) -> int:
        return sum(1 for r in results if r[key])

    b_cnt = _cnt("budget_distinguishes")
    m_cnt = _cnt("memory_flag_distinguishes")
    o_cnt = _cnt("online_breaks_equality")
    full_cnt = _cnt("full_collision")

    return {
        "total": total,
        "byte_identical_prefix_count": _cnt("byte_identical_prefix"),
        "identical_prefix_actions_count": _cnt("identical_prefix_actions"),
        "expected_mismatch_count": _cnt("expected_mismatch"),
        "both_terminal_valid_count": _cnt("both_terminal_valid"),
        "full_collision_count": full_cnt,
        "all_collide": bool(full_cnt == total),
        "controls": {
            "budget_distinguishes_count": b_cnt,
            "budget_distinguishes_rate": float(b_cnt / total),
            "memory_flag_distinguishes_count": m_cnt,
            "memory_flag_distinguishes_rate": float(m_cnt / total),
            "online_breaks_equality_count": o_cnt,
            "online_breaks_equality_rate": float(o_cnt / total),
        },
    }


def _run_fresh_check(
    *,
    seed: int,
    n: int,
    delays: Tuple[int, ...],
) -> Dict[str, Any]:
    be = _get_branch_env()
    bc = _get_branch_clock()
    fb = _get_feedback_batch()
    mw = _get_memory_world()
    revise_world = _get_revise_world()
    revisit_world = _get_revisit_world()
    revisit_score = _get_revisit_score()

    old_worlds: Dict[Tuple[int, int, int], object] = {}
    for (i, d, s, kind), world in revise_world.cases(seed, n, delays):
        if kind == revise_world.KIND_SWITCH:
            old_worlds[(i, d, s)] = world

    new_worlds: Dict[Tuple[int, int, int], object] = {}
    for (i, d, s, mode), world in revisit_world.cases(seed, n, delays):
        if mode == "branch_hit":
            new_worlds[(i, d, s)] = world

    pair_results: List[Dict[str, Any]] = []
    for i in range(n):
        for d in sorted(delays):
            for s in DEFAULT_SIDES:
                old_key = (i, d, s, revise_world.KIND_SWITCH)
                old_run = _rollout_old_switch(
                    old_key, old_worlds[(i, d, s)], be, bc, fb, revise_world
                )
                new_run = _rollout_new_branch_hit(
                    new_worlds[(i, d, s)],
                    d,
                    s,
                    offline=True,
                    fb=fb,
                    mw=mw,
                    revisit_score=revisit_score,
                    revisit_world=revisit_world,
                )
                new_online_run = _rollout_new_branch_hit(
                    new_worlds[(i, d, s)],
                    d,
                    s,
                    offline=False,
                    fb=fb,
                    mw=mw,
                    revisit_score=revisit_score,
                    revisit_world=revisit_world,
                )
                pair_results.append(
                    _check_pair(d, old_run, new_run, new_online_run, be)
                )

    summary = _aggregate_pair_results(pair_results)
    summary["seed"] = int(seed)
    summary["n"] = int(n)
    summary["delays"] = [int(d) for d in sorted(delays)]
    summary["sides"] = [int(s) for s in DEFAULT_SIDES]
    return summary


def _run_historical_check(
    *,
    training_batch: Optional[Mapping[str, np.ndarray]],
    hist_seed: int,
    hist_n: int,
    delays: Tuple[int, ...],
) -> Dict[str, Any]:
    be = _get_branch_env()
    bc = _get_branch_clock()
    fb = _get_feedback_batch()
    mw = _get_memory_world()
    revise_world = _get_revise_world()
    revisit_world = _get_revisit_world()
    revisit_score = _get_revisit_score()

    if training_batch is None:
        batch = _get_investigate_batch().training_batch()
    else:
        batch = training_batch

    obs_arr = np.asarray(batch["obs"], dtype=np.float32)
    act_arr = np.asarray(batch["actions"], dtype=np.int32)
    keys_arr = np.asarray(batch["keys"], dtype=np.int32)

    # Index actual task=0, kind=1, index<hist_n rows by (index, d, side).
    # Key layout: [task, index, d, side, kind, ...]
    batch_rows: Dict[Tuple[int, int, int], int] = {}
    for row_idx in range(keys_arr.shape[0]):
        task = int(keys_arr[row_idx, 0])
        index = int(keys_arr[row_idx, 1])
        d = int(keys_arr[row_idx, 2])
        side = int(keys_arr[row_idx, 3])
        kind = int(keys_arr[row_idx, 4])
        if task == TASK_REVISION and kind == KIND_SWITCH and 0 <= index < hist_n:
            if (index, d, side) in batch_rows:
                raise ValueError("Duplicate historical switch")
            batch_rows[(index, d, side)] = row_idx

    if training_batch is None and set(batch_rows) != {
        (i, d, side) for i in range(hist_n) for d in delays for side in DEFAULT_SIDES
    }:
        raise ValueError("Incomplete historical grid")


    if not batch_rows:
        return {
            "seed": int(hist_seed),
            "n": int(hist_n),
            "total": 0,
            "old_matches_batch_obs_count": 0,
            "old_matches_batch_action_count": 0,
            "full_collision_count": 0,
            "all_collide": False,
            "all_old_match_batch": False,
            "controls": {
                "budget_distinguishes_count": 0,
                "budget_distinguishes_rate": 0.0,
                "memory_flag_distinguishes_count": 0,
                "memory_flag_distinguishes_rate": 0.0,
                "online_breaks_equality_count": 0,
                "online_breaks_equality_rate": 0.0,
            },
        }

    needed_n = max(k[0] for k in batch_rows) + 1
    old_worlds: Dict[Tuple[int, int, int], object] = {}
    for (i, d, s, kind), world in revise_world.cases(hist_seed, needed_n, delays):
        if kind == revise_world.KIND_SWITCH and (i, d, s) in batch_rows:
            old_worlds[(i, d, s)] = world

    new_worlds: Dict[Tuple[int, int, int], object] = {}
    for (i, d, s, mode), world in revisit_world.cases(hist_seed, needed_n, delays):
        if mode == "branch_hit" and (i, d, s) in batch_rows:
            new_worlds[(i, d, s)] = world

    pair_results: List[Dict[str, Any]] = []
    old_obs_match_count = 0
    old_act_match_count = 0

    for (i, d, s), row_idx in sorted(batch_rows.items()):
        dec = _decision_index(d)
        prefix_len = dec + 1

        old_key = (i, d, s, revise_world.KIND_SWITCH)
        old_run = _rollout_old_switch(
            old_key, old_worlds[(i, d, s)], be, bc, fb, revise_world
        )
        new_run = _rollout_new_branch_hit(
            new_worlds[(i, d, s)],
            d,
            s,
            offline=True,
            fb=fb,
            mw=mw,
            revisit_score=revisit_score,
            revisit_world=revisit_world,
        )
        new_online_run = _rollout_new_branch_hit(
            new_worlds[(i, d, s)],
            d,
            s,
            offline=False,
            fb=fb,
            mw=mw,
            revisit_score=revisit_score,
            revisit_world=revisit_world,
        )

        # Verify actual batch row matches reconstructed old switch history & label.
        batch_obs_slice = obs_arr[row_idx, :prefix_len]
        old_obs_match = bool(
            batch_obs_slice.tobytes() == old_run["obs"][:prefix_len].tobytes()
        )
        old_act_match = bool(
            np.array_equal(act_arr[row_idx, :prefix_len], old_run["actions"][:prefix_len])
            and np.all(batch["valid"][row_idx, :prefix_len])
            and not np.any(batch["reset"][row_idx, :prefix_len])
        )
        if old_obs_match:
            old_obs_match_count += 1
        if old_act_match:
            old_act_match_count += 1

        pair_res = _check_pair(d, old_run, new_run, new_online_run, be)
        pair_results.append(pair_res)

    summary = _aggregate_pair_results(pair_results)
    summary["seed"] = int(hist_seed)
    summary["n"] = int(hist_n)
    summary["old_matches_batch_obs_count"] = int(old_obs_match_count)
    summary["old_matches_batch_action_count"] = int(old_act_match_count)
    summary["all_old_match_batch"] = bool(
        old_obs_match_count == summary["total"]
        and old_act_match_count == summary["total"]
    )
    return summary


def run_audit(
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    training_batch: Optional[Mapping[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run fresh and historical prefix-collision audits; return JSON-safe dict."""
    fresh = _run_fresh_check(seed=int(seed), n=int(n), delays=DEFAULT_DELAYS)
    historical = _run_historical_check(
        training_batch=training_batch,
        hist_seed=HISTORICAL_SEED,
        hist_n=HISTORICAL_N,
        delays=DEFAULT_DELAYS,
    )
    return {
        "experiment_id": EXPERIMENT_ID,
        "fresh": fresh,
        "historical": historical,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {out_path}")

    result = run_audit(seed=args.seed, n=args.n)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
