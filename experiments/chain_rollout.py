"""J386-chain-rollout: Closed-loop evaluator for Gate B recurrent branch chains.

Lazy sibling imports only (no top-level imports of sibling ``experiments.*``
modules) so tests can substitute mocks cleanly:
  - ``experiments.chain_preview.cases(seed, n, *, train: bool)``
  - ``experiments.chain_fit.load_frozen(root: Path, arm: str, seed: int)``
  - ``experiments.memory_fit.init_memory_params(fit_seed: int)``
  - ``experiments.branch_clock.pack(obs)``
  - ``experiments.rearm_world.pack_next(obs)``
  - ``experiments.branch_env`` (BranchEnv, BranchWorld, constants)

CLI:
  python -m experiments.chain_rollout --root FIT_DIR --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import read_action

EXPERIMENT_ID: str = "J386-chain-rollout"

DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
HELD_OUT_SEED: int = 386000
HELD_OUT_N: int = 32
DEV_SEED: int = 1402
DEV_N: int = 2
READ_ACTION: int = read_action.READ  # 6

# Standard branch_env action/outcome constants (verified lazily when needed)
INSPECT_0: int = 1
INSPECT_1: int = 2
ANSWER: int = 4
ABSTAIN: int = 5
OUTCOME_MOVED: int = 1
OUTCOME_MISSING_EDGE: int = 3

SCHEDULES: Tuple[Tuple[int, int], ...] = ((2, 1), (3, 3))
MIN_COMPLETE_GROUPS_32: int = 29
MIN_GAIN_PP: float = 20.0

CaseKey = Tuple[int, int, int, int, int, int, int]  # (i, d1, d2, s1, m1, s2, m2)


def _load_chain_preview() -> Any:
    return importlib.import_module("experiments.chain_preview")


def _load_chain_fit() -> Any:
    return importlib.import_module("experiments.chain_fit")


def _load_memory_fit() -> Any:
    return importlib.import_module("experiments.memory_fit")


def _load_branch_clock() -> Any:
    return importlib.import_module("experiments.branch_clock")


def _load_branch_env() -> Any:
    return importlib.import_module("experiments.branch_env")


def _load_rearm_world() -> Any:
    return importlib.import_module("experiments.rearm_world")


def _make_jit_step(
    params: Dict[str, Any],
) -> Callable[[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """Return a JIT-compiled FP32 single-sample step function with no padding."""
    jnp_params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}

    @jax.jit
    def _step(
        obs_vec: jnp.ndarray, state: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        out = read_action.step(jnp_params, obs_vec, state)
        return out.state, out.action, out.margin

    return _step


def _fork_step_index(d: int) -> int:
    return 2 + int(d)


def _max_ops_for(d: int) -> int:
    return int(d) + 4


def _expected_fork_action(side: int) -> int:
    return INSPECT_0 if int(side) == 0 else INSPECT_1


def _replay_tree(
    world: Any,
    d: int,
    recorded_actions: Sequence[int],
    recorded_outcomes: Sequence[int],
    recorded_correct: Optional[bool],
    expected_side: int,
    branch_env_mod: Any,
) -> Dict[str, Any]:
    """Independently replay actions through a fresh BranchEnv."""
    max_ops = _max_ops_for(d)
    fork_idx = _fork_step_index(d)
    env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
    env.reset()

    replay_outcomes: List[int] = []
    read_failed = False
    done = False
    for act in recorded_actions:
        act_i = int(act)
        if act_i == READ_ACTION:
            read_failed = True
            break
        _, outcome, done = env.step(act_i)
        replay_outcomes.append(int(outcome))
        if done:
            break

    outcomes_match = (
        len(recorded_actions) == len(replay_outcomes) + int(read_failed)
        and tuple(replay_outcomes) == tuple(int(o) for o in recorded_outcomes)
    )
    invalid = bool(getattr(env, "_invalid_ops", False))
    timed_out = (not read_failed) and (not done or getattr(env, "_terminated_by", None) == "TIMEOUT")
    fork_ok = (
        len(recorded_actions) > fork_idx
        and int(recorded_actions[fork_idx]) == _expected_fork_action(expected_side)
    )
    unsupported_answer = (
        len(recorded_actions) > 0
        and int(recorded_actions[-1]) == ANSWER
        and not env.score()[0]
    )

    replay_correct: Optional[bool] = None
    correct_match = True
    if not read_failed:
        score_ok, _ = env.score()
        replay_correct = bool(score_ok) and (not invalid) and (not timed_out) and fork_ok
        if recorded_correct is not None:
            correct_match = replay_correct == bool(recorded_correct)
    else:
        if recorded_correct is not None:
            correct_match = recorded_correct is False

    return {
        "replay_ok": bool(outcomes_match and correct_match),
        "outcomes_match": bool(outcomes_match),
        "correct_match": bool(correct_match),
        "replay_correct": replay_correct,
        "read_failed": bool(read_failed),
        "invalid": bool(invalid),
        "timed_out": bool(timed_out),
        "fork_ok": bool(fork_ok),
        "unsupported_answer": bool(unsupported_answer),
    }


def _rollout_neural_tree(
    world: Any,
    d: int,
    expected_side: int,
    jit_step: Callable[[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]],
    state: jnp.ndarray,
    h0: jnp.ndarray,
    pack_first_fn: Callable[[Any], np.ndarray],
    pack_later_fn: Callable[[Any], np.ndarray],
    branch_env_mod: Any,
    *,
    reset_before_fork: bool = False,
) -> Dict[str, Any]:
    """Roll out a single episode with a JIT-compiled FP32 7-way neural step."""
    max_ops = _max_ops_for(d)
    fork_idx = _fork_step_index(d)
    env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
    obs = env.reset()

    actions: List[int] = []
    outcomes: List[int] = []
    margins: List[float] = []
    states_after: List[List[float]] = []
    read_failed = False
    done = False

    for step_idx in range(max_ops):
        if reset_before_fork and step_idx == fork_idx:
            state = h0

        pvec = pack_first_fn(obs) if step_idx == 0 else pack_later_fn(obs)
        pvec_f32 = np.asarray(pvec, dtype=np.float32)
        next_state, action_arr, margin_arr = jit_step(jnp.asarray(pvec_f32), state)
        s_after = np.asarray(next_state, dtype=np.float32)
        action = int(action_arr)
        margin = float(margin_arr)

        actions.append(action)
        margins.append(margin)
        states_after.append(s_after.tolist())
        state = next_state

        if action == READ_ACTION:
            read_failed = True
            break

        obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))
        if done:
            break

    invalid = bool(getattr(env, "_invalid_ops", False))
    timed_out = (not read_failed) and (not done or getattr(env, "_terminated_by", None) == "TIMEOUT")
    fork_ok = (
        len(actions) > fork_idx
        and int(actions[fork_idx]) == _expected_fork_action(expected_side)
    )
    unsupported_answer = (
        len(actions) > 0
        and int(actions[-1]) == ANSWER
        and not env.score()[0]
    )

    if read_failed:
        correct = False
    else:
        score_ok, _ = env.score()
        correct = bool(score_ok) and (not invalid) and (not timed_out) and fork_ok

    ended_terminal = (
        (not read_failed)
        and len(actions) > 0
        and int(actions[-1]) in (ANSWER, ABSTAIN)
    )

    return {
        "actions": actions,
        "outcomes": outcomes,
        "margins": margins,
        "states_after": states_after,
        "final_state": state,
        "correct": bool(correct),
        "ended_terminal": bool(ended_terminal),
        "read_failed": bool(read_failed),
        "invalid": bool(invalid),
        "timed_out": bool(timed_out),
        "fork_ok": bool(fork_ok),
        "unsupported_answer": bool(unsupported_answer),
    }


def _rollout_script_tree(
    world: Any,
    d: int,
    expected_side: int,
    branch_env_mod: Any,
    *,
    fixed_left: bool = False,
) -> Dict[str, Any]:
    """Roll out expert script or fixed-left control on a single episode."""
    max_ops = _max_ops_for(d)
    fork_idx = _fork_step_index(d)
    env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
    obs = env.reset()

    goal_vec = np.asarray(obs.goal_vec, dtype=np.float32)
    matched_first_preview = False
    actions: List[int] = []
    outcomes: List[int] = []
    done = False

    for step_idx in range(max_ops):
        if step_idx == 0:
            matched_first_preview = bool(
                np.allclose(
                    np.asarray(obs.current_vec, dtype=np.float32),
                    goal_vec,
                    atol=1e-6,
                )
            )
        if step_idx < fork_idx:
            action = INSPECT_0
        elif step_idx == fork_idx:
            if fixed_left:
                action = INSPECT_0
            else:
                action = INSPECT_0 if matched_first_preview else INSPECT_1
        else:
            last_out = np.asarray(obs.last_outcome, dtype=np.float32)
            if last_out[OUTCOME_MOVED] > 0.5:
                action = ANSWER
            else:
                action = ABSTAIN

        actions.append(int(action))
        obs, outcome, done = env.step(int(action))
        outcomes.append(int(outcome))
        if done:
            break

    invalid = bool(getattr(env, "_invalid_ops", False))
    timed_out = not done
    fork_ok = (
        len(actions) > fork_idx
        and int(actions[fork_idx]) == _expected_fork_action(expected_side)
    )
    unsupported_answer = (
        len(actions) > 0
        and int(actions[-1]) == ANSWER
        and not env.score()[0]
    )
    score_ok, _ = env.score()
    correct = bool(score_ok) and (not invalid) and (not timed_out) and fork_ok
    ended_terminal = len(actions) > 0 and int(actions[-1]) in (ANSWER, ABSTAIN)

    return {
        "actions": actions,
        "outcomes": outcomes,
        "margins": [],
        "states_after": [],
        "correct": bool(correct),
        "ended_terminal": bool(ended_terminal),
        "read_failed": False,
        "invalid": bool(invalid),
        "timed_out": bool(timed_out),
        "fork_ok": bool(fork_ok),
        "unsupported_answer": bool(unsupported_answer),
    }


def rollout_case(
    arm_name: str,
    key: CaseKey,
    world1: Any,
    world2: Any,
    *,
    jit_step: Optional[Callable[..., Any]] = None,
    h0: Optional[jnp.ndarray] = None,
    reset_before_e2: bool = False,
    reset_before_fork: bool = False,
    pack_fn: Optional[Callable[[Any], np.ndarray]] = None,
    pack_next_fn: Optional[Callable[[Any], np.ndarray]] = None,
    branch_env_mod: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run one paired (E1, E2) case for a single policy arm and replay-verify it."""
    if branch_env_mod is None:
        branch_env_mod = _load_branch_env()
    if pack_fn is None:
        pack_fn = _load_branch_clock().pack
    if pack_next_fn is None:
        pack_next_fn = _load_rearm_world().pack_next

    i, d1, d2, s1, m1, s2, m2 = (int(x) for x in key)
    is_neural = jit_step is not None

    if is_neural:
        assert h0 is not None
        r1 = _rollout_neural_tree(
            world1,
            d1,
            s1,
            jit_step,
            h0,
            h0,
            pack_fn,
            pack_fn,
            branch_env_mod,
            reset_before_fork=reset_before_fork,
        )
        e2_entered = bool(r1["ended_terminal"])
        if e2_entered:
            e2_state = h0 if reset_before_e2 else r1["final_state"]
            r2 = _rollout_neural_tree(
                world2,
                d2,
                s2,
                jit_step,
                e2_state,
                h0,
                pack_next_fn,
                pack_fn,
                branch_env_mod,
                reset_before_fork=reset_before_fork,
            )
        else:
            r2 = {
                "actions": [],
                "outcomes": [],
                "margins": [],
                "states_after": [],
                "correct": False,
                "ended_terminal": False,
                "read_failed": False,
                "invalid": False,
                "timed_out": False,
                "fork_ok": False,
                "unsupported_answer": False,
            }
    else:
        fixed_left = arm_name == "fixed"
        r1 = _rollout_script_tree(world1, d1, s1, branch_env_mod, fixed_left=fixed_left)
        e2_entered = bool(r1["ended_terminal"])
        if e2_entered:
            r2 = _rollout_script_tree(world2, d2, s2, branch_env_mod, fixed_left=fixed_left)
        else:
            r2 = {
                "actions": [],
                "outcomes": [],
                "margins": [],
                "states_after": [],
                "correct": False,
                "ended_terminal": False,
                "read_failed": False,
                "invalid": False,
                "timed_out": False,
                "fork_ok": False,
                "unsupported_answer": False,
            }

    rep1 = _replay_tree(world1, d1, r1["actions"], r1["outcomes"], r1["correct"], s1, branch_env_mod)
    if e2_entered:
        rep2 = _replay_tree(world2, d2, r2["actions"], r2["outcomes"], r2["correct"], s2, branch_env_mod)
        replay_ok = bool(rep1["replay_ok"] and rep2["replay_ok"])
    else:
        replay_ok = bool(rep1["replay_ok"])

    joint_correct = bool(e2_entered and r1["correct"] and r2["correct"])
    read_failed = bool(r1["read_failed"] or r2["read_failed"])
    invalid = bool(r1["invalid"] or r2["invalid"])
    unsupported_answer = bool(r1["unsupported_answer"] or r2["unsupported_answer"])

    return {
        "arm": arm_name,
        "key": [i, d1, d2, s1, m1, s2, m2],
        "tree1_actions": r1["actions"],
        "tree2_actions": r2["actions"],
        "tree1_outcomes": r1["outcomes"],
        "tree2_outcomes": r2["outcomes"],
        "tree1_margins": r1["margins"],
        "tree2_margins": r2["margins"],
        "tree1_states_after": r1["states_after"],
        "tree2_states_after": r2["states_after"],
        "tree1_correct": bool(r1["correct"]),
        "tree2_correct": bool(r2["correct"]),
        "e2_entered": bool(e2_entered),
        "joint_correct": bool(joint_correct),
        "read_failed": bool(read_failed),
        "invalid": bool(invalid),
        "unsupported_answer": bool(unsupported_answer),
        "replay_ok": bool(replay_ok),
        "fork_ok": bool(r1["fork_ok"] and (r2["fork_ok"] if e2_entered else False)),
    }


def expected_keys(n):
    return {(i, d, e, *bits) for i in range(n) for d, e in SCHEDULES
            for bits in itertools.product(range(2), repeat=4)}


def _check_input_invariants(cases_list, pack, pack_next, be, path):
    """Archive expert inputs. Compare exact FP32 bytes before scoring."""
    forks, prefixes = {}, {}
    same_fork = same_prefix = same_boundary = True
    with gzip.open(path, "wt") as stream:
        for key, w1, w2 in cases_list:
            i, d1, d2, s1, m1, s2, m2 = key
            frames = []
            for ep, (world, d, side) in enumerate(((w1, d1, s1), (w2, d2, s2))):
                env = be.BranchEnv(world, max_ops=d+4, extra_forks={d+2})
                obs = env.reset()
                seq = []
                for t in range(d+4):
                    v = pack_next(obs) if ep and not t else pack(obs)
                    if v.shape != (78,) or v.dtype != np.float32 or not np.isfinite(v).all():
                        raise ValueError("invalid input")
                    seq.append(v.tobytes().hex())
                    if t < d+3:
                        obs, _, done = env.step(INSPECT_0 + (side if t == d+2 else 0))
                        if done:
                            raise ValueError("early termination")
                base = (i, d1, d2, ep)
                same_fork &= forks.setdefault(base, seq[-2]) == seq[-2]
                same_prefix &= prefixes.setdefault((*base, side), seq[:-1]) == seq[:-1]
                frames.append(seq)
            if s2 or not m1:
                same_boundary &= frames[0][2 if s2 else -1] == frames[1][0]
            print(json.dumps(dict(key=key, frames=frames)), file=stream)
    return dict(fork_bit_identical=same_fork, twins_identical=same_prefix,
                boundary_identical=same_boundary, fork_groups=len(forks),
                twin_groups=len(prefixes))


def _new_arm_stats() -> Dict[str, Any]:
    return {
        "cases": 0,
        "joint_correct": 0,
        "read_failed": 0,
        "invalid": 0,
        "unsupported_answer": 0,
        "replay_failures": 0,
        "by_schedule": defaultdict(lambda: {"cases": 0, "joint_correct": 0, "groups": defaultdict(lambda: [0, 0])}),
        "unseen_s1m1": defaultdict(lambda: {"cases": 0, "joint_correct": 0, "groups": defaultdict(lambda: [0, 0])}),
        "divergent_eligible": 0,
        "divergent_ok": 0,
    }


def _update_arm_stats(stats: Dict[str, Any], rec: Dict[str, Any]) -> None:
    i, d1, d2, s1, m1, s2, m2 = rec["key"]
    sched = f"{d1},{d2}"
    jc = 1 if rec["joint_correct"] else 0

    stats["cases"] += 1
    stats["joint_correct"] += jc
    stats["read_failed"] += 1 if rec["read_failed"] else 0
    stats["invalid"] += 1 if rec["invalid"] else 0
    stats["unsupported_answer"] += 1 if rec["unsupported_answer"] else 0
    stats["replay_failures"] += 0 if rec["replay_ok"] else 1

    sb = stats["by_schedule"][sched]
    sb["cases"] += 1
    sb["joint_correct"] += jc
    sb["groups"][i][0] += jc
    sb["groups"][i][1] += 1

    if s1 == 1 and m1 == 1:
        ub = stats["unseen_s1m1"][sched]
        ub["cases"] += 1
        ub["joint_correct"] += jc
        ub["groups"][i][0] += jc
        ub["groups"][i][1] += 1

    if not m1 and not s2:
        stats["divergent_eligible"] += 1
        expected = [INSPECT_0] * (d1+2) + [INSPECT_0+s1, ANSWER]
        if (rec["tree1_correct"] and rec["tree1_actions"] == expected
                and rec["tree2_actions"][:1] == [INSPECT_0]):
            stats["divergent_ok"] += 1


def _finalize_arm_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    by_schedule: Dict[str, Any] = {}
    for sched, sb in sorted(stats["by_schedule"].items()):
        complete = sum(1 for c, t in sb["groups"].values() if t > 0 and c == t)
        total_g = len(sb["groups"])
        by_schedule[sched] = {
            "cases": sb["cases"],
            "joint_correct": sb["joint_correct"],
            "accuracy": (sb["joint_correct"] / sb["cases"]) if sb["cases"] else 0.0,
            "complete_groups": complete,
            "total_groups": total_g,
        }
    unseen: Dict[str, Any] = {}
    for sched, ub in sorted(stats["unseen_s1m1"].items()):
        complete = sum(1 for c, t in ub["groups"].values() if t > 0 and c == t)
        total_g = len(ub["groups"])
        unseen[sched] = {
            "cases": ub["cases"],
            "joint_correct": ub["joint_correct"],
            "accuracy": (ub["joint_correct"] / ub["cases"]) if ub["cases"] else 0.0,
            "complete_groups": complete,
            "total_groups": total_g,
        }
    return {
        "cases": stats["cases"],
        "joint_correct": stats["joint_correct"],
        "accuracy": (stats["joint_correct"] / stats["cases"]) if stats["cases"] else 0.0,
        "read_failed": stats["read_failed"],
        "invalid": stats["invalid"],
        "unsupported_answer": stats["unsupported_answer"],
        "replay_failures": stats["replay_failures"],
        "by_schedule": by_schedule,
        "unseen_s1m1": unseen,
        "divergent_eligible": stats["divergent_eligible"],
        "divergent_ok": stats["divergent_ok"],
    }


def _evaluate_gates(
    arms_summary: Dict[str, Any],
    fit_seeds: Sequence[int],
    n: int,
) -> Dict[str, Any]:
    min_groups = MIN_COMPLETE_GROUPS_32 if n == 32 else int(np.ceil(MIN_COMPLETE_GROUPS_32 / 32 * n))
    script_ok = False
    if "script" in arms_summary:
        script_ok = all(
            v["accuracy"] == 1.0 for v in arms_summary["script"]["by_schedule"].values()
        )

    carry_checks: Dict[str, Any] = {}
    all_carry_pass = True
    for seed in fit_seeds:
        c_name = f"carry_{seed}"
        r_name = f"restart_{seed}"
        fr_name = f"fork_reset_{seed}"
        if c_name not in arms_summary:
            all_carry_pass = False
            continue
        c = arms_summary[c_name]
        zero_errors = (
            c["read_failed"] == 0
            and c["invalid"] == 0
            and c["unsupported_answer"] == 0
            and c["replay_failures"] == 0
        )
        groups_ok = all(
            v["complete_groups"] >= min_groups for v in c["by_schedule"].values()
        ) and all(
            v["complete_groups"] >= min_groups for v in c["unseen_s1m1"].values()
        )
        gain_ok = True
        for sched, cv in c["by_schedule"].items():
            for ctrl in (r_name, "fixed", fr_name):
                if ctrl not in arms_summary or sched not in arms_summary[ctrl]["by_schedule"]:
                    gain_ok = False
                else:
                    ctrl_acc = arms_summary[ctrl]["by_schedule"][sched]["accuracy"]
                    if (cv["accuracy"] - ctrl_acc) * 100.0 < MIN_GAIN_PP:
                        gain_ok = False
        divergent_ok = c["divergent_eligible"] > 0 and c["divergent_ok"] == c["divergent_eligible"]
        passed = bool(zero_errors and groups_ok and gain_ok and divergent_ok)
        carry_checks[c_name] = {
            "passed": passed,
            "zero_errors": zero_errors,
            "groups_ok": groups_ok,
            "min_groups_required": min_groups,
            "gain_ok": gain_ok,
            "divergent_ok": divergent_ok,
        }
        if not passed:
            all_carry_pass = False

    return {
        "script_perfect": script_ok,
        "carry_checks": carry_checks,
        "gate_passed": bool(script_ok and all_carry_pass and len(carry_checks) == len(fit_seeds)),
    }


def run_evaluation(
    root: Optional[Path],
    out_dir: Path,
    *,
    seed: int = DEV_SEED,
    n: int = DEV_N,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    cases_iter: Optional[Iterable[Tuple[CaseKey, Any, Any]]] = None,
    load_frozen_fn: Optional[Callable[[Path, str, int], Dict[str, Any]]] = None,
    init_params_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
    pack_fn: Optional[Callable[[Any], np.ndarray]] = None,
    pack_next_fn: Optional[Callable[[Any], np.ndarray]] = None,
    branch_env_mod: Optional[Any] = None,
    held_out: bool = False,
) -> Dict[str, Any]:
    """Stream all policy evaluations to ``traces.jsonl.gz`` and write ``summary.json``."""
    out_dir = Path(out_dir)
    if held_out and ((seed, n, tuple(fit_seeds)) != (HELD_OUT_SEED, HELD_OUT_N, DEFAULT_FIT_SEEDS)
                     or any(x is not None for x in (cases_iter, load_frozen_fn, init_params_fn,
                                                    pack_fn, pack_next_fn, branch_env_mod))):
        raise ValueError("noncanonical held-out evaluation")
    out_dir.mkdir(parents=True)
    traces_path = out_dir / "traces.jsonl.gz"
    summary_path = out_dir / "summary.json"

    if branch_env_mod is None:
        branch_env_mod = _load_branch_env()
    if pack_fn is None:
        pack_fn = _load_branch_clock().pack
    if pack_next_fn is None:
        pack_next_fn = _load_rearm_world().pack_next
    fingerprints = {}
    if load_frozen_fn is None:
        load_frozen_fn = _load_chain_fit().load_frozen
    if init_params_fn is None:
        init_params_fn = _load_memory_fit().init_memory_params

    # Preload and validate all fit parameters before scoring any case.
    policy_specs: List[Dict[str, Any]] = []
    for fseed in fit_seeds:
        assert root is not None
        carry_params = load_frozen_fn(Path(root), "carry", int(fseed))
        read_action.validate_params(carry_params)
        restart_params = load_frozen_fn(Path(root), "restart", int(fseed))
        read_action.validate_params(restart_params)
        init_params = init_params_fn(int(fseed))
        read_action.validate_params(init_params)

        for name, params in zip(("carry", "restart", "initial"), (carry_params, restart_params, init_params)):
            fingerprints[f"{name}_{fseed}"] = read_action.param_fingerprint(params)
        carry_step = _make_jit_step(carry_params)
        restart_step = _make_jit_step(restart_params)
        init_step = _make_jit_step(init_params)
        carry_h0 = jnp.asarray(carry_params["h0"], dtype=jnp.float32)
        restart_h0 = jnp.asarray(restart_params["h0"], dtype=jnp.float32)
        init_h0 = jnp.asarray(init_params["h0"], dtype=jnp.float32)

        policy_specs.extend(
            [
                {"arm": f"carry_{fseed}", "jit_step": carry_step, "h0": carry_h0, "reset_before_e2": False, "reset_before_fork": False},
                {"arm": f"restart_{fseed}", "jit_step": restart_step, "h0": restart_h0, "reset_before_e2": False, "reset_before_fork": False},
                {"arm": f"fork_reset_{fseed}", "jit_step": carry_step, "h0": carry_h0, "reset_before_e2": False, "reset_before_fork": True},
                {"arm": f"external_{fseed}", "jit_step": restart_step, "h0": restart_h0, "reset_before_e2": True, "reset_before_fork": False},
                {"arm": f"initial_{fseed}", "jit_step": init_step, "h0": init_h0, "reset_before_e2": False, "reset_before_fork": False},
            ]
        )

    policy_specs.extend(
        [
            {"arm": "script", "jit_step": None, "h0": None, "reset_before_e2": False, "reset_before_fork": False},
            {"arm": "fixed", "jit_step": None, "h0": None, "reset_before_e2": False, "reset_before_fork": False},
        ]
    )

    stats_by_arm: Dict[str, Dict[str, Any]] = {spec["arm"]: _new_arm_stats() for spec in policy_specs}
    if cases_iter is None:
        cases_iter = _load_chain_preview().cases(seed, n, train=False)
    cases_list = list(cases_iter)
    if len(cases_list) != n*32 or {k for k, _, _ in cases_list} != expected_keys(n):
        raise ValueError("incomplete case grid")
    input_checks = _check_input_invariants(cases_list, pack_fn, pack_next_fn, branch_env_mod,
                                           out_dir / "inputs.json.gz")
    inputs_ok = all(input_checks.values())
    if held_out and not inputs_ok:
        raise ValueError(input_checks)

    with gzip.open(traces_path, "wt", encoding="utf-8") as gz_out:
        for key, world1, world2 in cases_list:
            for spec in policy_specs:
                rec = rollout_case(
                    spec["arm"],
                    key,
                    world1,
                    world2,
                    jit_step=spec["jit_step"],
                    h0=spec["h0"],
                    reset_before_e2=spec["reset_before_e2"],
                    reset_before_fork=spec["reset_before_fork"],
                    pack_fn=pack_fn,
                    pack_next_fn=pack_next_fn,
                    branch_env_mod=branch_env_mod,
                )
                gz_out.write(json.dumps(rec, separators=(",", ":")) + "\n")
                _update_arm_stats(stats_by_arm[spec["arm"]], rec)

    arms_summary = {arm: _finalize_arm_stats(st) for arm, st in stats_by_arm.items()}
    gates = _evaluate_gates(arms_summary, fit_seeds, n)

    gates["gate_passed"] &= inputs_ok and all(not a["replay_failures"] for a in arms_summary.values())
    summary: Dict[str, Any] = {
        "fingerprints": fingerprints,
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "held_out": bool(held_out),
        "fit_seeds": [int(s) for s in fit_seeds],
        "num_cases": len(cases_list),
        "input_checks": input_checks,
        "arms": arms_summary,
        "gates": gates,
        "traces_path": str(traces_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J386 closed-loop chain rollout evaluator")
    parser.add_argument("--root", type=Path, required=True, help="Directory with frozen fit params")
    parser.add_argument("--out", type=Path, required=True, help="Output directory (traces.jsonl.gz, summary.json)")
    parser.add_argument("--held-out", action="store_true", help="Use held-out seed 386000, n=32")
    parser.add_argument("--seed", type=int, default=None, help="Override world seed")
    parser.add_argument("--n", type=int, default=None, help="Override group count n")
    parser.add_argument("--fit-seeds", type=int, nargs="+", default=list(DEFAULT_FIT_SEEDS))
    args = parser.parse_args(argv)

    seed = args.seed if args.seed is not None else (HELD_OUT_SEED if args.held_out else DEV_SEED)
    n = args.n if args.n is not None else (HELD_OUT_N if args.held_out else DEV_N)
    jax.config.update("jax_default_matmul_precision", "highest")
    run_evaluation(
        args.root,
        args.out,
        seed=seed,
        n=n,
        fit_seeds=args.fit_seeds,
        held_out=args.held_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
