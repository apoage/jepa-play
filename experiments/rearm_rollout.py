"""J379-rearm-rollout: Runner and scorer for recurrent branch controller re-arming.

Gate B evaluation harness with lazy sibling imports:
  - experiments.branch_rearm.build(edited: bool = True)
  - experiments.rearm_world.cases(seed: int, n: int)
  - experiments.rearm_world.pack_next(obs) -> np.ndarray

Only DEV seeds (default 1402, n=2) are executed in worker tests.
"""

from __future__ import annotations

import argparse
from itertools import product
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import branch_clock
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    MAX_OPS,
    NUM_ACTIONS,
    RETURN,
    SAVE,
    BranchEnv,
    BranchWorld,
    EpisodeResult,
    EpisodeTrace,
    FixedLeftPolicy,
    Observation,
    ScriptedBacktrackPolicy,
)
from jepa_play import read_action

DEV_SEED: int = 1402
DEV_N: int = 2
READ_ACTION: int = read_action.READ  # 6

ARMS: Tuple[str, ...] = (
    "edited",
    "original",
    "external_reset",
    "edited_return_reset",
    "scripted",
    "fixed_left",
)


def _load_branch_rearm() -> Any:
    return importlib.import_module("experiments.branch_rearm")


def _load_rearm_world() -> Any:
    return importlib.import_module("experiments.rearm_world")


def _make_jit_step(params: Dict[str, Any]) -> Callable[[jnp.ndarray, jnp.ndarray], Any]:
    """Return a JIT-compiled FP32 single-step policy function with no padding."""
    jnp_params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}

    @jax.jit
    def _step(obs_vec: jnp.ndarray, state: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        out = read_action.step(jnp_params, obs_vec, state)
        return out.state, out.action, out.margin

    return _step


def _replay_trace(world: BranchWorld, trace_actions: Sequence[int], recorded_outcomes: Sequence[int], recorded_correct: Optional[bool]) -> Dict[str, Any]:
    """Independently replay actions through a fresh BranchEnv and verify outcomes & correctness."""
    env = BranchEnv(world, max_ops=MAX_OPS)
    env.reset()
    replay_outcomes: List[int] = []
    read_failed = False
    for act in trace_actions:
        if act == READ_ACTION:
            read_failed = True
            break
        _, outcome, done = env.step(int(act))
        replay_outcomes.append(int(outcome))
        if done:
            break

    outcomes_match = len(trace_actions) == len(replay_outcomes) + int(read_failed) and (tuple(replay_outcomes) == tuple(int(o) for o in recorded_outcomes))
    correct_match = True
    replay_correct: Optional[bool] = None
    if not read_failed:
        replay_correct_val, _ = env.score()
        replay_correct = bool(replay_correct_val) and not env._invalid_ops
        if recorded_correct is not None:
            correct_match = replay_correct == bool(recorded_correct)

    return {
        "replay_ok": bool(outcomes_match and correct_match) if not read_failed else (outcomes_match and recorded_correct is False),
        "outcomes_match": bool(outcomes_match),
        "correct_match": bool(correct_match),
        "replay_correct": replay_correct,
        "read_failed": bool(read_failed),
    }


def _rollout_neural_tree(
    world: BranchWorld,
    jit_step: Callable[[jnp.ndarray, jnp.ndarray], Any],
    state: jnp.ndarray,
    h0: jnp.ndarray,
    pack_first_fn: Callable[[Observation], np.ndarray],
    reset_after_return: bool = False,
) -> Dict[str, Any]:
    """Roll out a single tree with a JIT-compiled FP32 7-way neural step."""
    env = BranchEnv(world, max_ops=MAX_OPS)
    obs = env.reset()

    actions: List[int] = []
    outcomes: List[int] = []
    packed_obs: List[np.ndarray] = []
    margins: List[float] = []
    states_before: List[List[float]] = []
    states_after: List[List[float]] = []
    read_failed = False

    for step_idx in range(MAX_OPS):
        pvec = pack_first_fn(obs) if step_idx == 0 else branch_clock.pack(obs)
        pvec_f32 = np.asarray(pvec, dtype=np.float32)
        packed_obs.append(pvec_f32)

        s_before = np.asarray(state, dtype=np.float32)
        next_state, action_arr, margin_arr = jit_step(jnp.asarray(pvec_f32), state)
        s_after = np.asarray(next_state, dtype=np.float32)
        action = int(action_arr)
        margin = float(margin_arr)

        states_before.append(s_before.tolist())
        states_after.append(s_after.tolist())
        margins.append(margin)
        actions.append(action)

        if action == READ_ACTION:
            read_failed = True
            state = next_state
            break

        obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))

        if reset_after_return and action == RETURN:
            state = h0
        else:
            state = next_state

        if done:
            break

    if read_failed:
        terminated_by = "READ"
        correct = False
        invalid_ops = int(env._invalid_ops) + 1
        unsupported_answer = False
        ops_used = len(actions)
    else:
        correct_val, _ = env.score()
        terminated_by = str(env._terminated_by)
        correct = bool(correct_val) and not env._invalid_ops
        invalid_ops = int(env._invalid_ops)
        unsupported_answer = bool(
            terminated_by == "ANSWER" and not correct
        )
        ops_used = int(env._ops_used)

    replay = _replay_trace(world, actions, outcomes, correct)

    return {
        "actions": actions,
        "outcomes": outcomes,
        "packed_obs": packed_obs,
        "margins": margins,
        "states_before": states_before,
        "states_after": states_after,
        "terminated_by": terminated_by,
        "correct": correct,
        "invalid_ops": invalid_ops,
        "unsupported_answer": unsupported_answer,
        "ops_used": ops_used,
        "read_failed": read_failed,
        "final_state": state,
        "replay": replay,
    }


def _rollout_privileged_tree(world: BranchWorld, policy_cls: type) -> Dict[str, Any]:
    """Roll out a privileged control policy (ScriptedBacktrackPolicy or FixedLeftPolicy)."""
    policy = policy_cls()
    pstate = policy.init_state()
    env = BranchEnv(world, max_ops=MAX_OPS)
    obs = env.reset()
    actions: List[int] = []
    outcomes: List[int] = []

    for _ in range(MAX_OPS):
        act, pstate = policy.step(obs, pstate)
        act_int = int(act)
        actions.append(act_int)
        obs, outcome, done = env.step(act_int)
        outcomes.append(int(outcome))
        if done:
            break

    correct_val, _ = env.score()
    terminated_by = str(env._terminated_by)
    replay = _replay_trace(world, actions, outcomes, bool(correct_val))

    return {
        "actions": actions,
        "outcomes": outcomes,
        "packed_obs": [],
        "margins": [],
        "states_before": [],
        "states_after": [],
        "terminated_by": terminated_by,
        "correct": bool(correct_val),
        "invalid_ops": int(env._invalid_ops),
        "unsupported_answer": bool(terminated_by == "ANSWER" and not correct_val),
        "ops_used": int(env._ops_used),
        "read_failed": False,
        "final_state": None,
        "replay": replay,
    }


def _check_alias_witness(tree1_actions: Sequence[int], tree1_packed: Sequence[np.ndarray], tree2_packed: Sequence[np.ndarray], tree2_actions: Sequence[int]) -> Dict[str, Any]:
    """Check exact alias witness: tree2 root packed input == tree1 interior packed input after SAVE, INSPECT_0."""
    if len(tree2_packed) == 0 or len(tree1_packed) < 3:
        return {"alias_matched": False, "alias_indices": None}
    if tuple(tree1_actions[:3]) != (SAVE, INSPECT_0, INSPECT_0) or not tree2_actions or tree2_actions[0] != SAVE:
        return {"alias_matched": False, "alias_indices": None}
    matched = bool(np.array_equal(tree1_packed[2], tree2_packed[0]))
    return {
        "alias_matched": matched,
        "alias_indices": [2, 0] if matched else None,
    }


def _run_case_for_arm(
    arm: str,
    key: Tuple[Any, ...],
    world1: BranchWorld,
    world2: BranchWorld,
    pack_next_fn: Callable[[Observation], np.ndarray],
    jit_step: Optional[Callable[[jnp.ndarray, jnp.ndarray], Any]] = None,
    h0: Optional[jnp.ndarray] = None,
) -> Dict[str, Any]:
    """Run one (world1, world2) case for a given arm."""
    if arm in ("scripted", "fixed_left"):
        policy_cls = ScriptedBacktrackPolicy if arm == "scripted" else FixedLeftPolicy
        t1 = _rollout_privileged_tree(world1, policy_cls)
        t2 = _rollout_privileged_tree(world2, policy_cls)
        alias = {"alias_matched": False, "alias_indices": None}
        tree2_skipped = False
    else:
        assert jit_step is not None and h0 is not None
        reset_after_return = arm == "edited_return_reset"
        use_external_reset = arm == "external_reset"

        t1 = _rollout_neural_tree(
            world=world1,
            jit_step=jit_step,
            state=h0,
            h0=h0,
            pack_first_fn=branch_clock.pack,
            reset_after_return=reset_after_return,
        )

        # Tree2 starts after tree1 ANSWER or ABSTAIN even if wrong
        if t1["terminated_by"] in ("ANSWER", "ABSTAIN"):
            tree2_skipped = False
            t2_state = h0 if use_external_reset else t1["final_state"]
            t2_pack_first = branch_clock.pack if use_external_reset else pack_next_fn
            t2 = _rollout_neural_tree(
                world=world2,
                jit_step=jit_step,
                state=t2_state,
                h0=h0,
                pack_first_fn=t2_pack_first,
                reset_after_return=reset_after_return,
            )
            alias = _check_alias_witness(t1["actions"], t1["packed_obs"], t2["packed_obs"], t2["actions"])
        else:
            tree2_skipped = True
            t2 = {
                "actions": [],
                "outcomes": [],
                "packed_obs": [],
                "margins": [],
                "states_before": [],
                "states_after": [],
                "terminated_by": "SKIPPED",
                "correct": False,
                "invalid_ops": 0,
                "unsupported_answer": False,
                "ops_used": 0,
                "read_failed": False,
                "final_state": None,
                "replay": {
                    "replay_ok": True,
                    "outcomes_match": True,
                    "correct_match": True,
                    "replay_correct": False,
                    "read_failed": False,
                },
            }
            alias = {"alias_matched": False, "alias_indices": None}

    joint_correct = bool(t1["correct"] and t2["correct"] and not tree2_skipped)
    replay_ok = bool(t1["replay"]["replay_ok"] and t2["replay"]["replay_ok"])

    return {
        "arm": arm,
        "key": list(key),
        "group_id": int(key[0]),
        "stratum2": str(key[1]),
        "w1": int(key[2]),
        "w2": int(key[3]),
        "m1": int(key[4]),
        "m2": int(key[5]),
        "joint_correct": joint_correct,
        "tree1_correct": bool(t1["correct"]),
        "tree2_correct": bool(t2["correct"]),
        "tree2_skipped": tree2_skipped,
        "tree1_terminated_by": t1["terminated_by"],
        "tree2_terminated_by": t2["terminated_by"],
        "tree1_ops": int(t1["ops_used"]),
        "tree2_ops": int(t2["ops_used"]),
        "tree1_actions": t1["actions"],
        "tree2_actions": t2["actions"],
        "tree1_outcomes": t1["outcomes"],
        "tree2_outcomes": t2["outcomes"],
        "tree1_margins": t1["margins"],
        "tree2_margins": t2["margins"],
        "tree1_states_before": t1["states_before"],
        "tree1_states_after": t1["states_after"],
        "tree2_states_before": t2["states_before"],
        "tree2_states_after": t2["states_after"],
        "invalid_ops": int(t1["invalid_ops"] + t2["invalid_ops"]),
        "unsupported_answers": int(bool(t1["unsupported_answer"])) + int(bool(t2["unsupported_answer"])),
        "read_failures": int(bool(t1["read_failed"])) + int(bool(t2["read_failed"])),
        "alias_matched": bool(alias["alias_matched"]),
        "alias_indices": alias["alias_indices"],
        "replay_ok": replay_ok,
        "tree1_replay": t1["replay"],
        "tree2_replay": t2["replay"],
    }


def _summarize_arm(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    by_group: Dict[int, List[bool]] = {}
    by_stratum: Dict[str, Dict[str, int]] = {}
    by_terminal_t1: Dict[str, int] = {}
    by_terminal_t2: Dict[str, int] = {}

    joint_ok = 0
    invalid_ops = 0
    unsupported_answers = 0
    read_failures = 0
    alias_ok = 0
    replay_ok = 0
    total_ops = 0

    for r in records:
        gid = int(r["group_id"])
        by_group.setdefault(gid, []).append(bool(r["joint_correct"]))

        st = str(r["stratum2"])
        st_entry = by_stratum.setdefault(st, {"cases": 0, "joint_correct": 0})
        st_entry["cases"] += 1
        if r["joint_correct"]:
            st_entry["joint_correct"] += 1
            joint_ok += 1

        t1_term = str(r["tree1_terminated_by"])
        t2_term = str(r["tree2_terminated_by"])
        by_terminal_t1[t1_term] = by_terminal_t1.get(t1_term, 0) + 1
        by_terminal_t2[t2_term] = by_terminal_t2.get(t2_term, 0) + 1

        invalid_ops += int(r["invalid_ops"])
        unsupported_answers += int(r["unsupported_answers"])
        read_failures += int(r["read_failures"])
        if r["alias_matched"]:
            alias_ok += 1
        if r["replay_ok"]:
            replay_ok += 1
        total_ops += int(r["tree1_ops"]) + int(r["tree2_ops"])

    groups_total = len(by_group)
    groups_all_correct = sum(1 for vals in by_group.values() if all(vals))
    joint_rate = float(joint_ok / total) if total > 0 else 0.0

    return {
        "cases": total,
        "groups_total": groups_total,
        "groups_all_correct": groups_all_correct,
        "joint_correct": joint_ok,
        "joint_rate": joint_rate,
        "invalid_ops": invalid_ops,
        "unsupported_answers": unsupported_answers,
        "read_failures": read_failures,
        "alias_matched": alias_ok,
        "alias_all_matched": bool(total > 0 and alias_ok == total),
        "replay_ok": replay_ok,
        "replay_all_ok": bool(total > 0 and replay_ok == total),
        "total_ops": total_ops,
        "by_stratum": by_stratum,
        "by_terminal_t1": by_terminal_t1,
        "by_terminal_t2": by_terminal_t2,
    }


def compute_gates(arm_summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Gate B checks from per-arm summaries."""
    ed = arm_summaries["edited"]
    orig = arm_summaries["original"]
    ext = arm_summaries["external_reset"]
    rr = arm_summaries["edited_return_reset"]
    scr = arm_summaries["scripted"]
    fix = arm_summaries["fixed_left"]

    drop_pp = float(ed["joint_rate"] - rr["joint_rate"])
    return_reset_drop_ok = drop_pp >= 0.20

    edited_groups = int(ed["groups_all_correct"])
    orig_groups = int(orig["groups_all_correct"])
    total_groups = int(ed["groups_total"])

    gates = {
        "edited_ge_29_of_32": edited_groups >= 29,
        "edited_minus_original_ge_7": (edited_groups - orig_groups) >= 7,
        "edited_zero_unsupported_or_invalid": (
            int(ed["unsupported_answers"]) == 0
            and int(ed["invalid_ops"]) == 0
            and int(ed["read_failures"]) == 0
        ),
        "external_reset_all_groups": int(ext["groups_all_correct"]) == total_groups and total_groups > 0,
        "scripted_all_groups": int(scr["groups_all_correct"]) == total_groups and total_groups > 0,
        "fixed_left_zero_groups": int(fix["groups_all_correct"]) == 0,
        "alias_witness_all_edited": bool(ed["alias_all_matched"]),
        "return_reset_drop_ge_20pp": return_reset_drop_ok,
        "return_reset_drop_pp": drop_pp,
        "all_replays_ok": all(bool(s["replay_all_ok"]) for s in arm_summaries.values()),
    }
    gates["passed"] = all(bool(v) for k, v in gates.items() if k != "return_reset_drop_pp")
    return gates


def run_rollout(
    out_dir: Path,
    seed: int = DEV_SEED,
    n: int = DEV_N,
    branch_rearm_mod: Any = None,
    rearm_world_mod: Any = None,
) -> Dict[str, Any]:
    """Run all 6 arms over rearm_world.cases(seed, n) and write summary.json + traces.jsonl."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    br = branch_rearm_mod if branch_rearm_mod is not None else _load_branch_rearm()
    rw = rearm_world_mod if rearm_world_mod is not None else _load_rearm_world()

    edited_params = br.build(edited=True)
    orig_params = br.build(edited=False)

    edited_step = _make_jit_step(edited_params)
    orig_step = _make_jit_step(orig_params)
    edited_h0 = jnp.asarray(edited_params["h0"], dtype=jnp.float32)
    orig_h0 = jnp.asarray(orig_params["h0"], dtype=jnp.float32)

    cases_list = list(rw.cases(seed, n))

    if rearm_world_mod is None or seed == 379000:
        expected = set(product(range(n), ("direct", "deep", "return_challenge"), *[(0, 1)] * 4))
        if len(cases_list) != len(expected) or {k for k, _, _ in cases_list} != expected:
            raise ValueError("Incomplete or duplicated branch case grid")

    all_records: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in ARMS}
    traces_path = out_dir / "traces.jsonl"

    with traces_path.open("w", encoding="utf-8") as tf:
        for arm in ARMS:
            if arm in ("edited", "edited_return_reset"):
                jstep, h0 = edited_step, edited_h0
            elif arm in ("original", "external_reset"):
                jstep, h0 = orig_step, orig_h0
            else:
                jstep, h0 = None, None

            for key, world1, world2 in cases_list:
                rec = _run_case_for_arm(
                    arm=arm,
                    key=key,
                    world1=world1,
                    world2=world2,
                    pack_next_fn=rw.pack_next,
                    jit_step=jstep,
                    h0=h0,
                )
                all_records[arm].append(rec)
                tf.write(json.dumps(rec) + "\n")

    arm_summaries = {arm: _summarize_arm(all_records[arm]) for arm in ARMS}
    gates = compute_gates(arm_summaries)

    summary = {
        "seed": int(seed),
        "n": int(n),
        "cases_per_arm": len(cases_list),
        "arms": arm_summaries,
        "gates": gates,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J379 recurrent branch controller re-arming rollout")
    parser.add_argument("--out", required=True, help="Output directory for summary.json and traces.jsonl")
    parser.add_argument("--held-out", action="store_true", help="Use held-out configuration (lead-only)")
    parser.add_argument("--seed", type=int, default=None, help="Override seed (default 1402 for DEV)")
    parser.add_argument("--n", type=int, default=None, help="Override group count n (default 2 for DEV)")
    args = parser.parse_args(argv)

    if args.held_out:
        if args.seed is not None or args.n is not None:
            parser.error("held-out protocol disallows overrides")
        seed = 379000
        n = 32
    else:
        seed = DEV_SEED if args.seed is None else args.seed
        n = DEV_N if args.n is None else args.n

    run_rollout(out_dir=Path(args.out), seed=seed, n=n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
