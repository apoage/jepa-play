"""J494-legacy-cost: Legacy tight-deadline switch/gap evaluation and replay scorer.

Evaluates frozen policies on the original ``revise_world.cases`` ``KIND_SWITCH``
and ``KIND_GAP`` episodes (both sides ``s in {0, 1}``) under the legacy tight
budget ``d + 7`` with ``extra_forks = frozenset({d + 2})``, ``branch_clock.pack``,
``feedback_batch.encode(..., "feedback")``, and
``integrated_memory.make_variant_step_fn("aligned")``.

``READ`` (and any other action outside ``BranchEnv`` domain ``0..5``) is NOT
masked: it is counted as invalid (and a read if ``action == READ``) and
terminates the episode immediately.

All sibling ``experiments.*`` imports are lazy so isolated DEV tests can run
with injected mocks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J494-legacy-cost"
DEFAULT_SEED: int = 492000
DEFAULT_N: int = 32
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2)
LEGACY_KINDS: Tuple[int, ...] = (1, 2)
READ_ACTION: int = 6


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _get_branch_clock():
    from experiments import branch_clock

    return branch_clock


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_revise_world():
    from experiments import revise_world

    return revise_world


def _get_integrated_memory():
    from experiments import integrated_memory

    return integrated_memory


def _legacy_cases(
    seed: int,
    n: int,
    delays: Sequence[int],
) -> List[Tuple[Tuple[int, int, int, int], Any]]:
    rw = _get_revise_world()
    delay_tuple = tuple(sorted(int(d) for d in delays))
    out: List[Tuple[Tuple[int, int, int, int], Any]] = []
    for key, world in rw.cases(int(seed), int(n), delay_tuple):
        if int(key[3]) in (rw.KIND_SWITCH, rw.KIND_GAP):
            out.append((tuple(int(x) for x in key), world))  # type: ignore[arg-type]
    return out


def _evaluate_trace(
    *,
    key: Tuple[int, int, int, int],
    world: Any,
    actions: Sequence[int],
    recorded_outcomes: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Independently replay one action trace on real ``BranchEnv``."""
    be = _get_branch_env()
    rw = _get_revise_world()
    _, d, s, kind = key
    budget = int(rw.budget_for_delay(d))
    fork_id = int(rw.fork_node_for_delay(d))
    expert = tuple(int(a) for a in rw.expert_actions(d, s, kind))

    env = be.BranchEnv(world, max_ops=budget, extra_forks=frozenset({fork_id}))
    env.reset()

    replayed_outcomes: List[int] = []
    terminated_invalid = False
    read_count = 0
    invalid = False
    wrong_answer = False
    timeout = False
    terminal_valid = False
    premature = False
    done = False

    for step_idx, raw_action in enumerate(actions):
        if done:
            raise ValueError(
                f"Extra action after episode termination at step {step_idx} for key {key}"
            )
        if type(raw_action) is not int or not 0 <= raw_action <= READ_ACTION:
            raise ValueError("Invalid recorded action")
        action = int(raw_action)
        if action < 0 or action >= be.NUM_ACTIONS:
            outcome = int(be.OUTCOME_INVALID)
            replayed_outcomes.append(outcome)
            terminated_invalid = True
            invalid = True
            if action == READ_ACTION:
                read_count += 1
            done = True
            continue

        _, outcome, done = env.step(action)
        outcome_int = int(outcome)
        replayed_outcomes.append(outcome_int)
        if outcome_int == int(be.OUTCOME_INVALID):
            invalid = True

    if recorded_outcomes is not None:
        if any(type(o) is not int for o in recorded_outcomes) or list(recorded_outcomes) != replayed_outcomes:
            raise ValueError(
                f"Outcome tampering detected for key {key}: "
                f"recorded={list(recorded_outcomes)} replayed={replayed_outcomes}"
            )

    steps = len(actions)
    last_action = int(actions[-1]) if actions else -1

    if not done:
        raise ValueError("Incomplete legacy trace")
    if not terminated_invalid:
        terminal_valid, premature = env.score()
        timeout = env._terminated_by == "TIMEOUT"
        wrong_answer = last_action == be.ANSWER and not terminal_valid

    exact_route = tuple(int(a) for a in actions) == expert

    first_mismatch_step: Optional[int] = None
    first_mismatch_expected: Optional[int] = None
    first_mismatch_actual: Optional[int] = None
    max_len = max(len(actions), len(expert))
    for idx in range(max_len):
        exp_a = int(expert[idx]) if idx < len(expert) else None
        act_a = int(actions[idx]) if idx < len(actions) else None
        if exp_a != act_a:
            first_mismatch_step = idx
            first_mismatch_expected = exp_a
            first_mismatch_actual = act_a
            break

    return {
        "budget": budget,
        "outcomes": replayed_outcomes,
        "steps": steps,
        "terminated_invalid": bool(terminated_invalid),
        "read_count": int(read_count),
        "invalid": bool(invalid),
        "wrong_answer": bool(wrong_answer),
        "timeout": bool(timeout),
        "premature": bool(premature),
        "terminal_valid": bool(terminal_valid),
        "exact_route": bool(exact_route),
        "first_mismatch_step": first_mismatch_step,
        "first_mismatch_expected": first_mismatch_expected,
        "first_mismatch_actual": first_mismatch_actual,
    }


def _run_episode(
    *,
    policy_name: str,
    seed: int,
    key: Tuple[int, int, int, int],
    world: Any,
    params: Mapping[str, Any],
    step_fn: Callable[[Mapping[str, Any], Any, Any], Any],
) -> Dict[str, Any]:
    be = _get_branch_env()
    bc = _get_branch_clock()
    fb = _get_feedback_batch()
    rw = _get_revise_world()

    _, d, s, kind = key
    budget = int(rw.budget_for_delay(d))
    fork_id = int(rw.fork_node_for_delay(d))

    env = be.BranchEnv(world, max_ops=budget, extra_forks=frozenset({fork_id}))
    obs = env.reset()
    state = jnp.asarray(params["h0"], dtype=jnp.float32)

    actions: List[int] = []
    outcomes: List[int] = []
    done = False

    while not done:
        packed = bc.pack(obs)
        prev_action = actions[-1] if actions else None
        encoded = fb.encode(packed, prev_action, "feedback")
        out = step_fn(params, jnp.asarray(encoded, dtype=jnp.float32), state)
        action = int(jax.device_get(out.action))
        state = out.state
        actions.append(action)

        if action < 0 or action >= be.NUM_ACTIONS:
            outcomes.append(int(be.OUTCOME_INVALID))
            done = True
            break

        obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))

    replay = _evaluate_trace(key=key, world=world, actions=actions, recorded_outcomes=outcomes)
    return {
        "policy": policy_name,
        "seed": int(seed),
        "key": [int(x) for x in key],
        "delay": int(d),
        "side": int(s),
        "kind": int(kind),
        "actions": actions,
        **replay,
    }


def run(
    policies: Mapping[str, Mapping[str, Any]],
    path: Path | str,
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    delays: Sequence[int] = DEFAULT_DELAYS,
    step_fn: Optional[Callable[[Mapping[str, Any], Any, Any], Any]] = None,
) -> int:
    """Run legacy tight-deadline switch/gap evaluation and write a NEW JSONL file."""
    out_file = Path(path)
    if out_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {out_file}")
    if not policies:
        raise ValueError("policies must be non-empty")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    delay_tuple = tuple(sorted(int(d) for d in delays))
    cases = _legacy_cases(int(seed), int(n), delay_tuple)

    resolved_step_fn = (
        _get_integrated_memory().make_variant_step_fn("aligned")
        if step_fn is None
        else step_fn
    )

    rows_written = 0
    with jax.default_matmul_precision("highest"):
        with out_file.open("x", encoding="utf-8") as f_out:
            for policy_name in sorted(policies.keys()):
                params = policies[policy_name]
                for key, world in cases:
                    row = _run_episode(
                        policy_name=policy_name,
                        seed=int(seed),
                        key=key,
                        world=world,
                        params=params,
                        step_fn=resolved_step_fn,
                    )
                    f_out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    rows_written += 1

    return rows_written


def _summarize_bucket(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    count = len(rows)
    exact_count = sum(1 for r in rows if r["exact_route"])
    valid_count = sum(1 for r in rows if r["terminal_valid"])
    wrong_count = sum(1 for r in rows if r["wrong_answer"])
    timeout_count = sum(1 for r in rows if r["timeout"])
    invalid_count = sum(1 for r in rows if r["invalid"])
    premature_count = sum(1 for r in rows if r["premature"])
    read_count = sum(int(r["read_count"]) for r in rows)
    total_steps = sum(int(r["steps"]) for r in rows)

    mismatch_hist: Dict[str, int] = {}
    mismatch_count = 0
    for r in rows:
        act = r["first_mismatch_actual"]
        exp = r["first_mismatch_expected"]
        if r["first_mismatch_step"] is not None:
            mismatch_count += 1
            key = f"{exp}->{act}"
            mismatch_hist[key] = mismatch_hist.get(key, 0) + 1

    denom = float(count) if count > 0 else 1.0
    return {
        "n": count,
        "exact_route_count": exact_count,
        "exact_route_rate": exact_count / denom if count > 0 else 0.0,
        "terminal_valid_count": valid_count,
        "terminal_valid_rate": valid_count / denom if count > 0 else 0.0,
        "wrong_answer_count": wrong_count,
        "timeout_count": timeout_count,
        "invalid_count": invalid_count,
        "premature_count": premature_count,
        "read_count": read_count,
        "total_steps": total_steps,
        "mean_steps": total_steps / denom if count > 0 else 0.0,
        "mismatch_count": mismatch_count,
        "first_mismatch_action": dict(sorted(mismatch_hist.items())),
    }


def score(
    path: Path | str,
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    delays: Sequence[int] = DEFAULT_DELAYS,
    policies: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Independently replay and score a ``legacy_cost.run`` JSONL archive."""
    in_file = Path(path)
    if not in_file.is_file():
        raise FileNotFoundError(f"Archive not found: {in_file}")

    delay_tuple = tuple(sorted(int(d) for d in delays))
    cases = _legacy_cases(int(seed), int(n), delay_tuple)
    world_by_key = {key: world for key, world in cases}
    expected_keys = set(world_by_key.keys())

    replayed_rows: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[str, Tuple[int, int, int, int]]] = set()
    observed_policies: set[str] = set()

    with in_file.open("r", encoding="utf-8") as f_in:
        for line_no, line in enumerate(f_in, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict) or not isinstance(row.get("policy"), str):
                raise ValueError(f"Line {line_no}: invalid policy")
            for field in ("key", "actions", "outcomes"):
                if not isinstance(row.get(field), list) or any(type(v) is not int for v in row[field]):
                    raise ValueError(f"Line {line_no}: invalid {field}")
            for field in ("seed", "delay", "side", "kind"):
                if type(row.get(field)) is not int:
                    raise ValueError(f"Line {line_no}: invalid {field}")
            policy_name = row["policy"]
            key = tuple(row["key"])
            if len(key) != 4:
                raise ValueError(f"Line {line_no}: invalid key {key!r}")
            if key not in world_by_key:
                raise ValueError(f"Line {line_no}: unexpected key {key!r} for seed={seed} n={n}")
            if row["seed"] != seed:
                raise ValueError(f"Line {line_no}: seed mismatch {row.get('seed')} != {seed}")
            if (row["delay"], row["side"], row["kind"]) != key[1:]:
                raise ValueError(f"Line {line_no}: key/field mismatch for {key!r}")

            pair = (policy_name, key)
            if pair in seen_pairs:
                raise ValueError(f"Line {line_no}: duplicate entry for {pair!r}")
            seen_pairs.add(pair)
            observed_policies.add(policy_name)

            replay = _evaluate_trace(
                key=key,
                world=world_by_key[key],
                actions=row["actions"],
                recorded_outcomes=row["outcomes"],
            )

            expected_fields = {"policy", "key", "seed", "delay", "side", "kind", "actions"}
            if set(row) != expected_fields | set(replay):
                raise ValueError(f"Line {line_no}: invalid fields")
            for flag, value in replay.items():
                if type(row[flag]) is not type(value) or row[flag] != value:
                    raise ValueError(
                        f"Line {line_no}: tampered field {flag!r} for {pair!r}: "
                        f"recorded={row[flag]!r} replayed={replay[flag]!r}"
                    )

            replayed_rows.append(
                {
                    "policy": policy_name,
                    "key": list(key),
                    "delay": key[1],
                    "side": key[2],
                    "kind": key[3],
                    **replay,
                }
            )

    if policies is not None:
        expected_policies = {str(p) for p in policies}
        if observed_policies != expected_policies:
            raise ValueError(
                f"Policy mismatch: expected={sorted(expected_policies)} "
                f"observed={sorted(observed_policies)}"
            )
    else:
        expected_policies = observed_policies

    for p_name in sorted(expected_policies):
        for k in expected_keys:
            if (p_name, k) not in seen_pairs:
                raise ValueError(f"Missing episode for policy={p_name!r} key={k!r}")

    by_policy_delay_kind: Dict[str, Dict[str, Any]] = {}
    by_policy: Dict[str, Dict[str, Any]] = {}

    for p_name in sorted(expected_policies):
        p_rows = [r for r in replayed_rows if r["policy"] == p_name]
        by_policy[p_name] = _summarize_bucket(p_rows)
        for d in delay_tuple:
            for k in LEGACY_KINDS:
                b_rows = [r for r in p_rows if r["delay"] == d and r["kind"] == k]
                by_policy_delay_kind[f"{p_name}|d{d}|k{k}"] = _summarize_bucket(b_rows)

    return {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": list(delay_tuple),
        "policies": sorted(expected_policies),
        "total_episodes": len(replayed_rows),
        "by_policy": by_policy,
        "by_policy_delay_kind": by_policy_delay_kind,
    }
