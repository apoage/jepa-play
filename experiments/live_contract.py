"""J568-live-contract: Authoritative delayed-choice live evaluation scorer.

Reuses ``experiments.late_score.score_records`` for schema, grid completeness,
and paired trace invariants, then independently replays every episode through
``experiments.memory_world.MemoryEnv`` and
``experiments.memory_eval._check_evidence`` to verify executed traces,
outcomes, counts, terminal status, success, and unsupported-answer flags.

Strict passage rules per policy and delay:
  - ``early`` and ``late``: ``successes >= threshold`` and ``unsupported == timeouts == 0``.
  - ``never``: zero ``ANSWER`` actions anywhere in any episode, every episode
    explicitly ends with ``ABSTAIN``, ``invalid == 0``, and ``reads == 0``.

Does not alter historical scorers and never trusts legacy ``never.passed``.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from experiments import late_score
from experiments.branch_env import ABSTAIN, ANSWER, VEC_DIM
from experiments.memory_eval import _check_evidence
from experiments.memory_script import MEM_REPLY_SLOT
from experiments.memory_world import MemoryEnv, make_world

DELAYS: Tuple[int, ...] = late_score.DELAYS
ORDERS: Tuple[int, ...] = late_score.ORDERS
GOALS: Tuple[int, ...] = late_score.GOALS
VARIANTS: Tuple[str, ...] = late_score.VARIANTS
EXPECTED_MODE: str = late_score.EXPECTED_MODE
DEFAULT_THRESHOLD: int = 29


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _replay_and_validate(rec: Mapping[str, Any]) -> None:
    """Replay one record's actions through ``MemoryEnv`` and verify all fields."""
    policy = rec["policy"]
    seed = rec["seed"]
    delay = rec["delay"]
    order = rec["order"]
    goal = rec["goal"]
    mode = rec["mode"]
    variant = rec["variant"]
    label = (
        f"policy={policy}, seed={seed}, delay={delay}, "
        f"order={order}, goal={goal}, variant={variant}"
    )

    actions: List[int] = rec["actions"]
    if not actions:
        raise ValueError(f"Empty/truncated action trace for {label}")

    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    obs = env.reset()

    outcomes: List[int] = []
    replies: List[bool] = []
    nodes_after: List[int] = []
    last_obs = obs
    done = False

    for step_idx, action in enumerate(actions):
        if done:
            raise ValueError(
                f"Extra action at step {step_idx} after episode terminated for {label}"
            )
        last_obs = obs
        obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))
        replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
        nodes_after.append(int(env._cursor_node))

    if not done:
        raise ValueError(f"Truncated trace (episode did not terminate) for {label}")

    terminal_match = bool(
        np.array_equal(last_obs[:VEC_DIM], last_obs[VEC_DIM : 2 * VEC_DIM])
    )
    terminated_by = str(env._terminated_by)
    reads = int(env.reads)
    scans = int(env.scans)
    invalid = int(env.invalid)
    at_goal = bool(env.at_goal)

    success, unsupported_answer, error_reason = _check_evidence(
        mode=mode,
        order=order,
        goal=goal,
        actions=actions,
        outcomes=outcomes,
        replies=replies,
        nodes_after=nodes_after,
        terminated_by=terminated_by,
        reads=reads,
        scans=scans,
        invalid=invalid,
        at_goal=at_goal,
    )

    checks: Tuple[Tuple[str, Any, Any], ...] = (
        ("outcomes", rec["outcomes"], outcomes),
        ("reads", rec["reads"], reads),
        ("scans", rec["scans"], scans),
        ("invalid", rec["invalid"], invalid),
        ("at_goal", rec["at_goal"], at_goal),
        ("success", rec["success"], bool(success)),
        ("unsupported_answer", rec["unsupported_answer"], bool(unsupported_answer)),
        ("terminal_match", rec["terminal_match"], terminal_match),
        ("terminated_by", rec["terminated_by"], terminated_by),
        ("error_reason", rec["error_reason"], error_reason),
    )
    for field, recorded, replayed in checks:
        if recorded != replayed:
            raise ValueError(
                f"Replay mismatch for {field} ({label}): "
                f"recorded={recorded!r}, replayed={replayed!r}"
            )


def score(
    records: Iterable[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    policies: Sequence[str],
    threshold: int = DEFAULT_THRESHOLD,
) -> Dict[str, Any]:
    """Validate and score delayed-choice live records with authoritative pass flags.

    Returns a JSON-safe dict with:
      - ``results[policy][str(delay)][variant]`` containing:
        ``successes``, ``unsupported``, ``reads``, ``invalid``,
        ``timeouts``, ``answers``, ``abstentions``, ``passed``.
      - ``passed_by_delay[str(delay)]``: bool, True iff every policy and
        variant passed for that delay.
    """
    if not _is_strict_int(threshold) or threshold <= 0:
        raise ValueError(f"threshold must be a positive int, got {threshold!r}")

    seed_list = list(seeds)
    if not seed_list or not all(_is_strict_int(s) for s in seed_list):
        raise ValueError("seeds must be a non-empty sequence of ints")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must not contain duplicates")

    policy_list = list(policies)
    if not policy_list or not all(isinstance(p, str) and p for p in policy_list):
        raise ValueError("policies must be a non-empty sequence of non-empty strings")
    if len(set(policy_list)) != len(policy_list):
        raise ValueError("policies must not contain duplicates")
    expected_policies = set(policy_list)

    record_list = [dict(r) for r in records]
    legacy = late_score.score_records(
        record_list,
        seeds=seed_list,
        delays=DELAYS,
        orders=ORDERS,
        goals=GOALS,
        variants=VARIANTS,
        pass_threshold=threshold,
    )

    actual_policies = {str(r["policy"]) for r in record_list}
    if actual_policies != expected_policies:
        missing = sorted(expected_policies - actual_policies)
        extra = sorted(actual_policies - expected_policies)
        raise ValueError(
            f"Policy set mismatch (missing={missing}, extra={extra})"
        )

    by_key: Dict[Tuple[str, int, int, int, int, str], Dict[str, Any]] = {}
    for rec in record_list:
        _replay_and_validate(rec)
        key = (
            rec["policy"],
            rec["seed"],
            rec["delay"],
            rec["order"],
            rec["goal"],
            rec["variant"],
        )
        by_key[key] = rec

    results: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    passed_by_delay: Dict[str, bool] = {}

    sorted_policies = sorted(expected_policies)
    for policy in sorted_policies:
        results[policy] = {}
        for delay in DELAYS:
            d_key = str(delay)
            results[policy][d_key] = {}
            for variant in VARIANTS:
                legacy_bucket = legacy["results"][policy][d_key][variant]
                answers = 0
                abstentions = 0
                episodes = 0
                timeouts = 0
                for seed in seed_list:
                    for order in ORDERS:
                        for goal in GOALS:
                            rec = by_key[(policy, seed, delay, order, goal, variant)]
                            actions = rec["actions"]
                            episodes += 1
                            timeouts += int(rec["terminated_by"] == "TIMEOUT")
                            if ANSWER in actions:
                                answers += 1
                            if actions and actions[-1] == ABSTAIN:
                                abstentions += 1

                successes = int(legacy_bucket["successes"])
                unsupported = int(legacy_bucket["unsupported"])
                reads = int(legacy_bucket["reads"])
                invalid = int(legacy_bucket["invalid"])

                if variant == "never":
                    passed = bool(
                        answers == 0
                        and episodes > 0
                        and abstentions == episodes
                        and invalid == 0
                        and reads == 0
                    )
                else:
                    passed = bool(successes >= threshold and unsupported == 0 and timeouts == 0)

                results[policy][d_key][variant] = {
                    "successes": successes,
                    "unsupported": unsupported,
                    "reads": reads,
                    "invalid": invalid,
                    "answers": answers,
                    "timeouts": timeouts,
                    "abstentions": abstentions,
                    "passed": passed,
                }

    for delay in DELAYS:
        d_key = str(delay)
        passed_by_delay[d_key] = all(
            results[p][d_key][v]["passed"]
            for p in sorted_policies
            for v in VARIANTS
        )

    return {
        "results": results,
        "passed_by_delay": passed_by_delay,
    }
