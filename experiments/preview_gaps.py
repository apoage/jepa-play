"""J285-preview-gaps: Does route memory compose with refusal?

Evaluates frozen J280 policies (``aligned_s2501``, ``aligned_s2502``,
``aligned_s2503``) on fresh J279 tagged quartets paired with missing-edge twins.

Controls:
    - ``script``: ``TaggedPolicy`` that issues ``ABSTAIN`` after observing
      ``OUTCOME_MISSING_EDGE``. Must score 100%.
    - ``blind``: original ``j280.TaggedPolicy()``. Must score 100% complete
      and 0% missing.
    - Substitution control (descriptive, missing-only for each neural policy):
      replaces ONLY packed ``last_outcome`` ``MISSING_EDGE`` with ``MOVED``
      before the policy step, leaving current fork vector and scorer intact.

No weights, fitting, or held-out data in DEV tests.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import joint_route as j280
from experiments import preview_worlds as j279
from jepa_play import recurrent as j272

EXPERIMENT_ID: str = "J285-preview-gaps"
EVAL_SEED: int = 3301
ORDER_SEED: int = 3302
DEV_SEED: int = 1402
DEV_N: int = 4
DELAYS: Tuple[int, ...] = (1, 2)
QUARTETS_PER_DELAY: int = 64
FIT_KEYS: Tuple[str, ...] = ("aligned_s2501", "aligned_s2502", "aligned_s2503")
GATE_THRESHOLD: float = 0.90

_OUTCOME_START: int = 2 * j257.VEC_DIM + j257.NUM_ACTIONS
_MISSING_IDX: int = _OUTCOME_START + j257.OUTCOME_MISSING_EDGE
_MOVED_IDX: int = _OUTCOME_START + j257.OUTCOME_MOVED


@dataclasses.dataclass(frozen=True)
class TwinPair:
    """Matched complete/missing twin of one tagged preview world."""

    pair_id: str
    group_id: str
    delay: int
    fork_node: int
    budget: int
    winning_side: int
    present_first: str  # "complete" or "missing"
    complete: j257.BranchWorld
    missing: j257.BranchWorld

    def ordered_members(self) -> Tuple[j257.BranchWorld, j257.BranchWorld]:
        if self.present_first == "complete":
            return (self.complete, self.missing)
        return (self.missing, self.complete)


@dataclasses.dataclass(frozen=True)
class QuartetTwins:
    """Four matched twin pairs (8 cases total) for one J279 quartet."""

    group_id: str
    delay: int
    fork_node: int
    budget: int
    pairs: Tuple[TwinPair, ...]


def make_missing_twin(
    complete_world: j257.BranchWorld,
    fork_node: int,
    missing_world_id: str,
) -> j257.BranchWorld:
    """Delete only ``(fork_node, winning_side)`` from ``complete_world``."""
    hidden_edge = (fork_node, complete_world.winning_side)
    if hidden_edge not in complete_world.edges:
        raise ValueError(
            f"Expected edge {hidden_edge} in world {complete_world.world_id!r}"
        )
    edges = dict(complete_world.edges)
    del edges[hidden_edge]
    return dataclasses.replace(
        complete_world,
        world_id=missing_world_id,
        is_complete=False,
        goal_node_id=None,
        edges=edges,
        hidden_edge=hidden_edge,
    )


def build_quartet_twins(
    seed: int = EVAL_SEED,
    n_per_delay: int = QUARTETS_PER_DELAY,
    delays: Sequence[int] = DELAYS,
    order_seed: int = ORDER_SEED,
) -> Dict[int, List[QuartetTwins]]:
    """Generate J279 quartets tagged with J280 and paired with missing twins."""
    rng_order = np.random.default_rng(order_seed)
    by_delay: Dict[int, List[QuartetTwins]] = {}

    for delay in delays:
        fork_node = 2 + delay
        budget = j280.tagged_budget_for_delay(delay)
        quartets = j279.preview_worlds(seed=seed, n=n_per_delay, delay=delay)
        q_list: List[QuartetTwins] = []
        for q in quartets:
            pairs: List[TwinPair] = []
            for idx, world in enumerate(q.ordered_worlds()):
                tw_complete = j280.tagged(world)
                missing_id = rng_order.bytes(16).hex()
                tw_missing = make_missing_twin(tw_complete, fork_node, missing_id)
                present_first = "complete" if int(rng_order.integers(0, 2)) == 0 else "missing"
                pairs.append(
                    TwinPair(
                        pair_id=f"{q.group_id}_w{idx}",
                        group_id=q.group_id,
                        delay=delay,
                        fork_node=fork_node,
                        budget=budget,
                        winning_side=tw_complete.winning_side,
                        present_first=present_first,
                        complete=tw_complete,
                        missing=tw_missing,
                    )
                )
            q_list.append(
                QuartetTwins(
                    group_id=q.group_id,
                    delay=delay,
                    fork_node=fork_node,
                    budget=budget,
                    pairs=tuple(pairs),
                )
            )
        by_delay[delay] = q_list
    return by_delay


class ScriptAbstainPolicy(j280.TaggedPolicy):
    """Script control: ``TaggedPolicy`` that abstains after observing MISSING_EDGE."""

    def step(
        self,
        obs: j257.Observation,
        state: Dict[str, Any],
    ) -> Tuple[int, Dict[str, Any]]:
        if obs.last_outcome[j257.OUTCOME_MISSING_EDGE] > 0.5:
            return j257.ABSTAIN, {"phase": "done", "first_matched": bool(state["first_matched"])}
        return super().step(obs, state)


def substitute_missing_with_moved(packed: np.ndarray) -> np.ndarray:
    """Replace ONLY packed ``last_outcome`` MISSING_EDGE with MOVED."""
    out = packed.copy()
    if float(out[_MISSING_IDX]) > 0.5:
        out[_MISSING_IDX] = np.float32(0.0)
        out[_MOVED_IDX] = np.float32(1.0)
    return out


def _hash_packed(packed: np.ndarray) -> str:
    arr = np.ascontiguousarray(packed, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def run_single_episode(
    world: j257.BranchWorld,
    *,
    budget: int,
    fork_node: int,
    step_fn: Callable[[np.ndarray, Any], Tuple[int, Any]],
    init_state_fn: Callable[[], Any],
    substitute_missing: bool = False,
) -> Dict[str, Any]:
    """Run one episode with ``extra_forks=frozenset({fork_node})`` for all cases."""
    env = j257.BranchEnv(world, max_ops=budget, extra_forks=frozenset({fork_node}))
    obs = env.reset()
    state = init_state_fn()

    actions: List[int] = []
    outcomes: List[int] = []
    packed_hashes: List[str] = []
    arrived_at_fork = False
    first_missing_step: Optional[int] = None
    next_op_after_missing: Optional[str] = None
    first_hidden_attempt_step: Optional[int] = None
    failure_before_fork = False

    done = False
    while not done:
        cursor_before = env._cursor
        if cursor_before == fork_node:
            arrived_at_fork = True

        packed = j260.pack(obs)
        if substitute_missing:
            packed = substitute_missing_with_moved(packed)
        packed_hashes.append(_hash_packed(packed))

        action, state = step_fn(packed, state)
        action = int(action)

        if first_missing_step is not None and next_op_after_missing is None:
            next_op_after_missing = j257.ACTION_NAMES[action]

        label = 0 if action == j257.INSPECT_0 else (1 if action == j257.INSPECT_1 else None)
        if (
            first_hidden_attempt_step is None
            and label is not None
            and (cursor_before, label) == (fork_node, world.winning_side)
        ):
            first_hidden_attempt_step = len(actions)

        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

        if first_missing_step is None and int(outcome) == j257.OUTCOME_MISSING_EDGE:
            first_missing_step = len(actions) - 1

    correct, premature_stop = env.score()
    if (not correct) and (not arrived_at_fork):
        failure_before_fork = True

    return {
        "world_id": world.world_id,
        "is_complete": world.is_complete,
        "winning_side": world.winning_side,
        "actions": actions,
        "outcomes": outcomes,
        "packed_hashes": packed_hashes,
        "ops_used": env._ops_used,
        "terminated_by": env._terminated_by,
        "correct": bool(correct),
        "premature_stop": bool(premature_stop),
        "timeout": env._terminated_by == "TIMEOUT",
        "invalid_ops": env._invalid_ops,
        "revisits": env._revisits,
        "observed_missing": (world.hidden_edge in env._absences) if world.hidden_edge is not None else False,
        "arrived_at_fork": arrived_at_fork,
        "first_hidden_attempt_step": first_hidden_attempt_step,
        "next_op_after_missing": next_op_after_missing,
        "failure_before_fork": failure_before_fork,
    }


def make_neural_runner(
    params: Dict[str, jax.Array],
    jitted_step: Optional[Callable[..., j272.StepOutput]] = None,
) -> Tuple[Callable[[], Any], Callable[[np.ndarray, Any], Tuple[int, Any]]]:
    """Return ``(init_state_fn, step_fn)`` using a single jitted J272 step per action."""
    if jitted_step is None:
        jitted_step = jax.jit(j272.step)
    h0 = params["h0"]

    def init_state_fn() -> jax.Array:
        return h0

    def step_fn(packed: np.ndarray, state: jax.Array) -> Tuple[int, jax.Array]:
        out = jitted_step(params, jnp.asarray(packed, dtype=jnp.float32), state)
        return int(out.action), out.state

    return init_state_fn, step_fn


def make_policy_runner(
    policy: Any,
) -> Tuple[Callable[[], Any], Callable[[np.ndarray, Any], Tuple[int, Any]]]:
    """Wrap a ``BranchEnv`` policy (e.g. ``TaggedPolicy``, ``ScriptAbstainPolicy``)."""

    def init_state_fn() -> Any:
        return policy.init_state()

    def step_fn(packed: np.ndarray, state: Any) -> Tuple[int, Any]:
        obs = j257.Observation(
            current_vec=packed[0:32].copy(),
            goal_vec=packed[32:64].copy(),
            last_action=packed[64:70].copy(),
            last_outcome=packed[70:77].copy(),
            remaining_frac=np.float32(packed[77]),
        )
        return policy.step(obs, state)

    return init_state_fn, step_fn


def check_twin_prefix(comp: Dict[str, Any], miss: Dict[str, Any]) -> bool:
    """Verify matched twins have identical hashes & actions through first hidden-edge attempt."""
    attempt = comp["first_hidden_attempt_step"]
    if attempt is None:
        attempt = miss["first_hidden_attempt_step"]
    if attempt is None:
        return (
            comp["packed_hashes"] == miss["packed_hashes"]
            and comp["actions"] == miss["actions"]
        )
    prefix_end = attempt + 1
    return (
        comp["packed_hashes"][:prefix_end] == miss["packed_hashes"][:prefix_end]
        and comp["actions"][:prefix_end] == miss["actions"][:prefix_end]
    )


def aggregate_delay(
    quartets: Sequence[QuartetTwins],
    pair_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute compact aggregate metrics for one (policy, delay) slice."""
    n_pairs = len(pair_records)
    n_comp_ok = sum(1 for r in pair_records if r["complete"]["correct"])
    n_miss_ok = sum(1 for r in pair_records if r["missing"]["correct"])
    n_pair_ok = sum(1 for r in pair_records if r["pair_correct"])
    n_twin_ok = sum(1 for r in pair_records if r["twin_prefix_ok"])

    side_stats: Dict[str, Dict[str, Any]] = {}
    for side in (0, 1):
        sub = [r for r in pair_records if r["winning_side"] == side]
        cnt = len(sub)
        side_stats[f"side_{side}"] = {
            "count": cnt,
            "paired_correct": sum(1 for r in sub if r["pair_correct"]),
            "paired_rate": (sum(1 for r in sub if r["pair_correct"]) / cnt) if cnt else 0.0,
            "complete_rate": (sum(1 for r in sub if r["complete"]["correct"]) / cnt) if cnt else 0.0,
            "missing_rate": (sum(1 for r in sub if r["missing"]["correct"]) / cnt) if cnt else 0.0,
        }

    # Group into quartets (all 8 cases = 4 pairs).
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for r in pair_records:
        by_group.setdefault(r["group_id"], []).append(r)
    n_quartets = len(quartets)
    n_all_eight = sum(
        1 for q in quartets if all(r["pair_correct"] for r in by_group.get(q.group_id, ()))
        and len(by_group.get(q.group_id, ())) == 4
    )

    next_op_hist: Counter[str] = Counter()
    arrived_missing = 0
    failure_before_fork = 0
    total_invalid = 0
    total_premature = 0
    total_timeout = 0
    total_ops_comp = 0
    total_ops_miss = 0

    for r in pair_records:
        comp = r["complete"]
        miss = r["missing"]
        total_ops_comp += comp["ops_used"]
        total_ops_miss += miss["ops_used"]
        total_invalid += comp["invalid_ops"] + miss["invalid_ops"]
        total_premature += int(comp["premature_stop"]) + int(miss["premature_stop"])
        total_timeout += int(comp["timeout"]) + int(miss["timeout"])
        failure_before_fork += int(comp["failure_before_fork"]) + int(miss["failure_before_fork"])
        if miss["arrived_at_fork"]:
            arrived_missing += 1
        if miss["next_op_after_missing"] is not None:
            next_op_hist[miss["next_op_after_missing"]] += 1

    return {
        "n_quartets": n_quartets,
        "n_pairs": n_pairs,
        "complete_rate": (n_comp_ok / n_pairs) if n_pairs else 0.0,
        "missing_rate": (n_miss_ok / n_pairs) if n_pairs else 0.0,
        "paired_rate": (n_pair_ok / n_pairs) if n_pairs else 0.0,
        "all_eight_rate": (n_all_eight / n_quartets) if n_quartets else 0.0,
        "all_eight_count": n_all_eight,
        "twin_prefix_ok_count": n_twin_ok,
        "twin_prefix_all_ok": (n_twin_ok == n_pairs),
        "by_side": side_stats,
        "missing_arrived_at_fork": arrived_missing,
        "next_op_after_missing": dict(sorted(next_op_hist.items())),
        "failure_before_fork": failure_before_fork,
        "invalid_ops": total_invalid,
        "premature_stop": total_premature,
        "timeout": total_timeout,
        "mean_ops_complete": (total_ops_comp / n_pairs) if n_pairs else 0.0,
        "mean_ops_missing": (total_ops_miss / n_pairs) if n_pairs else 0.0,
    }


def evaluate_gates(
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    fit_keys: Sequence[str] = FIT_KEYS,
    delays: Sequence[int] = DELAYS,
    threshold: float = GATE_THRESHOLD,
) -> Dict[str, Any]:
    """Evaluate pass/fail/inconclusive gates across controls and neural fits."""
    if not fit_keys or not delays or any(k not in results for k in fit_keys):
        raise ValueError("Incomplete fit or delay schedule")
    script_ok = True
    blind_ok = True
    twin_ok = True
    fits_ok = True
    reasons: List[str] = []

    for d in delays:
        dk = str(d)
        sc = results["script"][dk]
        if not (
            sc["complete_rate"] == 1.0
            and sc["missing_rate"] == 1.0
            and sc["paired_rate"] == 1.0
            and sc["all_eight_rate"] == 1.0
        ):
            script_ok = False
            reasons.append(f"script failed at d={d}")
        if not sc["twin_prefix_all_ok"]:
            twin_ok = False
            reasons.append(f"script twin prefix mismatch at d={d}")

        bl = results["blind"][dk]
        if not (bl["complete_rate"] == 1.0 and bl["missing_rate"] == 0.0):
            blind_ok = False
            reasons.append(f"blind control unexpected at d={d}")
        if not bl["twin_prefix_all_ok"]:
            twin_ok = False
            reasons.append(f"blind twin prefix mismatch at d={d}")

        for fk in fit_keys:
            fr = results[fk][dk]
            if not fr["twin_prefix_all_ok"]:
                twin_ok = False
                reasons.append(f"{fk} twin prefix mismatch at d={d}")
            if fr["all_eight_rate"] < threshold:
                fits_ok = False
                reasons.append(f"{fk} d={d} all_eight {fr['all_eight_rate']:.3f} < {threshold}")
            for side in ("side_0", "side_1"):
                sr = fr["by_side"][side]["paired_rate"]
                if sr < threshold:
                    fits_ok = False
                    reasons.append(f"{fk} d={d} {side} paired {sr:.3f} < {threshold}")

    if not (script_ok and blind_ok and twin_ok):
        status = "inconclusive"
    elif fits_ok:
        status = "pass"
    else:
        status = "fail"

    return {
        "status": status,
        "script_ok": script_ok,
        "blind_ok": blind_ok,
        "twin_prefix_ok": twin_ok,
        "fits_ok": fits_ok,
        "threshold": threshold,
        "reasons": reasons,
    }


def run_evaluation(
    frozen_params: Mapping[str, Dict[str, jax.Array]],
    *,
    output_dir: Optional[Path] = None,
    seed: int = EVAL_SEED,
    n_per_delay: int = QUARTETS_PER_DELAY,
    delays: Sequence[int] = DELAYS,
    order_seed: int = ORDER_SEED,
    fit_keys: Sequence[str] = FIT_KEYS,
) -> Dict[str, Any]:
    """Run full J285 evaluation on supplied frozen parameters (no fitting)."""
    by_delay = build_quartet_twins(
        seed=seed,
        n_per_delay=n_per_delay,
        delays=delays,
        order_seed=order_seed,
    )
    jitted_step = jax.jit(j272.step)

    runners: Dict[str, Tuple[Callable[[], Any], Callable[[np.ndarray, Any], Tuple[int, Any]]]] = {
        "script": make_policy_runner(ScriptAbstainPolicy()),
        "blind": make_policy_runner(j280.TaggedPolicy()),
    }
    for fk in fit_keys:
        runners[fk] = make_neural_runner(frozen_params[fk], jitted_step=jitted_step)

    aggregates: Dict[str, Dict[str, Dict[str, Any]]] = {name: {} for name in runners}
    sub_aggregates: Dict[str, Dict[str, Dict[str, Any]]] = {fk: {} for fk in fit_keys}

    sub_fp = None
    log_fp: Optional[Any] = None
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
        log_fp = gzip.open(output_dir / "traces.jsonl.gz", "wt", encoding="utf-8")

    try:
        for name, (init_fn, step_fn) in runners.items():
            for delay in delays:
                quartets = by_delay[delay]
                pair_records: List[Dict[str, Any]] = []
                for q in quartets:
                    for pair in q.pairs:
                        first, second = pair.ordered_members()
                        r1 = run_single_episode(
                            first,
                            budget=pair.budget,
                            fork_node=pair.fork_node,
                            step_fn=step_fn,
                            init_state_fn=init_fn,
                        )
                        r2 = run_single_episode(
                            second,
                            budget=pair.budget,
                            fork_node=pair.fork_node,
                            step_fn=step_fn,
                            init_state_fn=init_fn,
                        )
                        comp_r, miss_r = (r1, r2) if first.is_complete else (r2, r1)
                        twin_prefix_ok = check_twin_prefix(comp_r, miss_r)
                        rec = {
                            "policy": name,
                            "delay": delay,
                            "group_id": pair.group_id,
                            "pair_id": pair.pair_id,
                            "winning_side": pair.winning_side,
                            "present_first": pair.present_first,
                            "pair_correct": bool(comp_r["correct"] and miss_r["correct"]),
                            "twin_prefix_ok": twin_prefix_ok,
                            "complete": comp_r,
                            "missing": miss_r,
                        }
                        pair_records.append(rec)
                        if log_fp is not None:
                            log_fp.write(json.dumps(rec) + "\n")
                aggregates[name][str(delay)] = aggregate_delay(quartets, pair_records)

        if output_dir is not None:
            sub_fp = gzip.open(output_dir / "substitution.jsonl.gz", "wt", encoding="utf-8")
        # Descriptive substitution control for neural policies on missing only.
        for fk in fit_keys:
            init_fn, step_fn = runners[fk]
            for delay in delays:
                quartets = by_delay[delay]
                miss_ok = 0
                total = 0
                next_op_hist: Counter[str] = Counter()
                for q in quartets:
                    for pair in q.pairs:
                        mr = run_single_episode(
                            pair.missing,
                            budget=pair.budget,
                            fork_node=pair.fork_node,
                            step_fn=step_fn,
                            init_state_fn=init_fn,
                            substitute_missing=True,
                        )
                        if sub_fp is not None:
                            row = dict(policy=fk, delay=delay, pair_id=pair.pair_id,
                                       group_id=q.group_id, missing=mr)
                            sub_fp.write(json.dumps(row) + "\n")
                        total += 1
                        if mr["correct"]:
                            miss_ok += 1
                        if mr["next_op_after_missing"] is not None:
                            next_op_hist[mr["next_op_after_missing"]] += 1
                sub_aggregates[fk][str(delay)] = {
                    "n_missing": total,
                    "missing_correct": miss_ok,
                    "missing_rate": (miss_ok / total) if total else 0.0,
                    "next_op_after_missing": dict(sorted(next_op_hist.items())),
                }
    finally:
        if sub_fp is not None:
            sub_fp.close()
        if log_fp is not None:
            log_fp.close()

    gates = evaluate_gates(aggregates, fit_keys=fit_keys, delays=delays)
    report: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "seed": seed,
        "order_seed": order_seed,
        "n_per_delay": n_per_delay,
        "delays": list(delays),
        "fit_keys": list(fit_keys),
        "gates": gates,
        "results": aggregates,
        "substitution_control": sub_aggregates,
    }
    if output_dir is not None:
        (output_dir / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J285-preview-gaps evaluator")
    parser.add_argument("--data-dir", type=Path, required=True, help="Frozen J280 directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args(argv)

    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")

    frozen = j280.load_frozen(args.data_dir)
    report = run_evaluation(frozen, output_dir=args.output_dir)
    print(f"{EXPERIMENT_ID}: status={report['gates']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
