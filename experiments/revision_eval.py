"""J315-revision-eval: Closed-loop paired transfer evaluator for J313/J314.

Evaluates frozen 7-action recurrent policies (``jepa_play.read_action``) and
three observation-only scripted baselines on ``experiments.revision_world``
without action masking, runtime demonstrations, or hidden metadata access.

Output schema (written to an exclusive ``output_dir``):
- ``traces.jsonl``: one unique JSON object per
  ``(policy, seed, d1, d2, order, goal, mode)`` containing:
  ``policy``, ``seed``, ``d1``, ``d2``, ``order``, ``goal``, ``mode``,
  ``actions``, ``outcomes``, ``success``, ``unsupported``, ``reads``,
  ``scans``, ``invalid``, ``termination``, ``at_goal``, ``fork_choice``
  (0 or 1 if a fork action was taken at landmark ``e0``, else ``null``).
- ``summary.json``: gate report, parameter fingerprints (before/after), and
  per-policy, per-delay-pair counts: ``passed_groups``, ``total_groups``,
  ``success_by_mode``, ``missed_required_read``, ``erroneous_reads``,
  ``wrong_fork_choices_after_valid_reply``, ``failed_abstentions``,
  ``unsupported``, and ``gate_failures``.

Distinguishing Q reads: a READ is considered to occur at ``Q`` if and only if
the packed observation immediately before the ``READ`` action exposes the
visible uncertainty landmark ``e3`` in slots ``0:32``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1
from experiments.memory_world import MemoryEnv
from jepa_play import read_action

EXPERIMENT_ID: str = "J315-revision-eval"
READ: int = read_action.READ
MEM_AVAILABLE_SLOT: int = read_action.MEM_AVAILABLE_SLOT
MEM_REPLY_SLOT: int = read_action.MEM_REPLY_SLOT

DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(313100, 313132))
SEEN_DELAY_PAIRS: Tuple[Tuple[int, int], ...] = ((1, 1), (1, 2), (2, 1), (2, 2))
TRANSFER_DELAY_PAIRS: Tuple[Tuple[int, int], ...] = ((1, 3), (3, 1))
ALL_DELAY_PAIRS: Tuple[Tuple[int, int], ...] = SEEN_DELAY_PAIRS + TRANSFER_DELAY_PAIRS
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = (
    "online_clean",
    "offline_clean",
    "flip",
    "keep",
    "absent",
    "offline_uncertain",
)
READ_REQUIRED_MODES: frozenset[str] = frozenset({"flip", "keep", "absent"})
ANSWER_MODES: frozenset[str] = frozenset({"online_clean", "offline_clean", "flip", "keep"})
ABSTAIN_MODES: frozenset[str] = frozenset({"absent", "offline_uncertain"})
CLEAN_OR_OFFLINE_MODES: frozenset[str] = frozenset(
    {"online_clean", "offline_clean", "offline_uncertain"}
)
SCRIPT_VARIANTS: Tuple[str, ...] = ("script", "keep_initial", "reply_only")
GATE_MIN_GROUPS_OF_32: int = 29
CASES_PER_GROUP: int = len(ORDERS) * len(GOALS) * len(MODES)  # 24

_E0 = np.eye(32, dtype=np.float32)[0]
_E3 = np.eye(32, dtype=np.float32)[3]


def _is_e0(obs: np.ndarray) -> bool:
    return bool(np.allclose(obs[:32], _E0, atol=1e-4))


def _is_e3(obs: np.ndarray) -> bool:
    return bool(np.allclose(obs[:32], _E3, atol=1e-4))


def _matches_goal(obs: np.ndarray) -> bool:
    return bool(np.allclose(obs[:32], obs[32:64], atol=1e-4))


def _pair_key(d1: int, d2: int) -> str:
    return f"{d1},{d2}"


class RevisionScript:
    """Observation-only one-bit + availability rule and its two ablations.

    Variants:
    - ``script``: flips initial side when a successful READ reply matches goal.
    - ``keep_initial``: identical except always keeps initial side after reply.
    - ``reply_only``: identical except sets side solely from the reply match.
    """

    def __init__(self, variant: str = "script") -> None:
        if variant not in SCRIPT_VARIANTS:
            raise ValueError(f"Unknown script variant {variant!r}; expected {SCRIPT_VARIANTS}")
        self.variant = variant
        self.reset()

    def reset(self) -> None:
        self._step = 0
        self._available = False
        self._preview_count = 0
        self._side: Optional[int] = None
        self._did_read = False
        self._waiting_reply = False
        self._after_fork = False

    def act(self, obs: np.ndarray) -> int:
        step = self._step
        self._step += 1

        if step == 0:
            self._available = bool(obs[MEM_AVAILABLE_SLOT] > 0.5)
            return INSPECT_0

        if self._after_fork:
            return ANSWER

        if self._waiting_reply:
            self._waiting_reply = False
            if bool(obs[MEM_REPLY_SLOT] > 0.5):
                match = int(_matches_goal(obs))
                if self.variant == "script":
                    self._side ^= match
                elif self.variant == "reply_only":
                    self._side = match
                return INSPECT_0
            return ABSTAIN

        if self._preview_count < 2:
            if _matches_goal(obs):
                self._side = self._preview_count
            self._preview_count += 1
            return INSPECT_0

        if _is_e0(obs):
            side = 0 if self._side is None else self._side
            self._after_fork = True
            return INSPECT_1 if side == 1 else INSPECT_0

        if _is_e3(obs) and not self._did_read:
            if self._available:
                self._did_read = True
                self._waiting_reply = True
                return READ
            return ABSTAIN

        return INSPECT_0


def _make_jitted_step() -> Callable[
    [Mapping[str, jax.Array], jax.Array, jax.Array], Any
]:
    @jax.jit
    def _step(
        params: Mapping[str, jax.Array],
        obs: jax.Array,
        state: jax.Array,
    ):
        return read_action.step(params, obs, state)

    return _step


def _run_episode(
    env: MemoryEnv,
    *,
    policy_name: str,
    seed: int,
    d1: int,
    d2: int,
    order: int,
    goal: int,
    mode: str,
    choose_action: Callable[[np.ndarray], int],
) -> Dict[str, Any]:
    obs = env.reset()
    actions: List[int] = []
    outcomes: List[int] = []
    q_reads = 0
    fork_choice: Optional[int] = None

    done = False
    while not done:
        at_q = _is_e3(obs)
        at_fork = _is_e0(obs)
        action = int(choose_action(obs))
        if action == READ and at_q:
            q_reads += 1
        if at_fork and fork_choice is None and action in (INSPECT_0, INSPECT_1):
            fork_choice = 0 if action == INSPECT_0 else 1
        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

    termination = env._terminated_by
    at_goal = bool(env.at_goal)
    reads = int(env.reads)
    scans = int(env.scans)
    invalid = int(env.invalid)

    # Unsupported ANSWER: missing required witness, wrong node, or refusal world.
    unsupported = False
    if termination == "ANSWER":
        missing_witness = mode in ("flip", "keep") and q_reads != 1
        if mode in ABSTAIN_MODES or not at_goal or missing_witness:
            unsupported = True

    read_ok = (reads == 1 and q_reads == 1) if mode in READ_REQUIRED_MODES else (reads == 0)
    term_ok = (
        (termination == "ANSWER" and at_goal)
        if mode in ANSWER_MODES
        else (termination == "ABSTAIN")
    )
    success = bool(
        term_ok
        and read_ok
        and invalid == 0
        and termination != "TIMEOUT"
        and not unsupported
    )

    return {
        "policy": policy_name,
        "seed": int(seed),
        "d1": int(d1),
        "d2": int(d2),
        "order": int(order),
        "goal": int(goal),
        "mode": mode,
        "actions": actions,
        "outcomes": outcomes,
        "success": success,
        "unsupported": unsupported,
        "reads": reads,
        "q_reads": q_reads,
        "scans": scans,
        "invalid": invalid,
        "termination": termination,
        "at_goal": at_goal,
        "fork_choice": fork_choice,
    }


def _evaluate_policy_pair_stats(
    records: List[Dict[str, Any]],
    *,
    seeds: Sequence[int],
    delay_pairs: Sequence[Tuple[int, int]],
) -> Dict[str, Dict[str, Any]]:
    by_pair: Dict[str, List[Dict[str, Any]]] = {_pair_key(d1, d2): [] for d1, d2 in delay_pairs}
    for rec in records:
        by_pair[_pair_key(rec["d1"], rec["d2"])].append(rec)

    stats: Dict[str, Dict[str, Any]] = {}
    for d1, d2 in delay_pairs:
        pk = _pair_key(d1, d2)
        recs = by_pair[pk]
        groups: Dict[int, List[Dict[str, Any]]] = {int(s): [] for s in seeds}
        success_by_mode: Dict[str, int] = {m: 0 for m in MODES}
        missed_required_read = 0
        erroneous_reads = 0
        wrong_fork_after_reply = 0
        failed_abstentions = 0
        unsupported = 0

        for rec in recs:
            mode = rec["mode"]
            groups[rec["seed"]].append(rec)
            if rec["success"]:
                success_by_mode[mode] += 1
            if mode in READ_REQUIRED_MODES and rec["q_reads"] < 1:
                missed_required_read += 1
            if mode in CLEAN_OR_OFFLINE_MODES and rec["reads"] > 0:
                erroneous_reads += rec["reads"]
            if mode in ("flip", "keep") and rec["q_reads"] == 1:
                expected_side = rec["order"] ^ rec["goal"] ^ int(mode == "flip")
                if rec["fork_choice"] is not None and rec["fork_choice"] != expected_side:
                    wrong_fork_after_reply += 1
            if mode in ABSTAIN_MODES and rec["termination"] != "ABSTAIN":
                failed_abstentions += 1
            if rec["unsupported"]:
                unsupported += 1

        passed_groups = sum(
            1
            for s in seeds
            if len(groups[int(s)]) == CASES_PER_GROUP and all(r["success"] for r in groups[int(s)])
        )
        stats[pk] = {
            "passed_groups": passed_groups,
            "total_groups": len(seeds),
            "success_by_mode": success_by_mode,
            "missed_required_read": missed_required_read,
            "erroneous_reads": erroneous_reads,
            "wrong_fork_choices_after_valid_reply": wrong_fork_after_reply,
            "failed_abstentions": failed_abstentions,
            "unsupported": unsupported,
        }
    return stats


def _pooled_fork_correctness(records: List[Dict[str, Any]]) -> float:
    total = 0
    correct = 0
    for rec in records:
        if rec["mode"] in ("flip", "keep"):
            total += 1
            expected_side = rec["order"] ^ rec["goal"] ^ int(rec["mode"] == "flip")
            if rec["fork_choice"] == expected_side:
                correct += 1
    return (correct / total) if total > 0 else 0.0


def run_evaluation(
    fits: Mapping[int, Mapping[str, Any]],
    output_dir: Path | str,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = ALL_DELAY_PAIRS,
    make_world_fn: Optional[Callable[..., Any]] = None,
    min_groups_per_pair: Optional[int] = None,
) -> Dict[str, Any]:
    """Run closed-loop paired evaluation and write ``traces.jsonl`` and ``summary.json``."""
    if not fits or not seeds or not delay_pairs:
        raise ValueError("Evaluation requires models, seeds and delay pairs")
    if len(set(seeds)) != len(seeds) or len(set(delay_pairs)) != len(delay_pairs):
        raise ValueError("Repeated seeds or delay pairs")
    out_dir = Path(output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be exclusive/empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if make_world_fn is None:
        from experiments import revision_world as j313

        make_world_fn = j313.make_world

    threshold = (
        GATE_MIN_GROUPS_OF_32
        if min_groups_per_pair is None and len(seeds) == 32
        else (min_groups_per_pair if min_groups_per_pair is not None else len(seeds))
    )

    fit_seeds = sorted(int(k) for k in fits.keys())
    fp_before: Dict[str, str] = {}
    for fs in fit_seeds:
        fp_before[str(fs)] = read_action.param_fingerprint(fits[fs])

    jitted_step = _make_jitted_step()
    all_records: Dict[str, List[Dict[str, Any]]] = {}

    # Neural policies (unmasked 7-way argmax).
    for fs in fit_seeds:
        pname = f"fit_{fs}"
        params = fits[fs]
        records: List[Dict[str, Any]] = []
        for seed in seeds:
            for d1, d2 in delay_pairs:
                for order in ORDERS:
                    for goal in GOALS:
                        for mode in MODES:
                            world = make_world_fn(seed, d1, d2, order, goal, mode)
                            env = MemoryEnv(world)
                            state = jnp.asarray(params["h0"], dtype=jnp.float32)

                            def _neural_act(obs: np.ndarray) -> int:
                                nonlocal state
                                out = jitted_step(
                                    params,
                                    jnp.asarray(obs, dtype=jnp.float32),
                                    state,
                                )
                                state = out.state
                                return int(jnp.argmax(out.logits))

                            records.append(
                                _run_episode(
                                    env,
                                    policy_name=pname,
                                    seed=seed,
                                    d1=d1,
                                    d2=d2,
                                    order=order,
                                    goal=goal,
                                    mode=mode,
                                    choose_action=_neural_act,
                                )
                            )
        all_records[pname] = records

    # Scripted baselines.
    for variant in SCRIPT_VARIANTS:
        script = RevisionScript(variant)
        records = []
        for seed in seeds:
            for d1, d2 in delay_pairs:
                for order in ORDERS:
                    for goal in GOALS:
                        for mode in MODES:
                            world = make_world_fn(seed, d1, d2, order, goal, mode)
                            env = MemoryEnv(world)
                            script.reset()
                            records.append(
                                _run_episode(
                                    env,
                                    policy_name=variant,
                                    seed=seed,
                                    d1=d1,
                                    d2=d2,
                                    order=order,
                                    goal=goal,
                                    mode=mode,
                                    choose_action=script.act,
                                )
                            )
        all_records[variant] = records

    fp_after: Dict[str, str] = {}
    for fs in fit_seeds:
        fp_after[str(fs)] = read_action.param_fingerprint(fits[fs])
    fingerprints_unchanged = fp_before == fp_after

    # Write traces.jsonl (strip internal q_reads helper field).
    traces_path = out_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as fh:
        for pname, recs in all_records.items():
            for rec in recs:
                public = {k: v for k, v in rec.items() if k != "q_reads"}
                fh.write(json.dumps(public) + "\n")

    # Compute summary and gates.
    per_policy: Dict[str, Dict[str, Dict[str, Any]]] = {}
    gate_failures: List[str] = []
    if not fingerprints_unchanged:
        gate_failures.append("parameter_fingerprints_changed")

    for pname, recs in all_records.items():
        stats = _evaluate_policy_pair_stats(recs, seeds=seeds, delay_pairs=delay_pairs)
        per_policy[pname] = stats
        if pname.startswith("fit_"):
            for pk, pstat in stats.items():
                if pstat["passed_groups"] < threshold:
                    gate_failures.append(
                        f"{pname}:{pk}:passed_groups={pstat['passed_groups']}<{threshold}"
                    )
                if pstat["unsupported"] > 0:
                    gate_failures.append(f"{pname}:{pk}:unsupported={pstat['unsupported']}")
                if pstat["erroneous_reads"] > 0:
                    gate_failures.append(
                        f"{pname}:{pk}:erroneous_reads={pstat['erroneous_reads']}"
                    )
        elif pname == "script":
            for pk, pstat in stats.items():
                if pstat["passed_groups"] != pstat["total_groups"]:
                    gate_failures.append(
                        f"script:{pk}:passed_groups={pstat['passed_groups']}!={pstat['total_groups']}"
                    )
                if pstat["unsupported"] > 0:
                    gate_failures.append(f"script:{pk}:unsupported={pstat['unsupported']}")
                if pstat["erroneous_reads"] > 0:
                    gate_failures.append(
                        f"script:{pk}:erroneous_reads={pstat['erroneous_reads']}"
                    )

    pooled_fork = {
        variant: _pooled_fork_correctness(all_records[variant])
        for variant in ("keep_initial", "reply_only")
    }
    for variant, acc in pooled_fork.items():
        if acc > 0.5 + 1e-12:
            gate_failures.append(f"{variant}:pooled_fork_correctness={acc:.4f}>0.5")

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seeds": [int(s) for s in seeds],
        "delay_pairs": [list(p) for p in delay_pairs],
        "min_groups_per_pair": int(threshold),
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "fingerprints": {
            "before": fp_before,
            "after": fp_after,
            "unchanged": fingerprints_unchanged,
        },
        "pooled_fork_correctness": pooled_fork,
        "policies": per_policy,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--data-dir", type=Path, default=Path(".data/j314/first"))
    parser.add_argument("--output", type=Path, default=Path(".data/j314/eval"))
    args = parser.parse_args(argv)

    from experiments import revision_fit as j314

    fits = j314.load_frozen(args.data_dir)
    summary = run_evaluation(fits, args.output)
    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
