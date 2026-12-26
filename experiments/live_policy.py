"""J340-live-policy: Closed-loop frozen rollout for live two-update revision.

Evaluates J334 plastic fits (2501..2503), J327 authored revision controller,
and three observation-only scripts (``reference``, ``ignore``, ``always``) on
the J339 live-update contract (``experiments.live_updates``).

CLI:
    python -m experiments.live_policy .data/j334/first .data/j339/first
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import authored_revision, protect_operation, revision_fit
from experiments.branch_env import ABSTAIN, ANSWER
from jepa_play import read_action

EXPERIMENT_ID: str = "J340-live-policy"
READ: int = read_action.READ
SEEDS: Tuple[int, ...] = tuple(range(339100, 339132))
D1_VALUES: Tuple[int, ...] = (1, 2)
GOALS: Tuple[int, ...] = (0, 1)
ORDERS: Tuple[int, ...] = (0, 1)
KEY_ORDERS: Tuple[int, ...] = (0, 1)
FIRST_MODES: Tuple[str, ...] = ("keep", "flip")
SECOND_MODES: Tuple[str, ...] = ("keep", "flip", "clean", "absent")
SCRIPT_VARIANTS: Tuple[str, ...] = ("reference", "ignore", "always")
PLASTIC_FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
GATE_MIN_GROUPS_OF_128: int = 116
TOTAL_GROUPS: int = len(SEEDS) * len(D1_VALUES) * len(GOALS)  # 128
CASES_PER_GROUP: int = (
    len(ORDERS) * len(KEY_ORDERS) * len(FIRST_MODES) * len(SECOND_MODES)
)  # 32
BUDGET: int = 16

CaseSpec = Tuple[int, int, int, int, int, str, str]
GroupKey = Tuple[int, int, int]
TRACE_KEYS: Tuple[str, ...] = (
    "policy",
    "seed",
    "d1",
    "goal",
    "order",
    "key_order",
    "first",
    "second",
    "actions",
    "scans",
    "at_goal",
)


def _import_live_updates() -> Any:
    from experiments import live_updates

    return live_updates


def build_cases(
    *,
    seeds: Sequence[int] = SEEDS,
    d1_values: Sequence[int] = D1_VALUES,
    goals: Sequence[int] = GOALS,
    orders: Sequence[int] = ORDERS,
    key_orders: Sequence[int] = KEY_ORDERS,
    first_modes: Sequence[str] = FIRST_MODES,
    second_modes: Sequence[str] = SECOND_MODES,
) -> List[CaseSpec]:
    """Return ordered list of ``(seed, d1, goal, order, key_order, first, second)``."""
    cases: List[CaseSpec] = []
    for seed in seeds:
        for d1 in d1_values:
            for goal in goals:
                for order in orders:
                    for key_order in key_orders:
                        for first in first_modes:
                            for second in second_modes:
                                cases.append(
                                    (
                                        int(seed),
                                        int(d1),
                                        int(goal),
                                        int(order),
                                        int(key_order),
                                        str(first),
                                        str(second),
                                    )
                                )
    return cases


def _make_batched_step() -> Callable[
    [Mapping[str, jax.Array], jax.Array, jax.Array], Any
]:
    @jax.jit
    def _batched_step(
        params: Mapping[str, jax.Array],
        obs_batch: jax.Array,
        state_batch: jax.Array,
    ):
        return jax.vmap(lambda o, s: read_action.step(params, o, s))(
            obs_batch, state_batch
        )

    return _batched_step


def _build_trace(
    policy_name: str,
    case: CaseSpec,
    actions: List[int],
    scans: int,
    at_goal: bool,
) -> Dict[str, Any]:
    seed, d1, goal, order, key_order, first, second = case
    return {
        "policy": str(policy_name),
        "seed": int(seed),
        "d1": int(d1),
        "goal": int(goal),
        "order": int(order),
        "key_order": int(key_order),
        "first": str(first),
        "second": str(second),
        "actions": [int(a) for a in actions],
        "scans": int(scans),
        "at_goal": bool(at_goal),
    }


def _rollout_neural_policy(
    policy_name: str,
    params: Mapping[str, jax.Array],
    cases: Sequence[CaseSpec],
    make_env_fn: Callable[..., Any],
    batched_step: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    *,
    budget: int = BUDGET,
) -> List[Dict[str, Any]]:
    """Run a batched closed-loop recurrent rollout for one frozen policy."""
    n = len(cases)
    if n == 0:
        return []

    envs = [make_env_fn(*case) for case in cases]
    obs_list = [np.asarray(env.reset(), dtype=np.float32) for env in envs]
    obs_arr = np.stack(obs_list, axis=0)
    h0 = np.asarray(params["h0"], dtype=np.float32)
    state_arr = np.broadcast_to(h0[None, :], (n, h0.shape[0])).copy()

    actions_all: List[List[int]] = [[] for _ in range(n)]
    done_all = [False] * n

    for _ in range(budget):
        if all(done_all):
            break
        out = batched_step(
            params,
            jnp.asarray(obs_arr, dtype=jnp.float32),
            jnp.asarray(state_arr, dtype=jnp.float32),
        )
        logits_np = np.asarray(out.logits)
        next_state_np = np.asarray(out.state)

        for i in range(n):
            if done_all[i]:
                continue
            action = int(np.argmax(logits_np[i]))
            next_obs, _outcome, done = envs[i].step(action)
            actions_all[i].append(action)
            obs_arr[i] = np.asarray(next_obs, dtype=np.float32)
            state_arr[i] = next_state_np[i]
            done_all[i] = bool(done)

    return [
        _build_trace(
            policy_name,
            cases[i],
            actions_all[i],
            int(envs[i].scans),
            bool(envs[i].at_goal),
        )
        for i in range(n)
    ]


def _rollout_script_policy(
    variant: str,
    cases: Sequence[CaseSpec],
    make_env_fn: Callable[..., Any],
    script_cls: Callable[[str], Any],
    *,
    budget: int = BUDGET,
) -> List[Dict[str, Any]]:
    """Run closed-loop rollout for a public-observation script with fresh state."""
    records: List[Dict[str, Any]] = []
    for case in cases:
        env = make_env_fn(*case)
        script = script_cls(variant)
        obs = env.reset()
        actions: List[int] = []
        done = False
        for _ in range(budget):
            if done:
                break
            action = int(script.act(obs))
            obs, _outcome, done = env.step(action)
            actions.append(action)
        records.append(
            _build_trace(
                variant,
                case,
                actions,
                int(env.scans),
                bool(env.at_goal),
            )
        )
    return records


def _summarize_policy(
    records: Sequence[Dict[str, Any]],
    demo_map: Mapping[CaseSpec, Tuple[int, ...]],
    *,
    second_modes: Sequence[str] = SECOND_MODES,
    key_orders: Sequence[int] = KEY_ORDERS,
    cases_per_group: int = CASES_PER_GROUP,
) -> Dict[str, Any]:
    groups: Dict[GroupKey, List[bool]] = {}
    exact_cases = 0
    unsupported = 0
    abs_read_errors = 0
    abstentions = 0
    scans_total = 0
    scans_by_second: Dict[str, int] = {m: 0 for m in second_modes}
    by_mode = {mode: dict(exact=0, unsupported=0, read_errors=0, abstentions=0)
               for mode in second_modes}

    prefix_buckets: List[str] = [
        f"k{k}_{m}" for k in key_orders for m in second_modes
    ]
    q1_counts: Dict[str, List[int]] = {b: [0, 0] for b in prefix_buckets}
    q2_counts: Dict[str, List[int]] = {b: [0, 0] for b in prefix_buckets}

    for rec in records:
        case: CaseSpec = (
            rec["seed"],
            rec["d1"],
            rec["goal"],
            rec["order"],
            rec["key_order"],
            rec["first"],
            rec["second"],
        )
        demo = demo_map[case]
        actions = tuple(rec["actions"])
        is_exact = actions == demo
        counts = by_mode[rec["second"]]
        counts["exact"] += int(is_exact)
        counts["unsupported"] += int(ANSWER in actions and not is_exact)
        counts["read_errors"] += abs(actions.count(READ) - demo.count(READ))
        counts["abstentions"] += int(actions[-1] == ABSTAIN)
        if is_exact:
            exact_cases += 1
        gkey: GroupKey = (rec["seed"], rec["d1"], rec["goal"])
        groups.setdefault(gkey, []).append(is_exact)

        if ANSWER in actions and not is_exact:
            unsupported += 1
        abs_read_errors += abs(actions.count(READ) - demo.count(READ))
        if actions and actions[-1] == ABSTAIN:
            abstentions += 1
        scans_total += int(rec["scans"])
        scans_by_second[rec["second"]] = scans_by_second.get(rec["second"], 0) + int(
            rec["scans"]
        )

        # Natural prefix READ rates at Q1 and Q2.
        bucket = f"k{rec['key_order']}_{rec['second']}"
        if READ in demo:
            q1_idx = demo.index(READ)
            if len(actions) > q1_idx and actions[:q1_idx] == demo[:q1_idx]:
                q1_counts[bucket][1] += 1
                if actions[q1_idx] == READ:
                    q1_counts[bucket][0] += 1
            q2_idx = q1_idx + 2
            if len(actions) > q2_idx and actions[:q2_idx] == demo[:q2_idx]:
                q2_counts[bucket][1] += 1
                if actions[q2_idx] == READ:
                    q2_counts[bucket][0] += 1

    exact_groups = sum(
        1
        for flags in groups.values()
        if len(flags) == cases_per_group and all(flags)
    )

    def _format_rates(counts: Dict[str, List[int]]) -> Dict[str, Dict[str, Any]]:
        return {
            b: {
                "reads": num,
                "reached": den,
                "rate": (num / den) if den > 0 else None,
            }
            for b, (num, den) in counts.items()
        }

    return {
        "exact_groups": exact_groups,
        "total_groups": len(groups),
        "exact_cases": exact_cases,
        "total_cases": len(records),
        "unsupported": unsupported,
        "abs_read_errors": abs_read_errors,
        "abstentions": abstentions,
        "scans_total": scans_total,
        "scans_by_second": scans_by_second,
        "by_second": by_mode,
        "q1_read_rates": _format_rates(q1_counts),
        "q2_read_rates": _format_rates(q2_counts),
    }


def load_plastic_fits(j334_dir: Path) -> Dict[int, Dict[str, jax.Array]]:
    """Load and verify frozen J334 plastic checkpoints."""
    j334_dir = Path(j334_dir)
    fits = revision_fit.load_frozen(
        j334_dir / "plastic",
        **protect_operation.config("plastic"),
    )
    if tuple(sorted(fits.keys())) != PLASTIC_FIT_SEEDS:
        raise ValueError(
            f"Plastic fit seeds mismatch: expected {PLASTIC_FIT_SEEDS}, "
            f"got {tuple(sorted(fits.keys()))}"
        )
    return fits


def run_evaluation(
    plastic_fits: Mapping[int, Mapping[str, jax.Array]],
    output_dir: Path | str,
    *,
    authored_params: Optional[Mapping[str, jax.Array]] = None,
    live_updates_module: Any = None,
    seeds: Sequence[int] = SEEDS,
    d1_values: Sequence[int] = D1_VALUES,
    goals: Sequence[int] = GOALS,
    orders: Sequence[int] = ORDERS,
    key_orders: Sequence[int] = KEY_ORDERS,
    first_modes: Sequence[str] = FIRST_MODES,
    second_modes: Sequence[str] = SECOND_MODES,
    min_exact_groups: Optional[int] = None,
    budget: int = BUDGET,
) -> Dict[str, Any]:
    """Run J340 frozen rollout and write ``traces.jsonl`` and ``summary.json``."""
    out_dir = Path(output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new/empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    lu = _import_live_updates() if live_updates_module is None else live_updates_module
    cases = build_cases(
        seeds=seeds,
        d1_values=d1_values,
        goals=goals,
        orders=orders,
        key_orders=key_orders,
        first_modes=first_modes,
        second_modes=second_modes,
    )
    demo_map: Dict[CaseSpec, Tuple[int, ...]] = {
        case: tuple(int(a) for a in lu.demo_actions(case[1], case[2], case[3], case[5], case[6]))
        for case in cases
    }

    total_groups = len(seeds) * len(d1_values) * len(goals)
    cases_per_group = len(orders) * len(key_orders) * len(first_modes) * len(second_modes)
    threshold = (
        GATE_MIN_GROUPS_OF_128
        if min_exact_groups is None and total_groups == TOTAL_GROUPS
        else (min_exact_groups if min_exact_groups is not None else total_groups)
    )

    neural_policies: List[Tuple[str, Mapping[str, jax.Array]]] = [
        (str(int(s)), plastic_fits[int(s)]) for s in sorted(int(k) for k in plastic_fits.keys())
    ]
    auth_p = authored_revision.build_params() if authored_params is None else authored_params
    neural_policies.append(("authored", auth_p))

    fp_before = {name: read_action.param_fingerprint(p) for name, p in neural_policies}

    batched_step = _make_batched_step()
    all_records: Dict[str, List[Dict[str, Any]]] = {}

    for pname, params in neural_policies:
        all_records[pname] = _rollout_neural_policy(
            pname, params, cases, lu.make_env, batched_step, budget=budget
        )

    for variant in SCRIPT_VARIANTS:
        all_records[variant] = _rollout_script_policy(
            variant, cases, lu.make_env, lu.Script, budget=budget
        )

    fp_after = {name: read_action.param_fingerprint(p) for name, p in neural_policies}
    fingerprints_unchanged = fp_before == fp_after

    traces_path = out_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as fh:
        for pname in [n for n, _ in neural_policies] + list(SCRIPT_VARIANTS):
            for rec in all_records[pname]:
                fh.write(json.dumps(rec) + "\n")

    per_policy: Dict[str, Dict[str, Any]] = {}
    for pname, recs in all_records.items():
        per_policy[pname] = _summarize_policy(
            recs,
            demo_map,
            second_modes=second_modes,
            key_orders=key_orders,
            cases_per_group=cases_per_group,
        )

    gate_failures: List[str] = []
    if not fingerprints_unchanged:
        gate_failures.append("parameter_fingerprints_changed")

    for s in sorted(int(k) for k in plastic_fits.keys()):
        pname = str(s)
        stats = per_policy[pname]
        if stats["exact_groups"] < threshold:
            gate_failures.append(
                f"{pname}:exact_groups={stats['exact_groups']}<{threshold}"
            )
        if stats["unsupported"] > 0:
            gate_failures.append(f"{pname}:unsupported={stats['unsupported']}")
        if stats["abs_read_errors"] > 0:
            gate_failures.append(
                f"{pname}:abs_read_errors={stats['abs_read_errors']}"
            )

    ref_stats = per_policy["reference"]
    if ref_stats["exact_groups"] != ref_stats["total_groups"]:
        gate_failures.append(
            f"reference:exact_groups={ref_stats['exact_groups']}!={ref_stats['total_groups']}"
        )
    for variant in ("ignore", "always"):
        v_stats = per_policy[variant]
        if v_stats["exact_groups"] != 0:
            gate_failures.append(
                f"{variant}:exact_groups={v_stats['exact_groups']}!=0"
            )

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seeds": [int(s) for s in seeds],
        "d1_values": [int(d) for d in d1_values],
        "goals": [int(g) for g in goals],
        "budget": int(budget),
        "total_groups": int(total_groups),
        "cases_per_group": int(cases_per_group),
        "min_exact_groups": int(threshold),
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "fingerprints": {
            "before": fp_before,
            "after": fp_after,
            "unchanged": fingerprints_unchanged,
        },
        "policies": per_policy,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("j334_dir", type=Path, help="J334 root directory containing plastic/")
    parser.add_argument("output_dir", type=Path, help="New output directory for traces/summary")
    args = parser.parse_args(argv)

    with jax.default_matmul_precision("highest"):
        plastic_fits = load_plastic_fits(args.j334_dir)
        summary = run_evaluation(plastic_fits, args.output_dir)
    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
