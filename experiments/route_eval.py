"""J281-route-eval: Independent Gate B evaluator for J280 joint route models.

Evaluates frozen J280 controllers on fresh J279 preview quartets (tagged via
``experiments.joint_route.tagged``) and fresh J276 interior-stop graph groups.
Does NOT import ``experiments.joint_route`` at module load time; callers may
inject ``tagged``, ``TaggedPolicy``, and ``load_frozen`` for DEV/unit testing.

CLI:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        .venv/bin/python -m experiments.route_eval \\
        --data-dir .data/j280/first \\
        --output-dir .data/j281/eval
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import blind_control as j263
from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import interior_stop as j276
from experiments import preview_worlds as j279
from jepa_play import recurrent as j272

FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
PREVIEW_DELAYS: Tuple[int, ...] = (1, 2, 3)
PREVIEW_SEED_OFFSET: int = 300
LEGACY_SEED_OFFSET: int = 400
DEFAULT_N_QUARTETS: int = 32
DEFAULT_N_LEGACY_GROUPS: int = 32

GATE_ALL_FOUR_RATE: float = 0.90
GATE_LEGACY_ALL_EIGHT_RATE: float = 0.90
GATE_MIN_DROP_PP: float = 0.20

_step = jax.jit(j272.step)


def tagged_budget(delay: int) -> int:
    """Exact optimal operation budget for a J280-tagged preview world (delay + 5)."""
    return j279.budget_for_delay(delay) + 1


def optimal_tagged_actions(delay: int, winning_side: int) -> Tuple[int, ...]:
    """Optimal action sequence for a tagged preview world (diagnostic only).

    From root -1: ``delay + 3`` ``INSPECT_0`` steps to reach fork (node ``2 + delay``),
    then branch action (``INSPECT_0`` or ``INSPECT_1``), then ``ANSWER``.
    """
    branch = j257.INSPECT_0 if winning_side == 0 else j257.INSPECT_1
    return (j257.INSPECT_0,) * (delay + 3) + (branch, j257.ANSWER)


def first_divergence(
    actual: Sequence[int],
    optimal: Sequence[int],
) -> Optional[int]:
    """Return index of first differing action vs optimal sequence, or None if equal."""
    n = min(len(actual), len(optimal))
    for i in range(n):
        if actual[i] != optimal[i]:
            return i
    if len(actual) != len(optimal):
        return n
    return None


def _is_fork_vec(vec: np.ndarray, atol: float = 1e-6) -> bool:
    return bool(np.allclose(vec, j279.FORK_VEC, atol=atol, rtol=0.0))


def fork_node_id_for_delay(delay: int) -> int:
    """Node ID of the shared e0 fork in a J279/J280 preview world."""
    return 2 + delay


def _record_fork_decision(
    cursor: int,
    action: int,
    fork_id: int,
) -> Optional[int]:
    """Return actual branch choice (0/1) if cursor is at fork and action inspects."""
    if cursor != fork_id:
        return None
    if action == j257.INSPECT_0:
        return 0
    if action == j257.INSPECT_1:
        return 1
    return None


@dataclass
class PreviewEpisodeOutcome:
    """Replayable telemetry for one tagged preview episode."""

    world_id: str
    group_id: str
    delay: int
    order: str
    goal_label: str
    correct_side: int
    policy_id: str
    actions: Tuple[int, ...]
    outcomes: Tuple[int, ...]
    ops_used: int
    correct: bool
    fork_reached: bool
    fork_choice: Optional[int]
    fork_correct: bool
    first_divergence: Optional[int]
    margins: Optional[Tuple[float, ...]]
    mean_margin: Optional[float]
    obs_seq_hash: str
    state_seq_hash: Optional[str]
    terminated_by: str
    presentation_order: Tuple[str, ...]
    fork_obs_hash: Optional[str] = None


def run_preview_neural_episode(
    world: j257.BranchWorld,
    params: Mapping[str, jax.Array],
    *,
    group_id: str,
    delay: int,
    order: str,
    goal_label: str,
    policy_id: str,
    presentation_order: Tuple[str, ...],
    reset_at_fork: bool = False,
) -> PreviewEpisodeOutcome:
    """Run one tagged preview episode with a frozen J272 policy."""
    max_ops = tagged_budget(delay)
    fork_id = fork_node_id_for_delay(delay)
    env = j257.BranchEnv(world, max_ops=max_ops)
    obs = env.reset()
    state = params["h0"]

    actions: List[int] = []
    fork_obs_hash = None
    outcomes: List[int] = []
    obs_vecs: List[np.ndarray] = []
    state_seq: List[np.ndarray] = [np.asarray(state, dtype=np.float32)]
    margins: List[float] = []

    fork_reached = False
    fork_choice: Optional[int] = None

    done = False
    while not done:
        if reset_at_fork and _is_fork_vec(obs.current_vec):
            state = params["h0"]

        obs_vec = j260.pack(obs)
        obs_vecs.append(obs_vec)

        out = _step(params, jnp.asarray(obs_vec, dtype=jnp.float32), state)
        action = int(jnp.argmax(out.logits))
        margin = float(out.margin)
        state = out.state

        cursor_before = env._cursor
        if cursor_before == fork_id and not fork_reached:
            fork_obs_hash = j263._hash_obs_seq([obs_vec])
            fork_reached = True
            fork_choice = _record_fork_decision(cursor_before, action, fork_id)

        state_seq.append(np.asarray(state, dtype=np.float32))
        margins.append(margin)

        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

    correct, _premature = env.score()
    opt = optimal_tagged_actions(delay, world.winning_side)
    div = first_divergence(actions, opt)

    return PreviewEpisodeOutcome(
        world_id=world.world_id,
        group_id=group_id,
        delay=delay,
        order=order,
        goal_label=goal_label,
        correct_side=int(world.winning_side),
        policy_id=policy_id,
        actions=tuple(actions),
        outcomes=tuple(outcomes),
        ops_used=int(env._ops_used),
        correct=bool(correct),
        fork_reached=fork_reached,
        fork_choice=fork_choice,
        fork_correct=bool(fork_reached and fork_choice == world.winning_side),
        first_divergence=div,
        margins=tuple(margins),
        mean_margin=float(np.mean(margins)) if margins else None,
        obs_seq_hash=j263._hash_obs_seq(obs_vecs),
        fork_obs_hash=fork_obs_hash,
        state_seq_hash=j263._hash_state_seq(state_seq),
        terminated_by=str(env._terminated_by),
        presentation_order=presentation_order,
    )


def run_preview_script_episode(
    world: j257.BranchWorld,
    policy: Any,
    *,
    group_id: str,
    delay: int,
    order: str,
    goal_label: str,
    policy_id: str,
    presentation_order: Tuple[str, ...],
) -> PreviewEpisodeOutcome:
    """Run one tagged preview episode with a BranchEnv policy (script/fixed)."""
    max_ops = tagged_budget(delay)
    fork_id = fork_node_id_for_delay(delay)
    env = j257.BranchEnv(world, max_ops=max_ops)
    obs = env.reset()
    state = policy.init_state()

    actions: List[int] = []
    outcomes: List[int] = []
    obs_vecs: List[np.ndarray] = []

    fork_reached = False
    fork_choice: Optional[int] = None

    done = False
    while not done:
        obs_vecs.append(j260.pack(obs))
        action, state = policy.step(obs, state)
        action = int(action)

        cursor_before = env._cursor
        if cursor_before == fork_id and not fork_reached:
            fork_reached = True
            fork_choice = _record_fork_decision(cursor_before, action, fork_id)

        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

    correct, _premature = env.score()
    opt = optimal_tagged_actions(delay, world.winning_side)
    div = first_divergence(actions, opt)

    return PreviewEpisodeOutcome(
        world_id=world.world_id,
        group_id=group_id,
        delay=delay,
        order=order,
        goal_label=goal_label,
        correct_side=int(world.winning_side),
        policy_id=policy_id,
        actions=tuple(actions),
        outcomes=tuple(outcomes),
        ops_used=int(env._ops_used),
        correct=bool(correct),
        fork_reached=fork_reached,
        fork_choice=fork_choice,
        fork_correct=bool(fork_reached and fork_choice == world.winning_side),
        first_divergence=div,
        margins=None,
        mean_margin=None,
        obs_seq_hash=j263._hash_obs_seq(obs_vecs),
        state_seq_hash=None,
        terminated_by=str(env._terminated_by),
        presentation_order=presentation_order,
    )


def evaluate_preview_quartets(
    *,
    policy_id: str,
    quartets: Sequence[j279.PreviewQuartet],
    tagged_fn: Callable[[j257.BranchWorld], j257.BranchWorld],
    params: Optional[Mapping[str, jax.Array]] = None,
    script_policy: Any = None,
    reset_at_fork: bool = False,
    trace_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate one policy across a list of PreviewQuartets, preserving presentation order."""
    if (params is None) == (script_policy is None):
        raise ValueError("Provide exactly one of params or script_policy.")

    all_eps: List[PreviewEpisodeOutcome] = []
    quartet_ok = 0
    order_pair_ok = 0
    order_pair_total = 0

    for q in quartets:
        pres_labels = tuple(f"{o}_{g}" for o, g in q.presentation_order)
        by_key: Dict[Tuple[str, str], PreviewEpisodeOutcome] = {}
        for order, goal_label in q.presentation_order:
            world = tagged_fn(q.worlds[(order, goal_label)])
            if params is not None:
                rec = run_preview_neural_episode(
                    world,
                    params,
                    group_id=q.group_id,
                    delay=q.delay,
                    order=order,
                    goal_label=goal_label,
                    policy_id=policy_id,
                    presentation_order=pres_labels,
                    reset_at_fork=reset_at_fork,
                )
            else:
                rec = run_preview_script_episode(
                    world,
                    script_policy,
                    group_id=q.group_id,
                    delay=q.delay,
                    order=order,
                    goal_label=goal_label,
                    policy_id=policy_id,
                    presentation_order=pres_labels,
                )
            by_key[(order, goal_label)] = rec
            all_eps.append(rec)

        if all(r.correct for r in by_key.values()):
            quartet_ok += 1

        for goal_label in ("A", "B"):
            order_pair_total += 1
            if by_key[("AB", goal_label)].correct and by_key[("BA", goal_label)].correct:
                order_pair_ok += 1

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(trace_path, "wt", encoding="utf-8") as fh:
            for rec in all_eps:
                fh.write(json.dumps(asdict(rec)) + "\n")

    n_q = len(quartets)
    n_e = len(all_eps)
    margins = [e.mean_margin for e in all_eps if e.mean_margin is not None]
    return {
        "policy_id": policy_id,
        "reset_at_fork": bool(reset_at_fork),
        "n_quartets": n_q,
        "n_episodes": n_e,
        "all_four_rate": quartet_ok / n_q if n_q else 0.0,
        "order_pair_rate": order_pair_ok / order_pair_total if order_pair_total else 0.0,
        "episode_accuracy": sum(e.correct for e in all_eps) / n_e if n_e else 0.0,
        "fork_reached_rate": sum(e.fork_reached for e in all_eps) / n_e if n_e else 0.0,
        "fork_accuracy": sum(e.fork_correct for e in all_eps) / n_e if n_e else 0.0,
        "fork_choice_0_count": sum(1 for e in all_eps if e.fork_choice == 0),
        "fork_choice_1_count": sum(1 for e in all_eps if e.fork_choice == 1),
        "fork_missing_count": sum(1 for e in all_eps if not e.fork_reached or e.fork_choice is None),
        "mean_ops": float(np.mean([e.ops_used for e in all_eps])) if n_e else 0.0,
        "mean_margin": float(np.mean(margins)) if margins else None,
        "first_divergence_count": sum(1 for e in all_eps if e.first_divergence is not None),
    }


def evaluate_seed_gates(
    *,
    by_delay: Mapping[str, Mapping[str, Mapping[str, Any]]],
    legacy_script: Mapping[str, Any],
    legacy_aligned: Mapping[str, Any],
) -> Dict[str, Any]:
    """Evaluate J280/J281 gates for a single fit seed block."""
    script_ok = legacy_script["all_eight_rate"] == 1.0
    delay_controls: Dict[str, Dict[str, bool]] = {}
    delay_model: Dict[str, Dict[str, Any]] = {}

    for d_key, pols in by_delay.items():
        sc = pols["script"]
        f0 = pols["fixed_0"]
        f1 = pols["fixed_1"]
        al = pols["aligned"]
        rs = pols["aligned_reset"]

        c_script = sc["all_four_rate"] == 1.0
        c_f0 = f0["episode_accuracy"] == 0.5 and f0["order_pair_rate"] == 0.0
        c_f1 = f1["episode_accuracy"] == 0.5 and f1["order_pair_rate"] == 0.0
        c_rs = rs["order_pair_rate"] == 0.0

        delay_controls[d_key] = {
            "script_ok": c_script,
            "fixed_0_ok": c_f0,
            "fixed_1_ok": c_f1,
            "reset_ok": c_rs,
        }
        script_ok = script_ok and c_script

        drop_reset = al["all_four_rate"] - rs["all_four_rate"]
        drop_f0 = al["all_four_rate"] - f0["all_four_rate"]
        drop_f1 = al["all_four_rate"] - f1["all_four_rate"]

        delay_model[d_key] = {
            "all_four_ok": al["all_four_rate"] >= GATE_ALL_FOUR_RATE,
            "drop_vs_reset": drop_reset,
            "drop_vs_reset_ok": drop_reset >= GATE_MIN_DROP_PP,
            "drop_vs_fixed_0": drop_f0,
            "drop_vs_fixed_0_ok": drop_f0 >= GATE_MIN_DROP_PP,
            "drop_vs_fixed_1": drop_f1,
            "drop_vs_fixed_1_ok": drop_f1 >= GATE_MIN_DROP_PP,
        }

    controls_ok = (
        script_ok
        and all(all(v.values()) for v in delay_controls.values())
    )
    legacy_ok = legacy_aligned["all_eight_rate"] >= GATE_LEGACY_ALL_EIGHT_RATE
    model_ok = legacy_ok and all(
        m["all_four_ok"]
        and m["drop_vs_reset_ok"]
        and m["drop_vs_fixed_0_ok"]
        and m["drop_vs_fixed_1_ok"]
        for m in delay_model.values()
    )

    status = "INCONCLUSIVE" if not controls_ok else ("PASS" if model_ok else "FAIL")
    return {
        "controls_ok": controls_ok,
        "legacy_script_ok": legacy_script["all_eight_rate"] == 1.0,
        "legacy_all_eight_ok": legacy_ok,
        "delay_controls": delay_controls,
        "delay_model": delay_model,
        "status": status,
    }


def score(
    data_dir: Path,
    output_dir: Path,
    *,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    delays: Sequence[int] = PREVIEW_DELAYS,
    n_quartets: int = DEFAULT_N_QUARTETS,
    n_legacy_groups: int = DEFAULT_N_LEGACY_GROUPS,
    load_frozen_fn: Optional[Callable[[Path], Mapping[str, Any]]] = None,
    tagged_fn: Optional[Callable[[j257.BranchWorld], j257.BranchWorld]] = None,
    tagged_policy_cls: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Run full J280/J281 evaluation. Imports ``experiments.joint_route`` lazily."""
    if load_frozen_fn is None or tagged_fn is None or tagged_policy_cls is None:
        from experiments import joint_route as j280

        if load_frozen_fn is None:
            load_frozen_fn = j280.load_frozen
        if tagged_fn is None:
            tagged_fn = j280.tagged
        if tagged_policy_cls is None:
            tagged_policy_cls = j280.TaggedPolicy

    # Load and verify frozen parameters BEFORE constructing any held-out block.
    all_params = load_frozen_fn(Path(data_dir))
    authored_params = all_params["authored"]

    out_dir = Path(output_dir)
    traces_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=False)

    blocks: Dict[str, Any] = {}
    for seed in fit_seeds:
        aligned_key = f"aligned_s{seed}"
        aligned_params = all_params[aligned_key]

        by_delay: Dict[str, Dict[str, Any]] = {}
        for d in delays:
            d_key = f"d{d}"
            quartets = j279.preview_worlds(seed=seed + PREVIEW_SEED_OFFSET, n=n_quartets, delay=d)
            delay_results: Dict[str, Any] = {
                "script": evaluate_preview_quartets(
                    policy_id="script",
                    quartets=quartets,
                    tagged_fn=tagged_fn,
                    script_policy=tagged_policy_cls(fixed_side=None),
                    trace_path=traces_dir / f"s{seed}_{d_key}_script.jsonl.gz",
                ),
                "fixed_0": evaluate_preview_quartets(
                    policy_id="fixed_0",
                    quartets=quartets,
                    tagged_fn=tagged_fn,
                    script_policy=tagged_policy_cls(fixed_side=0),
                    trace_path=traces_dir / f"s{seed}_{d_key}_fixed_0.jsonl.gz",
                ),
                "fixed_1": evaluate_preview_quartets(
                    policy_id="fixed_1",
                    quartets=quartets,
                    tagged_fn=tagged_fn,
                    script_policy=tagged_policy_cls(fixed_side=1),
                    trace_path=traces_dir / f"s{seed}_{d_key}_fixed_1.jsonl.gz",
                ),
                "authored": evaluate_preview_quartets(
                    policy_id="authored",
                    quartets=quartets,
                    tagged_fn=tagged_fn,
                    params=authored_params,
                    trace_path=traces_dir / f"s{seed}_{d_key}_authored.jsonl.gz",
                ),
                "aligned": evaluate_preview_quartets(
                    policy_id="aligned",
                    quartets=quartets,
                    tagged_fn=tagged_fn,
                    params=aligned_params,
                    trace_path=traces_dir / f"s{seed}_{d_key}_aligned.jsonl.gz",
                ),
                "aligned_reset": evaluate_preview_quartets(
                    policy_id="aligned_reset",
                    quartets=quartets,
                    tagged_fn=tagged_fn,
                    params=aligned_params,
                    reset_at_fork=True,
                    trace_path=traces_dir / f"s{seed}_{d_key}_aligned_reset.jsonl.gz",
                ),
            }
            by_delay[d_key] = delay_results

        legacy_groups = j276.build_interior_stop_groups(
            seed=seed + LEGACY_SEED_OFFSET,
            n=n_legacy_groups,
        )
        legacy_script = j276.evaluate_policy_on_groups(
            policy_id="script",
            policy_kind="scripted",
            groups=legacy_groups,
            scripted_name="scripted",
            trace_path=traces_dir / f"s{seed}_legacy_script.jsonl.gz",
        )
        legacy_authored = j276.evaluate_policy_on_groups(
            policy_id="authored",
            policy_kind="neural",
            groups=legacy_groups,
            params=authored_params,
            trace_path=traces_dir / f"s{seed}_legacy_authored.jsonl.gz",
        )
        legacy_aligned = j276.evaluate_policy_on_groups(
            policy_id="aligned",
            policy_kind="neural",
            groups=legacy_groups,
            params=aligned_params,
            trace_path=traces_dir / f"s{seed}_legacy_aligned.jsonl.gz",
        )

        gates = evaluate_seed_gates(
            by_delay=by_delay,
            legacy_script=legacy_script,
            legacy_aligned=legacy_aligned,
        )
        blocks[f"s{seed}"] = {
            "fit_seed": seed,
            "preview_by_delay": by_delay,
            "legacy": {
                "script": legacy_script,
                "authored": legacy_authored,
                "aligned": legacy_aligned,
            },
            "gates": gates,
        }

    report = {
        "schema": "j281_route_eval_v1",
        "fit_seeds": list(fit_seeds),
        "delays": list(delays),
        "n_quartets": n_quartets,
        "n_legacy_groups": n_legacy_groups,
        "blocks": blocks,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J281-route-eval independent J280 evaluator")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = score(args.data_dir, args.output_dir)
    statuses = {k: v["gates"]["status"] for k, v in report["blocks"].items()}
    print(json.dumps({"statuses": statuses}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
