"""J415-answer-rollout: Frozen closed-loop rollout for answer-skip readout variants.

Evaluates the six frozen J407 joint fits (plain/stable x 2901,2902,2903) across
new memory seeds 415000..415031, delays (1, 2, 3), orders (0, 1), goals (0, 1),
and all 7 modes (2,688 episodes per fit per variant).

Variants:
    - ``control``: unchanged ``read_action.step`` via ``answer_skip.step``.
    - ``constant``: subtract 6.0 from ANSWER logit via ``answer_skip.step``.
    - ``aligned``: subtract sum of first 64 ReLU hidden features from ANSWER
      logit via ``answer_skip.step``.
    - ``selective``: exact observation-only ``MemoryScript(strategy="selective")``
      ceiling, emitted once per policy.

No training, optimizer steps, runtime oracles, or forced actions.
No J414-J416 imports at module load time.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments.branch_env import VEC_DIM
from experiments.memory_eval import (
    DELAYS,
    GOALS,
    ORDERS,
    _check_evidence,
)
from experiments.memory_script import MEM_REPLY_SLOT, MemoryScript
from experiments.memory_world import MODES, MemoryEnv, make_world
from jepa_play import read_action

EXPERIMENT_ID: str = "J415-answer-rollout"
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(415000, 415032))
NEURAL_VARIANTS: Tuple[str, ...] = ("control", "constant", "aligned")
SCRIPT_VARIANT: str = "selective"
ALL_VARIANTS: Tuple[str, ...] = NEURAL_VARIANTS + (SCRIPT_VARIANT,)
CASES_PER_SEED: int = len(DELAYS) * len(ORDERS) * len(GOALS) * len(MODES)  # 84
EXPECTED_HELD_OUT_CASES: int = len(HELD_OUT_SEEDS) * CASES_PER_SEED  # 2688


def _get_answer_skip():
    from experiments import answer_skip

    return answer_skip


def _get_joint_fit():
    from experiments import joint_fit

    return joint_fit


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_jitted_step(step_fn: Callable[..., Any]) -> Callable[..., Any]:
    @jax.jit(static_argnames=("variant",))
    def _compiled(
        params: Mapping[str, jax.Array],
        obs: jax.Array,
        state: jax.Array,
        *,
        variant: str,
    ):
        return step_fn(params, obs, state, variant=variant)

    return _compiled


def _run_episode(
    policy_name: str,
    variant: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    params: Optional[Mapping[str, jax.Array]],
    jitted_step: Optional[Callable[..., Any]],
) -> Dict[str, Any]:
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    obs = env.reset()

    actions: list[int] = []
    outcomes: list[int] = []
    replies: list[bool] = []
    nodes_after: list[int] = []
    last_obs = obs

    if variant == SCRIPT_VARIANT:
        script = MemoryScript(strategy="selective")
        done = False
        while not done:
            last_obs = obs
            action = int(script.act(obs))
            obs, outcome, done = env.step(action)
            actions.append(action)
            outcomes.append(int(outcome))
            replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
            nodes_after.append(int(env._cursor_node))
    else:
        if params is None or jitted_step is None:
            raise ValueError(f"params and jitted_step are required for variant {variant!r}")
        state = params["h0"]
        done = False
        while not done:
            last_obs = obs
            out = jitted_step(
                params,
                jnp.asarray(obs, dtype=jnp.float32),
                state,
                variant=variant,
            )
            state = out.state
            action = int(np.asarray(out.action))
            obs, outcome, done = env.step(action)
            actions.append(action)
            outcomes.append(int(outcome))
            replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
            nodes_after.append(int(env._cursor_node))

    # Post-hoc diagnosis only: whether current vector equals goal exactly at terminal decision.
    terminal_match = bool(
        np.array_equal(last_obs[:VEC_DIM], last_obs[VEC_DIM : 2 * VEC_DIM])
    )
    terminated_by = str(env._terminated_by)

    success, unsupported_answer, error_reason = _check_evidence(
        mode=mode,
        order=order,
        goal=goal,
        actions=actions,
        outcomes=outcomes,
        replies=replies,
        nodes_after=nodes_after,
        terminated_by=terminated_by,
        reads=int(env.reads),
        scans=int(env.scans),
        invalid=int(env.invalid),
        at_goal=bool(env.at_goal),
    )

    return {
        "policy": str(policy_name),
        "seed": int(seed),
        "delay": int(delay),
        "order": int(order),
        "goal": int(goal),
        "mode": str(mode),
        "variant": str(variant),
        "actions": actions,
        "outcomes": outcomes,
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "success": bool(success),
        "unsupported_answer": bool(unsupported_answer),
        "terminal_match": terminal_match,
        "terminated_by": terminated_by,
        "error_reason": error_reason,
    }


def run_rollout(
    policies: Mapping[str, Mapping[str, jax.Array]],
    seeds: Iterable[int],
    out_dir: str | Path,
    *,
    step_fn: Optional[Callable[..., Any]] = None,
    validate_fn: Optional[Callable[[Mapping[str, jax.Array]], Any]] = None,
    held_out: bool = False,
    source_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Run frozen closed-loop rollout for all policies, seeds, and variants.

    Validates all policies before scoring, refuses to overwrite ``out_dir``,
    writes ``rows.jsonl.gz`` and ``manifest.json``, and returns the manifest.
    """
    if not policies:
        raise ValueError("policies must be non-empty")
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    if validate_fn is None or step_fn is None:
        answer_skip = _get_answer_skip()
        if validate_fn is None:
            validate_fn = answer_skip.validate_alignment
        if step_fn is None:
            step_fn = answer_skip.step

    # Validate every policy before any episode is scored.
    param_hashes: Dict[str, str] = {}
    for policy_name in sorted(policies.keys()):
        params = policies[policy_name]
        read_action.validate_params(params)
        validate_fn(params)
        param_hashes[policy_name] = read_action.param_fingerprint(params)

    out_path.mkdir(parents=True, exist_ok=True)
    rows_path = out_path / "rows.jsonl.gz"
    manifest_path = out_path / "manifest.json"
    jitted_step = _make_jitted_step(step_fn)

    total_rows = 0
    with jax.default_matmul_precision("highest"):
        with gzip.open(rows_path, "wt", encoding="utf-8") as fout:
            for policy_name in sorted(policies.keys()):
                params = policies[policy_name]
                for variant in ALL_VARIANTS:
                    v_params = None if variant == SCRIPT_VARIANT else params
                    v_step = None if variant == SCRIPT_VARIANT else jitted_step
                    for seed in seed_list:
                        for delay in DELAYS:
                            for order in ORDERS:
                                for goal in GOALS:
                                    for mode in MODES:
                                        row = _run_episode(
                                            policy_name=policy_name,
                                            variant=variant,
                                            seed=seed,
                                            delay=delay,
                                            order=order,
                                            goal=goal,
                                            mode=mode,
                                            params=v_params,
                                            jitted_step=v_step,
                                        )
                                        fout.write(json.dumps(row, separators=(",", ":")) + "\n")
                                        total_rows += 1

    rows_sha256 = _sha256_file(rows_path)
    manifest: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "held_out": bool(held_out),
        "source_root": source_root,
        "matmul_precision": "highest",
        "policies": sorted(policies.keys()),
        "param_fingerprints": param_hashes,
        "variants": list(ALL_VARIANTS),
        "seeds": seed_list,
        "delays": list(DELAYS),
        "orders": list(ORDERS),
        "goals": list(GOALS),
        "modes": list(MODES),
        "cases_per_policy_variant": len(seed_list) * CASES_PER_SEED,
        "total_rows": total_rows,
        "rows_file": "rows.jsonl.gz",
        "rows_sha256": rows_sha256,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=f"{EXPERIMENT_ID} CLI")
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory containing frozen J407 joint_fit checkpoints and manifest.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for manifest.json and rows.jsonl.gz",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="Run the frozen held-out memory seed grid (415000..415031)",
    )
    args = parser.parse_args(argv)

    if not args.held_out:
        raise SystemExit("--held-out is required for frozen J415 rollout")

    _refuse_overwrite(args.out)
    joint_fit = _get_joint_fit()
    policies = joint_fit.load_all(args.root)
    run_rollout(
        policies=policies,
        seeds=HELD_OUT_SEEDS,
        out_dir=args.out,
        held_out=True,
        source_root=str(args.root),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
