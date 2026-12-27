"""J441-feedback-transfer: Observation-feedback confound runner for composed worlds.

Isolates whether restoring previous executed inspection feedback (slots 66/67)
alone recovers transfer of frozen aligned J425 policies (``rotated_2901``,
``rotated_2902``, ``rotated_2903``; ``identity=False``) to online gap episodes
on ``composed_world.cases(441000, 32, (1, 2, 3))``.

Arms:
  - ``hidden``: inspection feedback slots 66/67 are always 0.0 (J434 contract).
  - ``feedback``: slots 66/67 encode previous executed ``INSPECT_0`` / ``INSPECT_1``.
  - ``flipped``: swaps previous executed ``INSPECT_0`` <-> ``INSPECT_1`` only.

Uses the ``answer_skip`` ``aligned`` variant for all three model arms, runs
FP32 with ``jax.default_matmul_precision("highest")``, writes the exact J435
JSONL schema with ``variant = arm``, and appends each J435 script control
(``selective``, ``never``, ``eager``) once. Refuses to overwrite existing files.

CLI:
    python -m experiments.feedback_transfer --root FIT_DIR --out NEW_JSONL --held-out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import composed_run
from experiments import feedback_batch
from experiments.branch_env import INSPECT_0, INSPECT_1

EXPERIMENT_ID: str = "J441-feedback-transfer"
HELD_OUT_SEED: int = 441000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

EXPECTED_POLICIES: Tuple[str, ...] = composed_run.EXPECTED_POLICIES
ARMS: Tuple[str, ...] = ("hidden", "feedback", "flipped")
MODEL_VARIANT: str = "aligned"
SCRIPT_POLICY: str = composed_run.SCRIPT_POLICY
SCRIPT_VARIANTS: Tuple[str, ...] = composed_run.SCRIPT_VARIANTS


def flip_action(previous_action: int | None) -> int | None:
    """Swap ``INSPECT_0`` and ``INSPECT_1``; leave ``None`` and other actions unchanged."""
    if previous_action is None:
        return None
    prev = int(previous_action)
    if prev == INSPECT_0:
        return INSPECT_1
    if prev == INSPECT_1:
        return INSPECT_0
    return prev


def encode_feedback(obs: np.ndarray, previous_action: int | None, arm: str) -> np.ndarray:
    """Apply ``feedback_batch.encode`` for one of ``hidden``, ``feedback``, or ``flipped``."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {ARMS}")
    if arm == "hidden":
        return feedback_batch.encode(obs, previous_action, "hidden")
    if arm == "feedback":
        return feedback_batch.encode(obs, previous_action, "feedback")
    # flipped
    return feedback_batch.encode(obs, flip_action(previous_action), "feedback")


def run_model_episode(
    *,
    policy_name: str,
    arm: str,
    key: Sequence[Any],
    world: Any,
    params: Mapping[str, jax.Array],
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    memory_env_cls: Optional[type] = None,
) -> Dict[str, Any]:
    """Run one closed-loop episode with a frozen aligned policy and feedback arm."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {ARMS}")
    env_cls = (
        composed_run._get_memory_world().MemoryEnv
        if memory_env_cls is None
        else memory_env_cls
    )
    env = env_cls(world)
    obs = encode_feedback(env.reset(), None, arm)
    state = jnp.asarray(params["h0"], dtype=jnp.float32)

    actions: List[int] = []
    outcomes: List[int] = []
    done = False
    while not done:
        out = step_fn(params, jnp.asarray(obs, dtype=jnp.float32), state)
        action = int(jax.device_get(out.action))
        state = out.state
        raw_obs, outcome, done = env.step(action)
        obs = encode_feedback(raw_obs, action, arm)
        actions.append(action)
        outcomes.append(int(outcome))

    return composed_run._make_row(
        policy=policy_name,
        variant=arm,
        key=key,
        actions=actions,
        outcomes=outcomes,
        env=env,
    )


def run_eval(
    policies: Mapping[str, Mapping[str, jax.Array]],
    *,
    out_path: Path | str,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    arms: Sequence[str] = ARMS,
    script_variants: Sequence[str] = SCRIPT_VARIANTS,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    cases_fn: Optional[Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]] = None,
    step_fn_factory: Optional[
        Callable[[str], Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]]
    ] = None,
    validate_alignment_fn: Optional[Callable[[Mapping[str, jax.Array]], None]] = None,
    memory_env_cls: Optional[type] = None,
) -> int:
    """Run closed-loop feedback-transfer evaluation and write J435-schema JSONL."""
    composed_run._validate_policies(
        policies,
        expected_policies=expected_policies,
        validate_alignment_fn=validate_alignment_fn,
    )
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"Unsupported arm {arm!r}; expected one of {ARMS}")
    for sv in script_variants:
        if sv not in SCRIPT_VARIANTS:
            raise ValueError(
                f"Unsupported script variant {sv!r}; expected one of {SCRIPT_VARIANTS}"
            )

    out_file = Path(out_path)
    composed_run._refuse_overwrite(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    resolved_cases_fn = (
        composed_run._get_composed_world().cases if cases_fn is None else cases_fn
    )
    cases = list(resolved_cases_fn(int(seed), int(n), tuple(int(d) for d in delays)))

    if step_fn_factory is None:
        step_fn = composed_run.make_variant_step_fn(MODEL_VARIANT)
    else:
        step_fn = step_fn_factory(MODEL_VARIANT)

    rows_written = 0
    with jax.default_matmul_precision("highest"):
        with out_file.open("x", encoding="utf-8") as f_out:
            for policy_name in sorted(policies.keys()):
                params = policies[policy_name]
                for arm in arms:
                    for key, world in cases:
                        row = run_model_episode(
                            policy_name=policy_name,
                            arm=arm,
                            key=key,
                            world=world,
                            params=params,
                            step_fn=step_fn,
                            memory_env_cls=memory_env_cls,
                        )
                        f_out.write(json.dumps(row, separators=(",", ":")) + "\n")
                        rows_written += 1

            for sv in script_variants:
                for key, world in cases:
                    row = composed_run.run_script_episode(
                        variant=sv,
                        key=key,
                        world=world,
                        memory_env_cls=memory_env_cls,
                    )
                    f_out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    rows_written += 1

    return rows_written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.feedback_transfer",
        description=f"{EXPERIMENT_ID} frozen observation-feedback transfer evaluation.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory with J425 coordinate_fit checkpoints and manifest (identity=False).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output JSONL file path (refuses overwrite).",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Confirm held-out evaluation on composed seed 441000, n=32, delays=(1,2,3).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    composed_run._refuse_overwrite(args.out)
    composed_run._validate_manifest_identity_false(args.root)
    policies = composed_run._get_coordinate_fit().load_all(args.root)
    count = run_eval(policies, out_path=args.out)
    print(f"wrote {count} feedback-transfer rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
