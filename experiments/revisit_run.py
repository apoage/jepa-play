"""J476-revisit-run: Frozen revisit-and-revise evaluation runner and script controls.

Evaluates frozen J465 ``persistence_fit.load_all(root)`` policies on
``experiments.revisit_world.cases`` using ``integrated_memory.make_variant_step_fn("aligned")``
with FP32 ``jax.default_matmul_precision("highest")`` and ``MemoryEnv``, plus two
observation-only scripted controls (``explore`` and ``probe``).

Refuses to overwrite an existing output path. Sibling ``experiments.*`` imports
are lazy so tests can run with injected DEV fixtures.

CLI:
    python -m experiments.revisit_run --root FIT_DIR --out NEW.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import composed_run, hidden_tail_run
from experiments.branch_env import (
    ANSWER,
    INSPECT_0,
    OUTCOME_MOVED,
    RETURN,
    VEC_DIM,
)

EXPERIMENT_ID: str = "J476-revisit-run"
DEFAULT_SEED: int = 475000
DEFAULT_N: int = 16
DEFAULT_DELAYS: Tuple[int, ...] = (1, 3, 6)

MODEL_VARIANT: str = "feedback"
SCRIPT_POLICY: str = composed_run.SCRIPT_POLICY
SCRIPT_VARIANTS: Tuple[str, ...] = ("explore", "probe")


def _get_revisit_world():
    from experiments import revisit_world

    return revisit_world


def _get_persistence_fit():
    from experiments import persistence_fit

    return persistence_fit


def _get_integrated_memory():
    from experiments import integrated_memory

    return integrated_memory


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _state_sha256(state: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(jax.device_get(state), dtype=np.float32))
    return hashlib.sha256(arr.tobytes()).hexdigest()


class ExploreScriptController(hidden_tail_run.TailScriptController):
    """Observation-only scripted control that probes the first leaf once.

    Follows ``hidden_tail_run.TailScriptController("probe")`` except that at
    ``check_first`` it issues one ``INSPECT_0`` probe of the first leaf before
    deciding whether to ``ANSWER`` (on goal match) or ``RETURN``.
    """

    def __init__(self) -> None:
        super().__init__("probe")

    def act(self, obs: np.ndarray) -> int:
        if self._phase == "check_first":
            cur = obs[:VEC_DIM]
            goal = obs[VEC_DIM : 2 * VEC_DIM]
            self._step_idx += 1
            if composed_run._obs_vec_equal(cur, goal):
                return ANSWER
            self._phase = "check_first_leaf"
            return INSPECT_0

        if self._phase == "check_first_leaf":
            last_outcome = int(np.argmax(obs[70:77]))
            cur = obs[:VEC_DIM]
            goal = obs[VEC_DIM : 2 * VEC_DIM]
            self._step_idx += 1
            if last_outcome == OUTCOME_MOVED and composed_run._obs_vec_equal(cur, goal):
                return ANSWER
            self._phase = "at_fork_after_return"
            return RETURN

        return super().act(obs)


def _make_script_controller(variant: str) -> Any:
    if variant == "explore":
        return ExploreScriptController()
    if variant == "probe":
        return hidden_tail_run.TailScriptController("probe")
    raise ValueError(
        f"Unsupported script variant {variant!r}; expected one of {SCRIPT_VARIANTS}"
    )


def run_model_episode(
    *,
    policy_name: str,
    variant: str,
    key: Sequence[Any],
    world: Any,
    params: Mapping[str, Any],
    step_fn: Callable[[Mapping[str, Any], Any, Any], Any],
    memory_env_cls: Optional[type] = None,
) -> Dict[str, Any]:
    """Run one closed-loop episode with a frozen recurrent policy."""
    env_cls = _get_memory_world().MemoryEnv if memory_env_cls is None else memory_env_cls
    env = env_cls(world)
    obs = env.reset()
    state = jnp.asarray(params["h0"], dtype=jnp.float32)

    actions: List[int] = []
    outcomes: List[int] = []
    states: List[str] = []
    done = False
    from experiments import feedback_batch

    while not done:
        states.append(_state_sha256(state))
        encoded = feedback_batch.encode(obs, actions[-1] if actions else None, "feedback")
        out = step_fn(params, jnp.asarray(encoded, dtype=jnp.float32), state)
        action = int(jax.device_get(out.action))
        state = out.state
        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

    row = composed_run._make_row(
        policy=policy_name,
        variant=variant,
        key=key,
        actions=actions,
        outcomes=outcomes,
        env=env,
    )
    row["states"] = states
    return row


def run_script_episode(
    *,
    variant: str,
    key: Sequence[Any],
    world: Any,
    memory_env_cls: Optional[type] = None,
) -> Dict[str, Any]:
    """Run one closed-loop episode with an observation-only script control."""
    env_cls = _get_memory_world().MemoryEnv if memory_env_cls is None else memory_env_cls
    env = env_cls(world)
    obs = env.reset()
    ctrl = _make_script_controller(variant)

    actions: List[int] = []
    outcomes: List[int] = []
    done = False
    while not done:
        action = int(ctrl.act(np.asarray(obs, dtype=np.float32)))
        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

    row = composed_run._make_row(
        policy=SCRIPT_POLICY,
        variant=variant,
        key=key,
        actions=actions,
        outcomes=outcomes,
        env=env,
    )
    row["states"] = []
    return row


def run_eval(
    policies: Mapping[str, Mapping[str, Any]],
    out_path: Path | str,
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    delays: Sequence[int] = DEFAULT_DELAYS,
    cases_fn: Optional[Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]] = None,
    step_fn: Optional[Callable[[Mapping[str, Any], Any, Any], Any]] = None,
) -> int:
    """Run closed-loop revisit evaluation for frozen models and script controls.

    Writes one JSON object per line to ``out_path`` (refusing overwrite) and
    returns the number of rows written.
    """
    out_file = Path(out_path)
    composed_run._refuse_overwrite(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    resolved_cases_fn = _get_revisit_world().cases if cases_fn is None else cases_fn
    cases = list(resolved_cases_fn(int(seed), int(n), tuple(int(d) for d in delays)))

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
                    row = run_model_episode(
                        policy_name=policy_name,
                        variant=MODEL_VARIANT,
                        key=key,
                        world=world,
                        params=params,
                        step_fn=resolved_step_fn,
                    )
                    f_out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    rows_written += 1

            for sv in SCRIPT_VARIANTS:
                for key, world in cases:
                    row = run_script_episode(
                        variant=sv,
                        key=key,
                        world=world,
                    )
                    f_out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    rows_written += 1

    return rows_written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.revisit_run",
        description=f"{EXPERIMENT_ID} frozen revisit evaluation runner.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory with J465 persistence_fit checkpoints and manifest.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output JSONL file path (refuses overwrite).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    composed_run._refuse_overwrite(args.out)
    policies = _get_persistence_fit().load_all(Path(args.root))
    count = run_eval(policies, args.out)
    print(f"wrote {count} revisit rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
