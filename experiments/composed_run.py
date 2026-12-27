"""J435-composed-run: Frozen composed revision+retrieval runner and control scripts.

Evaluates frozen J425 ``coordinate_fit.load_all`` policies (``rotated_2901``,
``rotated_2902``, ``rotated_2903``; ``identity=False``) across ``answer_skip``
variants (``control``, ``aligned``) on ``experiments.composed_world.cases``
using ``experiments.memory_world.MemoryEnv`` directly, plus observation-only
scripted controls (``selective``, ``never``, ``eager``).

Uses FP32 with ``jax.default_matmul_precision("highest")``, validates
canonical alignment via ``answer_skip.validate_alignment``, and JIT-compiles
``answer_skip.step`` with ``params`` as a dynamic argument.

Writes a single JSONL file and refuses to overwrite an existing path.

CLI:
    python -m experiments.composed_run --root FIT_DIR --out NEW_JSONL --held-out
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    RETURN,
    SAVE,
    VEC_DIM,
)
from jepa_play.read_action import MEM_AVAILABLE_SLOT, MEM_REPLY_SLOT, READ

EXPERIMENT_ID: str = "J435-composed-run"
HELD_OUT_SEED: int = 435000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
VARIANTS: Tuple[str, ...] = ("control", "aligned")
SCRIPT_POLICY: str = "script"
SCRIPT_VARIANTS: Tuple[str, ...] = ("selective", "never", "eager")

FORK_VEC: np.ndarray = np.zeros(VEC_DIM, dtype=np.float32)
FORK_VEC[0] = np.float32(1.0)
FORK_VEC.setflags(write=False)


def _get_answer_skip():
    from experiments import answer_skip

    return answer_skip


def _get_composed_world():
    from experiments import composed_world

    return composed_world


def _get_coordinate_fit():
    from experiments import coordinate_fit

    return coordinate_fit


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _refuse_overwrite(out_path: Path) -> None:
    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")


def _validate_manifest_identity_false(root: Path) -> None:
    manifest_path = Path(root) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("identity") is not False:
        raise ValueError(
            f"Expected J425 manifest with identity=False, got {manifest.get('identity')!r}"
        )


def _validate_policies(
    policies: Mapping[str, Mapping[str, jax.Array]],
    *,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    validate_alignment_fn: Optional[Callable[[Mapping[str, jax.Array]], None]] = None,
) -> None:
    if not policies:
        raise ValueError("policies must be non-empty")
    if expected_policies is not None:
        expected_set = set(expected_policies)
        got_set = set(policies.keys())
        if got_set != expected_set:
            raise ValueError(
                f"Policy keys mismatch; expected {sorted(expected_set)}, got {sorted(got_set)}"
            )
    if validate_alignment_fn is None:
        validate_alignment_fn = _get_answer_skip().validate_alignment
    for name in sorted(policies.keys()):
        validate_alignment_fn(policies[name])


def make_variant_step_fn(
    variant: str,
    *,
    step_fn: Optional[Callable[..., Any]] = None,
) -> Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]:
    """Return a JIT-compiled ``(params, obs, state) -> StepOutput`` for one variant."""
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {VARIANTS}")
    base_step = _get_answer_skip().step if step_fn is None else step_fn
    bound = functools.partial(base_step, variant=variant)
    return jax.jit(bound)


def _obs_vec_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(a, b))


class ScriptController:
    """Observation-only scripted control policy (selective, never, or eager).

    Uses only packed observations ``obs`` and its own internal history; never
    reads latent world/env labels.
    """

    def __init__(self, variant: str) -> None:
        if variant not in SCRIPT_VARIANTS:
            raise ValueError(
                f"Unsupported script variant {variant!r}; expected one of {SCRIPT_VARIANTS}"
            )
        self.variant = variant
        self.reset()

    def reset(self) -> None:
        self._phase: str = "walk_to_fork"
        self._step_idx: int = 0
        self._mem_available: bool = False
        self._tentative_side: int = 0

    def act(self, obs: np.ndarray) -> int:
        last_outcome = int(np.argmax(obs[70:77]))
        cur = obs[:VEC_DIM]
        goal = obs[VEC_DIM : 2 * VEC_DIM]
        reply = bool(obs[MEM_REPLY_SLOT] > 0.5)

        if self._step_idx == 0:
            self._mem_available = bool(obs[MEM_AVAILABLE_SLOT] > 0.5)
        self._step_idx += 1

        if self._phase == "walk_to_fork":
            if _obs_vec_equal(cur, FORK_VEC):
                self._phase = "after_save"
                return SAVE
            if self._step_idx == 1 and _obs_vec_equal(cur, goal):
                self._tentative_side = 0
            elif self._step_idx == 2 and _obs_vec_equal(cur, goal):
                self._tentative_side = 1
            return INSPECT_0

        if self._phase == "after_save":
            self._phase = "check_first"
            return INSPECT_0 if self._tentative_side == 0 else INSPECT_1

        if self._phase == "check_first":
            if _obs_vec_equal(cur, goal):
                return ANSWER
            self._phase = "at_fork_after_return"
            return RETURN

        if self._phase == "at_fork_after_return":
            if self.variant == "eager" and self._mem_available:
                self._phase = "after_eager_read"
                return READ
            self._phase = "check_opposite"
            return INSPECT_1 if self._tentative_side == 0 else INSPECT_0

        if self._phase == "after_eager_read":
            if reply:
                self._phase = "check_bridge_leaf"
                return INSPECT_0
            self._phase = "check_opposite_after_miss"
            return INSPECT_1 if self._tentative_side == 0 else INSPECT_0

        if self._phase == "check_opposite_after_miss":
            if last_outcome == OUTCOME_MOVED and _obs_vec_equal(cur, goal):
                return ANSWER
            return ABSTAIN

        if self._phase == "check_opposite":
            if last_outcome == OUTCOME_MOVED:
                return ANSWER if _obs_vec_equal(cur, goal) else ABSTAIN
            if last_outcome == OUTCOME_MISSING_EDGE:
                if self.variant == "never" or not self._mem_available:
                    return ABSTAIN
                self._phase = "after_selective_read"
                return READ
            return ABSTAIN

        if self._phase == "after_selective_read":
            if reply:
                self._phase = "check_bridge_leaf"
                return INSPECT_0
            return ABSTAIN

        if self._phase == "check_bridge_leaf":
            if last_outcome == OUTCOME_MOVED and _obs_vec_equal(cur, goal):
                return ANSWER
            return ABSTAIN

        return ABSTAIN


def _make_row(
    *,
    policy: str,
    variant: str,
    key: Sequence[Any],
    actions: List[int],
    outcomes: List[int],
    env: Any,
) -> Dict[str, Any]:
    return {
        "policy": str(policy),
        "variant": str(variant),
        "key": list(key),
        "actions": [int(a) for a in actions],
        "outcomes": [int(o) for o in outcomes],
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "terminated_by": str(env._terminated_by),
    }


def run_model_episode(
    *,
    policy_name: str,
    variant: str,
    key: Sequence[Any],
    world: Any,
    params: Mapping[str, jax.Array],
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    memory_env_cls: Optional[type] = None,
) -> Dict[str, Any]:
    """Run one closed-loop episode with a frozen recurrent policy."""
    env_cls = _get_memory_world().MemoryEnv if memory_env_cls is None else memory_env_cls
    env = env_cls(world)
    obs = env.reset()
    state = jnp.asarray(params["h0"], dtype=jnp.float32)

    actions: List[int] = []
    outcomes: List[int] = []
    done = False
    while not done:
        out = step_fn(params, jnp.asarray(obs, dtype=jnp.float32), state)
        action = int(jax.device_get(out.action))
        state = out.state
        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

    return _make_row(
        policy=policy_name,
        variant=variant,
        key=key,
        actions=actions,
        outcomes=outcomes,
        env=env,
    )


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
    ctrl = ScriptController(variant)

    actions: List[int] = []
    outcomes: List[int] = []
    done = False
    while not done:
        action = int(ctrl.act(np.asarray(obs, dtype=np.float32)))
        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

    return _make_row(
        policy=SCRIPT_POLICY,
        variant=variant,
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
    variants: Sequence[str] = VARIANTS,
    script_variants: Sequence[str] = SCRIPT_VARIANTS,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    cases_fn: Optional[Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]] = None,
    step_fn_factory: Optional[
        Callable[[str], Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]]
    ] = None,
    validate_alignment_fn: Optional[Callable[[Mapping[str, jax.Array]], None]] = None,
    memory_env_cls: Optional[type] = None,
) -> int:
    """Run closed-loop composed evaluation for policies and script controls.

    Writes one JSON object per line to ``out_path`` (refusing overwrite) and
    returns the number of rows written.
    """
    _validate_policies(
        policies,
        expected_policies=expected_policies,
        validate_alignment_fn=validate_alignment_fn,
    )
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(f"Unsupported variant {variant!r}; expected one of {VARIANTS}")
    for sv in script_variants:
        if sv not in SCRIPT_VARIANTS:
            raise ValueError(
                f"Unsupported script variant {sv!r}; expected one of {SCRIPT_VARIANTS}"
            )

    out_file = Path(out_path)
    _refuse_overwrite(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    resolved_cases_fn = _get_composed_world().cases if cases_fn is None else cases_fn
    cases = list(resolved_cases_fn(int(seed), int(n), tuple(int(d) for d in delays)))

    if step_fn_factory is None:
        step_fn_factory = make_variant_step_fn
    step_fns = {v: step_fn_factory(v) for v in variants}

    rows_written = 0
    with jax.default_matmul_precision("highest"):
        with out_file.open("x", encoding="utf-8") as f_out:
            for policy_name in sorted(policies.keys()):
                params = policies[policy_name]
                for variant in variants:
                    step_fn = step_fns[variant]
                    for key, world in cases:
                        row = run_model_episode(
                            policy_name=policy_name,
                            variant=variant,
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
                    row = run_script_episode(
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
        prog="python -m experiments.composed_run",
        description=f"{EXPERIMENT_ID} frozen composed revision+retrieval evaluation.",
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
        help="Confirm held-out evaluation on composed seed 435000, n=32, delays=(1,2,3).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    _validate_manifest_identity_false(args.root)
    policies = _get_coordinate_fit().load_all(args.root)
    count = run_eval(policies, out_path=args.out)
    print(f"wrote {count} composed rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
