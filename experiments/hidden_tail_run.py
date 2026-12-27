"""J453-tail-run: Frozen hidden-tail evaluation runner and script controls.

Evaluates frozen J444 ``combination_fit.load_all(root, "mixed")`` policies
on ``experiments.hidden_tail.cases`` using ``feedback_transfer.run_eval``
with ``arms=("feedback",)``, ``script_variants=()``, aligned FP32 with
``jax.default_matmul_precision("highest")``, and appends two observation-only
scripted controls (``probe`` and ``refuse``) in the J435 JSONL schema.

Script controls (``policy="script"``):
  - ``probe``: follows J435 ``selective`` until the bridge and first
    successor, then ``INSPECT_0`` until ``cur == goal`` (``ANSWER``) or
    ``OUTCOME_MISSING_EDGE`` (``ABSTAIN``).
  - ``refuse``: identical through the first successor, then ``ANSWER`` on
    match else ``ABSTAIN`` (equivalent to J435 ``selective``).

Refuses to overwrite an existing output path. All sibling ``experiments.*``
imports are lazy for isolated development and mock testing.

CLI:
    python -m experiments.hidden_tail_run --root FIT_DIR --out NEW_JSONL --held-out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments import composed_run
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    VEC_DIM,
)

EXPERIMENT_ID: str = "J453-tail-run"
HELD_OUT_SEED: int = 452000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

FIT_ARM: str = "mixed"
MODEL_ARMS: Tuple[str, ...] = ("feedback",)
SCRIPT_POLICY: str = composed_run.SCRIPT_POLICY
SCRIPT_VARIANTS: Tuple[str, ...] = ("probe", "refuse")
EXPECTED_POLICIES: Tuple[str, ...] = composed_run.EXPECTED_POLICIES


def _get_hidden_tail():
    from experiments import hidden_tail

    return hidden_tail


def _get_combination_fit():
    from experiments import combination_fit

    return combination_fit


def _get_feedback_transfer():
    from experiments import feedback_transfer

    return feedback_transfer


def _get_memory_world():
    from experiments import memory_world

    return memory_world


class TailScriptController(composed_run.ScriptController):
    """Observation-only scripted control for hidden-tail episodes.

    Follows J435 ``selective`` through the bridge and first successor.
    At ``check_bridge_leaf``:
      - ``refuse``: ``ANSWER`` on match, else ``ABSTAIN``.
      - ``probe``: ``ANSWER`` on match, ``INSPECT_0`` on moved mismatch,
        ``ABSTAIN`` on missing edge or any other outcome.
    """

    def __init__(self, variant: str) -> None:
        if variant not in SCRIPT_VARIANTS:
            raise ValueError(
                f"Unsupported tail script variant {variant!r}; expected one of {SCRIPT_VARIANTS}"
            )
        super().__init__("selective")
        self.tail_variant = variant

    def act(self, obs: np.ndarray) -> int:
        if self._phase == "check_bridge_leaf" and self.tail_variant == "probe":
            last_outcome = int(np.argmax(obs[70:77]))
            cur = obs[:VEC_DIM]
            goal = obs[VEC_DIM : 2 * VEC_DIM]
            self._step_idx += 1
            if last_outcome == OUTCOME_MOVED:
                if composed_run._obs_vec_equal(cur, goal):
                    return ANSWER
                return INSPECT_0
            if last_outcome == OUTCOME_MISSING_EDGE:
                return ABSTAIN
            return ABSTAIN
        return super().act(obs)


def run_tail_script_episode(
    *,
    variant: str,
    key: Sequence[Any],
    world: Any,
    memory_env_cls: Optional[type] = None,
) -> Dict[str, Any]:
    """Run one closed-loop episode with a ``probe`` or ``refuse`` script control."""
    env_cls = (
        _get_memory_world().MemoryEnv if memory_env_cls is None else memory_env_cls
    )
    env = env_cls(world)
    obs = env.reset()
    ctrl = TailScriptController(variant)

    actions: List[int] = []
    outcomes: List[int] = []
    done = False
    while not done:
        action = int(ctrl.act(np.asarray(obs, dtype=np.float32)))
        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

    return composed_run._make_row(
        policy=SCRIPT_POLICY,
        variant=variant,
        key=key,
        actions=actions,
        outcomes=outcomes,
        env=env,
    )


def run_eval(
    policies: Mapping[str, Mapping[str, Any]],
    *,
    out_path: Path | str,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    script_variants: Sequence[str] = SCRIPT_VARIANTS,
    expected_policies: Optional[Sequence[str]] = EXPECTED_POLICIES,
    cases_fn: Optional[Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]] = None,
    step_fn_factory: Optional[
        Callable[[str], Callable[[Mapping[str, Any], Any, Any], Any]]
    ] = None,
    validate_alignment_fn: Optional[Callable[[Mapping[str, Any]], None]] = None,
    memory_env_cls: Optional[type] = None,
) -> int:
    """Run frozen model evaluation (feedback arm) and append tail script controls."""
    for sv in script_variants:
        if sv not in SCRIPT_VARIANTS:
            raise ValueError(
                f"Unsupported tail script variant {sv!r}; expected one of {SCRIPT_VARIANTS}"
            )

    out_file = Path(out_path)
    composed_run._refuse_overwrite(out_file)

    resolved_cases_fn = (
        _get_hidden_tail().cases if cases_fn is None else cases_fn
    )
    ft = _get_feedback_transfer()

    rows_written = ft.run_eval(
        policies,
        out_path=out_file,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
        arms=MODEL_ARMS,
        script_variants=(),
        expected_policies=expected_policies,
        cases_fn=resolved_cases_fn,
        step_fn_factory=step_fn_factory,
        validate_alignment_fn=validate_alignment_fn,
        memory_env_cls=memory_env_cls,
    )

    if script_variants:
        cases = list(resolved_cases_fn(int(seed), int(n), tuple(int(d) for d in delays)))
        with out_file.open("a", encoding="utf-8") as f_out:
            for sv in script_variants:
                for key, world in cases:
                    row = run_tail_script_episode(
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
        prog="python -m experiments.hidden_tail_run",
        description=f"{EXPERIMENT_ID} frozen hidden-tail evaluation runner.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory with J444 mixed combination_fit checkpoints and manifest.",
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
        help="Confirm held-out evaluation on hidden-tail seed 452000, n=32, delays=(1,2,3).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    composed_run._refuse_overwrite(args.out)
    policies = _get_combination_fit().load_all(Path(args.root), FIT_ARM)
    count = run_eval(policies, out_path=args.out)
    print(f"wrote {count} hidden-tail rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
