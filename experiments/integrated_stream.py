"""J432-integrated-stream: Asynchronous expression stream check for aligned J425 fits.

Streams the ``aligned`` variant (``experiments.answer_skip.step``) of each
frozen J425 policy (``rotated_2901``, ``rotated_2902``, ``rotated_2903``) in
FP32 with ``jax.default_matmul_precision("highest")`` across:
  - Memory: ``seed=430000``, ``delay=3``, all 28 cases (order x goal x 7 modes)
    using an env wrapper that encodes the immediately previous executed action
    via ``feedback_batch.encode(obs, prev_action, "feedback")``.
  - Revision: ``seed=431000``, ``n=1`` (``i=0``), ``delay=3``, all 6 cases
    using an offline ``BranchEnv`` wrapper adapted from J409
    (``experiments.joint_stream``) where ``READ`` terminates as invalid offline.

Uses ``jepa_play.trajectory.run_trajectory`` and ``ExpressionStream`` so
rendering runs asynchronously and ``stream.drain()`` happens only after text
production completes (``text_s`` recorded before drain). Compares streamed
actions against saved records from ``--memory`` and ``--revision`` JSONL files.

CLI:
  python -m experiments.integrated_stream \\
    --root FIT_DIR --memory MEMORY_JSONL --revision REVISION_JSONL \\
    --out NEW_JSONL --held-out
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import read_action
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest
from jepa_play.trajectory import run_trajectory

EXPERIMENT_ID: str = "J432-integrated-stream"
VARIANT: str = "aligned"
EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
MEMORY_SEED: int = 430000
REVISION_SEED: int = 431000
DELAY: int = 3
LATENT_DIM: int = 32


def _get_answer_skip():
    from experiments import answer_skip

    return answer_skip


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _get_branch_clock():
    from experiments import branch_clock

    return branch_clock


def _get_coordinate_fit():
    from experiments import coordinate_fit

    return coordinate_fit


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_memory_eval():
    from experiments import memory_eval

    return memory_eval


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_revise_world():
    from experiments import revise_world

    return revise_world


def _make_jit_step() -> Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]:
    """Return a JIT-compiled ``answer_skip.step(..., variant='aligned')``."""
    answer_skip = _get_answer_skip()
    return jax.jit(functools.partial(answer_skip.step, variant=VARIANT))


class _OfflineBranchEnv:
    """Adapter around ``BranchEnv`` that treats READ as an immediate offline failure."""

    def __init__(self, world: object, max_ops: int, fork_id: int) -> None:
        branch = _get_branch_env()
        self._branch = branch
        self._env = branch.BranchEnv(
            world, max_ops=max_ops, extra_forks=frozenset({fork_id})
        )
        self._last_obs: Any = None
        self.reads: int = 0
        self.offline_read: bool = False

    def reset(self) -> Any:
        self.reads = 0
        self.offline_read = False
        self._last_obs = self._env.reset()
        return self._last_obs

    def step(self, action: int) -> Tuple[Any, int, bool]:
        if int(action) == read_action.READ:
            self.reads += 1
            self.offline_read = True
            return self._last_obs, self._branch.OUTCOME_INVALID, True
        obs, outcome, done = self._env.step(int(action))
        self._last_obs = obs
        return obs, int(outcome), bool(done)


class _FeedbackMemoryEnv:
    """Adapter around ``MemoryEnv`` that injects previous executed action feedback."""

    def __init__(
        self,
        world: object,
        *,
        encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    ) -> None:
        memory_world = _get_memory_world()
        self._env = memory_world.MemoryEnv(world)
        self.budget: int = int(self._env.budget)
        self._encode_fn = encode_fn or _get_feedback_batch().encode
        self._prev_action: Optional[int] = None

    def reset(self) -> np.ndarray:
        self._prev_action = None
        obs = self._env.reset()
        return np.asarray(self._encode_fn(obs, None, "feedback"), dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, int, bool]:
        act = int(action)
        obs, outcome, done = self._env.step(act)
        self._prev_action = act
        enc = np.asarray(self._encode_fn(obs, self._prev_action, "feedback"), dtype=np.float32)
        return enc, int(outcome), bool(done)


def _check_stream_integrity(
    query_id: int,
    result: Any,
    segments: Sequence[Any],
    tiles: Sequence[Any],
    renderer: LatentVisualRenderer,
    saved_actions: Optional[Sequence[int]],
) -> Tuple[bool, bool, bool, bool]:
    """Check action match, coverage, ordering, detached digest, and saved match."""
    actions = [int(a) for a in result.actions]
    seg_actions = [int(s.action) for s in segments]
    actions_match = seg_actions == actions
    coverage_ok = len(tiles) == len(actions) and len(result.latents) == len(actions)
    order_and_digest_ok = coverage_ok and all(
        (int(tile.query_id), int(tile.segment_index)) == (int(query_id), i)
        and (int(seg.query_id), int(seg.segment_index)) == (int(query_id), i)
        and str(tile.digest) == tile_digest(renderer.render(latent))
        for i, (tile, seg, latent) in enumerate(
            zip(tiles, segments, result.latents, strict=True)
        )
    )
    saved_match = True
    if saved_actions is not None:
        saved_match = actions == [int(a) for a in saved_actions]
    stream_ok = bool(actions_match and coverage_ok and order_and_digest_ok and saved_match)
    return stream_ok, bool(actions_match), bool(coverage_ok), bool(order_and_digest_ok)


def _stream_memory_case(
    params: Mapping[str, jax.Array],
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    query_id: int,
    *,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    saved_actions: Optional[Sequence[int]] = None,
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run one memory episode through ``run_trajectory`` and ``ExpressionStream``."""
    branch = _get_branch_env()
    memory_world = _get_memory_world()
    action_names = branch.ACTION_NAMES + ("READ",)
    terminal_actions = (branch.ANSWER, branch.ABSTAIN)

    world = memory_world.make_world(
        seed=int(seed), delay=int(delay), order=int(order), goal=int(goal), mode=str(mode)
    )
    env = _FeedbackMemoryEnv(world, encode_fn=encode_fn)
    renderer = LatentVisualRenderer(LATENT_DIM)
    segments: List[Any] = []

    with jax.default_matmul_precision("highest"):
        with ExpressionStream(renderer.render) as stream:
            result = run_trajectory(
                params,
                int(query_id),
                env,
                segments.append,
                stream,
                step_fn=step_fn,
                pack_fn=jnp.asarray,
                action_names=action_names,
                outcome_names=branch.OUTCOME_NAMES,
                terminal_actions=terminal_actions,
                max_ops=env.budget,
            )
            text_s = float(result.text_elapsed_s)
            tiles = stream.drain()

    stream_ok, actions_match, coverage_ok, order_and_digest_ok = _check_stream_integrity(
        query_id, result, segments, tiles, renderer, saved_actions
    )
    actions = [int(a) for a in result.actions]
    digests = [
        {
            "query_id": int(t.query_id),
            "segment_index": int(t.segment_index),
            "digest": str(t.digest),
        }
        for t in tiles
    ]
    return {
        "task": "memory",
        "query_id": int(query_id),
        "seed": int(seed),
        "delay": int(delay),
        "order": int(order),
        "goal": int(goal),
        "mode": str(mode),
        "policy": str(policy),
        "variant": VARIANT,
        "actions": actions,
        "tiles": int(len(tiles)),
        "text_s": text_s,
        "stream_ok": stream_ok,
        "actions_match": actions_match,
        "coverage_ok": coverage_ok,
        "order_and_digest_ok": order_and_digest_ok,
        "saved_actions_match": (
            None if saved_actions is None else actions == [int(a) for a in saved_actions]
        ),
        "digests": digests,
    }


def _stream_revision_case(
    params: Mapping[str, jax.Array],
    policy: str,
    key: Sequence[int],
    world: object,
    query_id: int,
    *,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    saved_actions: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run one revision episode through ``run_trajectory`` and ``ExpressionStream``."""
    branch = _get_branch_env()
    branch_clock = _get_branch_clock()
    revise_world = _get_revise_world()
    action_names = branch.ACTION_NAMES + ("READ",)
    terminal_actions = (branch.ANSWER, branch.ABSTAIN)

    key_list = [int(x) for x in key]
    _i, d, _s, _kind = key_list
    max_ops = revise_world.budget_for_delay(d)
    fork_id = revise_world.fork_node_for_delay(d)

    env = _OfflineBranchEnv(world, max_ops=max_ops, fork_id=fork_id)
    renderer = LatentVisualRenderer(LATENT_DIM)
    segments: List[Any] = []

    with jax.default_matmul_precision("highest"):
        with ExpressionStream(renderer.render) as stream:
            result = run_trajectory(
                params,
                int(query_id),
                env,
                segments.append,
                stream,
                step_fn=step_fn,
                pack_fn=branch_clock.pack,
                action_names=action_names,
                outcome_names=branch.OUTCOME_NAMES,
                terminal_actions=terminal_actions,
                max_ops=max_ops,
            )
            text_s = float(result.text_elapsed_s)
            tiles = stream.drain()

    stream_ok, actions_match, coverage_ok, order_and_digest_ok = _check_stream_integrity(
        query_id, result, segments, tiles, renderer, saved_actions
    )
    actions = [int(a) for a in result.actions]
    digests = [
        {
            "query_id": int(t.query_id),
            "segment_index": int(t.segment_index),
            "digest": str(t.digest),
        }
        for t in tiles
    ]
    return {
        "task": "revision",
        "query_id": int(query_id),
        "key": key_list,
        "policy": str(policy),
        "variant": VARIANT,
        "actions": actions,
        "tiles": int(len(tiles)),
        "text_s": text_s,
        "stream_ok": stream_ok,
        "actions_match": actions_match,
        "coverage_ok": coverage_ok,
        "order_and_digest_ok": order_and_digest_ok,
        "saved_actions_match": (
            None if saved_actions is None else actions == [int(a) for a in saved_actions]
        ),
        "offline_read": bool(env.offline_read),
        "reads": int(env.reads),
        "digests": digests,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def _index_saved_memory(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, int, int, int, int, str], List[int]]:
    index: Dict[Tuple[str, int, int, int, int, str], List[int]] = {}
    for row in rows:
        if row.get("variant") != VARIANT:
            continue
        key = (
            str(row["policy"]),
            int(row["seed"]),
            int(row["delay"]),
            int(row["order"]),
            int(row["goal"]),
            str(row["mode"]),
        )
        index[key] = [int(a) for a in row["actions"]]
    return index


def _index_saved_revision(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, Tuple[int, ...]], List[int]]:
    index: Dict[Tuple[str, Tuple[int, ...]], List[int]] = {}
    for row in rows:
        if row.get("variant") != VARIANT:
            continue
        key = (str(row["policy"]), tuple(int(x) for x in row["key"]))
        index[key] = [int(a) for a in row["actions"]]
    return index


def run_stream(
    policies: Mapping[str, Mapping[str, jax.Array]],
    *,
    memory_seed: int = MEMORY_SEED,
    revision_seed: int = REVISION_SEED,
    delay: int = DELAY,
    saved_memory: Optional[Sequence[Mapping[str, Any]]] = None,
    saved_revision: Optional[Sequence[Mapping[str, Any]]] = None,
    validate: bool = True,
    step_fn: Optional[Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = None,
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    """Run aligned streaming audit across all given policies for memory and revision."""
    answer_skip = _get_answer_skip()
    memory_eval = _get_memory_eval()
    memory_world = _get_memory_world()
    revise_world = _get_revise_world()

    jit_step = step_fn if step_fn is not None else _make_jit_step()
    mem_index = _index_saved_memory(saved_memory) if saved_memory is not None else {}
    rev_index = _index_saved_revision(saved_revision) if saved_revision is not None else {}

    records: List[Dict[str, Any]] = []
    query_id = 0

    for policy_name, params in policies.items():
        if validate:
            answer_skip.validate_alignment(params)

        # Memory: delay=3, all 28 cases (order x goal x 7 modes)
        for order in memory_eval.ORDERS:
            for goal in memory_eval.GOALS:
                for mode in memory_world.MODES:
                    saved = mem_index.get(
                        (str(policy_name), int(memory_seed), int(delay), int(order), int(goal), str(mode))
                    )
                    if saved_memory is not None and saved is None:
                        raise ValueError("Missing saved memory actions")
                    try:
                        rec = _stream_memory_case(
                            params,
                            policy_name,
                            memory_seed,
                            delay,
                            order,
                            goal,
                            mode,
                            query_id,
                            step_fn=jit_step,
                            saved_actions=saved,
                            encode_fn=encode_fn,
                        )
                    except Exception as exc:
                        rec = {
                            "task": "memory",
                            "query_id": int(query_id),
                            "seed": int(memory_seed),
                            "delay": int(delay),
                            "order": int(order),
                            "goal": int(goal),
                            "mode": str(mode),
                            "policy": str(policy_name),
                            "variant": VARIANT,
                            "actions": [],
                            "tiles": 0,
                            "text_s": 0.0,
                            "stream_ok": False,
                            "digests": [],
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    records.append(rec)
                    query_id += 1

        # Use the exact evaluation grid, then select the six stream cases.
        for key, world in revise_world.cases(seed=int(revision_seed), n=32, delays=(1, 2, 3)):
            if key[0] != 0 or key[1] != delay:
                continue
            key_tuple = tuple(int(x) for x in key)
            saved = rev_index.get((str(policy_name), key_tuple))
            if saved_revision is not None and saved is None:
                raise ValueError("Missing saved revision actions")
            try:
                rec = _stream_revision_case(
                    params,
                    policy_name,
                    key_tuple,
                    world,
                    query_id,
                    step_fn=jit_step,
                    saved_actions=saved,
                )
            except Exception as exc:
                rec = {
                    "task": "revision",
                    "query_id": int(query_id),
                    "key": list(key_tuple),
                    "policy": str(policy_name),
                    "variant": VARIANT,
                    "actions": [],
                    "tiles": 0,
                    "text_s": 0.0,
                    "stream_ok": False,
                    "digests": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            records.append(rec)
            query_id += 1

    return records


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=f"{EXPERIMENT_ID} CLI")
    parser.add_argument("--root", type=Path, required=True, help="J425 fit directory")
    parser.add_argument("--memory", type=Path, required=True, help="Saved memory JSONL")
    parser.add_argument("--revision", type=Path, required=True, help="Saved revision JSONL")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path (must not exist)")
    parser.add_argument("--held-out", action="store_true", help="Use held-out seeds 430000/431000")
    args = parser.parse_args(argv)

    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.out}")

    coordinate_fit = _get_coordinate_fit()
    from experiments.integrated_memory import _validate_manifest_identity_false
    _validate_manifest_identity_false(args.root)
    policies = coordinate_fit.load_all(args.root)
    saved_memory = _load_jsonl(args.memory)
    saved_revision = _load_jsonl(args.revision)

    mem_seed = MEMORY_SEED if args.held_out else 1402
    rev_seed = REVISION_SEED if args.held_out else 1403

    records = run_stream(
        policies,
        memory_seed=mem_seed,
        revision_seed=rev_seed,
        delay=DELAY,
        saved_memory=saved_memory,
        saved_revision=saved_revision,
        validate=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
