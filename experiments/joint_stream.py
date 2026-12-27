"""Joint asynchronous expression stream audit for J409.

Exercises a single fixed parameter dict across:
- Memory: all 28 cases (order x goal x 7 modes) at delay=3 for the given seed,
  reusing ``experiments.memory_integration.stream_case``.
- Revision: all 6 cases (2 sides x 3 kinds) at n=1, delay=3 for
  ``seed=1402`` if ``seed == 1402`` else ``seed - 100``, using
  ``jepa_play.trajectory.run_trajectory`` with an offline READ guard that
  never consults any store.

Returns a JSON-safe dict with ``passed`` (stream integrity, separate from task
score), ``cases``, and ``diagnostics``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

import jax
import jax.numpy as jnp

from experiments import branch_env as branch
from experiments import memory_integration
from experiments import revise_world
from experiments.branch_clock import pack
from experiments.memory_eval import GOALS, ORDERS
from experiments.memory_world import MODES, make_world
from jepa_play import read_action
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest
from jepa_play.trajectory import run_trajectory

_step = jax.jit(read_action.step)
ACTION_NAMES = branch.ACTION_NAMES + ("READ",)
TERMINAL_ACTIONS = (branch.ANSWER, branch.ABSTAIN)


class _OfflineBranchEnv:
    """Adapter around ``BranchEnv`` that treats READ as an immediate offline failure."""

    def __init__(self, world: object, max_ops: int, fork_id: int) -> None:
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

    def step(self, action: int) -> tuple[Any, int, bool]:
        if int(action) == read_action.READ:
            self.reads += 1
            self.offline_read = True
            return self._last_obs, branch.OUTCOME_INVALID, True
        obs, outcome, done = self._env.step(int(action))
        self._last_obs = obs
        return obs, int(outcome), bool(done)


def _revision_stream_case(
    params: Mapping[str, jax.Array],
    key: revise_world.CaseKey,
    world: object,
    query_id: int,
) -> Dict[str, Any]:
    """Compare revision text-path operations to a plain replay. Drain only after text."""
    _i, d, s, kind = key
    max_ops = revise_world.budget_for_delay(d)
    fork_id = revise_world.fork_node_for_delay(d)

    replay_env = _OfflineBranchEnv(world, max_ops=max_ops, fork_id=fork_id)
    obs, state = replay_env.reset(), params["h0"]
    replay: List[int] = []
    for _ in range(max_ops):
        out = _step(params, jnp.asarray(pack(obs), dtype=jnp.float32), state)
        state = out.state
        action = int(out.action)
        replay.append(action)
        obs, _, done = replay_env.step(action)
        if done:
            break

    stream_env = _OfflineBranchEnv(world, max_ops=max_ops, fork_id=fork_id)
    renderer = LatentVisualRenderer(32)
    segments = []
    with ExpressionStream(renderer.render) as stream:
        result = run_trajectory(
            params,
            query_id,
            stream_env,
            segments.append,
            stream,
            step_fn=_step,
            pack_fn=pack,
            action_names=ACTION_NAMES,
            outcome_names=branch.OUTCOME_NAMES,
            terminal_actions=TERMINAL_ACTIONS,
            max_ops=max_ops,
        )
        tiles = stream.drain()

    actions_match = (
        replay == list(result.actions)
        and [seg.action for seg in segments] == replay
    )
    coverage_ok = len(tiles) == len(replay) and len(result.latents) == len(replay)
    order_and_digest_ok = coverage_ok and all(
        (tile.query_id, tile.segment_index) == (query_id, i)
        and (seg.query_id, seg.segment_index) == (query_id, i)
        and tile.digest == tile_digest(renderer.render(latent))
        for i, (tile, seg, latent) in enumerate(
            zip(tiles, segments, result.latents, strict=True)
        )
    )
    stream_ok = bool(actions_match and coverage_ok and order_and_digest_ok)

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
        "delay": int(d),
        "side": int(s),
        "kind": int(kind),
        "actions": [int(a) for a in replay],
        "tiles": int(len(tiles)),
        "text_s": float(result.text_elapsed_s),
        "digests": digests,
        "offline_read": bool(stream_env.offline_read),
        "reads": int(stream_env.reads),
        "stream_ok": stream_ok,
        "actions_match": bool(actions_match),
        "coverage_ok": bool(coverage_ok),
        "order_and_digest_ok": bool(order_and_digest_ok),
    }


def audit(
    params: Mapping[str, jax.Array],
    seed: int = 408100,
) -> Dict[str, Any]:
    """Audit stream integrity across memory (28 cases) and revision (6 cases) at delay=3.

    Uses the same frozen ``params`` for every case. ``passed`` reflects stream
    integrity only (exact action replay, ordered one-per-segment detached
    digests, and zero stream exceptions), separate from task score.
    """
    read_action.validate_params(params)
    mem_seed = int(seed)
    rev_seed = 1402 if mem_seed == 1402 else mem_seed - 100
    delay = 3

    case_records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    query_id = 0

    # Memory: delay=3, all 28 cases (order x goal x 7 modes)
    for order in ORDERS:
        for goal in GOALS:
            for mode in MODES:
                world = make_world(
                    seed=mem_seed, delay=delay, order=order, goal=goal, mode=mode
                )
                try:
                    res = memory_integration.stream_case(params, world, query_id)
                    case_records.append(
                        {
                            "task": "memory",
                            "query_id": int(query_id),
                            "delay": delay,
                            "order": int(order),
                            "goal": int(goal),
                            "mode": str(mode),
                            "actions": [int(a) for a in res["actions"]],
                            "tiles": int(res["tiles"]),
                            "text_s": float(res["text_s"]),
                            "digests": [
                                {
                                    "query_id": int(d["query_id"]),
                                    "segment_index": int(d["segment_index"]),
                                    "digest": str(d["digest"]),
                                }
                                for d in res["digests"]
                            ],
                            "stream_ok": True,
                        }
                    )
                except Exception as exc:  # pragma: no cover - defensive record
                    errors.append(
                        {
                            "task": "memory",
                            "query_id": int(query_id),
                            "mode": str(mode),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    case_records.append(
                        {
                            "task": "memory",
                            "query_id": int(query_id),
                            "delay": delay,
                            "order": int(order),
                            "goal": int(goal),
                            "mode": str(mode),
                            "stream_ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                query_id += 1

    # Revision: n=1, delay=3, all 6 cases (2 sides x 3 kinds)
    for key, world in revise_world.cases(seed=rev_seed, n=1, delays=(delay,)):
        try:
            rec = _revision_stream_case(params, key, world, query_id)
            case_records.append(rec)
            if not rec["stream_ok"]:
                errors.append(
                    {
                        "task": "revision",
                        "query_id": int(query_id),
                        "key": [int(x) for x in key],
                        "error": "stream_integrity_mismatch",
                    }
                )
        except Exception as exc:  # pragma: no cover - defensive record
            errors.append(
                {
                    "task": "revision",
                    "query_id": int(query_id),
                    "key": [int(x) for x in key],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            case_records.append(
                {
                    "task": "revision",
                    "query_id": int(query_id),
                    "delay": int(key[1]),
                    "side": int(key[2]),
                    "kind": int(key[3]),
                    "stream_ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        query_id += 1

    text_timings = [float(c["text_s"]) for c in case_records if "text_s" in c]
    memory_cases = [c for c in case_records if c["task"] == "memory"]
    revision_cases = [c for c in case_records if c["task"] == "revision"]
    offline_reads = sum(1 for c in revision_cases if c.get("offline_read", False))
    passed = (
        len(errors) == 0
        and len(memory_cases) == 28
        and len(revision_cases) == 6
        and all(bool(c["stream_ok"]) for c in case_records)
    )

    return {
        "passed": bool(passed),
        "cases": case_records,
        "diagnostics": {
            "seed": mem_seed,
            "revision_seed": rev_seed,
            "delay": delay,
            "memory_cases": int(len(memory_cases)),
            "revision_cases": int(len(revision_cases)),
            "total_cases": int(len(case_records)),
            "total_tiles": int(sum(int(c.get("tiles", 0)) for c in case_records)),
            "revision_offline_reads": int(offline_reads),
            "text_s_total": float(sum(text_timings)),
            "text_s_max": float(max(text_timings)) if text_timings else 0.0,
            "error_count": int(len(errors)),
            "errors": errors,
        },
    }
