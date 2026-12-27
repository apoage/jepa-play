"""J484-wait-stream: Asynchronous expression stream replay for matched-wait traces.

Loads saved traces from ``<root>/natural.jsonl`` and replays ``i == 0`` across
all sides, delays, modes, and frozen policies via ``matched_wait.cases`` (or an
injected ``cases_fn``) and the real ``memory_world.MemoryEnv`` with aligned
feedback encoding. Uses ``jepa_play.trajectory.run_trajectory`` and
``jepa_play.expression.ExpressionStream`` so rendering runs asynchronously and
``text_s`` is measured separately from ``stream.drain()``.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest
from jepa_play.trajectory import run_trajectory

EXPERIMENT_ID: str = "J484-wait-stream"
DEFAULT_SEED: int = 482000
DEFAULT_N: int = 32
DEFAULT_DELAYS: Tuple[int, ...] = (1, 6)
VARIANT: str = "aligned"
MODEL_VARIANT: str = "feedback"
LATENT_DIM: int = 32

CaseKey = Tuple[int, int, int, str]


def _get_matched_wait():
    from experiments import matched_wait

    return matched_wait


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_integrated_memory():
    from experiments import integrated_memory

    return integrated_memory


def _get_memory_world():
    from experiments import memory_world

    return memory_world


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


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def _normalize_key(key: Sequence[Any]) -> CaseKey:
    return (int(key[0]), int(key[1]), int(key[2]), str(key[3]))


def _index_saved_natural(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[str, CaseKey], List[int]]:
    index: Dict[Tuple[str, CaseKey], List[int]] = {}
    for row in rows:
        policy = str(row.get("policy", ""))
        if not policy or policy == "script":
            continue
        variant = row.get("variant")
        if variant is not None and str(variant) != MODEL_VARIANT:
            continue
        key = _normalize_key(row["key"])
        index[(policy, key)] = [int(a) for a in row["actions"]]
    return index


def _check_stream_integrity(
    query_id: int,
    result: Any,
    segments: Sequence[Any],
    tiles: Sequence[Any],
    renderer: LatentVisualRenderer,
    saved_actions: Sequence[int],
) -> Tuple[bool, bool, bool, bool, bool]:
    """Check action match, saved match, coverage, ordering, and detached tile digests."""
    actions = [int(a) for a in result.actions]
    seg_actions = [int(s.action) for s in segments]
    actions_match = seg_actions == actions
    saved_match = actions == [int(a) for a in saved_actions]
    coverage_ok = len(tiles) == len(actions) and len(result.latents) == len(actions)
    order_and_digest_ok = coverage_ok and all(
        (int(tile.query_id), int(tile.segment_index)) == (int(query_id), i)
        and (int(seg.query_id), int(seg.segment_index)) == (int(query_id), i)
        and str(tile.digest) == tile_digest(renderer.render(latent))
        for i, (tile, seg, latent) in enumerate(
            zip(tiles, segments, result.latents, strict=True)
        )
    )
    stream_ok = bool(actions_match and saved_match and coverage_ok and order_and_digest_ok)
    return (
        stream_ok,
        bool(actions_match),
        bool(saved_match),
        bool(coverage_ok),
        bool(order_and_digest_ok),
    )


def _stream_episode(
    params: Mapping[str, Any],
    policy: str,
    key: CaseKey,
    world: object,
    query_id: int,
    saved_actions: Sequence[int],
    *,
    step_fn: Callable[[Mapping[str, Any], jax.Array, jax.Array], Any],
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Replay one episode through ``run_trajectory`` and ``ExpressionStream``."""
    branch = _get_branch_env()
    action_names = tuple(branch.ACTION_NAMES) + ("READ",)
    terminal_actions = (int(branch.ANSWER), int(branch.ABSTAIN))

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
                outcome_names=tuple(branch.OUTCOME_NAMES),
                terminal_actions=terminal_actions,
                max_ops=env.budget,
            )
            text_s = float(result.text_elapsed_s)
            t_drain_start = time.perf_counter()
            tiles = stream.drain()
            drain_s = float(time.perf_counter() - t_drain_start)

    (
        stream_ok,
        actions_match,
        saved_actions_match,
        coverage_ok,
        order_and_digest_ok,
    ) = _check_stream_integrity(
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
        "query_id": int(query_id),
        "policy": str(policy),
        "variant": VARIANT,
        "key": [int(key[0]), int(key[1]), int(key[2]), str(key[3])],
        "actions": actions,
        "saved_actions": [int(a) for a in saved_actions],
        "segments": int(len(segments)),
        "tiles": int(len(tiles)),
        "text_s": text_s,
        "drain_s": drain_s,
        "stream_ok": stream_ok,
        "actions_match": actions_match,
        "saved_actions_match": saved_actions_match,
        "coverage_ok": coverage_ok,
        "order_and_digest_ok": order_and_digest_ok,
        "digests": digests,
    }


def run_stream(
    policies: Mapping[str, Mapping[str, Any]],
    root: Path | str,
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    delays: Sequence[int] = DEFAULT_DELAYS,
    cases_fn: Optional[
        Callable[[int, int, Tuple[int, ...]], Iterable[Tuple[Any, Any]]]
    ] = None,
    step_fn: Optional[
        Callable[[Mapping[str, Any], jax.Array, jax.Array], Any]
    ] = None,
    encode_fn: Optional[
        Callable[[np.ndarray, Optional[int], str], np.ndarray]
    ] = None,
) -> Dict[str, Any]:
    """Replay ``i == 0`` matched-wait traces from ``<root>/natural.jsonl``.

    Returns a JSON-safe summary dictionary containing per-episode trace,
    segment, tile-digest, and separate text/drain timing records.
    """
    root_path = Path(root)
    natural_path = root_path / "natural.jsonl"
    saved_rows = _load_jsonl(natural_path)
    saved_index = _index_saved_natural(saved_rows)

    resolved_cases_fn = _get_matched_wait().cases if cases_fn is None else cases_fn
    resolved_step_fn = (
        _get_integrated_memory().make_variant_step_fn(VARIANT)
        if step_fn is None
        else step_fn
    )
    delays_tuple = tuple(int(d) for d in delays)

    selected_cases: List[Tuple[CaseKey, Any]] = []
    for raw_key, world in resolved_cases_fn(int(seed), int(n), delays_tuple):
        key = _normalize_key(raw_key)
        if key[0] == 0:
            selected_cases.append((key, world))

    episodes: List[Dict[str, Any]] = []
    query_id = 0
    for policy_name in sorted(policies.keys()):
        params = policies[policy_name]
        for key, world in selected_cases:
            saved_actions = saved_index.get((str(policy_name), key))
            if saved_actions is None:
                raise ValueError(
                    f"Missing saved natural.jsonl actions for policy={policy_name!r}, key={key!r}"
                )
            rec = _stream_episode(
                params,
                policy_name,
                key,
                world,
                query_id,
                saved_actions,
                step_fn=resolved_step_fn,
                encode_fn=encode_fn,
            )
            episodes.append(rec)
            query_id += 1

    total_episodes = len(episodes)
    passed_episodes = sum(1 for ep in episodes if ep["stream_ok"])
    saved_matched = sum(1 for ep in episodes if ep["saved_actions_match"])
    segment_matched = sum(
        1
        for ep in episodes
        if ep["actions_match"] and ep["coverage_ok"] and ep["order_and_digest_ok"]
    )
    text_times = [float(ep["text_s"]) for ep in episodes]
    drain_times = [float(ep["drain_s"]) for ep in episodes]

    return {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": list(delays_tuple),
        "variant": VARIANT,
        "policies": sorted(str(p) for p in policies.keys()),
        "total_episodes": int(total_episodes),
        "passed_episodes": int(passed_episodes),
        "failed_episodes": int(total_episodes - passed_episodes),
        "total_segments": int(sum(ep["segments"] for ep in episodes)),
        "total_tiles": int(sum(ep["tiles"] for ep in episodes)),
        "trace_fidelity": (
            float(saved_matched / total_episodes) if total_episodes else 1.0
        ),
        "segment_fidelity": (
            float(segment_matched / total_episodes) if total_episodes else 1.0
        ),
        "all_ok": bool(total_episodes > 0 and passed_episodes == total_episodes),
        "text_elapsed_s_total": float(sum(text_times)),
        "drain_elapsed_s_total": float(sum(drain_times)),
        "text_elapsed_s_max": float(max(text_times)) if text_times else 0.0,
        "drain_elapsed_s_max": float(max(drain_times)) if drain_times else 0.0,
        "episodes": episodes,
    }
