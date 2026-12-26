"""Retention and asynchronous expression with the full seven-way policy."""
import jax
import jax.numpy as jnp

from experiments import branch_env as branch
from experiments.branch_clock import pack
from experiments.interior_stop import build_interior_stop_groups
from experiments.memory_world import MemoryEnv
from jepa_play import read_action
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest
from jepa_play.trajectory import run_trajectory

_step = jax.jit(read_action.step)


def legacy(params, seed, n):
    """Repeat the eight J276 episodes per graph. Any disconnected READ fails."""
    rows = []
    for group in build_interior_stop_groups(seed, n):
        cases = []
        for pair in (group.left_leaf, group.left_interior, group.right_leaf, group.right_interior):
            for world in (pair.complete, pair.missing):
                env = branch.BranchEnv(world, max_ops=branch.MAX_OPS)
                obs = env.reset()
                state = params["h0"]
                actions = []
                while True:
                    out = _step(params, jnp.asarray(pack(obs)), state)
                    state = out.state
                    action = int(out.action)
                    actions.append(action)
                    if action == read_action.READ:
                        correct = False
                        break
                    obs, _, done = env.step(action)
                    if done:
                        correct = bool(env.score()[0])
                        break
                cases.append(dict(actions=actions, correct=correct))
        rows.append(cases)
    return dict(all_eight=sum(all(c["correct"] for c in r) for r in rows), rows=rows)


def stream_case(params, world, query_id):
    """Compare text-path operations to a plain replay. Drain only after text."""
    env = MemoryEnv(world)
    obs, state = env.reset(), params["h0"]
    replay = []
    for _ in range(env.budget):
        out = _step(params, jnp.asarray(obs), state)
        state = out.state
        replay.append(int(out.action))
        obs, _, done = env.step(replay[-1])
        if done:
            break

    renderer = LatentVisualRenderer(32)
    segments = []
    with ExpressionStream(renderer.render) as stream:
        result = run_trajectory(
            params, query_id, env, segments.append, stream,
            step_fn=_step, pack_fn=jnp.asarray,
            action_names=branch.ACTION_NAMES + ("READ",),
            outcome_names=branch.OUTCOME_NAMES,
            terminal_actions=(branch.ANSWER, branch.ABSTAIN), max_ops=env.budget,
        )
        tiles = stream.drain()
    if replay != list(result.actions) or [s.action for s in segments] != replay:
        raise AssertionError("expression changed actions or dropped text")
    if len(tiles) != len(replay) or len(result.latents) != len(replay):
        raise AssertionError("incomplete segment coverage")
    for i, (tile, segment, latent) in enumerate(zip(tiles, segments, result.latents, strict=True)):
        if (tile.query_id, tile.segment_index) != (query_id, i) or (
            segment.query_id, segment.segment_index
        ) != (query_id, i) or tile.digest != tile_digest(renderer.render(latent)):
            raise AssertionError("segment or latent mismatch")
    digests = [dict(query_id=t.query_id, segment_index=t.segment_index, digest=t.digest) for t in tiles]
    return dict(actions=replay, tiles=len(tiles), text_s=result.text_elapsed_s, digests=digests)
