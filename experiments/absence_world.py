"""Missing-first absence transfer worlds for Gate B (J397).

Builds matched ``(k0=control, k1=one_missing, k2=both_missing)`` triples from
each original ``revise_world`` switch (``kind == 1``) case with tentative side
``s in {0, 1}``. Uses lazy imports of sibling ``experiments.*`` modules so
module load has no top-level coupling to sibling J397-399 files.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Iterable, Iterator, List, Tuple

import numpy as np

CaseKey = Tuple[int, int, int, int]

EVAL_SEED: int = 397000
EVAL_N: int = 32
EVAL_DELAYS: Tuple[int, ...] = (1, 2, 3)
PACK_DIM: int = 78

KIND_CONTROL: int = 0
KIND_ONE_MISSING: int = 1
KIND_BOTH_MISSING: int = 2
KINDS: Tuple[int, ...] = (KIND_CONTROL, KIND_ONE_MISSING, KIND_BOTH_MISSING)


def _revise_world_mod():
    from experiments import revise_world

    return revise_world


def _preview_gaps_mod():
    from experiments import preview_gaps

    return preview_gaps


def _branch_clock_mod():
    from experiments import branch_clock

    return branch_clock


def _branch_env_mod():
    from experiments import branch_env

    return branch_env


def budget_for_delay(delay: int) -> int:
    """Operation budget ``d + 7`` for an absence world of delay ``d``."""
    if not isinstance(delay, int) or isinstance(delay, bool) or delay < 1:
        raise ValueError(f"delay must be a positive integer, got {delay!r}")
    return delay + 7


def fork_node_for_delay(delay: int) -> int:
    """Fork node id ``d + 2`` for an absence world of delay ``d``."""
    if not isinstance(delay, int) or isinstance(delay, bool) or delay < 1:
        raise ValueError(f"delay must be a positive integer, got {delay!r}")
    return delay + 2


def expert_actions(d: int, s: int, kind: int) -> Tuple[int, ...]:
    """Reference action sequence for one ``(d, s, kind)`` absence episode.

    Prefix: ``[1]*(d+2) + [0, 1+s]``
    - ``kind == 0`` (control): prefix + ``[3, 2-s, 4]``
    - ``kind == 1`` (one_missing): prefix + ``[2-s, 4]``
    - ``kind == 2`` (both_missing): prefix + ``[2-s, 5]``
    """
    if not isinstance(d, int) or isinstance(d, bool) or d < 1:
        raise ValueError(f"d must be a positive integer, got {d!r}")
    if s not in (0, 1):
        raise ValueError(f"s must be 0 or 1, got {s!r}")
    if kind not in KINDS:
        raise ValueError(f"kind must be in {KINDS}, got {kind!r}")

    prefix = (1,) * (d + 2) + (0, 1 + s)
    if kind == KIND_CONTROL:
        return prefix + (3, 2 - s, 4)
    if kind == KIND_ONE_MISSING:
        return prefix + (2 - s, 4)
    return prefix + (2 - s, 5)


def _clone_world(world: object, world_id: str) -> object:
    """Return a non-aliasing copy of a ``BranchWorld``-like dataclass."""
    return dataclasses.replace(
        world,
        world_id=world_id,
        node_vecs={nid: vec.copy() for nid, vec in world.node_vecs.items()},  # type: ignore[attr-defined]
        edges=dict(world.edges),  # type: ignore[attr-defined]
        goal_vec=world.goal_vec.copy(),  # type: ignore[attr-defined]
    )


def _remove_tentative_edge(switch_world: object, fork_id: int, s: int, world_id: str) -> object:
    """Remove tentative edge ``(fork_id, s)`` while keeping the opposite goal reachable."""
    edge = (fork_id, s)
    if edge not in switch_world.edges:  # type: ignore[attr-defined]
        raise ValueError(f"Expected edge {edge} in world {switch_world.world_id!r}")  # type: ignore[attr-defined]
    edges = dict(switch_world.edges)  # type: ignore[attr-defined]
    del edges[edge]
    return dataclasses.replace(
        switch_world,
        world_id=world_id,
        # BranchEnv scores completeness by goal availability.
        is_complete=True,
        edges=edges,
        hidden_edge=None,
        node_vecs={nid: vec.copy() for nid, vec in switch_world.node_vecs.items()},  # type: ignore[attr-defined]
        goal_vec=switch_world.goal_vec.copy(),  # type: ignore[attr-defined]
    )


def cases(
    seed: int = EVAL_SEED,
    n: int = EVAL_N,
    delays: Tuple[int, ...] = EVAL_DELAYS,
) -> Iterator[Tuple[CaseKey, object]]:
    """Yield ``(key, world)`` in sorted ``key = (i, d, s, k)`` order."""
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    sorted_delays = tuple(sorted(delays))
    if not sorted_delays:
        raise ValueError("delays must be non-empty")

    rw = _revise_world_mod()
    pg = _preview_gaps_mod()

    for rev_key, rev_world in rw.cases(seed=seed, n=n, delays=sorted_delays):
        i, d, s, rev_kind = rev_key
        if rev_kind != rw.KIND_SWITCH:
            continue
        fork_id = fork_node_for_delay(d)
        k0 = _clone_world(rev_world, f"j397_s{seed}_i{i}_d{d}_s{s}_k0")
        k1 = _remove_tentative_edge(rev_world, fork_id, s, f"j397_s{seed}_i{i}_d{d}_s{s}_k1")
        k2 = pg.make_missing_twin(k1, fork_id, f"j397_s{seed}_i{i}_d{d}_s{s}_k2")
        # Ensure k2 does not alias mutable containers from k1.
        k2 = _clone_world(k2, f"j397_s{seed}_i{i}_d{d}_s{s}_k2")

        yield (i, d, s, KIND_CONTROL), k0
        yield (i, d, s, KIND_ONE_MISSING), k1
        yield (i, d, s, KIND_BOTH_MISSING), k2


def expert_inputs(key: CaseKey, world: object) -> np.ndarray:
    """Run reference actions on ``world`` and return FP32 packed inputs ``[T, 78]``."""
    be = _branch_env_mod()
    bc = _branch_clock_mod()

    _i, d, s, kind = key
    acts = expert_actions(d, s, kind)
    fork_id = fork_node_for_delay(d)
    env = be.BranchEnv(world, max_ops=budget_for_delay(d), extra_forks=frozenset({fork_id}))
    obs = env.reset()

    packed_steps: List[np.ndarray] = []
    for a in acts:
        packed_steps.append(np.asarray(bc.pack(obs), dtype=np.float32))
        obs, _out, _done = env.step(a)

    correct, premature = env.score()
    if not correct or premature or env._invalid_ops != 0:
        raise RuntimeError(f"Expert failed on key={key}")
    if kind == KIND_BOTH_MISSING and not {(fork_id, 0), (fork_id, 1)} <= env._absences:
        raise RuntimeError(f"Expert abstained without both observations on key={key}")

    out = np.stack(packed_steps, axis=0).astype(np.float32, copy=False)
    if out.shape != (len(acts), PACK_DIM) or out.dtype != np.float32:
        raise RuntimeError(f"Unexpected expert_inputs shape/dtype for key={key}: {out.shape} {out.dtype}")
    return out


def validate_cases(
    items: Iterable[Tuple[CaseKey, object]],
    n: int,
    delays: Tuple[int, ...],
) -> None:
    """Validate exact key grid, structural invariants, non-aliasing, and matched inputs.

    Raises ``ValueError`` (or ``RuntimeError`` if reference execution fails) on any mismatch.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    sorted_delays = tuple(sorted(delays))
    if not sorted_delays:
        raise ValueError("delays must be non-empty")

    item_list = list(items)
    expected_keys = [
        (i, d, s, k)
        for i in range(n)
        for d in sorted_delays
        for s in (0, 1)
        for k in KINDS
    ]
    actual_keys = [key for key, _world in item_list]
    if actual_keys != expected_keys:
        raise ValueError(
            f"Key grid mismatch: got {len(actual_keys)} keys, expected {len(expected_keys)} "
            f"in sorted (i, d, s, k) order"
        )

    by_key: Dict[CaseKey, object] = {key: world for key, world in item_list}

    for i in range(n):
        for d in sorted_delays:
            fork_id = fork_node_for_delay(d)
            for s in (0, 1):
                w0 = by_key[(i, d, s, KIND_CONTROL)]
                w1 = by_key[(i, d, s, KIND_ONE_MISSING)]
                w2 = by_key[(i, d, s, KIND_BOTH_MISSING)]
                opp = 1 - s

                # Non-aliasing of mutable containers across the triple.
                if w0.edges is w1.edges or w0.edges is w2.edges or w1.edges is w2.edges:  # type: ignore[attr-defined]
                    raise ValueError(f"Aliased edges dict in triple ({i}, {d}, {s})")
                if w0.node_vecs is w1.node_vecs or w0.node_vecs is w2.node_vecs or w1.node_vecs is w2.node_vecs:  # type: ignore[attr-defined]
                    raise ValueError(f"Aliased node_vecs dict in triple ({i}, {d}, {s})")
                if (
                    np.shares_memory(w0.goal_vec, w1.goal_vec)  # type: ignore[attr-defined]
                    or np.shares_memory(w0.goal_vec, w2.goal_vec)  # type: ignore[attr-defined]
                    or np.shares_memory(w1.goal_vec, w2.goal_vec)  # type: ignore[attr-defined]
                ):
                    raise ValueError(f"Aliased goal_vec array in triple ({i}, {d}, {s})")

                # Identical goal_vec and node_vecs across the triple.
                if not (
                    np.array_equal(w0.goal_vec, w1.goal_vec)  # type: ignore[attr-defined]
                    and np.array_equal(w0.goal_vec, w2.goal_vec)  # type: ignore[attr-defined]
                ):
                    raise ValueError(f"goal_vec mismatch in triple ({i}, {d}, {s})")
                if set(w0.node_vecs.keys()) != set(w1.node_vecs.keys()) or set(w0.node_vecs.keys()) != set(w2.node_vecs.keys()):  # type: ignore[attr-defined]
                    raise ValueError(f"node_vecs key mismatch in triple ({i}, {d}, {s})")
                for nid in w0.node_vecs:  # type: ignore[attr-defined]
                    if not (
                        np.array_equal(w0.node_vecs[nid], w1.node_vecs[nid])  # type: ignore[attr-defined]
                        and np.array_equal(w0.node_vecs[nid], w2.node_vecs[nid])  # type: ignore[attr-defined]
                    ):
                        raise ValueError(f"node_vecs[{nid}] mismatch in triple ({i}, {d}, {s})")

                # Structural edge and metadata invariants.
                if w0.winning_side != opp or w0.goal_node_id is None:  # type: ignore[attr-defined]
                    raise ValueError(f"Invalid k0 winning_side/goal_node_id for ({i}, {d}, {s})")
                if (fork_id, 0) not in w0.edges or (fork_id, 1) not in w0.edges:  # type: ignore[attr-defined]
                    raise ValueError(f"k0 missing fork edges for ({i}, {d}, {s})")

                if (
                    w1.winning_side != opp  # type: ignore[attr-defined]
                    or w1.goal_node_id != w0.goal_node_id  # type: ignore[attr-defined]
                    or not w1.is_complete  # type: ignore[attr-defined]
                    or w1.hidden_edge is not None  # type: ignore[attr-defined]
                ):
                    raise ValueError(f"Invalid k1 metadata for ({i}, {d}, {s})")
                if (fork_id, s) in w1.edges or (fork_id, opp) not in w1.edges:  # type: ignore[attr-defined]
                    raise ValueError(f"Invalid k1 fork edges for ({i}, {d}, {s})")

                if (
                    w2.winning_side != opp  # type: ignore[attr-defined]
                    or w2.goal_node_id is not None  # type: ignore[attr-defined]
                    or w2.is_complete  # type: ignore[attr-defined]
                    or w2.hidden_edge != (fork_id, opp)  # type: ignore[attr-defined]
                ):
                    raise ValueError(f"Invalid k2 metadata for ({i}, {d}, {s})")
                if (fork_id, s) in w2.edges or (fork_id, opp) in w2.edges:  # type: ignore[attr-defined]
                    raise ValueError(f"Invalid k2 fork edges for ({i}, {d}, {s})")

    inputs_by_key: Dict[CaseKey, np.ndarray] = {}
    for key, world in item_list:
        inputs_by_key[key] = expert_inputs(key, world)

    for i in range(n):
        for d in sorted_delays:
            for s in (0, 1):
                # Matched packed inputs.
                x0 = inputs_by_key[(i, d, s, KIND_CONTROL)]
                x1 = inputs_by_key[(i, d, s, KIND_ONE_MISSING)]
                x2 = inputs_by_key[(i, d, s, KIND_BOTH_MISSING)]
                # Through tentative inspection decision (index d + 3 inclusive).
                if (
                    x0[: d + 4].tobytes() != x1[: d + 4].tobytes()
                    or x0[: d + 4].tobytes() != x2[: d + 4].tobytes()
                ):
                    raise ValueError(f"Prefix mismatch through tentative inspection for ({i}, {d}, {s})")
                # k1/k2 identical through opposite inspection decision (index d + 4 inclusive).
                if x1[: d + 5].tobytes() != x2[: d + 5].tobytes():
                    raise ValueError(f"k1/k2 mismatch through opposite inspection for ({i}, {d}, {s})")
                # k2 identical packed inputs after first and second missing.
                if x2[d + 4].tobytes() != x2[d + 5].tobytes():
                    raise ValueError(f"k2 post-missing inputs differ for ({i}, {d}, {s})")

            # First fork input (index d + 2, SAVE decision) same across sides s=0, s=1.
            for k in KINDS:
                xs0 = inputs_by_key[(i, d, 0, k)]
                xs1 = inputs_by_key[(i, d, 1, k)]
                if xs0[d + 2].tobytes() != xs1[d + 2].tobytes():
                    raise ValueError(f"First fork input differs across sides for (i={i}, d={d}, k={k})")
