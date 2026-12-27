"""Exact rational feasibility proof for constant action bias vectors.

Determines whether any constant additive 7-action bias vector ``b`` can achieve
at least ``margin`` logit separation on every supplied ``(logits[i], targets[i])``
row across three regimes:

- ``unchanged``: ``b[k] = 0`` for all ``k``.
- ``answer_only``: ``b[k] = 0`` for all ``k != 4``; only ``b[4]`` is free.
- ``free``: all seven ``b[0..6]`` are free.

All arithmetic is exact over ``fractions.Fraction`` using
``Fraction.from_float(float(x))`` for binary32 logit entries and
``Fraction(str(margin))`` for the margin.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np

NUM_ACTIONS = 7
ANSWER_INDEX = 4


def _validate_inputs(
    logits: Any,
    targets: Any,
    margin: Any,
) -> tuple[np.ndarray, np.ndarray, Fraction]:
    if not isinstance(logits, np.ndarray):
        raise TypeError("logits must be a numpy.ndarray")
    if logits.dtype != np.float32:
        raise ValueError(f"logits must have dtype float32, got {logits.dtype}")
    if logits.ndim != 2 or logits.shape[1] != NUM_ACTIONS:
        raise ValueError(
            f"logits must have shape (N, {NUM_ACTIONS}), got {logits.shape}"
        )
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits must contain only finite values")

    if not isinstance(targets, np.ndarray):
        raise TypeError("targets must be a numpy.ndarray")
    if targets.dtype == np.bool_ or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError(f"targets must have an integer dtype, got {targets.dtype}")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError(
            f"targets must have shape ({logits.shape[0]},), got {targets.shape}"
        )
    if targets.shape[0] > 0:
        if int(targets.min()) < 0 or int(targets.max()) >= NUM_ACTIONS:
            raise ValueError(
                f"targets must be in [0, {NUM_ACTIONS - 1}]"
            )

    if isinstance(margin, bool) or not isinstance(margin, (int, float, Fraction, str)):
        raise TypeError("margin must be a real number or Fraction")
    if isinstance(margin, Fraction):
        margin_frac = margin
    else:
        try:
            margin_frac = Fraction(str(margin))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"invalid margin value: {margin!r}") from exc
    if margin_frac < 0:
        raise ValueError(f"margin must be non-negative, got {margin_frac}")

    return logits, targets, margin_frac


def _build_strongest_edges(
    logits: np.ndarray,
    targets: np.ndarray,
    margin_frac: Fraction,
) -> dict[tuple[int, int], tuple[Fraction, int]]:
    """Build strongest directed constraint edges (u, v) -> (w, row_idx).

    Each edge encodes ``b[v] >= b[u] + w`` where
    ``w = logit[row, u] - logit[row, v] + margin``.
    """
    edges: dict[tuple[int, int], tuple[Fraction, int]] = {}
    n = logits.shape[0]
    for i in range(n):
        t = int(targets[i])
        lt = Fraction.from_float(float(logits[i, t]))
        for j in range(NUM_ACTIONS):
            if j == t:
                continue
            lj = Fraction.from_float(float(logits[i, j]))
            w = lj - lt + margin_frac
            key = (j, t)
            prev = edges.get(key)
            if prev is None or w > prev[0]:
                edges[key] = (w, i)
    return edges


def _solve_difference_constraints(
    num_nodes: int,
    edges: dict[tuple[int, int], tuple[Fraction, int]],
) -> tuple[bool, list[Fraction] | None, list[tuple[int, int, Fraction, int | None]] | None]:
    """Solve ``b[v] >= b[u] + w`` using exact Bellman-Ford longest paths.

    Returns ``(True, potentials, None)`` if feasible, or
    ``(False, None, cycle_edges)`` if a strictly positive directed cycle exists.
    """
    # Check self-loops first.
    for (u, v), (w, row) in edges.items():
        if u == v and w > 0:
            return False, None, [(u, v, w, row)]

    dist: list[Fraction] = [Fraction(0)] * num_nodes
    pred: list[tuple[int, Fraction, int | None] | None] = [None] * num_nodes

    edge_list = [(u, v, w, row) for (u, v), (w, row) in edges.items() if u != v]

    for _ in range(num_nodes - 1):
        updated = False
        for u, v, w, row in edge_list:
            cand = dist[u] + w
            if cand > dist[v]:
                dist[v] = cand
                pred[v] = (u, w, row)
                updated = True
        if not updated:
            return True, dist, None

    # One extra pass to detect any strictly positive cycle.
    for u, v, w, row in edge_list:
        if dist[u] + w > dist[v]:
            # Walk back num_nodes steps to guarantee we are inside the cycle.
            cur = u
            pred[v] = (u, w, row)
            for _ in range(num_nodes):
                p = pred[cur]
                if p is None:
                    break
                cur = p[0]
            # Extract simple directed cycle starting and ending at `cur`.
            cycle: list[tuple[int, int, Fraction, int | None]] = []
            visited: dict[int, int] = {}
            node = cur
            while node not in visited:
                visited[node] = len(cycle)
                p = pred[node]
                assert p is not None
                prev_node, edge_w, edge_row = p
                cycle.append((prev_node, node, edge_w, edge_row))
                node = prev_node
            start_idx = visited[node]
            cycle = cycle[start_idx:]
            cycle.reverse()
            return False, None, cycle

    return True, dist, None


def _verify_potentials(
    potentials: list[Fraction],
    logits: np.ndarray,
    targets: np.ndarray,
    margin_frac: Fraction,
) -> bool:
    for i in range(logits.shape[0]):
        t = int(targets[i])
        lt = Fraction.from_float(float(logits[i, t]))
        bt = potentials[t]
        for j in range(NUM_ACTIONS):
            if j == t:
                continue
            lj = Fraction.from_float(float(logits[i, j]))
            bj = potentials[j]
            if bt < bj + lj - lt + margin_frac:
                return False
    return True


def _format_cycle(
    cycle: list[tuple[int, int, Fraction, int | None]],
) -> dict[str, Any]:
    if any(edge[0] != cycle[i - 1][1] for i, edge in enumerate(cycle)):
        raise ValueError("Nonclosed action cycle")
    total = sum((w for _, _, w, _ in cycle), Fraction(0))
    if total <= 0:
        raise AssertionError(f"extracted cycle sum is not positive: {total}")
    return {
        "edges": [
            {
                "from": int(u),
                "to": int(v),
                "weight": str(w),
                "row": int(row) if row is not None else None,
            }
            for u, v, w, row in cycle
        ],
        "sum": str(total),
    }


def _solve_unchanged(
    logits: np.ndarray,
    targets: np.ndarray,
    margin_frac: Fraction,
) -> dict[str, Any]:
    worst_violation: tuple[Fraction, int, int, int] | None = None
    for i in range(logits.shape[0]):
        t = int(targets[i])
        lt = Fraction.from_float(float(logits[i, t]))
        for j in range(NUM_ACTIONS):
            if j == t:
                continue
            lj = Fraction.from_float(float(logits[i, j]))
            w = lj - lt + margin_frac
            if w > 0:
                if worst_violation is None or w > worst_violation[0]:
                    worst_violation = (w, j, t, i)

    if worst_violation is None:
        zeros = [Fraction(0)] * NUM_ACTIONS
        verified = _verify_potentials(zeros, logits, targets, margin_frac)
        return {
            "feasible": True,
            "potentials": [str(p) for p in zeros],
            "verified": verified,
        }

    w, u, v, row = worst_violation
    return {
        "feasible": False,
        "cycle": _format_cycle([(u, v, w, row), (v, u, Fraction(0), None)]),
    }


def _solve_answer_only(
    logits: np.ndarray,
    targets: np.ndarray,
    margin_frac: Fraction,
    raw_edges: dict[tuple[int, int], tuple[Fraction, int]],
) -> dict[str, Any]:
    # Collapse all non-ANSWER actions into node 0; ANSWER is node 1.
    # Retain strongest edge per collapsed pair (cu, cv), tracking original nodes.
    collapsed: dict[tuple[int, int], tuple[Fraction, int, int, int]] = {}
    for (u, v), (w, row) in raw_edges.items():
        cu = 1 if u == ANSWER_INDEX else 0
        cv = 1 if v == ANSWER_INDEX else 0
        prev = collapsed.get((cu, cv))
        if prev is None or w > prev[0]:
            collapsed[(cu, cv)] = (w, row, u, v)

    solver_edges = {(cu, cv): (w, row) for (cu, cv), (w, row, _, _) in collapsed.items()}
    feasible, dist, cycle = _solve_difference_constraints(2, solver_edges)
    if feasible:
        assert dist is not None
        # Shift so non-ANSWER potential is 0.
        b_answer = dist[1] - dist[0]
        potentials = [Fraction(0)] * NUM_ACTIONS
        potentials[ANSWER_INDEX] = b_answer
        verified = _verify_potentials(potentials, logits, targets, margin_frac)
        return {
            "feasible": True,
            "potentials": [str(p) for p in potentials],
            "verified": verified,
        }

    assert cycle is not None
    orig_cycle: list[tuple[int, int, Fraction, int | None]] = []
    for i, (cu, cv, w, row) in enumerate(cycle):
        _, orig_row, ou, ov = collapsed[(cu, cv)]
        orig_cycle.append((ou, ov, w, orig_row))
        next_pair = cycle[(i + 1) % len(cycle)][:2]
        next_source = collapsed[next_pair][2]
        if ov != next_source:
            if ANSWER_INDEX in (ov, next_source):
                raise ValueError("Illegal ANSWER tie")
            orig_cycle.append((ov, next_source, Fraction(0), None))
    return {
        "feasible": False,
        "cycle": _format_cycle(orig_cycle),
    }


def _solve_free(
    logits: np.ndarray,
    targets: np.ndarray,
    margin_frac: Fraction,
    edges: dict[tuple[int, int], tuple[Fraction, int]],
) -> dict[str, Any]:
    feasible, dist, cycle = _solve_difference_constraints(NUM_ACTIONS, edges)
    if feasible:
        assert dist is not None
        verified = _verify_potentials(dist, logits, targets, margin_frac)
        return {
            "feasible": True,
            "potentials": [str(p) for p in dist],
            "verified": verified,
        }

    assert cycle is not None
    return {
        "feasible": False,
        "cycle": _format_cycle(cycle),
    }


def analyze(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    margin: float | int | Fraction | str = 0.001,
) -> dict[str, Any]:
    """Analyze feasibility of constant 7-action additive biases.

    Args:
        logits: Finite ``float32`` array of shape ``(N, 7)``.
        targets: Integer array of shape ``(N,)`` with values in ``0..6``.
        margin: Non-negative required logit margin (default ``0.001``).

    Returns:
        JSON-safe dictionary containing verdicts for ``unchanged``,
        ``answer_only`` (index 4), and ``free`` constant biases.
        A null row marks a zero-weight link between tied biases.
        All actions are tied for unchanged, all except ANSWER for
        answer_only. Free certificates use observation rows only.
    """
    logits, targets, margin_frac = _validate_inputs(logits, targets, margin)
    edges = _build_strongest_edges(logits, targets, margin_frac)

    return {
        "num_rows": int(logits.shape[0]),
        "num_actions": NUM_ACTIONS,
        "answer_index": ANSWER_INDEX,
        "margin": str(margin_frac),
        "unchanged": _solve_unchanged(logits, targets, margin_frac),
        "answer_only": _solve_answer_only(logits, targets, margin_frac, edges),
        "free": _solve_free(logits, targets, margin_frac, edges),
    }
