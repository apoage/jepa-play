"""The shape search over captured donor streams: the computable definition of a trajectory shape.

The brief calls this module ``jepa_play/trajectory.py``; that name is already the recurrent
expression loop, so the search lives here as ``thinking_paths`` and the deviation is recorded in
the M3 hand-back.

Definitions (frozen before any real donor is scored; see the M3 hand-back):

1. Descriptor. For one captured example, at boundary ``l`` and delta-step ``t`` (the change
   between the producing states of generated tokens ``t`` and ``t+1``): the stream at boundary
   ``l`` is scaled by one constant per (example, boundary) - the mean state norm over tokens -
   and ``g = s[t+1] - s[t]`` is taken on the scaled stream, then ``g`` is normalised to unit
   length. Only the direction of motion is kept; the magnitude is reported separately. Scaling
   per stream rather than per state keeps the direction free of radial artifacts when the state
   norm grows along the trajectory. Deltas shorter than ``MIN_DELTA_NORM`` are dropped.
2. Alignment. Inside one donor all examples share coordinates, so examples align by boundary
   index and delta-step index. No cross-donor alignment exists.
3. Cells and clustering. Items are grouped per (boundary, delta-step) cell. Within a cell,
   centroid-linkage clustering at cosine ``TAU_CELL``: grow a cluster around its mean direction
   until stable. A cell qualifies when its dominant cluster holds at least ``max(MIN_CELL_MEMBERS,
   MIN_CELL_SHARE * n_examples)`` members - a shape must dominate its cell, not be a few stray
   examples - and the cluster is a direction bundle: mean pairwise cosine at least
   ``MIN_MEAN_COS``. Without the tightness gate, centroid-linkage admits diffuse hub clusters
   whose members can be far from each other; this was caught by the shifted controls on the
   synthetic donor before any real donor was scored.
4. Shapes. Qualified cells connect to adjacent cells (one step in boundary or delta-step) when
   their centroid directions agree at cosine ``TAU_LINK``. A shape is a connected component. It
   is reported with its members, its layer span and its token span.
5. A shape counts for D5 when it passes all of: per-cell share, minimum span (``MIN_SHAPE_SPAN``
   cells - a trajectory shape stretches across layers or tokens), member overlap between adjacent
   cells (``MIN_OVERLAP`` - the same examples recur along the shape, which is what separates a
   coherent motion from fragments that happen to share a direction), at least ``MIN_TASKS``
   distinct tasks, no task above ``MAX_TASK_SHARE`` of the members, bounded spans, and recurrence
   above both controls by at least ``margin`` tasks, ``margin = max(CONTROL_MARGIN,
   ceil(CONTROL_MARGIN_SHARE * n_tasks))``.
6. Controls. (a) Shifted: each replicate cyclically shifts every example's captured stream along
   the token axis by a seeded random offset and runs the identical pipeline. (b) Null: one
   format-matched capture per example (same output tokens at the same positions, nothing to work
   out; the caller supplies them). A null example matches a shape when its direction at the same
   (boundary, delta-step) is within ``TAU_CELL`` of the shape's centroid there in at least
   ``MIN_OVERLAP`` of the shape's cells. The shift destroys token position, so only (b) can
   reject a direction tied to output position or format. Without null captures no shape counts.

The score is deliberately precision-first: a real shape that appears in a third of the examples is
missed rather than risk calling fragments shapes. Loosening any threshold is a new frozen rule,
decided before the next real donor, never after seeing one.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from jepa_play.donor_capture import CaptureExample

TAU_CELL = 0.65
TAU_LINK = 0.60
MIN_CELL_MEMBERS = 4
MIN_CELL_SHARE = 0.40
MIN_SHAPE_SPAN = 2
MIN_OVERLAP = 0.50
MIN_TASKS = 3
MAX_TASK_SHARE = 0.60
MAX_LAYER_SPAN = 6
MAX_TOKEN_SPAN = 8
MIN_DELTA_NORM = 1e-6
MIN_MEAN_COS = 0.5  # a qualifying cluster is a bundle of one direction, not a hub around a centroid
N_CONTROLS = 3
CONTROL_MARGIN = 2  # floor of the margin, in tasks
CONTROL_MARGIN_SHARE = 0.25  # reason: a flat 2 let a control reach 22 of 24 tasks and still pass
CONTROL_SEED = 0


@dataclass(frozen=True)
class ShapeRecord:
    """One found shape: who is in it and where it lives."""

    cells: tuple[tuple[int, int], ...]  # (boundary, delta-step)
    members: tuple[tuple[int, int, int], ...]  # (example index, boundary, delta-step)
    example_indices: tuple[int, ...]
    task_ids: tuple[str, ...]
    recurrence: int  # distinct tasks
    layer_span: int
    token_span: int
    overlap: float  # min member overlap across adjacent cells; 1.0 for single cells
    null_recurrence: int = 0  # distinct tasks whose format-matched null follows the same cells


@dataclass(frozen=True)
class ShapeSearchResult:
    shapes: tuple[ShapeRecord, ...]
    best_recurrence: int
    control_best_recurrence: int
    shape_found: bool  # the frozen D5 rule
    controls: tuple[ShapeRecord, ...] = field(default=())
    n_tasks: int = 0
    margin_required: int = CONTROL_MARGIN


def unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def stream_deltas(residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descriptor directions and magnitudes for one example's stream.

    ``residuals`` is [n_tokens, n_boundaries, d] float16 or float32. Returns (directions,
    magnitudes) shaped [n_tokens-1, n_boundaries, d] and [n_tokens-1, n_boundaries]; entry t is
    the change between the producing states of tokens t and t+1. Each boundary's stream is scaled
    by the mean state norm over that boundary's tokens before differencing, so the direction is
    not distorted by a norm that grows along the trajectory. Deltas below ``MIN_DELTA_NORM`` come
    out as zeros and are skipped by the search.
    """
    x = np.asarray(residuals, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] < 2:
        raise ValueError("residuals must be [n_tokens >= 2, n_boundaries, d]")
    norms = np.linalg.norm(x, axis=-1)  # [n_tokens, n_boundaries]
    scale = np.maximum(norms.mean(axis=0), 1e-12)[None, :, None]  # [1, n_boundaries, 1]
    raw = (x[1:] - x[:-1]) / scale
    magnitudes = np.linalg.norm(raw, axis=-1)
    directions = unit(np.where(magnitudes[..., None] > MIN_DELTA_NORM, raw, 0.0))
    directions = np.where(magnitudes[..., None] > MIN_DELTA_NORM, directions, 0.0)
    return directions, magnitudes


def _centroid_cluster(items: list[tuple[int, np.ndarray]], tau: float) -> list[list[int]]:
    """Deterministic centroid-linkage clustering; returns lists of indices into ``items``."""
    unassigned = list(range(len(items)))
    vectors = np.stack([v for _, v in items])
    clusters = []
    while unassigned:
        seed = unassigned[0]
        member = [seed]
        for _ in range(20):
            centroid = unit(vectors[member].mean(axis=0)[None])[0]
            grown = [i for i in unassigned if float(vectors[i] @ centroid) >= tau]
            if grown == member:
                break
            member = grown
        clusters.append(member)
        chosen = set(member)
        unassigned = [i for i in unassigned if i not in chosen]
    return clusters


def _build_cells(captures: list[CaptureExample]) -> dict[tuple[int, int], list[tuple[int, np.ndarray]]]:
    cells: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = {}
    for index, capture in enumerate(captures):
        directions, _ = stream_deltas(capture.residuals)
        n_tokens, n_boundaries = directions.shape[0] + 1, directions.shape[1]
        for t in range(n_tokens - 1):
            for l in range(n_boundaries):
                g = directions[t, l]
                if float(np.linalg.norm(g)) < 0.5:  # dropped delta stays zero
                    continue
                cells.setdefault((l, t), []).append((index, g))
    return cells


def _qualify_cells(
    cells: dict[tuple[int, int], list[tuple[int, np.ndarray]]], n_examples: int
) -> dict[tuple[int, int], list[int]]:
    """Cluster each cell and keep clusters that dominate it and hold one direction.

    Returns cell -> cluster positions inside that cell's item list; ``_component_shapes`` maps
    them to example indices, since cells with different coverage must not be compared by position.
    """
    threshold = max(MIN_CELL_MEMBERS, int(np.ceil(MIN_CELL_SHARE * n_examples)))
    qualified: dict[tuple[int, int], list[int]] = {}
    for key in sorted(cells):
        items = cells[key]
        if len(items) < threshold:
            continue
        for cluster in _centroid_cluster(items, TAU_CELL):
            if len(cluster) < threshold:
                continue
            vectors = np.stack([items[i][1] for i in cluster])
            similarities = vectors @ vectors.T
            off_diagonal = similarities[np.triu_indices(len(cluster), 1)]
            if float(off_diagonal.mean()) < MIN_MEAN_COS:
                continue  # a diffuse hub around a centroid is not a direction bundle
            qualified[key] = sorted(cluster)
            break  # a cell contributes its dominant cluster only
    return qualified


def _component_shapes(
    qualified: dict[tuple[int, int], list[int]], items: dict[tuple[int, int], list[tuple[int, np.ndarray]]]
) -> list[dict]:
    """Connected components of qualified cells linked by centroid agreement."""
    centroids = {
        key: unit(np.stack([items[key][i][1] for i in members]).mean(axis=0)[None])[0]
        for key, members in qualified.items()
    }
    keys = sorted(qualified)
    parent = {key: key for key in keys}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    edges = []
    for a in keys:
        for b in keys:
            if b <= a:
                continue
            (la, ta), (lb, tb) = a, b
            adjacent = (la == lb and abs(ta - tb) == 1) or (ta == tb and abs(la - lb) == 1)
            if adjacent and float(centroids[a] @ centroids[b]) >= TAU_LINK:
                union(a, b)
                edges.append((a, b))
    groups: dict[int, list] = {}
    for key in keys:
        groups.setdefault(find(key), []).append(key)

    shapes = []
    for root, cells in groups.items():
        # qualified[key] holds positions inside items[key]; map them to example indices, because
        # cells with different coverage would otherwise compare unrelated positions.
        examples_of = {key: [items[key][p][0] for p in qualified[key]] for key in cells}
        members = sorted(
            {(i, l, t) for key in cells for i in examples_of[key] for l, t in [key]}
        )
        cell_sets = {key: set(examples_of[key]) for key in cells}
        overlap = 1.0
        for a, b in edges:
            if find(a) == root and find(b) == root:
                sa, sb = cell_sets[a], cell_sets[b]
                overlap = min(overlap, len(sa & sb) / max(1, min(len(sa), len(sb))))
        layers = {l for l, _ in cells}
        steps = {t for _, t in cells}
        shapes.append(
            {
                "cells": tuple(cells),
                "members": tuple(members),
                "example_indices": tuple(sorted({i for i, _, _ in members})),
                "layer_span": max(layers) - min(layers) + 1,
                "token_span": max(steps) - min(steps) + 1,
                "overlap": float(overlap),
            }
        )
    return shapes


def _qualifying_shapes(
    captures: list[CaptureExample], task_ids: list[str]
) -> tuple[ShapeRecord, ...]:
    if len(captures) != len(task_ids):
        raise ValueError("one task id per capture")
    n_examples = len(captures)
    items = _build_cells(captures)
    qualified = _qualify_cells(items, n_examples)
    records = []
    for shape in _component_shapes(qualified, items):
        if max(shape["layer_span"], shape["token_span"]) < MIN_SHAPE_SPAN:
            continue
        if shape["layer_span"] > MAX_LAYER_SPAN or shape["token_span"] > MAX_TOKEN_SPAN:
            continue
        if shape["overlap"] < MIN_OVERLAP:
            continue
        tasks = tuple(sorted({task_ids[i] for i in shape["example_indices"]}))
        if len(tasks) < MIN_TASKS:
            continue
        counts = {task: sum(1 for i in shape["example_indices"] if task_ids[i] == task) for task in tasks}
        if max(counts.values()) / len(shape["example_indices"]) > MAX_TASK_SHARE:
            continue
        records.append(
            ShapeRecord(
                cells=shape["cells"],
                members=shape["members"],
                example_indices=shape["example_indices"],
                task_ids=tasks,
                recurrence=len(tasks),
                layer_span=shape["layer_span"],
                token_span=shape["token_span"],
                overlap=shape["overlap"],
            )
        )
    return tuple(records)


def _shifted_capture(capture: CaptureExample, offset: int) -> CaptureExample:
    """Cyclically shift one example's stream along the token axis."""
    residuals = np.asarray(capture.residuals)
    n = residuals.shape[0]
    offset = offset % n
    shifted = np.roll(residuals, offset, axis=0)
    return CaptureExample(
        example_id=capture.example_id,
        prompt_ids=capture.prompt_ids,
        generated_ids=capture.generated_ids,
        residuals=shifted.astype(np.float16),
    )


def required_margin(n_tasks: int) -> int:
    return max(CONTROL_MARGIN, int(np.ceil(CONTROL_MARGIN_SHARE * n_tasks)))


def _null_recurrence(
    shape: ShapeRecord, directions: list[np.ndarray], null_directions: list[np.ndarray], task_ids: list[str]
) -> int:
    """Distinct tasks whose null stream moves like the shape, at the shape's own positions."""
    centroids = {}
    for cell in shape.cells:
        boundary, step = cell
        vectors = [directions[i][step, boundary] for i, b, t in shape.members if (b, t) == cell]
        centroids[cell] = unit(np.mean(vectors, axis=0)[None])[0]
    needed = max(1, int(np.ceil(MIN_OVERLAP * len(shape.cells))))
    tasks = set()
    for i, stream in enumerate(null_directions):
        matches = sum(
            1 for (boundary, step), c in centroids.items()
            if step < stream.shape[0] and float(stream[step, boundary] @ c) >= TAU_CELL
        )
        if matches >= needed:
            tasks.add(task_ids[i])
    return len(tasks)


def search_shapes(
    captures: list[CaptureExample],
    task_ids: list[str],
    *,
    null_captures: list[CaptureExample] | None = None,
    n_controls: int = N_CONTROLS,
    seed: int = CONTROL_SEED,
) -> ShapeSearchResult:
    """Run the frozen shape pipeline on real streams, ``n_controls`` shifted controls and the
    format-matched null. ``null_captures[i]`` belongs to ``captures[i]``."""
    if null_captures is not None and len(null_captures) != len(captures):
        raise ValueError("one null capture per capture")
    shapes = _qualifying_shapes(captures, task_ids)
    if null_captures is not None:
        directions = [stream_deltas(c.residuals)[0] for c in captures]
        null_directions = [stream_deltas(c.residuals)[0] for c in null_captures]
        shapes = tuple(
            replace(s, null_recurrence=_null_recurrence(s, directions, null_directions, task_ids))
            for s in shapes
        )
    best = max((s.recurrence for s in shapes), default=0)
    rng = np.random.default_rng(seed)
    control_shapes: list[ShapeRecord] = []
    for _ in range(n_controls):
        shifted = [
            _shifted_capture(c, int(rng.integers(1, max(2, len(c.generated_ids)))))
            for c in captures
        ]
        control_shapes.extend(_qualifying_shapes(shifted, task_ids))
    control_best = max((s.recurrence for s in control_shapes), default=0)
    n_tasks = len(set(task_ids))
    margin = required_margin(n_tasks)
    found = null_captures is not None and any(
        s.recurrence >= MIN_TASKS and s.recurrence - max(control_best, s.null_recurrence) >= margin
        for s in shapes
    )
    return ShapeSearchResult(
        shapes=shapes,
        best_recurrence=best,
        control_best_recurrence=control_best,
        shape_found=found,
        controls=tuple(control_shapes),
        n_tasks=n_tasks,
        margin_required=margin,
    )
