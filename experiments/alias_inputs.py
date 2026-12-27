"""Alias-input grounding diagnostic worlds and projection utilities (J438).

Deterministic MiniLM synonym pairs projected from 384D to 32D and injected into
familiar J430 MemoryWorld topologies without changing symbolic structure or
scoring truth. No runtime teacher calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from experiments.memory_world import (
    LEAF_IDS,
    PREVIEW_0_ID,
    PREVIEW_1_ID,
    MemoryWorld,
    make_world as _base_make_world,
)

RAW_DIM: int = 384
PROJ_DIM: int = 32
NUM_PAIRS: int = 16
PROJ_SEED: int = 438000
SEED_BASE: int = 439000
UNIT_TOL: float = 1e-3

CONDITIONS: Tuple[str, ...] = ("original", "exact", "alias", "swapped")

PAIRS: Tuple[Tuple[Tuple[str, str], Tuple[str, str]], ...] = (
    (("car", "automobile"), ("dog", "canine")),
    (("sofa", "couch"), ("plane", "aircraft")),
    (("bicycle", "bike"), ("stone", "rock")),
    (("ship", "vessel"), ("child", "kid")),
    (("gift", "present"), ("forest", "woods")),
    (("rabbit", "bunny"), ("road", "street")),
    (("cup", "mug"), ("movie", "film")),
    (("hat", "cap"), ("house", "home")),
    (("book", "volume"), ("ocean", "sea")),
    (("doctor", "physician"), ("shop", "store")),
    (("violin", "fiddle"), ("mountain", "peak")),
    (("garbage", "trash"), ("flower", "blossom")),
    (("infant", "baby"), ("truck", "lorry")),
    (("picture", "photo"), ("coat", "jacket")),
    (("snake", "serpent"), ("chair", "seat")),
    (("sword", "blade"), ("bird", "avian")),
)


def _validate_array(arr: np.ndarray, expected_shape: Tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype != np.float32:
        raise ValueError(f"{name} must be float32, got {arr.dtype}")
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf")
    norms = np.linalg.norm(arr, axis=-1)
    if not np.allclose(norms, 1.0, atol=UNIT_TOL):
        raise ValueError(
            f"{name} vectors must be unit length (tol={UNIT_TOL}), "
            f"got min={norms.min():.6f} max={norms.max():.6f}"
        )
    return arr


def _flat_words() -> list[str]:
    return [
        word
        for pair in PAIRS
        for entity in pair
        for word in entity
    ]


def prepare(path: str | Path) -> np.ndarray:
    """Embed all 64 words once via frozen MiniLM teacher and save FP32 .npy (no overwrite)."""
    from jepa_play.teachers import embed_text

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    words = _flat_words()
    vectors, _ = embed_text("minilm", words)
    raw = np.asarray(vectors, dtype=np.float32).reshape(NUM_PAIRS, 2, 2, RAW_DIM)
    raw = _validate_array(raw, (NUM_PAIRS, 2, 2, RAW_DIM), "raw")
    with out_path.open("xb") as f:
        np.save(f, raw, allow_pickle=False)
    return raw


def load(path: str | Path) -> np.ndarray:
    """Load and validate raw FP32 unit vectors shaped (16, 2, 2, 384)."""
    raw = np.load(Path(path), allow_pickle=False)
    return _validate_array(raw, (NUM_PAIRS, 2, 2, RAW_DIM), "raw")


def project(raw: np.ndarray) -> np.ndarray:
    """Project (16, 2, 2, 384) FP32 vectors to unit-length (16, 2, 2, 32) without centering."""
    raw = _validate_array(raw, (NUM_PAIRS, 2, 2, RAW_DIM), "raw")
    proj_matrix = (
        np.random.default_rng(PROJ_SEED)
        .standard_normal((RAW_DIM, PROJ_DIM))
        .astype(np.float32)
    )
    projected = (raw @ proj_matrix).astype(np.float32)
    norms = np.linalg.norm(projected, axis=-1, keepdims=True)
    if np.any(norms == 0.0) or not np.isfinite(norms).all():
        raise ValueError("projected vectors have zero or non-finite norm")
    return (projected / norms).astype(np.float32)


def make_world(
    projected: np.ndarray,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    condition: str,
) -> MemoryWorld:
    """Build a J430 MemoryWorld with optional canonical/synonym/swapped vectors."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    base = _base_make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    if condition == "original":
        return base

    pair_idx = seed - SEED_BASE
    if not (0 <= pair_idx < NUM_PAIRS):
        raise ValueError(
            f"seed must be in {SEED_BASE}..{SEED_BASE + NUM_PAIRS - 1}, got {seed}"
        )
    projected = _validate_array(projected, (NUM_PAIRS, 2, 2, PROJ_DIM), "projected")

    canon = (projected[pair_idx, 0, 0], projected[pair_idx, 1, 0])
    syn = (projected[pair_idx, 0, 1], projected[pair_idx, 1, 1])

    p_vecs = (canon[0], canon[1]) if order == 0 else (canon[1], canon[0])
    if condition == "exact":
        goal_vec = canon[goal].copy()
    elif condition == "alias":
        goal_vec = syn[goal].copy()
    else:  # condition == "swapped"
        goal_vec = syn[1 - goal].copy()

    node_vecs = dict(base.node_vecs)
    node_vecs[PREVIEW_0_ID] = p_vecs[0].copy()
    node_vecs[PREVIEW_1_ID] = p_vecs[1].copy()
    node_vecs[LEAF_IDS[0]] = p_vecs[0].copy()
    node_vecs[LEAF_IDS[1]] = p_vecs[1].copy()

    return MemoryWorld(
        seed=base.seed,
        delay=base.delay,
        order=base.order,
        goal=base.goal,
        mode=base.mode,
        root_id=base.root_id,
        fork_id=base.fork_id,
        goal_vec=goal_vec,
        goal_leaf_id=base.goal_leaf_id,
        node_vecs=node_vecs,
        edges=base.edges,
        w_vec_to_node=base.w_vec_to_node,
        memory=base.memory,
        budget=base.budget,
    )
