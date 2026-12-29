"""Multi-token name-world dataset builder (J702).

Builds four paired evaluation datasets (``exact``, ``alternate``, ``shuffled``,
``random``) using first-form training capital/adjective SVD projection from
``experiments.multitoken.data``, reusing ``experiments.predictive_world.build``
for pre-fork layouts and labels and ``experiments.mixed_world.mix_pairs`` for
ordered preview consequences.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

from experiments import mixed_world, multitoken, predictive_world

VEC_DIM: int = 32
SEEDS: Tuple[int, ...] = tuple(range(702000, 702023))
DELAYS: Tuple[int, ...] = (1, 3)
LAYOUTS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("exact", "alternate", "shuffled", "random")
REQUIRED_RETAINED: int = 46
PERM_SEED: int = 702
RANDOM_SEED: int = 703
SHUFFLE_ROLL: int = 2
EXPECTED_KEYS: Tuple[str, ...] = (
    "x",
    "mask",
    "future",
    "goals",
    "labels",
    "seed",
    "delay",
    "layout",
    "order",
)


def _unit_f64(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norm == 0) or not np.all(np.isfinite(norm)):
        raise ValueError("Cannot normalize zero or non-finite vector")
    return arr / norm


def _pool_form(seq: Sequence[int], vectors: Mapping[int, np.ndarray]) -> np.ndarray:
    """Unit-normalize each token piece, average, and unit-normalize in float64."""
    if len(seq) == 0:
        raise ValueError("Token sequence must be non-empty")
    piece_vecs = np.stack([np.asarray(vectors[int(i)], dtype=np.float64) for i in seq], axis=0)
    return _unit_f64(_unit_f64(piece_vecs).mean(axis=0))


def fit_svd_projection(train_rows: np.ndarray, out_dim: int = VEC_DIM) -> Tuple[np.ndarray, np.ndarray]:
    """Fit centered thin SVD in CPU NumPy float64 with canonical sign orientation.

    Each returned right singular vector has its largest-magnitude coordinate positive.
    """
    mat = np.asarray(train_rows, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D training matrix, got shape {mat.shape}")
    if mat.shape[0] < out_dim or mat.shape[1] < out_dim:
        raise ValueError(f"Need at least {out_dim} rows and cols for SVD, got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Training matrix contains non-finite values")

    mean = mat.mean(axis=0)
    centered = mat - mean
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:out_dim].copy()
    for i in range(basis.shape[0]):
        idx = int(np.argmax(np.abs(basis[i])))
        if basis[i, idx] < 0.0:
            basis[i] = -basis[i]
    return mean, basis


def _project_f32(vec: np.ndarray, mean: np.ndarray, basis: np.ndarray) -> np.ndarray:
    proj = (np.asarray(vec, dtype=np.float64) - mean) @ basis.T
    return _unit_f64(proj).astype(np.float32)


def _select_retained_countries(
    pieces: Mapping[str, Sequence[Sequence[int]]],
    training: Sequence[Sequence[str]],
    groups: Sequence[Sequence[str]],
) -> list[str]:
    """Filter eligible test countries and greedily retain disjoint two-form unions."""
    train_first_ids: set[int] = set()
    for row in training:
        for col in range(4):
            word = row[col]
            if word == "-":
                continue
            train_first_ids.update(int(i) for i in pieces[word][0])

    seen_countries: set[str] = set()
    eligible: list[Tuple[str, set[int]]] = []
    for row in groups:
        country = row[0]
        if country in seen_countries:
            raise ValueError(f"Duplicate test country identity: {country}")
        seen_countries.add(country)

        seqs = pieces[country]
        if len(seqs) < 2:
            continue
        f0 = {int(i) for i in seqs[0]}
        f1 = {int(i) for i in seqs[1]}
        if not f0.isdisjoint(train_first_ids):
            continue
        if not f1.isdisjoint(train_first_ids):
            continue
        if not f0.isdisjoint(f1):
            continue
        eligible.append((country, f0 | f1))

    rng = np.random.default_rng(PERM_SEED)
    perm = rng.permutation(len(eligible))
    used_ids: set[int] = set()
    retained: list[str] = []
    for idx in perm:
        country, union_ids = eligible[int(idx)]
        if union_ids.isdisjoint(used_ids):
            retained.append(country)
            used_ids.update(union_ids)

    if len(retained) != REQUIRED_RETAINED:
        raise ValueError(f"Expected {REQUIRED_RETAINED} retained countries, got {len(retained)}")
    return retained


def _validate_dataset(name: str, ds: Mapping[str, np.ndarray], expected_n: int) -> None:
    if set(ds.keys()) != set(EXPECTED_KEYS):
        raise ValueError(f"{name}: keys mismatch {sorted(ds.keys())} != {sorted(EXPECTED_KEYS)}")
    for key in EXPECTED_KEYS:
        arr = ds[key]
        if arr.shape[0] != expected_n:
            raise ValueError(f"{name}[{key}]: expected {expected_n} rows, got {arr.shape[0]}")
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"{name}[{key}]: contains non-finite values")


def _build_mode_dataset(
    base: Mapping[str, np.ndarray],
    form0_rows: np.ndarray,
    goal_rows: np.ndarray,
) -> Dict[str, np.ndarray]:
    n = base["x"].shape[0]
    x = base["x"].copy()
    mask = base["mask"].copy()
    future = np.zeros_like(base["future"], dtype=np.float32)
    goals = np.zeros_like(base["goals"], dtype=np.float32)
    labels = base["labels"].copy()
    seed = base["seed"].copy()
    delay = base["delay"].copy()
    layout = base["layout"].copy()
    order = base["order"].copy()

    pair_form0 = form0_rows.reshape(-1, 2, VEC_DIM)
    pair_goals = goal_rows.reshape(-1, 2, VEC_DIM)
    seed_base = SEEDS[0]

    for idx in range(n):
        pair_idx = int(seed[idx]) - seed_base
        lay = int(layout[idx])
        ord_idx = int(order[idx])
        p0 = pair_form0[pair_idx]
        ordered = p0 if ord_idx == 0 else p0[::-1]
        x[idx, 1 + lay] = ordered[0]
        x[idx, 2 + lay] = ordered[1]
        future[idx] = mixed_world.mix_pairs(ordered)
        goals[idx] = pair_goals[pair_idx]

    return {
        "x": x,
        "mask": mask,
        "future": future,
        "goals": goals,
        "labels": labels,
        "seed": seed,
        "delay": delay,
        "layout": layout,
        "order": order,
    }


def prepare(data_root: str | Path) -> Dict[str, Dict[str, np.ndarray]]:
    """Prepare all four J702 name-world datasets from ``data_root``."""
    pieces, vectors, training, groups = multitoken.data(Path(data_root))

    train_vecs = []
    for row in training:
        train_vecs.append(_pool_form(pieces[row[1]][0], vectors))
        train_vecs.append(_pool_form(pieces[row[2]][0], vectors))
    train_mat = np.stack(train_vecs, axis=0)
    mean, basis = fit_svd_projection(train_mat, out_dim=VEC_DIM)

    retained = _select_retained_countries(pieces, training, groups)
    form0_rows = np.stack(
        [_project_f32(_pool_form(pieces[c][0], vectors), mean, basis) for c in retained],
        axis=0,
    )
    form1_rows = np.stack(
        [_project_f32(_pool_form(pieces[c][1], vectors), mean, basis) for c in retained],
        axis=0,
    )
    shuffled_rows = np.roll(form1_rows, shift=SHUFFLE_ROLL, axis=0)
    rng_rand = np.random.default_rng(RANDOM_SEED)
    random_rows = _unit_f64(rng_rand.standard_normal(form1_rows.shape)).astype(np.float32)

    base = predictive_world.build(SEEDS, DELAYS, LAYOUTS)
    expected_n = len(SEEDS) * len(DELAYS) * len(LAYOUTS) * 2
    mode_goals = {
        "exact": form0_rows,
        "alternate": form1_rows,
        "shuffled": shuffled_rows,
        "random": random_rows,
    }

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for mode in MODES:
        ds = _build_mode_dataset(base, form0_rows, mode_goals[mode])
        _validate_dataset(mode, ds, expected_n)
        out[mode] = ds
    return out


def pack(data_root: str | Path, out_dir: str | Path) -> None:
    """Write ``OUT/{mode}.npz`` containing numeric arrays only (no names or IDs)."""
    datasets = prepare(data_root)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        np.savez(target / f"{mode}.npz", **datasets[mode])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare J702 name-world datasets.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_pack = sub.add_parser("pack", help="Write OUT/{mode}.npz numeric arrays only.")
    p_pack.add_argument("--data-root", type=Path, required=True)
    p_pack.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "pack":
        pack(args.data_root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
