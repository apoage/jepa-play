"""Evaluation panel helpers for cross-form projection choice (J744).

Provides:
- ``pack(first, alternate, out_dir)``: builds and writes the four J702
  ``name_world`` evaluation datasets (``exact``, ``alternate``, ``shuffled``,
  ``random``) from caller-supplied ordered ``(46, 32)`` finite unit float32
  arrays, without fitting or SVD, rejecting overwrite.
- ``raw_cosine(first, alternate)``: counts strict passing groups out of 92
  for arbitrary-width ``(46, D)`` finite unit arrays via nearest cosine per
  goal in each adjacent pair (ties fail; both goals and x4 delay/layout cells
  required).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from experiments import predictive_world
from experiments.name_world import (
    REQUIRED_RETAINED as N_ENTITIES, VEC_DIM, SEEDS, DELAYS, LAYOUTS, MODES,
    RANDOM_SEED, SHUFFLE_ROLL, EXPECTED_KEYS, _unit_f64, _validate_dataset,
    _build_mode_dataset,
)

UNIT_TOL = 1e-4


def _validate_unit_rows(name: str, arr: np.ndarray, *, tol: float = UNIT_TOL) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: contains non-finite values")
    norms = np.linalg.norm(np.asarray(arr, dtype=np.float64), axis=-1)
    if not np.allclose(norms, 1.0, atol=tol, rtol=0.0):
        max_err = float(np.max(np.abs(norms - 1.0))) if norms.size else float("inf")
        raise ValueError(f"{name}: rows must be unit-normalized (max |norm-1|={max_err:.3e})")


def _validate_pack_inputs(first: np.ndarray, alternate: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    f0 = np.asarray(first)
    f1 = np.asarray(alternate)
    for name, arr in (("first", f0), ("alternate", f1)):
        if arr.dtype != np.float32:
            raise ValueError(f"{name}: expected float32 dtype, got {arr.dtype}")
        if arr.shape != (N_ENTITIES, VEC_DIM):
            raise ValueError(
                f"{name}: expected shape {(N_ENTITIES, VEC_DIM)}, got {arr.shape}"
            )
        _validate_unit_rows(name, arr)
    return f0, f1


def _validate_cosine_inputs(
    first: np.ndarray, alternate: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    f0 = np.asarray(first)
    f1 = np.asarray(alternate)
    for name, arr in (("first", f0), ("alternate", f1)):
        if arr.ndim != 2 or arr.shape[0] != N_ENTITIES or arr.shape[1] < 1:
            raise ValueError(
                f"{name}: expected shape ({N_ENTITIES}, D) with D >= 1, got {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.floating):
            raise ValueError(f"{name}: expected floating dtype, got {arr.dtype}")
        _validate_unit_rows(name, arr)
    if f0.shape[1] != f1.shape[1]:
        raise ValueError(
            f"Width mismatch: first has D={f0.shape[1]}, alternate has D={f1.shape[1]}"
        )
    return f0, f1


def pack(
    first: np.ndarray,
    alternate: np.ndarray,
    out_dir: str | Path,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Write the four J702 ``name_world`` ``.npz`` files into ``out_dir``.

    Rejects overwriting if any ``{mode}.npz`` file already exists in ``out_dir``.
    """
    form0_rows, form1_rows = _validate_pack_inputs(first, alternate)

    target = Path(out_dir)
    existing = [target / f"{mode}.npz" for mode in MODES if (target / f"{mode}.npz").exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing dataset file(s): {[str(p) for p in existing]}"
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

    datasets: Dict[str, Dict[str, np.ndarray]] = {}
    for mode in MODES:
        ds = _build_mode_dataset(base, form0_rows, mode_goals[mode])
        _validate_dataset(mode, ds, expected_n)
        datasets[mode] = ds

    target.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        np.savez(target / f"{mode}.npz", **datasets[mode])
    return datasets


def raw_cosine(first: np.ndarray, alternate: np.ndarray) -> int:
    """Count strict passing groups out of 92 via nearest cosine in each adjacent pair.

    Each adjacent pair ``(2p, 2p+1)`` must have both alternate goals strictly
    prefer their matching first-form vector by cosine similarity (ties fail).
    Each passing pair contributes ``len(DELAYS) * len(LAYOUTS) == 4`` groups.
    """
    f0, f1 = _validate_cosine_inputs(first, alternate)
    p0 = np.asarray(f0, dtype=np.float64).reshape(N_ENTITIES // 2, 2, -1)
    p1 = np.asarray(f1, dtype=np.float64).reshape(N_ENTITIES // 2, 2, -1)

    n0 = np.linalg.norm(p0, axis=-1)
    n1 = np.linalg.norm(p1, axis=-1)

    # goal 0 (p1[:, 0]) must strictly prefer p0[:, 0] over p0[:, 1]
    c00 = np.sum(p0[:, 0] * p1[:, 0], axis=-1) / (n0[:, 0] * n1[:, 0])
    c10 = np.sum(p0[:, 1] * p1[:, 0], axis=-1) / (n0[:, 1] * n1[:, 0])
    ok_g0 = np.isfinite(c00) & np.isfinite(c10) & (c00 > c10)

    # goal 1 (p1[:, 1]) must strictly prefer p0[:, 1] over p0[:, 0]
    c11 = np.sum(p0[:, 1] * p1[:, 1], axis=-1) / (n0[:, 1] * n1[:, 1])
    c01 = np.sum(p0[:, 0] * p1[:, 1], axis=-1) / (n0[:, 0] * n1[:, 1])
    ok_g1 = np.isfinite(c11) & np.isfinite(c01) & (c11 > c01)

    passed_pairs = int(np.sum(ok_g0 & ok_g1))
    return passed_pairs * len(DELAYS) * len(LAYOUTS)
