"""Validate and export a private inspection policy archive for live_inspect_replay.

Exports only the active FP32 parameter arrays (p_ prefix) in
``inspect_core.CORE_KEYS + inspect_core.POLICY_KEYS`` order, omitting auxiliary,
EMA target, and optimizer arrays. Never overwrites an existing output directory
and never records filesystem paths in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from experiments import inspect_core

EXPORT_FORMAT = "jepa-play.inspect-policy-export/v1"
NUM_ACTIONS = 5
LOSS_STEPS = 2000

RELEASE_SEED = 11
RELEASE_SOURCE_SHA256 = "af49bf6ab4451d68d1cdcc1c22121a436d8f3f785035dee5795269b15ea53e5e"
RELEASE_ACTIVE_SHA256 = "594a4f1e1f9bafc4a116f5b28e7719acfd7f8329a32674c94b04e77cad8fabc9"

EXPORT_KEYS = tuple(inspect_core.CORE_KEYS) + tuple(inspect_core.POLICY_KEYS)
ALL_MODEL_KEYS = EXPORT_KEYS + tuple(inspect_core.AUX_KEYS)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_spec() -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    ref = inspect_core.init_params(jax.random.PRNGKey(0), width=inspect_core.WIDTH, num_actions=NUM_ACTIONS)
    spec: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    for k in ALL_MODEL_KEYS:
        arr = np.asarray(ref[k])
        spec[f"p_{k}"] = (arr.shape, np.dtype(np.float32))
        if k in inspect_core.predictive.ENCODER_KEYS:
            spec[f"t_{k}"] = (arr.shape, np.dtype(np.float32))
    spec["losses"] = ((LOSS_STEPS,), np.dtype(np.float32))
    return spec


def _validate_archive(data: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    spec = _expected_spec()
    files = list(data.files)
    if len(files) != len(set(files)):
        raise ValueError("Source archive contains duplicate keys")
    actual = set(files)
    expected = set(spec.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Archive keys mismatch: missing={missing} extra={extra}")

    for key, (shape, dtype) in spec.items():
        arr = data[key]
        if arr.dtype != dtype:
            raise ValueError(f"Key {key!r} has dtype {arr.dtype}, expected {dtype}")
        if arr.shape != shape:
            raise ValueError(f"Key {key!r} has shape {arr.shape}, expected {shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Key {key!r} contains non-finite values")

    return {f"p_{k}": np.array(data[f"p_{k}"], dtype=np.float32, copy=True) for k in EXPORT_KEYS}


def export_policy(
    source: Path,
    out: Path,
    *,
    seed: int = RELEASE_SEED,
    expected_source_sha256: str | None = None,
    expected_active_sha256: str | None = None,
) -> dict:
    """Validate source archive and write clean policy NPZ + manifest to a fresh directory."""
    source = Path(source)
    out = Path(out)
    if not source.is_file():
        raise FileNotFoundError(f"Source archive not found: {source}")
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")

    if seed == RELEASE_SEED:
        if expected_source_sha256 not in (None, RELEASE_SOURCE_SHA256) or expected_active_sha256 not in (None, RELEASE_ACTIVE_SHA256):
            raise ValueError("Release digests are fixed")
        if expected_source_sha256 is None:
            expected_source_sha256 = RELEASE_SOURCE_SHA256
        if expected_active_sha256 is None:
            expected_active_sha256 = RELEASE_ACTIVE_SHA256

    source_sha = _sha256_file(source)
    if expected_source_sha256 is not None and source_sha != expected_source_sha256.lower():
        raise ValueError(
            f"Source archive sha256 mismatch: got {source_sha}, expected {expected_source_sha256.lower()}"
        )

    with np.load(source, allow_pickle=False) as data:
        exported = _validate_archive(data)

    param_count = int(sum(arr.size for arr in exported.values()))

    out.mkdir(parents=True, exist_ok=False)
    npz_path = out / f"policy-{seed}.npz"
    np.savez(npz_path, **exported)

    active_sha = _sha256_file(npz_path)
    if expected_active_sha256 is not None and active_sha != expected_active_sha256.lower():
        npz_path.unlink(missing_ok=True)
        out.rmdir()
        raise ValueError(
            f"Exported active NPZ sha256 mismatch: got {active_sha}, expected {expected_active_sha256.lower()}"
        )

    manifest = {
        "format": EXPORT_FORMAT,
        "seed": int(seed),
        "num_actions": NUM_ACTIONS,
        "width": int(inspect_core.WIDTH),
        "dtype": "float32",
        "source_sha256": source_sha,
        "active_npz_sha256": active_sha,
        "active_keys": list(exported.keys()),
        "param_count": param_count,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to source policy NPZ archive")
    parser.add_argument("out", type=Path, help="Fresh output directory (must not exist)")
    parser.add_argument("--seed", type=int, default=RELEASE_SEED, help="Policy seed (default: 11)")
    parser.add_argument("--expected-source-sha256", default=None, help="Expected SHA-256 of source archive")
    parser.add_argument("--expected-active-sha256", default=None, help="Expected SHA-256 of exported active NPZ")
    args = parser.parse_args(argv)
    manifest = export_policy(
        args.source,
        args.out,
        seed=args.seed,
        expected_source_sha256=args.expected_source_sha256,
        expected_active_sha256=args.expected_active_sha256,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
