"""J389-chain-shorten: Matched frame-shortening intervention for Gate B chains.

Reads archived expert inputs from ``inputs.json.gz`` (line JSON with hex FP32
frames), verifies frozen carry parameter fingerprints against ``summary.json``
before reading inputs, and runs teacher-forced single-sample JIT evaluation
with continuous hidden-state carry across E1 -> E2.

Variants:
  - ``original``: both schedules (2,1) and (3,3) as archived
  - ``short1``:   only original (3,3) keys; removes E1 frame index 4 (third neutral)
  - ``short2``:   only original (3,3) keys; removes E2 frame index 4 (third neutral)
  - ``both``:     only original (3,3) keys; removes frame index 4 in both E1 and E2

CLI:
  python -m experiments.chain_shorten \\
      --inputs .data/j384/eval/inputs.json.gz \\
      --root .data/j384/first \\
      --summary .data/j384/eval/summary.json \\
      --out NEW_DIR
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import read_action

EXPERIMENT_ID: str = "J389-chain-shorten"
DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
OBS_DIM: int = 78
REMOVE_FRAME_INDEX: int = 4
TARGET_SCHEDULE: Tuple[int, int] = (3, 3)

CaseKey = Tuple[int, int, int, int, int, int, int]


def _load_chain_fit() -> Any:
    return importlib.import_module("experiments.chain_fit")


def _make_jit_step(
    params: Dict[str, Any],
) -> Callable[[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """Return a JIT-compiled FP32 single-sample step function matching chain_rollout."""
    jnp_params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}

    @jax.jit
    def _step(
        obs_vec: jnp.ndarray, state: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        out = read_action.step(jnp_params, obs_vec, state)
        return out.state, out.action, out.margin

    return _step


def phase_for_step(t: int, d: int) -> str:
    """Return phase label for zero-based step index ``t`` with effective delay ``d``."""
    t_i = int(t)
    d_i = int(d)
    if t_i == 0:
        return "root"
    if t_i == 1:
        return "second_preview"
    if 2 <= t_i <= d_i + 1:
        return "delay"
    if t_i == d_i + 2:
        return "fork"
    if t_i == d_i + 3:
        return "terminal"
    raise ValueError(f"Step index t={t_i} out of range for effective delay d={d_i}")


def expert_actions(d: int, side: int, missing: int) -> List[int]:
    """Return expert action sequence [1]*(d+2) + [1+side, 4+missing]."""
    return [1] * (int(d) + 2) + [1 + int(side), 4 + int(missing)]


def decode_frame_hex(hex_str: str, obs_dim: int = OBS_DIM) -> np.ndarray:
    """Decode a hex-encoded FP32 observation vector."""
    raw = bytes.fromhex(hex_str)
    arr = np.frombuffer(raw, dtype=np.float32)
    if arr.shape != (obs_dim,):
        raise ValueError(f"Expected FP32 frame of shape ({obs_dim},), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Decoded frame contains non-finite values")
    return arr.copy()


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")


def apply_variant(
    frames_e1: Sequence[np.ndarray],
    frames_e2: Sequence[np.ndarray],
    d1: int,
    d2: int,
    variant: str,
) -> Tuple[List[np.ndarray], List[np.ndarray], int, int]:
    """Return modified (e1_frames, e2_frames, eff_d1, eff_d2) without mutating inputs."""
    if variant == "original":
        return list(frames_e1), list(frames_e2), int(d1), int(d2)
    if (int(d1), int(d2)) != TARGET_SCHEDULE:
        raise ValueError(f"Variant {variant!r} is only valid for original schedule {TARGET_SCHEDULE}")

    def _drop_idx4(seq: Sequence[np.ndarray]) -> List[np.ndarray]:
        if len(seq) <= REMOVE_FRAME_INDEX:
            raise ValueError(
                f"Cannot remove frame index {REMOVE_FRAME_INDEX} from sequence of length {len(seq)}"
            )
        return [f for idx, f in enumerate(seq) if idx != REMOVE_FRAME_INDEX]

    if variant == "short1":
        return _drop_idx4(frames_e1), list(frames_e2), int(d1) - 1, int(d2)
    if variant == "short2":
        return list(frames_e1), _drop_idx4(frames_e2), int(d1), int(d2) - 1
    if variant == "both":
        return _drop_idx4(frames_e1), _drop_idx4(frames_e2), int(d1) - 1, int(d2) - 1
    raise ValueError(f"Unknown variant: {variant!r}")


def variants_for_schedule(d1: int, d2: int) -> Tuple[str, ...]:
    if (int(d1), int(d2)) == TARGET_SCHEDULE:
        return ("original", "short1", "short2", "both")
    return ("original",)


def load_inputs(
    inputs_path: Path,
    *,
    obs_dim: int = OBS_DIM,
) -> List[Tuple[CaseKey, List[np.ndarray], List[np.ndarray]]]:
    """Load and validate archived inputs.json.gz (exact keys, no duplicates)."""
    records: List[Tuple[CaseKey, List[np.ndarray], List[np.ndarray]]] = []
    seen_keys: set[CaseKey] = set()
    with gzip.open(inputs_path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "key" not in obj or "frames" not in obj:
                raise ValueError(f"Line {line_no}: missing 'key' or 'frames'")
            raw_key = obj["key"]
            if len(raw_key) != 7:
                raise ValueError(f"Line {line_no}: expected 7-element key, got {raw_key!r}")
            key: CaseKey = tuple(int(x) for x in raw_key)  # type: ignore[assignment]
            if key in seen_keys:
                raise ValueError(f"Duplicate key in inputs: {key}")
            seen_keys.add(key)

            raw_frames = obj["frames"]
            if len(raw_frames) != 2:
                raise ValueError(f"Line {line_no}: expected 2 episode frame lists")
            _, d1, d2, _, _, _, _ = key
            e1 = [decode_frame_hex(h, obs_dim=obs_dim) for h in raw_frames[0]]
            e2 = [decode_frame_hex(h, obs_dim=obs_dim) for h in raw_frames[1]]
            if len(e1) != d1 + 4 or len(e2) != d2 + 4:
                raise ValueError(
                    f"Key {key}: expected frame lengths ({d1 + 4}, {d2 + 4}), "
                    f"got ({len(e1)}, {len(e2)})"
                )
            records.append((key, e1, e2))
    if not records:
        raise ValueError(f"No records found in {inputs_path}")
    return records


def evaluate_variant(
    arm: str,
    key: CaseKey,
    variant: str,
    frames_e1: Sequence[np.ndarray],
    frames_e2: Sequence[np.ndarray],
    jit_step: Callable[[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]],
    h0: jnp.ndarray,
) -> Dict[str, Any]:
    """Teacher-force packed frames in order with continuous carry; return row dict."""
    _, d1, d2, s1, m1, s2, m2 = (int(x) for x in key)
    e1_frames, e2_frames, eff_d1, eff_d2 = apply_variant(frames_e1, frames_e2, d1, d2, variant)
    exp_e1 = expert_actions(eff_d1, s1, m1)
    exp_e2 = expert_actions(eff_d2, s2, m2)

    state = h0
    first_error: Optional[Dict[str, Any]] = None

    for ep_idx, (ep_frames, ep_exp, eff_d) in enumerate(
        ((e1_frames, exp_e1, eff_d1), (e2_frames, exp_e2, eff_d2)), start=1
    ):
        for t, (frame, expected) in enumerate(zip(ep_frames, ep_exp)):
            state, action_arr, _ = jit_step(jnp.asarray(frame, dtype=jnp.float32), state)
            actual = int(action_arr)
            if first_error is None and actual != expected:
                first_error = {
                    "episode": ep_idx,
                    "t": t,
                    "phase": phase_for_step(t, eff_d),
                    "expected": int(expected),
                    "actual": actual,
                }
        if first_error is not None:
            break

    return {
        "arm": arm,
        "key": [int(x) for x in key],
        "variant": variant,
        "first_error": first_error,
    }


def run_shorten(
    inputs_path: Path,
    root: Path,
    summary_path: Path,
    out_dir: Path,
    *,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    load_frozen_fn: Optional[Callable[[Path, str, int], Dict[str, Any]]] = None,
    fingerprint_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    make_jit_step_fn: Optional[Callable[[Dict[str, Any]], Any]] = None,
    obs_dim: int = OBS_DIM,
) -> Dict[str, Any]:
    """Verify fingerprints before reading inputs, evaluate all variants, write rows.jsonl.gz."""
    inputs_path = Path(inputs_path)
    root = Path(root)
    summary_path = Path(summary_path)
    out_dir = Path(out_dir)

    _refuse_overwrite(out_dir)

    canonical = load_frozen_fn is None
    if canonical and tuple(fit_seeds) != tuple(DEFAULT_FIT_SEEDS):
        raise ValueError("all carry fits required")
    if canonical:
        load_frozen_fn = _load_chain_fit().load_frozen
    if fingerprint_fn is None:
        fingerprint_fn = read_action.param_fingerprint
    if make_jit_step_fn is None:
        make_jit_step_fn = _make_jit_step

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_fps = summary.get("fingerprints", {})

    # Load all frozen carry arms and verify fingerprints BEFORE reading inputs.
    arm_specs: List[Tuple[str, Any, jnp.ndarray]] = []
    verified_fps: Dict[str, str] = {}
    for fseed in fit_seeds:
        arm = f"carry_{int(fseed)}"
        if arm not in expected_fps:
            raise ValueError(f"Missing fingerprint for {arm!r} in {summary_path}")
        params = load_frozen_fn(root, "carry", int(fseed))
        read_action.validate_params(params)
        actual_fp = fingerprint_fn(params)
        if actual_fp != expected_fps[arm]:
            raise ValueError(
                f"Fingerprint mismatch for {arm!r}: expected {expected_fps[arm]}, got {actual_fp}"
            )
        verified_fps[arm] = actual_fp
        jit_step = make_jit_step_fn(params)
        h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
        arm_specs.append((arm, jit_step, h0))

    records = load_inputs(inputs_path, obs_dim=obs_dim)

    if canonical:
        grid = {(i, d, e, *bits) for i in range(32) for d, e in ((2, 1), (3, 3))
                for bits in itertools.product(range(2), repeat=4)}
        if {k for k, _, _ in records} != grid or (summary["seed"], summary["n"],
                summary["held_out"]) != (386000, 32, True):
            raise ValueError("unexpected archive grid or split")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl.gz"
    row_count = 0
    with gzip.open(rows_path, "wt", encoding="utf-8") as gz_out:
        for key, e1, e2 in records:
            _, d1, d2, _, _, _, _ = key
            for variant in variants_for_schedule(d1, d2):
                for arm, jit_step, h0 in arm_specs:
                    row = evaluate_variant(arm, key, variant, e1, e2, jit_step, h0)
                    gz_out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    row_count += 1

    report = {
        "experiment_id": EXPERIMENT_ID,
        "rows_path": str(rows_path),
        "num_inputs": len(records),
        "num_rows": row_count,
        "fingerprints": verified_fps,
    }
    (out_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J389 matched frame-shortening intervention")
    parser.add_argument("--inputs", type=Path, required=True, help="Path to inputs.json.gz")
    parser.add_argument("--root", type=Path, required=True, help="Directory with frozen carry params")
    parser.add_argument("--summary", type=Path, required=True, help="Path to summary.json with fingerprints")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--fit-seeds", type=int, nargs="+", default=list(DEFAULT_FIT_SEEDS))
    args = parser.parse_args(argv)

    jax.config.update("jax_default_matmul_precision", "highest")
    run_shorten(
        args.inputs,
        args.root,
        args.summary,
        args.out,
        fit_seeds=args.fit_seeds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
