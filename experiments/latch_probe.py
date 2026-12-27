"""J368-latch-probe: Forced-replay state and margin extraction for J366 latch fits.

Extracts ``h[15]`` after the first frame (step 0) and at echo (step ``d + 1``),
the final inspection logit difference ``logits[1] - logits[2]`` at echo, and the
full sequence of ``d + 2`` unmasked 7-way argmax actions on J361 normal frames.

Runs ``jepa_play.read_action.step`` in highest-precision FP32, once per frame
batched from ``h0``, stepping through all ``d + 2`` frames regardless of earlier
actions (forced replay). No truth columns are passed into ``step`` or emitted in
the trace rows.

Imports ``experiments.echo_latch_fit``, ``experiments.echo_world``, and
``experiments.branch_env`` lazily so the module can be imported and unit-tested
with mocks independently of sibling lanes.

Outputs (written exclusively to ``OUT/`` by CLI):
- ``traces.jsonl``: one JSON object per ``(policy, split, seed, d, order, goal)``
  with exact keys ``policy, split, seed, d, order, goal, first, echo, margin, actions``.
- ``meta.json``: config, seeds, delays, fit seeds, shared-prefix check, and
  parameter fingerprints before/after.

CLI:
    python -m experiments.latch_probe ROOT OUT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import echo_circuit_eval as j361
from jepa_play import read_action

EXPERIMENT_ID: str = "J368-latch-probe"
CAL_SEEDS: Tuple[int, ...] = tuple(range(368000, 368064))  # 64 seeds
TEST_SEEDS: Tuple[int, ...] = tuple(range(369000, 369128))  # 128 seeds
CAL_DELAYS: Tuple[int, ...] = (1, 3)
TEST_DELAYS: Tuple[int, ...] = (1, 2, 3, 6)
FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
ARMS: Tuple[str, str] = ("connected", "disconnected")
ORDERS: Tuple[int, ...] = j361.ORDERS
GOALS: Tuple[int, ...] = j361.GOALS

SIDE_STATE_INDEX: int = 15
INSPECT_1: int = 1
INSPECT_2: int = 2
VALID_ACTIONS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)

ROW_KEYS: Tuple[str, ...] = (
    "policy",
    "split",
    "seed",
    "d",
    "order",
    "goal",
    "first",
    "echo",
    "margin",
    "actions",
)


def _load_echo_latch_fit_load_frozen() -> Callable[[Path | str], Mapping[Tuple[str, int], Mapping[str, jax.Array]]]:
    from experiments import echo_latch_fit

    return echo_latch_fit.load_frozen


def _policy_name(arm: str, fit_seed: int) -> str:
    return f"{arm}-{int(fit_seed)}"


def _fingerprint_params(params: Mapping[str, jax.Array]) -> str:
    """Compute a deterministic SHA-256 fingerprint of a parameter dict."""
    hasher = hashlib.sha256()
    for key in sorted(params.keys()):
        arr = np.asarray(params[key])
        hasher.update(str(key).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(repr(arr.shape).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(np.ascontiguousarray(arr).tobytes())
    return hasher.hexdigest()


def _build_cases(
    split: str,
    seeds: Sequence[int],
    delays: Sequence[int],
    *,
    echo_world: Any,
    branch_env: Any,
) -> List[Tuple[str, int, int, int, int, np.ndarray]]:
    """Build ``(split, seed, d, order, goal, frames)`` tuples for normal frames."""
    cases: List[Tuple[str, int, int, int, int, np.ndarray]] = []
    for seed in seeds:
        seed_i = int(seed)
        for d in delays:
            d_i = int(d)
            for order in ORDERS:
                order_i = int(order)
                for goal in GOALS:
                    goal_i = int(goal)
                    frames = j361._build_frames(
                        seed_i,
                        d_i,
                        order_i,
                        goal_i,
                        stress=False,
                        echo_world=echo_world,
                        branch_env=branch_env,
                    )
                    cases.append((split, seed_i, d_i, order_i, goal_i, frames))
    return cases


def _check_shared_prefix(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Verify identical actions on shared prefixes ``0..d1`` within each split."""
    grouped: Dict[Tuple[str, str, int, int, int], List[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["policy"]),
            str(row["split"]),
            int(row["seed"]),
            int(row["order"]),
            int(row["goal"]),
        )
        grouped.setdefault(key, []).append(row)

    checked_pairs = 0
    violations = 0
    for group in grouped.values():
        group_sorted = sorted(group, key=lambda r: int(r["d"]))
        for i in range(len(group_sorted)):
            for j in range(i + 1, len(group_sorted)):
                r1, r2 = group_sorted[i], group_sorted[j]
                shared_steps = int(r1["d"]) + 1
                a1, a2 = r1["actions"], r2["actions"]
                checked_pairs += 1
                for step_idx in range(shared_steps):
                    if int(a1[step_idx]) != int(a2[step_idx]):
                        violations += 1
                        break

    return {
        "checked_pairs": checked_pairs,
        "violations": violations,
        "passed": violations == 0,
    }


def _check_coverage(
    rows: Sequence[Mapping[str, Any]],
    policies: Sequence[str],
    cal_seeds: Sequence[int],
    test_seeds: Sequence[int],
) -> None:
    """Verify exact row coverage and exact schema for every emitted row."""
    expected: set[Tuple[str, str, int, int, int, int]] = set()
    for p in policies:
        for s in cal_seeds:
            for d in CAL_DELAYS:
                for o in ORDERS:
                    for g in GOALS:
                        expected.add((p, "cal", int(s), int(d), int(o), int(g)))
        for s in test_seeds:
            for d in TEST_DELAYS:
                for o in ORDERS:
                    for g in GOALS:
                        expected.add((p, "test", int(s), int(d), int(o), int(g)))

    seen: set[Tuple[str, str, int, int, int, int]] = set()
    for row in rows:
        if tuple(row.keys()) != ROW_KEYS:
            raise ValueError(f"Row keys mismatch: {tuple(row.keys())} != {ROW_KEYS}")
        key = (
            str(row["policy"]),
            str(row["split"]),
            int(row["seed"]),
            int(row["d"]),
            int(row["order"]),
            int(row["goal"]),
        )
        if key not in expected:
            raise ValueError(f"Unexpected row key: {key}")
        if key in seen:
            raise ValueError(f"Duplicate row key: {key}")
        seen.add(key)

        expected_len = int(row["d"]) + 2
        actions = row["actions"]
        if not isinstance(actions, list) or len(actions) != expected_len:
            raise ValueError(f"Invalid actions length for {key}: {len(actions)} != {expected_len}")
        for a in actions:
            if not isinstance(a, int) or isinstance(a, bool) or a not in VALID_ACTIONS:
                raise ValueError(f"Invalid action {a!r} for {key}")
        for field in ("first", "echo", "margin"):
            val = row[field]
            if not isinstance(val, float) or not math.isfinite(val):
                raise ValueError(f"Non-finite or non-float {field}={val!r} for {key}")

    missing = expected - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} probe rows")


def _extract_forced_replay(
    policy_name: str,
    params: Mapping[str, jax.Array],
    cases: Sequence[Tuple[str, int, int, int, int, np.ndarray]],
) -> List[Dict[str, Any]]:
    """Run batched forced replay through echo for a single policy."""
    if not cases:
        return []

    n = len(cases)
    for _split, _seed, d, _order, _goal, frames in cases:
        expected_shape = (int(d) + 2, read_action.OBS_DIM)
        if frames.shape != expected_shape:
            raise ValueError(f"Expected frames shape {expected_shape}, got {frames.shape}")

    max_calls = max(int(c[2]) + 2 for c in cases)
    actions_acc: List[List[int]] = [[] for _ in range(n)]
    first_vals: List[Optional[float]] = [None] * n
    echo_vals: List[Optional[float]] = [None] * n
    margin_vals: List[Optional[float]] = [None] * n

    h0_single = jnp.asarray(params["h0"], dtype=jnp.float32)
    h_active = jnp.broadcast_to(h0_single, (n, read_action.STATE_DIM))
    active_idx = list(range(n))

    with jax.default_matmul_precision("highest"):
        for step_idx in range(max_calls):
            if not active_idx:
                break
            obs_batch = np.stack([cases[i][5][step_idx] for i in active_idx], axis=0)
            obs_jax = jnp.asarray(obs_batch, dtype=jnp.float32)
            out = read_action.step(params, obs_jax, h_active)

            logits_np = np.asarray(out.logits, dtype=np.float32)
            actions_np = np.asarray(out.action, dtype=np.int32)
            state_np = np.asarray(out.state, dtype=np.float32)

            if (
                not np.isfinite(logits_np).all()
                or not np.isfinite(state_np).all()
            ):
                raise ValueError(f"Nonfinite policy output for {policy_name} at step {step_idx}")

            next_active_idx: List[int] = []
            keep_rows: List[int] = []
            for row_i, case_i in enumerate(active_idx):
                d_i = int(cases[case_i][2])
                echo_step = d_i + 1
                a = int(actions_np[row_i])
                actions_acc[case_i].append(a)
                if step_idx == 0:
                    first_vals[case_i] = float(state_np[row_i, SIDE_STATE_INDEX])
                if step_idx == echo_step:
                    echo_vals[case_i] = float(state_np[row_i, SIDE_STATE_INDEX])
                    margin_vals[case_i] = float(logits_np[row_i, INSPECT_1]) - float(
                        logits_np[row_i, INSPECT_2]
                    )
                else:
                    next_active_idx.append(case_i)
                    keep_rows.append(row_i)

            active_idx = next_active_idx
            if active_idx:
                h_active = out.state[jnp.asarray(keep_rows, dtype=jnp.int32)]

    rows: List[Dict[str, Any]] = []
    for i, (split, seed, d, order, goal, _frames) in enumerate(cases):
        first_v = first_vals[i]
        echo_v = echo_vals[i]
        margin_v = margin_vals[i]
        if first_v is None or echo_v is None or margin_v is None:
            raise RuntimeError(f"Incomplete extraction for {policy_name} case {i}")
        rows.append(
            {
                "policy": policy_name,
                "split": str(split),
                "seed": int(seed),
                "d": int(d),
                "order": int(order),
                "goal": int(goal),
                "first": first_v,
                "echo": echo_v,
                "margin": margin_v,
                "actions": actions_acc[i],
            }
        )
    return rows


def _collect_with_meta(
    root: Path | str,
    cal_seeds: Sequence[int] = CAL_SEEDS,
    test_seeds: Sequence[int] = TEST_SEEDS,
    *,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    load_frozen: Optional[Callable[[Path | str], Mapping[Tuple[str, int], Mapping[str, jax.Array]]]] = None,
    echo_world: Any = None,
    branch_env: Any = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run probe extraction and return ``(rows, meta)``."""
    cal_seed_list = [int(s) for s in cal_seeds]
    test_seed_list = [int(s) for s in test_seeds]
    fit_seed_list = [int(fs) for fs in fit_seeds]

    if not cal_seed_list or len(set(cal_seed_list)) != len(cal_seed_list):
        raise ValueError("cal_seeds must be nonempty and unique")
    if not test_seed_list or len(set(test_seed_list)) != len(test_seed_list):
        raise ValueError("test_seeds must be nonempty and unique")
    if set(cal_seed_list) & set(test_seed_list):
        raise ValueError("cal_seeds and test_seeds must be disjoint")
    if not fit_seed_list or len(set(fit_seed_list)) != len(fit_seed_list):
        raise ValueError("fit_seeds must be nonempty and unique")

    root_path = Path(root)
    load_frozen_fn = load_frozen if load_frozen is not None else _load_echo_latch_fit_load_frozen()
    ew = echo_world if echo_world is not None else j361._load_echo_world()
    be = branch_env if branch_env is not None else j361._load_branch_env()

    frozen = load_frozen_fn(root_path)
    if not isinstance(frozen, Mapping):
        raise ValueError("load_frozen(root) must return a mapping of (arm, seed) -> params")

    policies: List[Tuple[str, Mapping[str, jax.Array]]] = []
    for fs in fit_seed_list:
        for arm in ARMS:
            key = (arm, fs)
            if key not in frozen:
                raise KeyError(f"Missing frozen parameters for {key!r} in {root_path}")
            policies.append((_policy_name(arm, fs), frozen[key]))

    fingerprints_before: Dict[str, str] = {
        name: _fingerprint_params(params) for name, params in policies
    }

    cases = _build_cases("cal", cal_seed_list, CAL_DELAYS, echo_world=ew, branch_env=be) + _build_cases(
        "test", test_seed_list, TEST_DELAYS, echo_world=ew, branch_env=be
    )

    rows: List[Dict[str, Any]] = []
    for name, params in policies:
        rows.extend(_extract_forced_replay(name, params, cases))

    fingerprints_after: Dict[str, str] = {
        name: _fingerprint_params(params) for name, params in policies
    }
    if fingerprints_before != fingerprints_after:
        raise RuntimeError("Frozen parameter fingerprints changed during extraction")

    policy_names = [name for name, _ in policies]
    _check_coverage(rows, policy_names, cal_seed_list, test_seed_list)
    prefix_check = _check_shared_prefix(rows)
    if not prefix_check["passed"]:
        raise RuntimeError(
            f"Shared-prefix action mismatch detected: {prefix_check['violations']} violations"
        )

    meta: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "root": str(root_path),
        "cal_seeds": cal_seed_list,
        "test_seeds": test_seed_list,
        "cal_delays": list(CAL_DELAYS),
        "test_delays": list(TEST_DELAYS),
        "fit_seeds": fit_seed_list,
        "arms": list(ARMS),
        "orders": list(ORDERS),
        "goals": list(GOALS),
        "policy_names": policy_names,
        "side_state_index": SIDE_STATE_INDEX,
        "row_keys": list(ROW_KEYS),
        "num_rows": len(rows),
        "fingerprints_before": fingerprints_before,
        "fingerprints_after": fingerprints_after,
        "fingerprints_unchanged": True,
        "shared_prefix_check": prefix_check,
    }
    return rows, meta


def collect(
    root: Path | str,
    cal_seeds: Sequence[int] = CAL_SEEDS,
    test_seeds: Sequence[int] = TEST_SEEDS,
    load_frozen: Optional[Callable[[Path | str], Mapping[Tuple[str, int], Mapping[str, jax.Array]]]] = None,
) -> List[Dict[str, Any]]:
    """Collect forced-replay latch probe rows for all frozen J366 policies."""
    rows, _meta = _collect_with_meta(
        root,
        cal_seeds=cal_seeds,
        test_seeds=test_seeds,
        load_frozen=load_frozen,
    )
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J368-latch-probe forced-replay extraction")
    parser.add_argument("root", help="Directory containing frozen J366 arms")
    parser.add_argument("out", help="Output directory (must not exist)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    rows, meta = _collect_with_meta(
        args.root,
        cal_seeds=CAL_SEEDS,
        test_seeds=TEST_SEEDS,
    )
    meta["out_dir"] = str(out_dir)

    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / "traces.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
