"""J349-probe-rollout: Batched frozen rollout over J348 paired sensor tasks.

Evaluates frozen J346 recurrent policies (``observed-*``, ``shuffled-*``),
their paired boundary-reset control (``reset-*`` using ``observed`` weights
with ``h0`` immediately before the second stream only), and two script
baselines (``script`` and ``repeat``) on ``experiments.probe_pair.Pair``.

Imports ``experiments.probe_pair``, ``experiments.sensor_fit``, and
``experiments.sensor_world`` lazily so this module can be imported and
unit-tested with mocks.

CLI:
    python -m experiments.probe_rollout ROOT OUT
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import read_action

EXPERIMENT_ID: str = "J349-probe-rollout"
FIRST_SEEDS: Tuple[int, ...] = tuple(348000 + 2 * i for i in range(128))
FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
ARMS: Tuple[str, ...] = ("observed", "shuffled")
BITS: Tuple[int, int] = (0, 1)
EXPECTED_FRAME_SHAPE: Tuple[int, int] = (4, read_action.OBS_DIM)

CaseMeta = Tuple[int, int, int, int, int]  # (seed, order1, goal1, order2, goal2)


def _load_probe_pair() -> Any:
    from experiments import probe_pair

    return probe_pair


def _load_sensor_fit() -> Any:
    from experiments import sensor_fit

    return sensor_fit


def _load_sensor_world() -> Any:
    from experiments import sensor_world

    return sensor_world


def _build_case_list(seeds: Sequence[int]) -> List[CaseMeta]:
    cases: List[CaseMeta] = []
    for seed in seeds:
        s = int(seed)
        for o1 in BITS:
            for g1 in BITS:
                for o2 in BITS:
                    for g2 in BITS:
                        cases.append((s, o1, g1, o2, g2))
    return cases


def _validate_frames(arr: Any, label: str) -> np.ndarray:
    frames = np.asarray(arr, dtype=np.float32)
    if frames.shape != EXPECTED_FRAME_SHAPE:
        raise ValueError(
            f"{label} returned shape {frames.shape}, expected {EXPECTED_FRAME_SHAPE}"
        )
    if not np.isfinite(frames).all():
        raise ValueError(f"{label} contains non-finite values")
    return frames


def _scan_stage(
    params: Mapping[str, jax.Array],
    obs_batch: np.ndarray,
    init_state: jax.Array,
) -> Tuple[jax.Array, np.ndarray, np.ndarray]:
    """Run one stage of batched unmasked ``read_action.step`` in highest FP32.

    Processes ``obs_batch`` of shape ``[B, T, 78]`` once starting from
    ``init_state`` of shape ``[B, 32]``.

    Returns ``(final_state [B, 32], actions [B] int32, margins [B] float32)``.
    """
    obs_tm = jnp.swapaxes(jnp.asarray(obs_batch, dtype=jnp.float32), 0, 1)
    with jax.default_matmul_precision("highest"):

        def _scan_fn(state: jax.Array, obs_t: jax.Array):
            out = read_action.step(params, obs_t, state)
            return out.state, (out.logits, out.action, out.margin)

        final_state, (logits_tm, actions_tm, margins_tm) = jax.lax.scan(
            _scan_fn, init_state, obs_tm
        )
        logits_last = np.asarray(logits_tm[-1], dtype=np.float32)
        actions_last = np.asarray(actions_tm[-1], dtype=np.int32)
        margins_last = np.asarray(margins_tm[-1], dtype=np.float32)

    if not np.isfinite(logits_last).all() or not np.isfinite(margins_last).all():
        raise ValueError("Non-finite policy output during rollout")
    return final_state, actions_last, margins_last


def _rollout_neural_policy(
    policy_name: str,
    params: Mapping[str, jax.Array],
    probe_pair: Any,
    cases: Sequence[CaseMeta],
    *,
    reset_between_stages: bool,
) -> List[Dict[str, Any]]:
    """Batched two-stage rollout keeping selected survivor states aligned."""
    n = len(cases)
    pairs = [
        probe_pair.Pair(seed, o1, g1, o2, g2) for (seed, o1, g1, o2, g2) in cases
    ]

    obs1 = np.stack(
        [_validate_frames(p.start(), f"Pair{cases[i]}.start()") for i, p in enumerate(pairs)],
        axis=0,
    )
    h0_all = jnp.broadcast_to(params["h0"], (n, read_action.STATE_DIM))
    state1, actions1, margins1 = _scan_stage(params, obs1, h0_all)

    packets1: List[int] = []
    survivor_indices: List[int] = []
    stage2_frames: List[np.ndarray] = []

    for i, pair in enumerate(pairs):
        pkt1, next_fr = pair.act(int(actions1[i]))
        pkt1_i = int(pkt1)
        if pkt1_i not in (0, 1):
            raise ValueError(f"Expected binary packet 0/1 at stage 1, got {pkt1!r}")
        packets1.append(pkt1_i)
        if next_fr is not None:
            survivor_indices.append(i)
            stage2_frames.append(_validate_frames(next_fr, f"Pair{cases[i]}.act()"))

    stage2_results: Dict[int, Tuple[int, int, float]] = {}
    if survivor_indices:
        obs2 = np.stack(stage2_frames, axis=0)
        if reset_between_stages:
            init_state2 = jnp.broadcast_to(
                params["h0"], (len(survivor_indices), read_action.STATE_DIM)
            )
        else:
            idx_arr = jnp.asarray(survivor_indices, dtype=jnp.int32)
            init_state2 = state1[idx_arr]

        _, actions2, margins2 = _scan_stage(params, obs2, init_state2)
        for j, orig_i in enumerate(survivor_indices):
            a2 = int(actions2[j])
            pkt2, end_fr = pairs[orig_i].act(a2)
            pkt2_i = int(pkt2)
            if pkt2_i not in (0, 1):
                raise ValueError(f"Expected binary packet 0/1 at stage 2, got {pkt2!r}")
            if end_fr is not None:
                raise RuntimeError(
                    f"Pair{cases[orig_i]}.act() returned frames after stage 2"
                )
            stage2_results[orig_i] = (a2, pkt2_i, float(margins2[j]))

    traces: List[Dict[str, Any]] = []
    for i, (seed, o1, g1, o2, g2) in enumerate(cases):
        if i in stage2_results:
            a2, pkt2_i, m2 = stage2_results[i]
            actions = [int(actions1[i]), a2]
            packets = [packets1[i], pkt2_i]
            margins: Optional[List[float]] = [float(margins1[i]), m2]
        else:
            actions = [int(actions1[i])]
            packets = [packets1[i]]
            margins = [float(margins1[i])]

        traces.append(
            {
                "policy": policy_name,
                "seed": seed,
                "order1": o1,
                "goal1": g1,
                "order2": o2,
                "goal2": g2,
                "actions": actions,
                "packets": packets,
                "margins": margins,
            }
        )
    return traces


def _rollout_script_policy(
    policy_name: str,
    probe_pair: Any,
    cases: Sequence[CaseMeta],
    script_fn: Callable[[np.ndarray], int],
    *,
    repeat_first: bool,
) -> List[Dict[str, Any]]:
    """Evaluate script or repeat baseline sequentially on Pair instances."""
    traces: List[Dict[str, Any]] = []
    for seed, o1, g1, o2, g2 in cases:
        pair = probe_pair.Pair(seed, o1, g1, o2, g2)
        fr1 = _validate_frames(pair.start(), f"Pair{(seed, o1, g1, o2, g2)}.start()")
        a1 = int(script_fn(fr1))
        pkt1, next_fr = pair.act(a1)
        pkt1_i = int(pkt1)
        if pkt1_i not in (0, 1):
            raise ValueError(f"Expected binary packet 0/1 at stage 1, got {pkt1!r}")

        if next_fr is not None:
            fr2 = _validate_frames(next_fr, f"Pair{(seed, o1, g1, o2, g2)}.act()")
            a2 = a1 if repeat_first else int(script_fn(fr2))
            pkt2, end_fr = pair.act(a2)
            pkt2_i = int(pkt2)
            if pkt2_i not in (0, 1):
                raise ValueError(f"Expected binary packet 0/1 at stage 2, got {pkt2!r}")
            if end_fr is not None:
                raise RuntimeError(
                    f"Pair{(seed, o1, g1, o2, g2)}.act() returned frames after stage 2"
                )
            actions = [a1, a2]
            packets = [pkt1_i, pkt2_i]
        else:
            actions = [a1]
            packets = [pkt1_i]

        traces.append(
            {
                "policy": policy_name,
                "seed": seed,
                "order1": o1,
                "goal1": g1,
                "order2": o2,
                "goal2": g2,
                "actions": actions,
                "packets": packets,
                "margins": None,
            }
        )
    return traces


def rollout(
    root: Path,
    out_dir: Path,
    *,
    seeds: Sequence[int] = FIRST_SEEDS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    probe_pair: Any = None,
    sensor_fit: Any = None,
    sensor_world: Any = None,
) -> Dict[str, Any]:
    """Run J349 rollout and write ``traces.jsonl`` and ``meta.json`` to new ``out_dir``."""
    for label, values in (("seeds", seeds), ("fit_seeds", fit_seeds)):
        if not len(values) or len(set(values)) != len(values):
            raise ValueError(f"{label} must be nonempty and unique")

    root = Path(root)
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    t0 = time.perf_counter()
    pp = probe_pair if probe_pair is not None else _load_probe_pair()
    sf = sensor_fit if sensor_fit is not None else _load_sensor_fit()
    sw = sensor_world if sensor_world is not None else _load_sensor_world()

    loaded: Dict[str, Dict[int, Mapping[str, jax.Array]]] = {}
    fingerprints_before: Dict[str, str] = {}
    for arm in ARMS:
        arm_params = sf.load_frozen(root, arm)
        loaded[arm] = {}
        for fs in fit_seeds:
            fs_int = int(fs)
            if fs_int not in arm_params:
                raise KeyError(f"Missing fit_seed {fs_int} in arm {arm!r}")
            p = arm_params[fs_int]
            loaded[arm][fs_int] = p
            fingerprints_before[f"{arm}-{fs_int}"] = read_action.param_fingerprint(p)

    cases = _build_case_list(seeds)
    all_traces: List[Dict[str, Any]] = []
    policies: List[str] = []

    for fs in fit_seeds:
        fs_int = int(fs)
        obs_name = f"observed-{fs_int}"
        policies.append(obs_name)
        all_traces.extend(
            _rollout_neural_policy(
                obs_name,
                loaded["observed"][fs_int],
                pp,
                cases,
                reset_between_stages=False,
            )
        )

        shuf_name = f"shuffled-{fs_int}"
        policies.append(shuf_name)
        all_traces.extend(
            _rollout_neural_policy(
                shuf_name,
                loaded["shuffled"][fs_int],
                pp,
                cases,
                reset_between_stages=False,
            )
        )

        reset_name = f"reset-{fs_int}"
        policies.append(reset_name)
        all_traces.extend(
            _rollout_neural_policy(
                reset_name,
                loaded["observed"][fs_int],
                pp,
                cases,
                reset_between_stages=True,
            )
        )

    for name, repeat_first in (("script", False), ("repeat", True)):
        policies.append(name)
        all_traces.extend(
            _rollout_script_policy(
                name,
                pp,
                cases,
                sw.script,
                repeat_first=repeat_first,
            )
        )

    fingerprints_after: Dict[str, str] = {}
    for arm in ARMS:
        for fs in fit_seeds:
            fs_int = int(fs)
            key = f"{arm}-{fs_int}"
            fp_after = read_action.param_fingerprint(loaded[arm][fs_int])
            fingerprints_after[key] = fp_after
            if fp_after != fingerprints_before[key]:
                raise RuntimeError(f"Parameter fingerprint changed for {key}")

    meta: Dict[str, Any] = {
        "fingerprints_before": fingerprints_before,
        "fingerprints_after": fingerprints_after,
        "seeds": [int(s) for s in seeds],
        "policies": policies,
        "total_traces": len(all_traces),
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    traces_path = out_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as f:
        for tr in all_traces:
            f.write(json.dumps(tr) + "\n")

    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    _ = time.perf_counter() - t0
    return meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("root", type=Path, help="Root containing frozen J346 arms")
    parser.add_argument("out", type=Path, help="New output directory for traces.jsonl and meta.json")
    args = parser.parse_args(argv)
    rollout(args.root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
