"""J353-boundary-eval: Rollout, verification, and Gate B scoring for J351/J352 boundary fits.

Evaluates frozen J352 recurrent policies (``carry-*``, ``restart-*``),
their paired boundary-reset controls (``reset-carry-*``, ``reset-restart-*``
using ``h0`` immediately before the second stream only), and two script
baselines (``script`` and ``repeat``) on ``experiments.probe_pair.Pair``.

Imports ``experiments.probe_pair``, ``experiments.boundary_fit``, and
``experiments.sensor_world`` lazily so this module can be imported and
unit-tested with mocks.

CLI:
    python -m experiments.boundary_eval ROOT OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import jax

from experiments import probe_rollout as pr
from experiments import probe_score as ps
from jepa_play import read_action

EXPERIMENT_ID: str = "J353-boundary-eval"
FIRST_SEEDS: Tuple[int, ...] = tuple(351800 + 2 * i for i in range(128))
FIT_SEEDS: Tuple[int, ...] = (2501, 2502, 2503)
ARMS: Tuple[str, ...] = ("carry", "restart")
BASELINE_POLICIES: Tuple[str, ...] = ("script", "repeat")

GATE_MIN_GROUPS: int = 116
GATE_MIN_SIDE_RATE: float = 0.90
GATE_MIN_FIRST_RATE: float = 0.99
GATE_MIN_MARGIN_GROUPS: int = 26
GATE_MAX_FIRST_DROP: int = 20

VerificationError = ps.VerificationError


def _load_probe_pair() -> Any:
    from experiments import probe_pair

    return probe_pair


def _load_boundary_fit() -> Any:
    from experiments import boundary_fit

    return boundary_fit


def _load_sensor_world() -> Any:
    from experiments import sensor_world

    return sensor_world


def _expected_policy_names(
    fit_seeds: Sequence[int],
) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    carry = tuple(f"carry-{int(s)}" for s in fit_seeds)
    restart = tuple(f"restart-{int(s)}" for s in fit_seeds)
    reset_carry = tuple(f"reset-carry-{int(s)}" for s in fit_seeds)
    reset_restart = tuple(f"reset-restart-{int(s)}" for s in fit_seeds)
    all_policies = carry + restart + reset_carry + reset_restart + BASELINE_POLICIES
    return carry, restart, reset_carry, reset_restart, all_policies


def _check_behavioral_invariants(
    records: Sequence[Dict[str, Any]],
    fit_seeds: Sequence[int] = FIT_SEEDS,
) -> None:
    by_key: Dict[Tuple[str, int, int, int, int, int], Dict[str, Any]] = {}
    first_actions_by_prefix: Dict[Tuple[str, int, int, int], Set[int]] = {}
    reset_second_by_suffix: Dict[Tuple[str, int, int, int], Set[int]] = {}

    for rec in records:
        p = rec["policy"]
        s = rec["seed"]
        o1, g1, o2, g2 = rec["order1"], rec["goal1"], rec["order2"], rec["goal2"]
        actions = rec["actions"]
        packets = rec["packets"]
        by_key[(p, s, o1, g1, o2, g2)] = rec

        prefix_key = (p, s, o1, g1)
        first_actions_by_prefix.setdefault(prefix_key, set()).add(actions[0])

        if p == "script":
            exp1 = ps.expected_action(o1, g1)
            exp2 = ps.expected_action(o2, g2)
            if actions != [exp1, exp2] or packets != [1, 1]:
                raise VerificationError(
                    f"script violation for seed={s} ({o1},{g1},{o2},{g2}): "
                    f"actions={actions}, packets={packets}"
                )

        if p == "repeat":
            exp1 = ps.expected_action(o1, g1)
            if actions != [exp1, exp1] or packets[0] != 1:
                raise VerificationError(
                    f"repeat violation for seed={s} ({o1},{g1},{o2},{g2}): "
                    f"actions={actions}, packets={packets}"
                )

        if p.startswith("reset-") and len(actions) == 2:
            suffix_key = (p, s, o2, g2)
            reset_second_by_suffix.setdefault(suffix_key, set()).add(actions[1])

    for prefix_key, acts in first_actions_by_prefix.items():
        if len(acts) != 1:
            raise VerificationError(
                f"First action depends on hidden second factors for {prefix_key}: {sorted(acts)}"
            )

    for suffix_key, acts in reset_second_by_suffix.items():
        if len(acts) != 1:
            raise VerificationError(
                f"Reset second action depends on first factors among survivors for {suffix_key}: {sorted(acts)}"
            )

    for fs in fit_seeds:
        fs_int = int(fs)
        for arm in ARMS:
            base_p = f"{arm}-{fs_int}"
            rst_p = f"reset-{arm}-{fs_int}"
            for (p, s, o1, g1, o2, g2), rec in by_key.items():
                if p != base_p:
                    continue
                rst_rec = by_key.get((rst_p, s, o1, g1, o2, g2))
                if rst_rec is None:
                    continue
                if rst_rec["actions"][0] != rec["actions"][0]:
                    raise VerificationError(
                        f"Reset first action mismatch for arm={arm}, fit={fs_int}, seed={s} "
                        f"({o1},{g1},{o2},{g2}): reset={rst_rec['actions'][0]}, "
                        f"{arm}={rec['actions'][0]}"
                    )


def score_dir(
    out_dir: str | Path,
    *,
    seeds: Optional[Sequence[int]] = FIRST_SEEDS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    min_groups: int = GATE_MIN_GROUPS,
    min_side_rate: float = GATE_MIN_SIDE_RATE,
    min_first_rate: float = GATE_MIN_FIRST_RATE,
    min_margin_groups: int = GATE_MIN_MARGIN_GROUPS,
    max_first_drop: int = GATE_MAX_FIRST_DROP,
) -> Dict[str, Any]:
    """Verify and score an OUT directory containing meta.json and traces.jsonl."""
    if not len(fit_seeds) or len(set(fit_seeds)) != len(fit_seeds):
        raise VerificationError("fit_seeds must be nonempty and unique")
    if seeds is not None and (not len(seeds) or len(set(seeds)) != len(seeds)):
        raise VerificationError("seeds must be nonempty and unique")

    out_path = Path(out_dir)
    meta_path = out_path / "meta.json"
    traces_path = out_path / "traces.jsonl"

    if not meta_path.is_file():
        raise VerificationError(f"Missing {meta_path}")
    if not traces_path.is_file():
        raise VerificationError(f"Missing {traces_path}")

    with meta_path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    carry_p, restart_p, _reset_carry_p, _reset_restart_p, expected_policies = (
        _expected_policy_names(fit_seeds)
    )
    expected_fp_keys = carry_p + restart_p

    verified_seeds, verified_policies = ps._validate_meta(
        meta, seeds, expected_policies, expected_fp_keys
    )
    records = ps._validate_and_load_traces(traces_path, verified_seeds, verified_policies)
    _check_behavioral_invariants(records, fit_seeds=fit_seeds)

    by_policy: Dict[str, List[Dict[str, Any]]] = {p: [] for p in verified_policies}
    for rec in records:
        by_policy[rec["policy"]].append(rec)

    num_groups = len(verified_seeds)
    metrics: Dict[str, Dict[str, Any]] = {
        p: ps._compute_policy_metrics(p, by_policy[p], num_groups)
        for p in expected_policies
    }

    script_perfect = metrics["script"]["groups_passed"] == num_groups
    repeat_zero = metrics["repeat"]["groups_passed"] == 0

    carry_min_groups = all(
        metrics[p]["groups_passed"] >= min_groups for p in carry_p
    )
    carry_same_side_rate = all(
        metrics[p]["same_side_rate"] >= min_side_rate for p in carry_p
    )
    carry_changed_side_rate = all(
        metrics[p]["changed_side_rate"] >= min_side_rate for p in carry_p
    )
    carry_first_rate = all(
        metrics[p]["first_rate"] >= min_first_rate for p in carry_p
    )
    carry_beats_restart = all(
        metrics[f"carry-{int(s)}"]["groups_passed"]
        - metrics[f"restart-{int(s)}"]["groups_passed"]
        >= min_margin_groups
        for s in fit_seeds
    )
    carry_first_within_restart = all(
        metrics[f"carry-{int(s)}"]["first_successes"]
        >= metrics[f"restart-{int(s)}"]["first_successes"] - max_first_drop
        for s in fit_seeds
    )

    absolute_gate = (
        carry_min_groups
        and carry_same_side_rate
        and carry_changed_side_rate
        and carry_first_rate
        and script_perfect
        and repeat_zero
    )
    relative_gate = (
        carry_beats_restart
        and carry_first_within_restart
        and script_perfect
        and repeat_zero
    )

    gates = {
        "carry_min_groups": carry_min_groups,
        "carry_same_side_rate": carry_same_side_rate,
        "carry_changed_side_rate": carry_changed_side_rate,
        "carry_first_rate": carry_first_rate,
        "carry_beats_restart": carry_beats_restart,
        "carry_first_within_restart": carry_first_within_restart,
        "script_perfect": script_perfect,
        "repeat_zero": repeat_zero,
        "absolute_gate": absolute_gate,
        "relative_gate": relative_gate,
    }

    return {
        "experiment_id": EXPERIMENT_ID,
        "out_dir": str(out_path),
        "num_seeds": num_groups,
        "total_traces": len(records),
        "fingerprints_before": meta["fingerprints_before"],
        "fingerprints_after": meta["fingerprints_after"],
        "metrics": metrics,
        "gates": gates,
        "overall_pass": absolute_gate and relative_gate,
    }


def evaluate(
    root: str | Path,
    out_dir: str | Path,
    *,
    seeds: Sequence[int] = FIRST_SEEDS,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    probe_pair: Any = None,
    boundary_fit: Any = None,
    sensor_world: Any = None,
    min_groups: int = GATE_MIN_GROUPS,
    min_side_rate: float = GATE_MIN_SIDE_RATE,
    min_first_rate: float = GATE_MIN_FIRST_RATE,
    min_margin_groups: int = GATE_MIN_MARGIN_GROUPS,
    max_first_drop: int = GATE_MAX_FIRST_DROP,
) -> Dict[str, Any]:
    """Run J353 rollout, verify invariants, and write meta.json, traces.jsonl, summary.json."""
    for label, values in (("seeds", seeds), ("fit_seeds", fit_seeds)):
        if not len(values) or len(set(values)) != len(values):
            raise ValueError(f"{label} must be nonempty and unique")

    root = Path(root)
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    pp = probe_pair if probe_pair is not None else _load_probe_pair()
    bf = boundary_fit if boundary_fit is not None else _load_boundary_fit()
    sw = sensor_world if sensor_world is not None else _load_sensor_world()

    loaded: Dict[str, Dict[int, Mapping[str, jax.Array]]] = {}
    fingerprints_before: Dict[str, str] = {}
    for arm in ARMS:
        arm_params = bf.load_frozen(root, arm)
        loaded[arm] = {}
        for fs in fit_seeds:
            fs_int = int(fs)
            if fs_int not in arm_params:
                raise KeyError(f"Missing fit_seed {fs_int} in arm {arm!r}")
            p = arm_params[fs_int]
            loaded[arm][fs_int] = p
            fingerprints_before[f"{arm}-{fs_int}"] = read_action.param_fingerprint(p)

    cases = pr._build_case_list(seeds)
    all_traces: List[Dict[str, Any]] = []
    policies: List[str] = []

    with jax.default_matmul_precision("highest"):
        for fs in fit_seeds:
            fs_int = int(fs)
            for arm in ARMS:
                name = f"{arm}-{fs_int}"
                policies.append(name)
                all_traces.extend(
                    pr._rollout_neural_policy(
                        name,
                        loaded[arm][fs_int],
                        pp,
                        cases,
                        reset_between_stages=False,
                    )
                )

                reset_name = f"reset-{arm}-{fs_int}"
                policies.append(reset_name)
                all_traces.extend(
                    pr._rollout_neural_policy(
                        reset_name,
                        loaded[arm][fs_int],
                        pp,
                        cases,
                        reset_between_stages=True,
                    )
                )

    for name, repeat_first in (("script", False), ("repeat", True)):
        policies.append(name)
        all_traces.extend(
            pr._rollout_script_policy(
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
    with traces_path.open("w", encoding="utf-8") as fh:
        for tr in all_traces:
            fh.write(json.dumps(tr) + "\n")

    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    summary = score_dir(
        out_dir,
        seeds=seeds,
        fit_seeds=fit_seeds,
        min_groups=min_groups,
        min_side_rate=min_side_rate,
        min_first_rate=min_first_rate,
        min_margin_groups=min_margin_groups,
        max_first_drop=max_first_drop,
    )
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("root", type=Path, help="Root containing frozen J352 arms")
    parser.add_argument(
        "out",
        type=Path,
        help="New output directory for meta.json, traces.jsonl, and summary.json",
    )
    args = parser.parse_args(argv)
    evaluate(args.root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
