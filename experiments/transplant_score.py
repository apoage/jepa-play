"""J331-transplant-score: Independent precheck and live scoring for J330.

Applies J330 frozen thresholds without fitting, checkpoint loading, or
modifications to existing modules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import control_traces as j264
from experiments import memory_fit
from experiments import revision_eval
from experiments import revision_fit
from experiments import revision_world
from jepa_play import read_action

ARMS: Tuple[str, ...] = ("aligned", "transfer", "sham")
CONTROLS: Tuple[str, ...] = ("aligned", "sham")
FIT_SEEDS: Tuple[int, ...] = revision_fit.FIT_SEEDS  # (2501, 2502, 2503)
DELAY_PAIRS_FAMILIAR: Tuple[Tuple[int, int], ...] = revision_eval.SEEN_DELAY_PAIRS
DELAY_PAIRS_FRESH: Tuple[Tuple[int, int], ...] = revision_eval.ALL_DELAY_PAIRS
ORDERS: Tuple[int, ...] = revision_fit.TRAIN_ORDERS  # (0, 1)
GOALS: Tuple[int, ...] = revision_fit.TRAIN_GOALS  # (0, 1)
MODES: Tuple[str, ...] = revision_fit.MODES
CASES_PER_GROUP: int = len(ORDERS) * len(GOALS) * len(MODES)  # 24
DELAYS_PER_SEED_TRAIN: int = len(revision_fit.TRAIN_DELAYS) * len(revision_fit.TRAIN_DELAYS)  # 4
EPISODES_PER_SEED_TRAIN: int = DELAYS_PER_SEED_TRAIN * CASES_PER_GROUP  # 96

MIN_GROUPS_PER_PAIR: int = 29
ADVANTAGE_FAMILIAR: int = 77  # of 384 (3 fits * 4 delays * 32 seeds)
ADVANTAGE_FRESH: int = 116  # of 576 (3 fits * 6 delays * 32 seeds)


def _pair_key(d1: int, d2: int) -> str:
    return f"{d1},{d2}"


def _verify_batch_ordering(batch: j264.TrainingBatch) -> int:
    """Verify batch matches J314 revision_fit.training_batch() ordering and return group count."""
    obs = np.asarray(batch.observations)
    acts = np.asarray(batch.actions)
    valid = np.asarray(batch.valid, dtype=bool)
    groups = np.asarray(batch.groups, dtype=np.int32)

    if obs.ndim != 3 or obs.shape[2] != read_action.OBS_DIM:
        raise ValueError(f"Unexpected observations shape: {obs.shape}")
    n_episodes = int(obs.shape[0])
    if acts.shape != obs.shape[:2] or valid.shape != obs.shape[:2] or groups.shape != (n_episodes,):
        raise ValueError("Batch field shapes are inconsistent")
    if n_episodes == 0 or n_episodes % EPISODES_PER_SEED_TRAIN != 0:
        raise ValueError(
            f"Episode count {n_episodes} is not a positive multiple of {EPISODES_PER_SEED_TRAIN}"
        )

    n_seeds = n_episodes // EPISODES_PER_SEED_TRAIN
    expected_groups = np.repeat(np.arange(n_seeds, dtype=np.int32), EPISODES_PER_SEED_TRAIN)
    if not np.array_equal(groups, expected_groups):
        raise ValueError(
            "Batch groups do not match contiguous seed -> d1 -> d2 -> order -> goal -> mode order"
        )
    reference = [revision_world.demo_actions(d1, d2, o, g, mode)
                 for d1, d2 in DELAY_PAIRS_FAMILIAR for o in ORDERS for g in GOALS for mode in MODES]
    for i, (row, mask) in enumerate(zip(acts, valid)):
        demo = reference[i % len(reference)]
        if not np.array_equal(mask, np.arange(len(mask)) < len(demo)) or tuple(row[:len(demo)]) != demo:
            raise ValueError("Unexpected demonstration order or valid mask")
    return n_seeds * DELAYS_PER_SEED_TRAIN


def precheck(
    params: Mapping[str, jax.Array],
    batch: j264.TrainingBatch,
) -> int:
    """Count exact complete (seed, d1, d2) groups via FP32 highest-precision causal scan.

    Used strictly for pre-training check: an exact full demonstration match
    under causal scan is equivalent to exact live match until first disagreement.
    """
    n_groups = _verify_batch_ordering(batch)
    obs = jnp.asarray(batch.observations, dtype=jnp.float32)
    target_actions = np.asarray(batch.actions, dtype=np.int32)
    valid = np.asarray(batch.valid, dtype=bool)

    with jax.default_matmul_precision("highest"):
        _, logits = memory_fit.scan_policy(params, obs)
        pred_actions = np.asarray(jnp.argmax(logits, axis=-1), dtype=np.int32)

    episode_exact = np.all((pred_actions == target_actions) | (~valid), axis=1)
    grouped = episode_exact.reshape((n_groups, CASES_PER_GROUP))
    return int(np.sum(np.all(grouped, axis=1)))


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_traces(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _validate_actions(actions: Any) -> Tuple[int, ...]:
    if not isinstance(actions, list) or len(actions) == 0:
        raise ValueError(f"Invalid actions field: {actions!r}")
    out: List[int] = []
    for a in actions:
        if isinstance(a, bool) or not isinstance(a, int) or not (0 <= a < read_action.NUM_ACTIONS):
            raise ValueError(f"Action out of domain 0..{read_action.NUM_ACTIONS - 1}: {a!r}")
        out.append(a)
    return tuple(out)


def _score_arm(
    arm_dir: Path,
    *,
    fit_seeds: Sequence[int],
    delay_pairs: Sequence[Tuple[int, int]],
    expected_seeds: Optional[Sequence[int]],
    demo_actions_fn: Callable[[int, int, int, int, str], Tuple[int, ...]],
) -> Dict[str, Any]:
    summary_path = arm_dir / "summary.json"
    traces_path = arm_dir / "traces.jsonl"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary.json: {summary_path}")
    if not traces_path.is_file():
        raise FileNotFoundError(f"Missing traces.jsonl: {traces_path}")

    summary = _load_json(summary_path)
    records = _load_traces(traces_path)

    seeds = list(summary.get("seeds", [])) if expected_seeds is None else [int(s) for s in expected_seeds]
    if summary.get("seeds") != seeds or summary.get("delay_pairs") != [list(p) for p in delay_pairs]:
        raise ValueError("Unexpected seeds or delays")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"Invalid or duplicate seeds in {summary_path}")

    fps = summary.get("fingerprints", {})
    fp_before = fps.get("before", {})
    fp_after = fps.get("after", {})
    expected_fp_keys = {str(int(fs)) for fs in fit_seeds}
    fingerprints_unchanged = (
        fps.get("unchanged") is True
        and set(fp_before.keys()) == expected_fp_keys
        and set(fp_after.keys()) == expected_fp_keys
        and fp_before == fp_after
    )

    fit_policies = [f"fit_{int(fs)}" for fs in fit_seeds]
    expected_policies = fit_policies + list(revision_eval.SCRIPT_VARIANTS)

    # Check exact key coverage, duplicates, and action domain.
    seen_keys: set[Tuple[str, int, int, int, int, int, str]] = set()
    by_policy_group: Dict[Tuple[str, int, int, int], List[Tuple[Dict[str, Any], bool]]] = {}
    unsupported_by_policy_pair: Dict[Tuple[str, str], int] = {}
    faulty_reads_by_policy: Dict[str, int] = {p: 0 for p in expected_policies}

    for rec in records:
        if any(type(rec.get(k)) is not int for k in ("seed", "d1", "d2", "goal", "order", "reads")):
            raise ValueError("Invalid trace factors or reads")
        if any(type(rec.get(k)) is not bool for k in ("success", "unsupported")):
            raise ValueError("Missing or invalid trace outcome")
        key = (
            str(rec["policy"]),
            int(rec["seed"]),
            int(rec["d1"]),
            int(rec["d2"]),
            int(rec["order"]),
            int(rec["goal"]),
            str(rec["mode"]),
        )
        if key in seen_keys:
            raise ValueError(f"Duplicate trace key in {traces_path}: {key!r}")
        seen_keys.add(key)

        acts = _validate_actions(rec.get("actions"))
        expected_acts = tuple(
            int(a) for a in demo_actions_fn(key[2], key[3], key[4], key[5], key[6])
        )
        is_exact = bool(rec.get("success") is True and acts == expected_acts)

        pkey = (key[0], key[1], key[2], key[3])
        by_policy_group.setdefault(pkey, []).append((rec, is_exact))

        pk = _pair_key(key[2], key[3])
        if rec.get("unsupported") is True:
            unsupported_by_policy_pair[(key[0], pk)] = unsupported_by_policy_pair.get((key[0], pk), 0) + 1

        reads = int(rec.get("reads", 0))
        mode = key[6]
        if mode in revision_eval.CLEAN_OR_OFFLINE_MODES and reads > 0:
            faulty_reads_by_policy[key[0]] = faulty_reads_by_policy.get(key[0], 0) + reads
        elif mode in revision_eval.READ_REQUIRED_MODES and reads != 1:
            faulty_reads_by_policy[key[0]] = faulty_reads_by_policy.get(key[0], 0) + abs(reads - 1)

    expected_keys = {
        (p, int(s), int(d1), int(d2), int(o), int(g), m)
        for p in expected_policies
        for s in seeds
        for d1, d2 in delay_pairs
        for o in ORDERS
        for g in GOALS
        for m in MODES
    }
    if seen_keys != expected_keys:
        missing = len(expected_keys - seen_keys)
        extra = len(seen_keys - expected_keys)
        raise ValueError(
            f"Key coverage mismatch in {traces_path}: missing={missing}, extra={extra}"
        )

    # Recompute exact group status per (policy, seed, d1, d2).
    fit_groups: Dict[Tuple[int, int, int, int], bool] = {}
    per_fit_delay_exact: Dict[str, Dict[str, int]] = {}
    per_fit_delay_unsupported: Dict[str, Dict[str, int]] = {}
    total_exact_groups = 0
    total_unsupported = 0

    for fs in fit_seeds:
        pname = f"fit_{int(fs)}"
        per_fit_delay_exact[pname] = {}
        per_fit_delay_unsupported[pname] = {}
        for d1, d2 in delay_pairs:
            pk = _pair_key(d1, d2)
            exact_count = 0
            for s in seeds:
                items = by_policy_group[(pname, int(s), int(d1), int(d2))]
                grp_exact = len(items) == CASES_PER_GROUP and all(flag for _, flag in items)
                fit_groups[(int(fs), int(s), int(d1), int(d2))] = grp_exact
                if grp_exact:
                    exact_count += 1
            unsup = unsupported_by_policy_pair.get((pname, pk), 0)
            per_fit_delay_exact[pname][pk] = exact_count
            per_fit_delay_unsupported[pname][pk] = unsup
            total_exact_groups += exact_count
            total_unsupported += unsup

    script_exact = 0
    script_unsupported = 0
    keep_initial_exact = 0
    for d1, d2 in delay_pairs:
        pk = _pair_key(d1, d2)
        script_unsupported += unsupported_by_policy_pair.get(("script", pk), 0)
        for s in seeds:
            s_items = by_policy_group[("script", int(s), int(d1), int(d2))]
            if len(s_items) == CASES_PER_GROUP and all(flag for _, flag in s_items):
                script_exact += 1
            k_items = by_policy_group[("keep_initial", int(s), int(d1), int(d2))]
            if len(k_items) == CASES_PER_GROUP and all(flag for _, flag in k_items):
                keep_initial_exact += 1

    total_groups_per_arm = len(fit_seeds) * len(delay_pairs) * len(seeds)
    total_script_groups = len(delay_pairs) * len(seeds)
    faulty_reads_fits = sum(faulty_reads_by_policy.get(p, 0) for p in fit_policies)

    return {
        "fingerprints_unchanged": fingerprints_unchanged,
        "per_fit_delay_exact": per_fit_delay_exact,
        "per_fit_delay_unsupported": per_fit_delay_unsupported,
        "total_exact_groups": total_exact_groups,
        "total_groups": total_groups_per_arm,
        "total_unsupported": total_unsupported,
        "faulty_reads": faulty_reads_fits,
        "script_exact_groups": script_exact,
        "script_total_groups": total_script_groups,
        "script_unsupported": script_unsupported,
        "keep_initial_exact_groups": keep_initial_exact,
        "_fit_groups": fit_groups,
    }


def _paired_wins_losses(
    transfer_groups: Mapping[Tuple[int, int, int, int], bool],
    control_groups: Mapping[Tuple[int, int, int, int], bool],
) -> Dict[str, int]:
    wins = 0
    losses = 0
    ties = 0
    for key, t_val in transfer_groups.items():
        c_val = control_groups[key]
        if t_val and not c_val:
            wins += 1
        elif c_val and not t_val:
            losses += 1
        else:
            ties += 1
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "delta": wins - losses,
    }


def score(
    paths: Mapping[str, Path | str],
    *,
    fresh: bool = False,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    delay_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    expected_seeds: Optional[Sequence[int]] = None,
    min_groups_per_pair: int = MIN_GROUPS_PER_PAIR,
    advantage_threshold: Optional[int] = None,
    demo_actions_fn: Optional[Callable[[int, int, int, int, str], Tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """Score aligned/transfer/sham revision_eval output dirs under J330 frozen criteria."""
    if set(paths.keys()) != set(ARMS):
        raise ValueError(f"Expected arms {ARMS}, got {sorted(paths.keys())}")

    pairs = (
        tuple(delay_pairs)
        if delay_pairs is not None
        else (DELAY_PAIRS_FRESH if fresh else DELAY_PAIRS_FAMILIAR)
    )
    adv_thr = (
        int(advantage_threshold)
        if advantage_threshold is not None
        else (ADVANTAGE_FRESH if fresh else ADVANTAGE_FAMILIAR)
    )
    demo_fn = revision_world.demo_actions if demo_actions_fn is None else demo_actions_fn

    arm_results: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        arm_results[arm] = _score_arm(
            Path(paths[arm]),
            fit_seeds=fit_seeds,
            delay_pairs=pairs,
            expected_seeds=expected_seeds,
            demo_actions_fn=demo_fn,
        )

    failures: List[str] = []
    for arm in ARMS:
        res = arm_results[arm]
        if not res["fingerprints_unchanged"]:
            failures.append(f"{arm}:fingerprints_changed")
        if res["script_exact_groups"] != res["script_total_groups"] or res["script_unsupported"] != 0:
            failures.append(
                f"{arm}:script_not_perfect={res['script_exact_groups']}/{res['script_total_groups']}"
            )
        if res["keep_initial_exact_groups"] != 0:
            failures.append(f"{arm}:keep_initial_exact_groups={res['keep_initial_exact_groups']}")

    transfer = arm_results["transfer"]
    for fs in fit_seeds:
        pname = f"fit_{int(fs)}"
        for d1, d2 in pairs:
            pk = _pair_key(d1, d2)
            cnt = transfer["per_fit_delay_exact"][pname][pk]
            if cnt < min_groups_per_pair:
                failures.append(f"transfer:{pname}:{pk}:exact_groups={cnt}<{min_groups_per_pair}")
            unsup = transfer["per_fit_delay_unsupported"][pname][pk]
            if unsup > 0:
                failures.append(f"transfer:{pname}:{pk}:unsupported={unsup}")

    paired: Dict[str, Dict[str, int]] = {}
    for ctrl in CONTROLS:
        wl = _paired_wins_losses(transfer["_fit_groups"], arm_results[ctrl]["_fit_groups"])
        paired[f"transfer_vs_{ctrl}"] = wl
        if wl["delta"] < adv_thr:
            failures.append(f"transfer_vs_{ctrl}:delta={wl['delta']}<{adv_thr}")

    public_arms = {
        arm: {k: v for k, v in res.items() if not k.startswith("_")}
        for arm, res in arm_results.items()
    }
    return {
        "gate": len(failures) == 0,
        "fresh": bool(fresh),
        "min_groups_per_pair": int(min_groups_per_pair),
        "advantage_threshold": int(adv_thr),
        "failures": failures,
        "paired_wins_losses": paired,
        "faulty_reads": {arm: arm_results[arm]["faulty_reads"] for arm in ARMS},
        "unsupported": {arm: arm_results[arm]["total_unsupported"] for arm in ARMS},
        "arms": public_arms,
    }
