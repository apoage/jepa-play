"""J335-protection-score: Independent matched consolidation evaluation for J334.

Evaluates plastic / protected / unrelated live traces against J334 frozen
benefit and reliability gates separately. No fitting, checkpoint loading, or
modifications to historical modules.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from experiments import error_locus
from experiments import revision_eval, revision_fit
from jepa_play import read_action
from experiments import revision_world
from experiments import transplant_score as ts

EXPERIMENT_ID: str = "J335-protection-score"

ARMS: Tuple[str, ...] = ("plastic", "protected", "unrelated")
CONTROLS: Tuple[str, ...] = ("plastic", "unrelated")
FIT_SEEDS: Tuple[int, ...] = ts.FIT_SEEDS  # (2501, 2502, 2503)
DELAY_PAIRS: Tuple[Tuple[int, int], ...] = revision_eval.ALL_DELAY_PAIRS
FRESH_SEEDS: Tuple[int, ...] = tuple(range(334100, 334132))
ORDERS: Tuple[int, ...] = ts.ORDERS
GOALS: Tuple[int, ...] = ts.GOALS
MODES: Tuple[str, ...] = ts.MODES
CASES_PER_GROUP: int = ts.CASES_PER_GROUP

MIN_GROUPS_PER_PAIR: int = 29
ADVANTAGE_THRESHOLD: int = 58  # of 576 (3 fits * 6 delays * 32 seeds)

REFUSAL_MODES: frozenset[str] = frozenset({"offline_uncertain", "absent"})


def _load_manifest(manifest_path: Path, *, fit_seeds: Sequence[int]) -> Dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Manifest must be a JSON object: {manifest_path}")

    from experiments.protect_operation import config

    cfg = config(manifest_path.parent.name)
    rows = cfg.get("extra_frozen_rows")
    expected = {k: list(v) for k, v in rows.items()} if rows else None
    if (data.get("experiment") != cfg["experiment_id"] or data.get("frozen") is not True
            or data.get("project_h0") is not True or data.get("extra_frozen_rows") != expected):
        raise ValueError(f"Incorrect protection settings in {manifest_path}")
    protocol = dict(epochs=revision_fit.DEFAULT_EPOCHS, batch_size=revision_fit.DEFAULT_BATCH_SIZE,
                    lr=revision_fit.DEFAULT_LR, train_seeds=list(revision_fit.TRAIN_SEEDS),
                    train_delays=list(revision_fit.TRAIN_DELAYS), train_modes=list(revision_fit.MODES),
                    fit_seeds=list(fit_seeds), num_train_examples=revision_fit.TOTAL_TRAIN_EPISODES,
                    total_params=read_action.TOTAL_PARAMS)
    if any(data.get(k) != v for k, v in protocol.items()):
        raise ValueError(f"Stale training protocol in {manifest_path}")
    keys = {str(seed) for seed in fit_seeds}
    checkpoints = data.get("checkpoints", {})
    fits = data.get("fits", {})
    if set(checkpoints) != keys or set(fits) != keys:
        raise ValueError("Unexpected checkpoint set")
    batch = data.get("batch_hash")
    if not isinstance(batch, str) or re.fullmatch(r"[a-f0-9]{64}", batch) is None:
        raise ValueError("Missing batch hash")
    initial, final = {}, {}
    for key in keys:
        entry, fit = checkpoints[key], fits[key]
        initial[key] = entry.get("initial_fingerprint")
        final[key] = entry.get("fingerprint")
        if (not all(isinstance(x, str) and x for x in (initial[key], final[key]))
                or fit.get("initial_fingerprint") != initial[key]
                or fit.get("final_fingerprint") != final[key]
                or fit.get("frozen_rows_byte_equal") is not True
                or (rows and fit.get("extra_frozen_rows_byte_equal") is not True)):
            raise ValueError(f"Invalid checkpoint provenance for {key}")
    return dict(initial_fingerprint=initial, final_fingerprints=final, batch_fingerprint=batch)


@lru_cache(maxsize=16384)
def _replay(seed, d1, d2, order, goal, mode, actions):
    """Reconstruct terminal facts, including query reads omitted from public traces."""
    world = revision_world.make_world(seed, d1, d2, order, goal, mode)
    steps = iter(actions)
    try:
        result = revision_eval._run_episode(
            revision_world.MemoryEnv(world), policy_name="replay", seed=seed,
            d1=d1, d2=d2, order=order, goal=goal, mode=mode,
            choose_action=lambda _: next(steps),
        )
    except StopIteration as exc:
        raise ValueError("Inconsistent truncated actions") from exc
    return result


def _extract_episode_metrics(
    arm_dir: Path,
    *,
    fit_seeds: Sequence[int],
    demo_actions_fn: Callable[[int, int, int, int, str], Tuple[int, ...]],
) -> Dict[str, Any]:
    """Compute per-fit successful/refused counts and unsupported deviation phases."""
    records = ts._load_traces(arm_dir / "traces.jsonl")
    fit_policies = [f"fit_{int(fs)}" for fs in fit_seeds]
    fit_policy_set = set(fit_policies)

    successful_by_fit: Dict[str, int] = {p: 0 for p in fit_policies}
    refused_by_fit: Dict[str, int] = {p: 0 for p in fit_policies}
    refused_success_by_fit: Dict[str, int] = {p: 0 for p in fit_policies}
    unsupported_by_fit: Dict[str, int] = {p: 0 for p in fit_policies}
    unsup_phases_by_fit: Dict[str, Dict[str, int]] = {
        p: {ph: 0 for ph in error_locus.PHASES} for p in fit_policies
    }
    unsup_phases_pooled: Dict[str, int] = {ph: 0 for ph in error_locus.PHASES}

    for rec in records:
        pname = str(rec.get("policy", ""))
        d1 = int(rec["d1"])
        d2 = int(rec["d2"])
        order = int(rec["order"])
        goal = int(rec["goal"])
        mode = str(rec["mode"])
        actions = tuple(int(a) for a in rec["actions"])
        success = rec.get("success") is True
        unsupported = rec.get("unsupported") is True
        termination = rec.get("termination")
        term_str = termination if isinstance(termination, str) else None

        error_locus._validate_record_strict(rec)
        actual = _replay(rec["seed"], d1, d2, order, goal, mode, actions)
        for field in ("actions", "outcomes", "termination", "reads", "scans", "invalid",
                      "at_goal", "fork_choice", "success", "unsupported"):
            if field not in rec or rec[field] != actual[field]:
                raise ValueError(f"Inconsistent {field} in {pname} seed {rec['seed']}")
        if pname not in fit_policy_set:
            continue
        if success:
            successful_by_fit[pname] += 1
        if term_str == "ABSTAIN":
            refused_by_fit[pname] += 1
            if success:
                refused_success_by_fit[pname] += 1

        if unsupported:
            unsupported_by_fit[pname] += 1
            demo = tuple(int(a) for a in demo_actions_fn(d1, d2, order, goal, mode))
            info = error_locus.classify_trace(
                actions,
                demo,
                d1=d1,
                d2=d2,
                mode=mode,
                termination=term_str,
            )
            phase = str(info["phase"])
            unsup_phases_by_fit[pname][phase] = unsup_phases_by_fit[pname].get(phase, 0) + 1
            unsup_phases_pooled[phase] = unsup_phases_pooled.get(phase, 0) + 1

    return {
        "successful_by_fit": successful_by_fit,
        "total_successful": sum(successful_by_fit.values()),
        "refused_by_fit": refused_by_fit,
        "total_refused": sum(refused_by_fit.values()),
        "refused_success_by_fit": refused_success_by_fit,
        "total_refused_success": sum(refused_success_by_fit.values()),
        "unsupported_by_fit": unsupported_by_fit,
        "unsupported_phases_by_fit": unsup_phases_by_fit,
        "unsupported_phases_pooled": unsup_phases_pooled,
    }


def _per_fit_paired_deltas(
    target_groups: Mapping[Tuple[int, int, int, int], bool],
    control_groups: Mapping[Tuple[int, int, int, int], bool],
    fit_seeds: Sequence[int],
) -> Dict[str, int]:
    deltas: Dict[str, int] = {}
    for fs in fit_seeds:
        fs_int = int(fs)
        t_sub = {k: v for k, v in target_groups.items() if k[0] == fs_int}
        c_sub = {k: v for k, v in control_groups.items() if k[0] == fs_int}
        deltas[f"fit_{fs_int}"] = ts._paired_wins_losses(t_sub, c_sub)["delta"]
    return deltas


def score(
    root: Path | str,
    *,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = DELAY_PAIRS,
    expected_seeds: Optional[Sequence[int]] = FRESH_SEEDS,
    min_groups_per_pair: int = MIN_GROUPS_PER_PAIR,
    advantage_threshold: int = ADVANTAGE_THRESHOLD,
    demo_actions_fn: Optional[Callable[[int, int, int, int, str], Tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """Score a J334 output root directory against J334 frozen criteria."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"Root directory not found: {base}")

    demo_fn = revision_world.demo_actions if demo_actions_fn is None else demo_actions_fn
    pairs = tuple((int(d1), int(d2)) for d1, d2 in delay_pairs)
    fits = tuple(int(fs) for fs in fit_seeds)

    manifests: Dict[str, Dict[str, Any]] = {}
    arm_results: Dict[str, Dict[str, Any]] = {}
    episode_metrics: Dict[str, Dict[str, Any]] = {}
    summary_fps_before: Dict[str, Dict[str, Any]] = {}

    for arm in ARMS:
        manifest_path = base / arm / "manifest.json"
        live_dir = base / f"live-{arm}"
        manifests[arm] = _load_manifest(manifest_path, fit_seeds=fits)
        arm_results[arm] = ts._score_arm(
            live_dir,
            fit_seeds=fits,
            delay_pairs=pairs,
            expected_seeds=expected_seeds,
            demo_actions_fn=demo_fn,
        )
        summary = ts._load_json(live_dir / "summary.json")
        summary_fps_before[arm] = dict(summary.get("fingerprints", {}).get("before", {}))
        episode_metrics[arm] = _extract_episode_metrics(
            live_dir,
            fit_seeds=fits,
            demo_actions_fn=demo_fn,
        )

    integrity_failures: List[str] = []
    control_failures: List[str] = []
    benefit_failures: List[str] = []
    reliability_failures: List[str] = []

    # Cross-arm initial and batch fingerprint identity.
    init_fps = {arm: manifests[arm]["initial_fingerprint"] for arm in ARMS}
    batch_fps = {arm: manifests[arm]["batch_fingerprint"] for arm in ARMS}
    if len({json.dumps(v, sort_keys=True) for v in init_fps.values()}) != 1:
        integrity_failures.append("initial_fingerprint_mismatch_across_arms")
    if len({json.dumps(v, sort_keys=True) for v in batch_fps.values()}) != 1:
        integrity_failures.append("batch_fingerprint_mismatch_across_arms")

    for arm in ARMS:
        res = arm_results[arm]
        if not res["fingerprints_unchanged"]:
            integrity_failures.append(f"{arm}:fingerprints_changed")
        if summary_fps_before[arm] != manifests[arm]["final_fingerprints"]:
            integrity_failures.append(f"{arm}:final_fingerprint_mismatch_manifest")

        if res["script_exact_groups"] != res["script_total_groups"] or res["script_unsupported"] != 0:
            control_failures.append(
                f"{arm}:script_not_perfect={res['script_exact_groups']}/{res['script_total_groups']}"
            )
        if res["keep_initial_exact_groups"] != 0:
            control_failures.append(
                f"{arm}:keep_initial_exact_groups={res['keep_initial_exact_groups']}"
            )

    protected = arm_results["protected"]
    plastic = arm_results["plastic"]

    # Benefit gate (useful protection).
    paired: Dict[str, Dict[str, int]] = {}
    per_fit_deltas: Dict[str, Dict[str, int]] = {}
    for ctrl in CONTROLS:
        wl = ts._paired_wins_losses(protected["_fit_groups"], arm_results[ctrl]["_fit_groups"])
        paired[f"protected_vs_{ctrl}"] = wl
        per_fit_deltas[f"protected_vs_{ctrl}"] = _per_fit_paired_deltas(
            protected["_fit_groups"], arm_results[ctrl]["_fit_groups"], fits
        )
        if wl["delta"] < advantage_threshold:
            benefit_failures.append(f"protected_vs_{ctrl}:delta={wl['delta']}<{advantage_threshold}")

    for pname, delta in per_fit_deltas["protected_vs_plastic"].items():
        if delta < 0:
            benefit_failures.append(f"protected_vs_plastic:{pname}:delta={delta}<0")

    if protected["total_unsupported"] >= plastic["total_unsupported"]:
        benefit_failures.append(
            f"protected_unsupported={protected['total_unsupported']}"
            f">=plastic_unsupported={plastic['total_unsupported']}"
        )

    # Reliability gate (independent).
    for fs in fits:
        pname = f"fit_{fs}"
        for d1, d2 in pairs:
            pk = ts._pair_key(d1, d2)
            cnt = protected["per_fit_delay_exact"][pname][pk]
            if cnt < min_groups_per_pair:
                reliability_failures.append(
                    f"protected:{pname}:{pk}:exact_groups={cnt}<{min_groups_per_pair}"
                )
    if protected["total_unsupported"] != 0:
        reliability_failures.append(f"protected:unsupported={protected['total_unsupported']}")
    if protected["faulty_reads"] != 0:
        reliability_failures.append(f"protected:faulty_reads={protected['faulty_reads']}")

    integrity_ok = len(integrity_failures) == 0
    controls_ok = len(control_failures) == 0
    benefit_gate = integrity_ok and controls_ok and len(benefit_failures) == 0
    reliability_gate = integrity_ok and controls_ok and len(reliability_failures) == 0

    public_arms: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        pub = {k: v for k, v in arm_results[arm].items() if not k.startswith("_")}
        pub.update(episode_metrics[arm])
        public_arms[arm] = pub

    return {
        "experiment_id": EXPERIMENT_ID,
        "root": str(base),
        "integrity_ok": integrity_ok,
        "controls_ok": controls_ok,
        "benefit_gate": benefit_gate,
        "reliability_gate": reliability_gate,
        "gate": benefit_gate and reliability_gate,
        "min_groups_per_pair": int(min_groups_per_pair),
        "advantage_threshold": int(advantage_threshold),
        "failures": {
            "integrity": integrity_failures,
            "controls": control_failures,
            "benefit": benefit_failures,
            "reliability": reliability_failures,
        },
        "paired_wins_losses": paired,
        "per_fit_deltas": per_fit_deltas,
        "faulty_reads": {arm: arm_results[arm]["faulty_reads"] for arm in ARMS},
        "unsupported": {arm: arm_results[arm]["total_unsupported"] for arm in ARMS},
        "successful_episodes": {arm: episode_metrics[arm]["total_successful"] for arm in ARMS},
        "refused_episodes": {arm: episode_metrics[arm]["total_refused"] for arm in ARMS},
        "arms": public_arms,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    result = score(args.root)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
