"""J332-error-locus: Descriptive first-divergence analysis of J331 transfer traces.

Classifies where held-out transfer episodes first depart from the J313
``demo_actions`` reference using longest common prefix. No fitting, tuning,
intervention, or causal attribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from experiments import revision_eval, revision_fit, revision_world, transplant_score
from experiments.branch_env import INSPECT_0, INSPECT_1
from jepa_play import read_action

EXPERIMENT_ID: str = "J332-error-locus"

DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(330100, 330132))
DEFAULT_DELAY_PAIRS: Tuple[Tuple[int, int], ...] = revision_eval.ALL_DELAY_PAIRS
DEFAULT_FIT_SEEDS: Tuple[int, ...] = transplant_score.FIT_SEEDS
ORDERS: Tuple[int, ...] = transplant_score.ORDERS
GOALS: Tuple[int, ...] = transplant_score.GOALS
MODES: Tuple[str, ...] = transplant_score.MODES
CASES_PER_GROUP: int = transplant_score.CASES_PER_GROUP

PHASES: Tuple[str, ...] = (
    "before_q",
    "q_read_skipped",
    "q_other",
    "reply",
    "post_query_neutral",
    "fork",
    "final_answer",
    "no_deviation",
)

ACQUISITION_OR_EARLY_PHASES: frozenset[str] = frozenset(
    {"before_q", "q_read_skipped"}
)


def _fork_index(d1: int, d2: int, mode: str) -> Optional[int]:
    if mode in revision_world.CLEAN_MODES:
        return d1 + d2 + 4
    if mode in ("flip", "keep"):
        return d1 + d2 + 5
    return None


def _phase_for_index(idx: int, d1: int, d2: int, mode: str) -> str:
    q_idx = d1 + 3
    if idx < q_idx:
        return "before_q"
    if idx == q_idx:
        if mode in revision_eval.READ_REQUIRED_MODES:
            return "q_read_skipped"
        return "q_other"
    if mode == "offline_uncertain":
        return "q_other"
    if mode == "absent":
        return "reply"
    if mode in ("flip", "keep"):
        reply_idx = q_idx + 1
        fork_idx = q_idx + d2 + 2
        if idx == reply_idx:
            return "reply"
        if idx < fork_idx:
            return "post_query_neutral"
        if idx == fork_idx:
            return "fork"
        return "final_answer"
    # clean modes: online_clean, offline_clean
    fork_idx = q_idx + d2 + 1
    if idx < fork_idx:
        return "post_query_neutral"
    if idx == fork_idx:
        return "fork"
    return "final_answer"


def classify_trace(
    actions: Sequence[int],
    demo: Sequence[int],
    *,
    d1: int,
    d2: int,
    mode: str,
    termination: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify first mismatch from ``demo`` using longest common prefix."""
    n_act = len(actions)
    n_demo = len(demo)
    lcp = 0
    limit = min(n_act, n_demo)
    while lcp < limit and actions[lcp] == demo[lcp]:
        lcp += 1

    if lcp == n_act == n_demo:
        return {
            "phase": "no_deviation",
            "lcp": lcp,
            "first_mismatch_index": None,
            "expected_action": None,
            "actual_action": None,
            "fork_subtype": None,
            "ambiguity": None,
        }

    ambiguity: Optional[str] = None
    if lcp == n_act and n_act < n_demo:
        ambiguity = "truncation"
    elif lcp == n_demo and n_act > n_demo:
        ambiguity = "overrun"
    elif termination == "TIMEOUT":
        ambiguity = "timeout"

    idx = min(lcp, n_demo - 1)
    phase = _phase_for_index(idx, d1, d2, mode)
    expected = int(demo[lcp]) if lcp < n_demo else None
    actual = int(actions[lcp]) if lcp < n_act else None

    fork_subtype: Optional[str] = None
    if phase == "fork":
        if actual in (INSPECT_0, INSPECT_1) and expected in (INSPECT_0, INSPECT_1) and actual != expected:
            fork_subtype = "wrong_inspect"
        else:
            fork_subtype = "other_action"

    return {
        "phase": phase,
        "lcp": lcp,
        "first_mismatch_index": lcp,
        "expected_action": expected,
        "actual_action": actual,
        "fork_subtype": fork_subtype,
        "ambiguity": ambiguity,
    }


def _validate_record_strict(rec: Any) -> Dict[str, Any]:
    if not isinstance(rec, dict):
        raise ValueError(f"Trace record must be a JSON object, got {type(rec).__name__}")
    for key in ("policy", "mode", "termination"):
        if type(rec.get(key)) is not str:
            raise ValueError(f"Invalid or missing string field {key!r}: {rec.get(key)!r}")
    for key in ("seed", "d1", "d2", "goal", "order", "reads", "scans", "invalid"):
        if type(rec.get(key)) is not int:
            raise ValueError(f"Invalid or missing int field {key!r}: {rec.get(key)!r}")
    for key in ("success", "unsupported", "at_goal"):
        if type(rec.get(key)) is not bool:
            raise ValueError(f"Invalid or missing bool field {key!r}: {rec.get(key)!r}")
    if rec["mode"] not in MODES:
        raise ValueError(f"Unknown mode {rec['mode']!r}")
    if rec["order"] not in ORDERS or rec["goal"] not in GOALS:
        raise ValueError(f"Invalid order/goal: {rec['order']!r}/{rec['goal']!r}")
    if rec["d1"] not in (1, 2, 3) or rec["d2"] not in (1, 2, 3):
        raise ValueError(f"Invalid delay pair: {(rec['d1'], rec['d2'])!r}")
    fc = rec.get("fork_choice")
    if fc is not None and (type(fc) is not int or fc not in (0, 1)):
        raise ValueError(f"Invalid fork_choice: {fc!r}")
    outcomes = rec.get("outcomes")
    actions = transplant_score._validate_actions(rec.get("actions"))
    if not isinstance(outcomes, list) or len(outcomes) != len(actions):
        raise ValueError("outcomes must be a list matching actions length")
    if any(type(o) is not int for o in outcomes):
        raise ValueError("outcomes entries must be ints")
    return rec


def _decision_label(unsupported_by_phase: Dict[str, int], total_unsupported: int) -> str:
    if total_unsupported == 0:
        return "no_unsupported"
    acq = sum(unsupported_by_phase.get(p, 0) for p in ACQUISITION_OR_EARLY_PHASES)
    fork = unsupported_by_phase.get("fork", 0)
    if acq * 3 >= total_unsupported * 2:
        return "prioritize_evidence_acquisition"
    if fork * 3 >= total_unsupported * 2:
        return "investigate_recurrent_decision_use"
    return "separate_failure_families"


def analyze_dir(
    transfer_dir: Path | str,
    *,
    expected_seeds: Sequence[int] = DEFAULT_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = DEFAULT_DELAY_PAIRS,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    demo_actions_fn: Optional[Callable[[int, int, int, int, str], Tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """Validate J331 transfer traces and classify first divergence per episode."""
    base = Path(transfer_dir)
    summary_path = base / "summary.json"
    traces_path = base / "traces.jsonl"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary.json: {summary_path}")
    if not traces_path.is_file():
        raise FileNotFoundError(f"Missing traces.jsonl: {traces_path}")

    summary = transplant_score._load_json(summary_path)
    records = transplant_score._load_traces(traces_path)
    demo_fn = revision_world.demo_actions if demo_actions_fn is None else demo_actions_fn

    seeds = [int(s) for s in expected_seeds]
    pairs = [(int(d1), int(d2)) for d1, d2 in delay_pairs]
    fits = [int(fs) for fs in fit_seeds]

    if summary.get("seeds") != seeds:
        raise ValueError(f"Unexpected seeds in {summary_path}")
    if summary.get("delay_pairs") != [[d1, d2] for d1, d2 in pairs]:
        raise ValueError(f"Unexpected delay_pairs in {summary_path}")

    fps = summary.get("fingerprints", {})
    fp_before = fps.get("before", {})
    fp_after = fps.get("after", {})
    expected_fp_keys = {str(fs) for fs in fits}
    fingerprints_unchanged = (
        fps.get("unchanged") is True
        and set(fp_before.keys()) == expected_fp_keys
        and set(fp_after.keys()) == expected_fp_keys
        and fp_before == fp_after
    )
    if not fingerprints_unchanged:
        raise ValueError(f"Parameter fingerprints missing or changed in {summary_path}")

    fit_policies = [f"fit_{fs}" for fs in fits]
    expected_policies = fit_policies + list(revision_eval.SCRIPT_VARIANTS)

    seen_keys: set[Tuple[str, int, int, int, int, int, str]] = set()
    script_mismatches = 0

    by_fit_phase_total: Dict[str, Dict[str, int]] = {
        p: {ph: 0 for ph in PHASES} for p in fit_policies
    }
    by_fit_phase_unsup: Dict[str, Dict[str, int]] = {
        p: {ph: 0 for ph in PHASES} for p in fit_policies
    }
    by_fit_mode_phase_total: Dict[str, Dict[str, Dict[str, int]]] = {
        p: {m: {ph: 0 for ph in PHASES} for m in MODES} for p in fit_policies
    }
    by_fit_mode_phase_unsup: Dict[str, Dict[str, Dict[str, int]]] = {
        p: {m: {ph: 0 for ph in PHASES} for m in MODES} for p in fit_policies
    }
    fork_subtypes_unsup: Dict[str, Dict[str, int]] = {
        p: {"wrong_inspect": 0, "other_action": 0} for p in fit_policies
    }
    fork_subtypes_total: Dict[str, Dict[str, int]] = {
        p: {"wrong_inspect": 0, "other_action": 0} for p in fit_policies
    }
    exact_prefork_unsup: Dict[str, int] = {p: 0 for p in fit_policies}
    required_read_through_fork_unsup: Dict[str, int] = {p: 0 for p in fit_policies}
    successful_episodes: Dict[str, int] = {p: 0 for p in fit_policies}
    episode_totals: Dict[str, int] = {p: 0 for p in fit_policies}
    unsupported_totals: Dict[str, int] = {p: 0 for p in fit_policies}
    ambiguities: Dict[str, int] = {"truncation": 0, "overrun": 0, "timeout": 0}
    by_policy_group: Dict[Tuple[str, int, int, int], List[bool]] = {}

    for raw in records:
        rec = _validate_record_strict(raw)
        key = (
            rec["policy"],
            rec["seed"],
            rec["d1"],
            rec["d2"],
            rec["order"],
            rec["goal"],
            rec["mode"],
        )
        if key in seen_keys:
            raise ValueError(f"Duplicate trace key in {traces_path}: {key!r}")
        seen_keys.add(key)

        pname, _, d1, d2, order, goal, mode = key
        actions = tuple(rec["actions"])
        demo = tuple(int(a) for a in demo_fn(d1, d2, order, goal, mode))
        is_exact = bool(rec["success"] is True and actions == demo)
        by_policy_group.setdefault((pname, key[1], d1, d2), []).append(is_exact)

        if pname == "script":
            if actions != demo or not rec["success"] or rec["unsupported"]:
                script_mismatches += 1
            continue
        if pname not in fit_policies:
            continue

        info = classify_trace(
            actions,
            demo,
            d1=d1,
            d2=d2,
            mode=mode,
            termination=rec["termination"],
        )
        phase = info["phase"]
        episode_totals[pname] += 1
        by_fit_phase_total[pname][phase] += 1
        by_fit_mode_phase_total[pname][mode][phase] += 1
        if rec["success"]:
            successful_episodes[pname] += 1

        if info["fork_subtype"] is not None:
            fork_subtypes_total[pname][info["fork_subtype"]] += 1

        if info["ambiguity"] is not None:
            ambiguities[info["ambiguity"]] = ambiguities.get(info["ambiguity"], 0) + 1

        if rec["unsupported"]:
            unsupported_totals[pname] += 1
            by_fit_phase_unsup[pname][phase] += 1
            by_fit_mode_phase_unsup[pname][mode][phase] += 1
            if info["fork_subtype"] is not None:
                fork_subtypes_unsup[pname][info["fork_subtype"]] += 1

            fidx = _fork_index(d1, d2, mode)
            if fidx is not None and len(actions) >= fidx and tuple(actions[:fidx]) == demo[:fidx]:
                exact_prefork_unsup[pname] += 1
                if mode in ("flip", "keep") and rec["reads"] == 1:
                    required_read_through_fork_unsup[pname] += 1

    expected_keys = {
        (p, s, d1, d2, o, g, m)
        for p in expected_policies
        for s in seeds
        for d1, d2 in pairs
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
    if script_mismatches > 0:
        raise ValueError(f"Script actions differed from demonstrations in {script_mismatches} traces")

    exact_groups_by_fit: Dict[str, int] = {}
    for pname in fit_policies:
        exact_groups_by_fit[pname] = sum(
            1
            for s in seeds
            for d1, d2 in pairs
            if len(by_policy_group[(pname, s, d1, d2)]) == CASES_PER_GROUP
            and all(by_policy_group[(pname, s, d1, d2)])
        )

    pooled_phase_total = {
        ph: sum(by_fit_phase_total[p][ph] for p in fit_policies) for ph in PHASES
    }
    pooled_phase_unsup = {
        ph: sum(by_fit_phase_unsup[p][ph] for p in fit_policies) for ph in PHASES
    }
    pooled_mode_phase_total = {
        m: {ph: sum(by_fit_mode_phase_total[p][m][ph] for p in fit_policies) for ph in PHASES}
        for m in MODES
    }
    pooled_mode_phase_unsup = {
        m: {ph: sum(by_fit_mode_phase_unsup[p][m][ph] for p in fit_policies) for ph in PHASES}
        for m in MODES
    }
    pooled_fork_unsup = {
        k: sum(fork_subtypes_unsup[p][k] for p in fit_policies)
        for k in ("wrong_inspect", "other_action")
    }
    pooled_fork_total = {
        k: sum(fork_subtypes_total[p][k] for p in fit_policies)
        for k in ("wrong_inspect", "other_action")
    }
    pooled_unsup = sum(unsupported_totals.values())
    pooled_episodes = sum(episode_totals.values())
    pooled_successful = sum(successful_episodes.values())
    pooled_exact_groups = sum(exact_groups_by_fit.values())

    decision_by_fit = {
        p: _decision_label(by_fit_phase_unsup[p], unsupported_totals[p]) for p in fit_policies
    }
    decision_pooled = _decision_label(pooled_phase_unsup, pooled_unsup)

    return {
        "experiment_id": EXPERIMENT_ID,
        "transfer_dir": str(base),
        "fingerprints_unchanged": fingerprints_unchanged,
        "script_mismatches": script_mismatches,
        "seeds_count": len(seeds),
        "delay_pairs": [list(p) for p in pairs],
        "fit_seeds": fits,
        "decision_pooled": decision_pooled,
        "decision_by_fit": decision_by_fit,
        "pooled": {
            "episodes": pooled_episodes,
            "successful_episodes": pooled_successful,
            "unsupported": pooled_unsup,
            "exact_groups": pooled_exact_groups,
            "by_phase_total": pooled_phase_total,
            "by_phase_unsupported": pooled_phase_unsup,
            "by_mode_phase_total": pooled_mode_phase_total,
            "by_mode_phase_unsupported": pooled_mode_phase_unsup,
            "fork_subtypes_total": pooled_fork_total,
            "fork_subtypes_unsupported": pooled_fork_unsup,
            "exact_prefork_unsupported": sum(exact_prefork_unsup.values()),
            "required_read_through_fork_unsupported": sum(
                required_read_through_fork_unsup.values()
            ),
        },
        "by_fit": {
            p: {
                "episodes": episode_totals[p],
                "successful_episodes": successful_episodes[p],
                "unsupported": unsupported_totals[p],
                "exact_groups": exact_groups_by_fit[p],
                "by_phase_total": by_fit_phase_total[p],
                "by_phase_unsupported": by_fit_phase_unsup[p],
                "by_mode_phase_total": by_fit_mode_phase_total[p],
                "by_mode_phase_unsupported": by_fit_mode_phase_unsup[p],
                "fork_subtypes_total": fork_subtypes_total[p],
                "fork_subtypes_unsupported": fork_subtypes_unsup[p],
                "exact_prefork_unsupported": exact_prefork_unsup[p],
                "required_read_through_fork_unsupported": required_read_through_fork_unsup[p],
            }
            for p in fit_policies
        },
        "ambiguities": ambiguities,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer_dir", type=Path)
    args = parser.parse_args(argv)
    result = analyze_dir(args.transfer_dir)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
