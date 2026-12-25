"""Can anonymous directed spelling pairs recover their action without bags? (J96).

Isolates whether J95's mean normalized LCP spelling prior can safely label
individual directed pairs when the two supplied bag labels are removed.

Loads J91 once (seeds 23/25/31), derives two opaque hub actions from topology
via J95, and computes each opaque hub action's mean normalized LCP score from
the 240 local probes. Flattens all 89 accepted directed spelling pairs, sorts
them canonically, and shuffles with ``np.random.default_rng(96).permutation``.

The selector sees ONLY the shuffled pairs and the two opaque local action mean
LCP scores (no grouping labels, pair origin/index, roles, state_ids, perm,
atlas, queries, gold, or global class sizes).

Policy:
- Group shuffled pairs by normalized source ``nav.key(src)``.
- Two edges per hub: assign higher individual LCP to higher local mean action
  and lower to lower; ties abstain both.
- Singleton hub: compare individual LCP to the midpoint of the two local means;
  equality abstains.
- Reject malformed inputs, duplicate normalized directed pairs, hub degree > 2,
  and ambiguous (equal or non-finite) local means.

Control:
- Independent midpoint classifier on every edge.
- Reversed primary assignment keeping refusals.
- Order-invariance check under reversed input row order.

All assignments are frozen before scoring against trusted J31 ``perm`` and the
original bag identities.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.ungrouped_pairs --data-root .data
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import offline_bundle as ob
from experiments import state_probes as sp
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/ungrouped-pairs.json"
OUT_MD_PATH = ROOT / "notes/results/ungrouped-pairs.md"
MAX_JSON_BYTES = 1_000_000
SHUFFLE_SEED = 96
MIN_PRIMARY_CORRECT = 80
REQUIRED_TOTAL_PAIRS = 89
REQUIRED_CAP_PAIRS = 43
REQUIRED_ADJ_PAIRS = 46


def pair_lcp_score(pair: tuple[str, str]) -> float:
    """Normalized LCP score for a single directed spelling pair."""
    return l95.normalized_lcp_score([pair])


def _validate_local_means(local_means: dict[int, float]) -> tuple[tuple[int, float], tuple[int, float]]:
    if not isinstance(local_means, dict) or len(local_means) != 2:
        raise ValueError("local_means must be a dict with exactly 2 opaque actions")
    items: list[tuple[int, float]] = []
    for k, v in local_means.items():
        if not isinstance(k, int) or isinstance(k, bool):
            raise ValueError(f"Invalid action id: {k!r}")
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            raise ValueError(f"Invalid local mean score for action {k}: {v!r}")
        items.append((k, float(v)))
    if items[0][1] == items[1][1]:
        raise ValueError(f"Ambiguous local means: tied score {items[0][1]}")
    items.sort(key=lambda kv: kv[1])
    return items[0], items[1]


def validate_and_normalize_pairs(pairs: Any) -> list[tuple[str, str]]:
    """Validate directed pairs and reject malformed entries or normalized duplicates."""
    if not isinstance(pairs, (list, tuple)) or len(pairs) == 0:
        raise ValueError("pairs must be a non-empty sequence of (src, dst) pairs")
    normalized: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for idx, item in enumerate(pairs):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Malformed pair at index {idx}: {item!r}")
        src, dst = item[0], item[1]
        if not isinstance(src, str) or not isinstance(dst, str):
            raise ValueError(f"Non-string pair endpoint at index {idx}: {item!r}")
        k_src = nav.key(src)
        k_dst = nav.key(dst)
        if not k_src or not k_dst:
            raise ValueError(f"Empty normalized endpoint at index {idx}: {item!r}")
        sig = (k_src, k_dst)
        if sig in seen:
            raise ValueError(f"Duplicate normalized directed pair at index {idx}: {item!r}")
        seen.add(sig)
        normalized.append((src, dst))
    return normalized


def select_actions(
    shuffled_pairs: list[tuple[str, str]],
    local_means: dict[int, float],
) -> list[dict[str, Any]]:
    """Group by normalized source; assign 2-edge hubs pairwise and singletons by midpoint."""
    (low_act, low_mean), (high_act, high_mean) = _validate_local_means(local_means)
    midpoint = 0.5 * (low_mean + high_mean)
    clean_pairs = validate_and_normalize_pairs(shuffled_pairs)

    groups: dict[str, list[int]] = {}
    for idx, (src, _dst) in enumerate(clean_pairs):
        groups.setdefault(nav.key(src), []).append(idx)

    decisions: list[dict[str, Any]] = [{}] * len(clean_pairs)
    scores = [pair_lcp_score(p) for p in clean_pairs]

    for _hub_key, idxs in groups.items():
        if len(idxs) == 1:
            i = idxs[0]
            s = scores[i]
            if s > midpoint:
                action: int | None = high_act
                reason = "singleton_above_midpoint"
            elif s < midpoint:
                action = low_act
                reason = "singleton_below_midpoint"
            else:
                action = None
                reason = "singleton_midpoint_tie"
            decisions[i] = {
                "pair": list(clean_pairs[i]),
                "score": s,
                "group_kind": "singleton",
                "action": action,
                "reason": reason,
            }
        elif len(idxs) == 2:
            i, j = idxs
            si, sj = scores[i], scores[j]
            if si == sj:
                decisions[i] = {
                    "pair": list(clean_pairs[i]),
                    "score": si,
                    "group_kind": "paired",
                    "action": None,
                    "reason": "paired_tie",
                }
                decisions[j] = {
                    "pair": list(clean_pairs[j]),
                    "score": sj,
                    "group_kind": "paired",
                    "action": None,
                    "reason": "paired_tie",
                }
            elif si > sj:
                decisions[i] = {
                    "pair": list(clean_pairs[i]),
                    "score": si,
                    "group_kind": "paired",
                    "action": high_act,
                    "reason": "paired_high",
                }
                decisions[j] = {
                    "pair": list(clean_pairs[j]),
                    "score": sj,
                    "group_kind": "paired",
                    "action": low_act,
                    "reason": "paired_low",
                }
            else:
                decisions[i] = {
                    "pair": list(clean_pairs[i]),
                    "score": si,
                    "group_kind": "paired",
                    "action": low_act,
                    "reason": "paired_low",
                }
                decisions[j] = {
                    "pair": list(clean_pairs[j]),
                    "score": sj,
                    "group_kind": "paired",
                    "action": high_act,
                    "reason": "paired_high",
                }
        else:
            raise ValueError(f"Unsupported hub degree {len(idxs)} for normalized source {_hub_key!r}")
    return decisions


def select_independent_midpoint(
    shuffled_pairs: list[tuple[str, str]],
    local_means: dict[int, float],
) -> list[dict[str, Any]]:
    """Control: classify every edge independently against the midpoint of local means."""
    (low_act, low_mean), (high_act, high_mean) = _validate_local_means(local_means)
    midpoint = 0.5 * (low_mean + high_mean)
    clean_pairs = validate_and_normalize_pairs(shuffled_pairs)
    out: list[dict[str, Any]] = []
    for p in clean_pairs:
        s = pair_lcp_score(p)
        if s > midpoint:
            action: int | None = high_act
            reason = "midpoint_above"
        elif s < midpoint:
            action = low_act
            reason = "midpoint_below"
        else:
            action = None
            reason = "midpoint_tie"
        out.append({
            "pair": list(p),
            "score": s,
            "action": action,
            "reason": reason,
        })
    return out


def reverse_assignments(
    decisions: list[dict[str, Any]],
    local_means: dict[int, float],
) -> list[int | None]:
    """Reverse non-abstaining assignments between the two opaque actions, keeping refusals."""
    (low_act, _), (high_act, _) = _validate_local_means(local_means)
    swap = {low_act: high_act, high_act: low_act}
    return [None if d["action"] is None else swap[int(d["action"])] for d in decisions]


def verify_order_invariance(
    shuffled_pairs: list[tuple[str, str]],
    local_means: dict[int, float],
    base_decisions: list[dict[str, Any]],
) -> bool:
    """Verify selector output is invariant under reversal of input row order."""
    rev_pairs = list(reversed(shuffled_pairs))
    rev_decisions = list(reversed(select_actions(rev_pairs, local_means)))
    if len(rev_decisions) != len(base_decisions):
        return False
    for a, b in zip(base_decisions, rev_decisions, strict=True):
        if a["pair"] != b["pair"] or a["action"] != b["action"]:
            return False
    return True


def _score_actions(
    actions: list[int | None],
    audit_roles: list[str],
    group_kinds: list[str],
    role_to_action: dict[str, int],
    pairs: list[tuple[str, str]],
    scores: list[float],
) -> dict[str, Any]:
    total = len(actions)
    correct = wrong = abstain = 0
    by_role: dict[str, dict[str, int]] = {
        "cap": {"total": 0, "correct": 0, "wrong": 0, "abstain": 0},
        "adj": {"total": 0, "correct": 0, "wrong": 0, "abstain": 0},
    }
    by_group: dict[str, dict[str, int]] = {
        "paired": {"total": 0, "correct": 0, "wrong": 0, "abstain": 0},
        "singleton": {"total": 0, "correct": 0, "wrong": 0, "abstain": 0},
    }
    mistakes: list[dict[str, Any]] = []

    for pred, role, kind, pair, score in zip(actions, audit_roles, group_kinds, pairs, scores, strict=True):
        expected = role_to_action[role]
        if pred is None:
            outcome = "abstain"
            abstain += 1
        elif pred == expected:
            outcome = "correct"
            correct += 1
        else:
            outcome = "wrong"
            wrong += 1
        by_role[role]["total"] += 1
        by_role[role][outcome] += 1
        by_group[kind]["total"] += 1
        by_group[kind][outcome] += 1
        if outcome != "correct":
            mistakes.append({
                "pair": list(pair),
                "role": role,
                "group_kind": kind,
                "score": score,
                "predicted": pred,
                "expected": expected,
                "outcome": outcome,
            })

    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "abstain": abstain,
        "by_role": by_role,
        "by_group": by_group,
        "mistakes": mistakes,
    }


def run_benchmark(data_root: Path) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    # Load J91 once (seeds 23/25/31) and derive J95 opaque topology & local bags (240 probes).
    bundle = ob.load_bundle(bundle_path)
    full_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))

    codes = bundle.system.navigator.codes
    maps = bundle.system.navigator.maps
    missing_state = bundle.system.missing_state
    action_candidates, _cand_rec = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _inv_rec = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
    local_bags, startup_lookups = l95.probe_local_hub_bags(bundle.system.local_familiar, h2l_a, h2l_b)

    local_means: dict[int, float] = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }
    (low_act, low_mean), (high_act, high_mean) = _validate_local_means(local_means)
    midpoint = 0.5 * (low_mean + high_mean)

    # Flatten all 89 accepted directed spelling pairs, sort, then shuffle with rng(96).
    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    rng = np.random.default_rng(SHUFFLE_SEED)
    perm_idx = rng.permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    # Selector sees ONLY shuffled_pairs and opaque local_means.
    primary_decisions = select_actions(shuffled_pairs, local_means)
    midpoint_decisions = select_independent_midpoint(shuffled_pairs, local_means)
    reversed_actions = reverse_assignments(primary_decisions, local_means)
    invariance_ok = verify_order_invariance(shuffled_pairs, local_means, primary_decisions)

    # --- Freeze complete. Scorer only below this line. ---
    trusted_perm = tuple(int(x) for x in full_evidence["perm"])
    role_to_action = {"cap": trusted_perm[0], "adj": trusted_perm[2]}
    cap_keys = {(nav.key(a), nav.key(b)) for a, b in cap_pairs}
    adj_keys = {(nav.key(a), nav.key(b)) for a, b in adj_pairs}
    if cap_keys & adj_keys:
        raise ValueError("Overlap between accepted_cap_pairs and accepted_adj_pairs")

    audit_roles: list[str] = []
    for a, b in shuffled_pairs:
        sig = (nav.key(a), nav.key(b))
        if sig in cap_keys:
            audit_roles.append("cap")
        elif sig in adj_keys:
            audit_roles.append("adj")
        else:
            raise ValueError(f"Pair missing from audit bags: {(a, b)!r}")

    group_kinds = [d["group_kind"] for d in primary_decisions]
    scores = [d["score"] for d in primary_decisions]
    primary_actions = [d["action"] for d in primary_decisions]
    midpoint_actions = [d["action"] for d in midpoint_decisions]

    majority_role = "adj" if len(adj_pairs) >= len(cap_pairs) else "cap"
    majority_actions: list[int | None] = [role_to_action[majority_role]] * len(shuffled_pairs)

    primary_sum = _score_actions(primary_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores)
    midpoint_sum = _score_actions(midpoint_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores)
    reversed_sum = _score_actions(reversed_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores)
    majority_sum = _score_actions(majority_actions, audit_roles, group_kinds, role_to_action, shuffled_pairs, scores)

    gates = {
        "primary_ge_80_correct": primary_sum["correct"] >= MIN_PRIMARY_CORRECT,
        "primary_zero_wrong": primary_sum["wrong"] == 0,
        "primary_beats_majority": primary_sum["correct"] > majority_sum["correct"],
        "order_invariant": invariance_ok,
    }
    gates["passed"] = all(gates.values())

    records: list[dict[str, Any]] = []
    for i, (pd, md, ra, role) in enumerate(
        zip(primary_decisions, midpoint_decisions, reversed_actions, audit_roles, strict=True)
    ):
        records.append({
            "idx": i,
            "pair": pd["pair"],
            "score": pd["score"],
            "group_kind": pd["group_kind"],
            "primary_action": pd["action"],
            "primary_reason": pd["reason"],
            "midpoint_action": md["action"],
            "reversed_action": ra,
            "audit_role": role,
            "audit_expected_action": role_to_action[role],
        })

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "transition_tol": bm.TRANSITION_TOL,
            "startup_lookups": startup_lookups,
            "total_pairs": len(shuffled_pairs),
            "cap_pairs": len(cap_pairs),
            "adj_pairs": len(adj_pairs),
        },
        "local_means": {
            "hub_actions": [int(h2l_a), int(h2l_b)],
            "leaf_inverses": [int(l2h_a), int(l2h_b)],
            "local_bag_sizes": [len(local_bags[0]), len(local_bags[1])],
            "by_action": {str(k): v for k, v in local_means.items()},
            "low_action": low_act,
            "low_mean": low_mean,
            "high_action": high_act,
            "high_mean": high_mean,
            "midpoint": midpoint,
        },
        "scorer_only": {
            "trusted_perm": list(trusted_perm),
            "role_to_action": role_to_action,
            "majority_role": majority_role,
        },
        "invariance_ok": invariance_ok,
        "summary": {
            "primary": primary_sum,
            "midpoint_control": midpoint_sum,
            "reversed_control": reversed_sum,
            "majority_oracle": majority_sum,
        },
        "gates": gates,
        "records": records,
        "limitations": (
            "Directions of all 89 accepted pairs are supplied; morphology prior "
            "(normalized LCP after nav.key) is calibrated on a closed 240-probe local "
            "vocabulary; no live integration or downstream retrieval claim is made."
        ),
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    if len(raw.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {len(raw.encode('utf-8'))}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    cfg = report["config"]
    lm = report["local_means"]
    s = report["summary"]
    g = report["gates"]

    lines = [
        "# J96 Ungrouped Pairs",
        "",
        "Can anonymous directed spelling pairs recover their opaque hub action without the two supplied bag labels?",
        "",
        "## Setup",
        f"- J91 seeds: `{cfg['nav_seed']}/{cfg['visual_seed']}/{cfg['evidence_seed']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Startup local probes: `{cfg['startup_lookups']}` (bag sizes `{lm['local_bag_sizes']}`)",
        f"- Hub actions: `{lm['hub_actions']}` (leaf inverses `{lm['leaf_inverses']}`)",
        f"- Local mean LCP: low action `{lm['low_action']}` = `{lm['low_mean']:.6f}`, high action `{lm['high_action']}` = `{lm['high_mean']:.6f}`, midpoint = `{lm['midpoint']:.6f}`",
        f"- Total pairs: `{cfg['total_pairs']}` (cap `{cfg['cap_pairs']}`, adj `{cfg['adj_pairs']}`)",
        f"- Order invariance (reversed rows): `{report['invariance_ok']}`",
        "",
        "## Results",
        "| Arm | Correct | Wrong | Abstain | Cap (C/W/A) | Adj (C/W/A) | Paired (C/W/A) | Singleton (C/W/A) |",
        "|---|---:|---:|---:|---|---|---|---|",
    ]
    for name, v in s.items():
        br = v["by_role"]
        bg = v["by_group"]
        lines.append(
            f"| {name} | {v['correct']}/{v['total']} | {v['wrong']} | {v['abstain']} "
            f"| {br['cap']['correct']}/{br['cap']['wrong']}/{br['cap']['abstain']} "
            f"| {br['adj']['correct']}/{br['adj']['wrong']}/{br['adj']['abstain']} "
            f"| {bg['paired']['correct']}/{bg['paired']['wrong']}/{bg['paired']['abstain']} "
            f"| {bg['singleton']['correct']}/{bg['singleton']['wrong']}/{bg['singleton']['abstain']} |"
        )
    lines.extend([
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Primary Mistakes",
    ])
    if not s["primary"]["mistakes"]:
        lines.append("- None.")
    else:
        for m in s["primary"]["mistakes"]:
            lines.append(
                f"- `{m['pair'][0]} -> {m['pair'][1]}` ({m['role']}, {m['group_kind']}, score `{m['score']:.6f}`): "
                f"predicted `{m['predicted']}`, expected `{m['expected']}` ({m['outcome']})"
            )
    lines.extend([
        "",
        "## Limitations",
        report["limitations"],
        "",
    ])
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    args = parser.parse_args()

    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "config": report["config"],
        "local_means": report["local_means"],
        "invariance_ok": report["invariance_ok"],
        "summary": {
            k: {sk: sv for sk, sv in v.items() if sk != "mistakes"}
            for k, v in report["summary"].items()
        },
        "gates": report["gates"],
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
