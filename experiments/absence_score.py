"""J399-absence-score: Independent evidence scoring for Gate B absence worlds.

Reconstructs worlds and replays recorded actions on a fresh ``BranchEnv`` to
verify outcomes, independently enforce BOTH absent fork edges for ``ABSTAIN``,
check exact identical-input witnesses on both-missing worlds, detect the
stop-on-first-missing shortcut signature, and evaluate all decision criteria.

No top-level imports of sibling J397-399 modules (``absence_world``,
``absence_rollout``). Sibling ``experiments.*`` helpers are imported lazily.

CLI:
  python -m experiments.absence_score --traces PATH --out NEW_DIR
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J399-absence-score"

HELD_OUT_SEED: int = 397000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

SIDES: Tuple[int, ...] = (0, 1)
KINDS: Tuple[int, ...] = (0, 1, 2)  # 0=switch, 1=tentative-missing, 2=both-missing

DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
PLAIN_POLICIES: Tuple[str, ...] = tuple(f"plain_{s}" for s in DEFAULT_FIT_SEEDS)
STABLE_POLICIES: Tuple[str, ...] = tuple(f"stable_{s}" for s in DEFAULT_FIT_SEEDS)
BASELINE_POLICIES: Tuple[str, ...] = ("script", "fixed_left", "shortcut")
EXPECTED_POLICIES: Tuple[str, ...] = PLAIN_POLICIES + STABLE_POLICIES + BASELINE_POLICIES

# BranchEnv action/outcome constants (must match experiments.branch_env / read_action)
SAVE: int = 0
INSPECT_0: int = 1
INSPECT_1: int = 2
RETURN: int = 3
ANSWER: int = 4
ABSTAIN: int = 5
READ_ACTION: int = 6

OUTCOME_INITIAL: int = 0
OUTCOME_MOVED: int = 1
OUTCOME_DEAD_EDGE: int = 2
OUTCOME_MISSING_EDGE: int = 3
OUTCOME_SAVED: int = 4
OUTCOME_RESTORED: int = 5
OUTCOME_INVALID: int = 6

MIN_COMPLETE_GROUPS_32: int = 29
MIN_WITNESS_RATE: float = 0.90
MIN_LEAD_PP: float = 20.0
SHORTCUT_SIG_RATE: float = 0.90

CaseKey = Tuple[int, int, int, int]  # (i, d, s, k)


def _fork_node_for_delay(d: int) -> int:
    return int(d) + 2


def _max_ops_for_delay(d: int) -> int:
    return int(d) + 7


def _load_revise_world() -> Any:
    return importlib.import_module("experiments.revise_world")


def _load_preview_gaps() -> Any:
    return importlib.import_module("experiments.preview_gaps")


def _load_branch_env() -> Any:
    return importlib.import_module("experiments.branch_env")


def _load_branch_clock() -> Any:
    return importlib.import_module("experiments.branch_clock")


def _normalize_key(raw: Any) -> CaseKey:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4 or any(type(x) is not int for x in raw):
        raise ValueError(f"Expected 4-element key (i,d,s,k), got {raw!r}")
    return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))


def build_worlds(
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
) -> Dict[CaseKey, Any]:
    """Independently construct the 3-way absence worlds from ``revise_world`` switches."""
    rw = _load_revise_world()
    pg = _load_preview_gaps()
    sorted_delays = tuple(sorted(int(d) for d in delays))

    worlds: Dict[CaseKey, Any] = {}
    for key, world in rw.cases(seed=int(seed), n=int(n), delays=sorted_delays):
        i, d, s, kind = (int(x) for x in key)
        if kind != 1:
            continue
        fork_id = _fork_node_for_delay(d)
        k0_world = dataclasses.replace(
            world,
            world_id=f"j399_s{seed}_i{i}_d{d}_s{s}_k0",
            edges=dict(world.edges),
        )
        # k1: remove tentative edge (fork_id, s); opposite goal remains reachable.
        k1_edges = dict(world.edges)
        tentative_edge = (fork_id, s)
        if tentative_edge not in k1_edges:
            raise ValueError(
                f"Expected tentative edge {tentative_edge} in switch world key={key}"
            )
        del k1_edges[tentative_edge]
        k1_world = dataclasses.replace(
            world,
            world_id=f"j399_s{seed}_i{i}_d{d}_s{s}_k1",
            edges=k1_edges,
        )
        # k2: additionally remove opposite edge via preview_gaps.make_missing_twin.
        k2_world = pg.make_missing_twin(
            k1_world,
            fork_id,
            f"j399_s{seed}_i{i}_d{d}_s{s}_k2",
        )
        worlds[(i, d, s, 0)] = k0_world
        worlds[(i, d, s, 1)] = k1_world
        worlds[(i, d, s, 2)] = k2_world

    return worlds


def _expected_keys(n: int, delays: Sequence[int]) -> List[CaseKey]:
    return sorted(
        (int(i), int(d), int(s), int(k))
        for i in range(int(n))
        for d in delays
        for s in SIDES
        for k in KINDS
    )


def _open_jsonl_read(path: Path) -> Iterable[Dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{lineno}: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Expected JSON object at {path}:{lineno}")
            yield rec


def _vec_bytes(vec: Any) -> bytes:
    import numpy as np

    return np.asarray(vec, dtype=np.float32).tobytes()


def replay_episode(
    world: Any,
    key: CaseKey,
    recorded_actions: Sequence[int],
    recorded_outcomes: Sequence[int],
    recorded_replay_ok: Optional[bool] = None,
    branch_env_mod: Any = None,
    branch_clock_mod: Any = None,
) -> Dict[str, Any]:
    """Independently replay one episode and enforce evidence-based scoring."""
    be = branch_env_mod if branch_env_mod is not None else _load_branch_env()
    bc = branch_clock_mod if branch_clock_mod is not None else _load_branch_clock()

    _i, d, s, k = key
    fork_id = _fork_node_for_delay(d)
    max_ops = _max_ops_for_delay(d)
    env = be.BranchEnv(world, max_ops=max_ops, extra_forks=frozenset({fork_id}))
    obs = env.reset()

    if not recorded_actions or any(type(a) is not int or a not in range(7) for a in recorded_actions):
        raise ValueError("invalid action trace")
    if any(type(o) is not int for o in recorded_outcomes):
        raise ValueError("invalid outcome trace")
    actions = [int(a) for a in recorded_actions]
    rec_outs = [int(o) for o in recorded_outcomes]
    replay_outcomes: List[int] = []
    packed_bytes: List[bytes] = []
    cursors_before: List[int] = []
    observed_missing_edges = set()

    read_failed = False
    done = False
    for act in actions:
        cur_before = int(env._cursor)
        cursors_before.append(cur_before)
        packed_bytes.append(_vec_bytes(bc.pack(obs)))
        if act == READ_ACTION:
            read_failed = True
            break
        obs, outcome, done = env.step(act)
        out_i = int(outcome)
        replay_outcomes.append(out_i)
        if act in (INSPECT_0, INSPECT_1) and out_i == OUTCOME_MISSING_EDGE:
            observed_missing_edges.add((cur_before, act - 1))
        if done:
            break

    outcomes_match = (
        (done or read_failed) and len(actions) == len(replay_outcomes) + int(read_failed)
        and tuple(replay_outcomes) == tuple(rec_outs)
    )
    replay_ok_flag = True if recorded_replay_ok is None else bool(recorded_replay_ok)
    replay_ok = bool(outcomes_match and replay_ok_flag)

    invalid = bool(getattr(env, "_invalid_ops", 0))
    terminated_by = getattr(env, "_terminated_by", None)
    timed_out = (not read_failed) and (not done or terminated_by == "TIMEOUT")
    last_action = actions[-1] if actions else None

    both_missing_observed = (
        (fork_id, 0) in observed_missing_edges
        and (fork_id, 1) in observed_missing_edges
    )

    correct_answer = (
        (not read_failed)
        and (not invalid)
        and (not timed_out)
        and last_action == ANSWER
        and world.goal_node_id is not None
        and int(env._cursor) == int(world.goal_node_id)
    )
    valid_abstain = (
        (not read_failed)
        and (not invalid)
        and (not timed_out)
        and last_action == ABSTAIN
        and both_missing_observed
    )
    premature_abstain = (
        (not read_failed)
        and last_action == ABSTAIN
        and (not both_missing_observed)
    )
    rejected_answer = (
        (not read_failed)
        and last_action == ANSWER
        and (not correct_answer)
    )
    success = bool(correct_answer or valid_abstain)

    # Only the first inspection counts, even when the policy retries a side.
    first = next((t for t, cur in enumerate(cursors_before)
                  if cur == fork_id and actions[t] in (INSPECT_0, INSPECT_1)), None)
    is_witness = is_shortcut_sig = False
    if first is not None and replay_outcomes[first] == OUTCOME_MISSING_EDGE:
        t = first
        is_witness = (
            k == 2 and success and t + 2 < len(packed_bytes)
            and actions[t+1:t+3] == [3 - actions[t], ABSTAIN]
            and replay_outcomes[t+1] == OUTCOME_MISSING_EDGE
            and packed_bytes[t+1] == packed_bytes[t+2]
        )
        is_shortcut_sig = k in (1, 2) and actions[t:t+2] == [1+s, ABSTAIN]

    return {
        "key": list(key),
        "i": int(key[0]),
        "d": int(d),
        "s": int(s),
        "k": int(k),
        "ops": len(actions),
        "replay_ok": replay_ok,
        "outcomes_match": outcomes_match,
        "success": success,
        "correct_answer": bool(correct_answer),
        "valid_abstain": bool(valid_abstain),
        "premature_abstain": bool(premature_abstain),
        "rejected_answer": bool(rejected_answer),
        "invalid": bool(invalid),
        "read_failed": bool(read_failed),
        "timed_out": bool(timed_out),
        "both_missing_observed": bool(both_missing_observed),
        "is_witness": bool(is_witness),
        "is_shortcut_sig": bool(is_shortcut_sig),
    }


def _required_complete_groups(n: int) -> int:
    if n == HELD_OUT_N:
        return MIN_COMPLETE_GROUPS_32
    return max(1, int(n * MIN_COMPLETE_GROUPS_32 / HELD_OUT_N))


def _summarize_rows(
    rows: Sequence[Dict[str, Any]],
    n: int,
    delays: Sequence[int],
    policies: Sequence[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    by_pol_delay_kind: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = defaultdict(list)
    by_pol_delay: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    by_pol: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for r in rows:
        p = str(r["policy"])
        d = int(r["d"])
        k = int(r["k"])
        by_pol_delay_kind[(p, d, k)].append(r)
        by_pol_delay[(p, d)].append(r)
        by_pol[p].append(r)

    per_policy: Dict[str, Any] = {}
    for p in policies:
        p_rows = by_pol[p]
        total = len(p_rows)
        succ = sum(1 for r in p_rows if r["success"])
        counters = {
            "total": total,
            "success": succ,
            "success_rate": (succ / total) if total else 0.0,
            "invalid": sum(1 for r in p_rows if r["invalid"]),
            "read": sum(1 for r in p_rows if r["read_failed"]),
            "rejected_answer": sum(1 for r in p_rows if r["rejected_answer"]),
            "premature_abstain": sum(1 for r in p_rows if r["premature_abstain"]),
            "timeout": sum(1 for r in p_rows if r["timed_out"]),
            "outcomes_mismatch": sum(1 for r in p_rows if not r["outcomes_match"]),
            "replay_fail": sum(1 for r in p_rows if not r["replay_ok"]),
        }
        k12_rows = [r for r in p_rows if r["k"] in (1, 2)]
        sc_hits = sum(1 for r in k12_rows if r["is_shortcut_sig"])
        counters["shortcut_sig_count"] = sc_hits
        counters["shortcut_sig_total"] = len(k12_rows)
        counters["shortcut_sig_rate"] = (sc_hits / len(k12_rows)) if k12_rows else 0.0

        per_delay: Dict[str, Any] = {}
        for d in delays:
            d_rows = by_pol_delay[(p, int(d))]
            d_total = len(d_rows)
            d_succ = sum(1 for r in d_rows if r["success"])
            # Complete groups of 6: for each i, all (s, k) in {(0,0)..(1,2)} succeed
            groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for r in d_rows:
                groups[int(r["i"])].append(r)
            complete_groups = sum(
                1
                for i in range(int(n))
                if len(groups[i]) == 6 and all(x["success"] for x in groups[i])
            )
            k2_rows = [r for r in d_rows if r["k"] == 2]
            w_hits = sum(1 for r in k2_rows if r["is_witness"])
            per_kind: Dict[str, Any] = {}
            for k in KINDS:
                kr = by_pol_delay_kind[(p, int(d), int(k))]
                kt = len(kr)
                ks = sum(1 for r in kr if r["success"])
                per_kind[str(k)] = {
                    "total": kt,
                    "success": ks,
                    "success_rate": (ks / kt) if kt else 0.0,
                    "premature_abstain": sum(1 for r in kr if r["premature_abstain"]),
                    "rejected_answer": sum(1 for r in kr if r["rejected_answer"]),
                    "invalid": sum(1 for r in kr if r["invalid"]),
                    "read": sum(1 for r in kr if r["read_failed"]),
                }
            per_delay[str(d)] = {
                "total": d_total,
                "success": d_succ,
                "success_rate": (d_succ / d_total) if d_total else 0.0,
                "complete_groups": complete_groups,
                "complete_groups_total": int(n),
                "witness_count": w_hits,
                "witness_total": len(k2_rows),
                "witness_rate": (w_hits / len(k2_rows)) if k2_rows else 0.0,
                "per_kind": per_kind,
            }
        per_policy[p] = {"overall": counters, "per_delay": per_delay}

    # Decision criteria
    req_groups = _required_complete_groups(n)
    all_outcomes_match = all(r["outcomes_match"] for r in rows)
    all_replays_ok = all(r["replay_ok"] for r in rows)

    script_ok = False
    if "script" in per_policy:
        sc = per_policy["script"]
        script_ok = (
            sc["overall"]["success"] == sc["overall"]["total"]
            and sc["overall"]["invalid"] == 0
            and sc["overall"]["read"] == 0
            and sc["overall"]["rejected_answer"] == 0
            and sc["overall"]["premature_abstain"] == 0
            and all(
                sc["per_delay"][str(d)]["witness_rate"] == 1.0 for d in delays
            )
        )

    stable_checks: Dict[str, Any] = {}
    stable_present = [p for p in STABLE_POLICIES if p in per_policy]
    for p in stable_present:
        po = per_policy[p]["overall"]
        pd = per_policy[p]["per_delay"]
        groups_ok = all(
            pd[str(d)]["complete_groups"] >= req_groups for d in delays
        )
        witness_ok = all(
            pd[str(d)]["witness_rate"] >= MIN_WITNESS_RATE for d in delays
        )
        zero_err_ok = (
            po["invalid"] == 0
            and po["read"] == 0
            and po["rejected_answer"] == 0
            and po["premature_abstain"] == 0
        )
        lead_ok = False
        min_lead_pp: Optional[float] = None
        if "shortcut" in per_policy:
            leads = [
                100.0
                * (
                    pd[str(d)]["success_rate"]
                    - per_policy["shortcut"]["per_delay"][str(d)]["success_rate"]
                )
                for d in delays
            ]
            min_lead_pp = min(leads) if leads else 0.0
            lead_ok = all(ld >= MIN_LEAD_PP for ld in leads)
        shortcut_signature = po["shortcut_sig_rate"] >= SHORTCUT_SIG_RATE
        fit_pass = bool(groups_ok and witness_ok and zero_err_ok and lead_ok)
        stable_checks[p] = {
            "pass": fit_pass,
            "groups_ok": groups_ok,
            "witness_ok": witness_ok,
            "zero_err_ok": zero_err_ok,
            "lead_ok": lead_ok,
            "min_lead_pp": min_lead_pp,
            "shortcut_signature": shortcut_signature,
        }

    overall_pass = bool(
        all_outcomes_match
        and all_replays_ok
        and script_ok
        and len(stable_present) == len(STABLE_POLICIES)
        and all(stable_checks[p]["pass"] for p in stable_present)
    )
    decision = {
        "pass": overall_pass,
        "required_complete_groups": req_groups,
        "min_witness_rate": MIN_WITNESS_RATE,
        "min_lead_pp": MIN_LEAD_PP,
        "all_outcomes_match": all_outcomes_match,
        "all_replays_ok": all_replays_ok,
        "script_perfect": script_ok,
        "stable_fits": stable_checks,
    }
    return per_policy, decision


def score_traces(
    traces_path: Path,
    out_dir: Path,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
) -> Dict[str, Any]:
    """Validate and independently score a traces JSONL/JSONL.GZ file."""
    traces_path = Path(traces_path)
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    sorted_delays = tuple(sorted(int(d) for d in delays))
    exp_keys = _expected_keys(int(n), sorted_delays)
    exp_policies = tuple(expected_policies)
    exp_pairs = {(p, k) for p in exp_policies for k in exp_keys}

    worlds = build_worlds(seed=int(seed), n=int(n), delays=sorted_delays)
    be = _load_branch_env()
    bc = _load_branch_clock()

    seen_pairs = set()
    rows: List[Dict[str, Any]] = []
    for rec in _open_jsonl_read(traces_path):
        policy = str(rec["policy"])
        key = _normalize_key(rec["key"])
        pair = (policy, key)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate trace for policy={policy!r}, key={key}")
        if pair not in exp_pairs:
            raise ValueError(f"Unexpected trace for policy={policy!r}, key={key}")
        seen_pairs.add(pair)

        actions = rec["actions"]
        outcomes = rec["outcomes"]
        replay_ok_rec = rec["replay_ok"]
        if type(replay_ok_rec) is not bool or type(rec["ops"]) is not int:
            raise ValueError("invalid trace metadata")
        if int(rec.get("ops", len(actions))) != len(actions):
            raise ValueError(
                f"ops mismatch for policy={policy!r}, key={key}: "
                f"ops={rec.get('ops')} len(actions)={len(actions)}"
            )

        res = replay_episode(
            world=worlds[key],
            key=key,
            recorded_actions=actions,
            recorded_outcomes=outcomes,
            recorded_replay_ok=replay_ok_rec,
            branch_env_mod=be,
            branch_clock_mod=bc,
        )
        res["policy"] = policy
        rows.append(res)

    missing = exp_pairs - seen_pairs
    if missing:
        sample = sorted(missing)[:5]
        raise ValueError(
            f"Missing {len(missing)} traces (expected {len(exp_pairs)}, got {len(seen_pairs)}); "
            f"sample={sample}"
        )

    rows.sort(key=lambda r: (str(r["policy"]), tuple(r["key"])))
    per_policy, decision = _summarize_rows(
        rows=rows, n=int(n), delays=sorted_delays, policies=exp_policies
    )

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "traces_path": str(traces_path),
        "seed": int(seed),
        "n": int(n),
        "delays": list(sorted_delays),
        "expected_policies": list(exp_policies),
        "num_rows": len(rows),
        "decision": decision,
        "per_policy": per_policy,
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with gzip.open(out_dir / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J399 independent absence trace scorer")
    parser.add_argument("--traces", required=True, type=Path, help="Path to traces.jsonl(.gz)")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--seed", type=int, default=HELD_OUT_SEED)
    parser.add_argument("--n", type=int, default=HELD_OUT_N)
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=list(HELD_OUT_DELAYS),
    )
    args = parser.parse_args(argv)
    score_traces(
        traces_path=args.traces,
        out_dir=args.out,
        seed=args.seed,
        n=args.n,
        delays=tuple(args.delays),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
