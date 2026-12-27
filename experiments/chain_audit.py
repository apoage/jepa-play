"""J387-chain-audit: Posthoc representation audit for frozen carry fits.

Computes training fork states via ``training_batch`` and ``memory_fit.scan_policy``
for each ``carry_<seed>`` fit present in rollout traces, then evaluates:
- Exact unique counts and overlaps of fork post-observation states (index ``d + 2``
  within each episode).
- Nearest L2 distances (min / median / max) from reached held-out fork states
  to training fork states.
- 1-NN prediction of expert fork side (first training row breaks ties) compared
  to actual held-out fork choices and expert sides.
- Coverage out of all forks by schedule ``(d1, d2)`` and episode (E1, E2).

E1 forks are included when their prefix matches ``INSPECT_0`` for ``d1 + 2`` steps.
E2 forks are included only when E1 is completely correct (prefix, fork choice,
and terminal action) and E2's prefix matches ``INSPECT_0`` for ``d2 + 2`` steps.

No closed-loop kNN claim is made. No sibling modules are imported at import time.

CLI:
    python -m experiments.chain_audit --root FIT_DIR --traces PATH --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

EXPERIMENT_ID: str = "J387-chain-audit"
TRAIN_SEED: int = 384000
TRAIN_N: int = 32

# Default action IDs matching experiments.branch_env (verified lazily when available).
_DEFAULT_INSPECT_0: int = 1
_DEFAULT_INSPECT_1: int = 2
_DEFAULT_ANSWER: int = 4
_DEFAULT_ABSTAIN: int = 5


def _load_branch_env() -> Any:
    from experiments import branch_env

    return branch_env


def _load_chain_preview() -> Any:
    from experiments import chain_preview

    return chain_preview


def _load_chain_fit() -> Any:
    from experiments import chain_fit

    return chain_fit


def _load_memory_fit() -> Any:
    from experiments import memory_fit

    return memory_fit


def _action_constants() -> Tuple[int, int, int, int]:
    try:
        be = _load_branch_env()
        return int(be.INSPECT_0), int(be.INSPECT_1), int(be.ANSWER), int(be.ABSTAIN)
    except Exception:
        return (
            _DEFAULT_INSPECT_0,
            _DEFAULT_INSPECT_1,
            _DEFAULT_ANSWER,
            _DEFAULT_ABSTAIN,
        )


def read_traces(traces_path: Path) -> List[Dict[str, Any]]:
    """Read gzipped JSONL traces produced by ``experiments.chain_rollout``."""
    records: List[Dict[str, Any]] = []
    with gzip.open(traces_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _parse_carry_arms(records: Sequence[Mapping[str, Any]]) -> List[Tuple[str, int]]:
    """Return sorted unique ``(arm_name, seed)`` pairs for ``carry_<seed>`` arms."""
    found: Dict[str, int] = {}
    for rec in records:
        arm = str(rec.get("arm", ""))
        if not arm.startswith("carry_"):
            continue
        suffix = arm[len("carry_") :]
        try:
            seed = int(suffix)
        except ValueError:
            continue
        found[arm] = seed
    return sorted(found.items(), key=lambda kv: kv[1])


def is_correct_prefix(actions: Sequence[int], delay: int, inspect_0: int = _DEFAULT_INSPECT_0) -> bool:
    """True when the episode takes ``INSPECT_0`` for the first ``delay + 2`` steps and reaches the fork."""
    fork_idx = int(delay) + 2
    if len(actions) <= fork_idx:
        return False
    return all(int(actions[t]) == inspect_0 for t in range(fork_idx))


def is_correct_episode(
    actions: Sequence[int],
    delay: int,
    side: int,
    missing: int,
    *,
    inspect_0: int = _DEFAULT_INSPECT_0,
    inspect_1: int = _DEFAULT_INSPECT_1,
    answer: int = _DEFAULT_ANSWER,
    abstain: int = _DEFAULT_ABSTAIN,
) -> bool:
    """True when prefix, fork choice, and terminal action all match the expert script."""
    fork_idx = int(delay) + 2
    if len(actions) != fork_idx + 2:
        return False
    if not is_correct_prefix(actions, delay, inspect_0=inspect_0):
        return False
    expected_fork = inspect_0 if int(side) == 0 else inspect_1
    expected_term = abstain if int(missing) == 1 else answer
    return int(actions[fork_idx]) == expected_fork and int(actions[fork_idx + 1]) == expected_term


def extract_train_fork_states(
    batch: Mapping[str, np.ndarray],
    states: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract post-observation fork states at index ``d + 2`` within each episode.

    Returns ``(fork_states, fork_sides, fork_episodes, fork_schedules)`` in
    row-major order (for each pair row ``i``: episode 1, then episode 2).
    """
    keys = np.asarray(batch["keys"], dtype=np.int32)
    reset = np.asarray(batch["reset"], dtype=bool)
    states_np = np.asarray(states, dtype=np.float32)

    n = keys.shape[0]
    if states_np.shape[0] != n:
        raise ValueError(f"states batch size {states_np.shape[0]} != keys batch size {n}")
    if reset.shape[0] != n:
        raise ValueError(f"reset batch size {reset.shape[0]} != keys batch size {n}")

    fork_states: List[np.ndarray] = []
    fork_sides: List[int] = []
    fork_episodes: List[int] = []
    fork_schedules: List[Tuple[int, int]] = []

    for i in range(n):
        d1 = int(keys[i, 1])
        d2 = int(keys[i, 2])
        s1 = int(keys[i, 3])
        s2 = int(keys[i, 5])

        f1 = d1 + 2
        if f1 >= states_np.shape[1]:
            raise IndexError(f"E1 fork index {f1} out of bounds for T={states_np.shape[1]}")
        fork_states.append(states_np[i, f1])
        fork_sides.append(s1)
        fork_episodes.append(1)
        fork_schedules.append((d1, d2))

        reset_idxs = np.flatnonzero(reset[i])
        if reset_idxs.size != 1:
            raise ValueError(
                f"Expected exactly 1 reset frame for row {i}, found {int(reset_idxs.size)}"
            )
        e2_start = int(reset_idxs[0])
        f2 = e2_start + d2 + 2
        if f2 >= states_np.shape[1]:
            raise IndexError(f"E2 fork index {f2} out of bounds for T={states_np.shape[1]}")
        fork_states.append(states_np[i, f2])
        fork_sides.append(s2)
        fork_episodes.append(2)
        fork_schedules.append((d1, d2))

    dim = states_np.shape[2]
    return (
        np.asarray(fork_states, dtype=np.float32).reshape(2 * n, dim),
        np.asarray(fork_sides, dtype=np.int32),
        np.asarray(fork_episodes, dtype=np.int32),
        np.asarray(fork_schedules, dtype=np.int32).reshape(2 * n, 2),
    )


def _state_bytes_set(arr: np.ndarray) -> set:
    if arr.size == 0:
        return set()
    c = np.ascontiguousarray(arr, dtype=np.float32)
    return {c[i].tobytes() for i in range(c.shape[0])}


def exact_unique_stats(
    train_states: np.ndarray,
    train_sides: np.ndarray,
    train_episodes: np.ndarray,
    heldout_states: Optional[np.ndarray] = None,
) -> Dict[str, int]:
    """Compute exact bit-level unique counts and overlaps for float32 state vectors."""
    e1_mask = train_episodes == 1
    e2_mask = train_episodes == 2
    s0_mask = train_sides == 0
    s1_mask = train_sides == 1

    train_set = _state_bytes_set(train_states)
    e1_set = _state_bytes_set(train_states[e1_mask])
    e2_set = _state_bytes_set(train_states[e2_mask])
    s0_set = _state_bytes_set(train_states[s0_mask])
    s1_set = _state_bytes_set(train_states[s1_mask])

    out: Dict[str, int] = {
        "train_total": int(train_states.shape[0]),
        "train_unique": len(train_set),
        "train_e1_unique": len(e1_set),
        "train_e2_unique": len(e2_set),
        "train_e1_e2_overlap": len(e1_set & e2_set),
        "train_side0_side1_overlap": len(s0_set & s1_set),
    }
    if heldout_states is not None:
        held_set = _state_bytes_set(heldout_states)
        out["heldout_total"] = int(heldout_states.shape[0])
        out["heldout_unique"] = len(held_set)
        out["train_heldout_overlap"] = len(train_set & held_set)
    return out


def one_nn_predict(
    train_states: np.ndarray,
    train_sides: np.ndarray,
    query_states: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1-NN prediction using exact L2 distance; first training row breaks ties."""
    if query_states.shape[0] == 0:
        return (
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )
    if train_states.shape[0] == 0:
        raise ValueError("train_states must be non-empty for 1-NN prediction")

    tr = np.asarray(train_states, dtype=np.float64)
    qu = np.asarray(query_states, dtype=np.float64)
    # Shape: [Q, N_train]
    dists = np.linalg.norm(qu[:, None, :] - tr[None, :, :], axis=-1)
    nn_idx = np.argmin(dists, axis=1)  # First index breaks ties.
    nn_dist = dists[np.arange(qu.shape[0]), nn_idx]
    pred_sides = np.asarray(train_sides, dtype=np.int32)[nn_idx]
    return pred_sides, nn_idx, nn_dist


def distance_summary(dists: np.ndarray) -> Dict[str, Optional[float]]:
    """Return min / median / max summary for a 1D distance array."""
    if dists.size == 0:
        return {"min": None, "median": None, "max": None}
    d = np.asarray(dists, dtype=np.float64)
    return {
        "min": float(np.min(d)),
        "median": float(np.median(d)),
        "max": float(np.max(d)),
    }


def _rate(num: int, den: int) -> Optional[float]:
    return float(num / den) if den > 0 else None


def audit_carry_arm(
    arm: str,
    records: Sequence[Mapping[str, Any]],
    train_batch: Mapping[str, np.ndarray],
    train_states: np.ndarray,
) -> Dict[str, Any]:
    """Run posthoc representation audit for one frozen ``carry_<seed>`` arm."""
    inspect_0, inspect_1, answer, abstain = _action_constants()
    tr_states, tr_sides, tr_eps, _tr_scheds = extract_train_fork_states(train_batch, train_states)

    arm_records = [r for r in records if str(r.get("arm", "")) == arm]

    seen_keys: set = set()
    dup_keys = 0
    missing_state_vectors = 0

    total_by_sched_ep: Dict[str, int] = defaultdict(int)
    reached_by_sched_ep: Dict[str, int] = defaultdict(int)

    query_states: List[np.ndarray] = []
    query_expert_sides: List[int] = []
    query_actual_sides: List[int] = []
    query_episodes: List[int] = []
    query_schedules: List[str] = []

    for rec in arm_records:
        key = tuple(int(x) for x in rec["key"])
        if key in seen_keys:
            dup_keys += 1
        seen_keys.add(key)

        _i, d1, d2, s1, m1, s2, _m2 = key
        sched = f"({d1},{d2})"

        total_by_sched_ep[f"{sched}/E1"] += 1
        total_by_sched_ep[f"{sched}/E2"] += 1

        t1_actions = rec.get("tree1_actions") or []
        t2_actions = rec.get("tree2_actions") or []
        t1_states = rec.get("tree1_states_after") or []
        t2_states = rec.get("tree2_states_after") or []

        # E1: include all first forks with correct prefix.
        if is_correct_prefix(t1_actions, d1, inspect_0=inspect_0):
            f1 = d1 + 2
            if f1 < len(t1_states):
                reached_by_sched_ep[f"{sched}/E1"] += 1
                query_states.append(np.asarray(t1_states[f1], dtype=np.float32))
                query_expert_sides.append(int(s1))
                act1 = int(t1_actions[f1])
                actual_s1 = 0 if act1 == inspect_0 else (1 if act1 == inspect_1 else -1)
                query_actual_sides.append(actual_s1)
                query_episodes.append(1)
                query_schedules.append(sched)
            else:
                missing_state_vectors += 1

        # E2: include only after correct first episode AND correct second prefix.
        if is_correct_episode(
            t1_actions,
            d1,
            s1,
            m1,
            inspect_0=inspect_0,
            inspect_1=inspect_1,
            answer=answer,
            abstain=abstain,
        ) and is_correct_prefix(t2_actions, d2, inspect_0=inspect_0):
            f2 = d2 + 2
            if f2 < len(t2_states):
                reached_by_sched_ep[f"{sched}/E2"] += 1
                query_states.append(np.asarray(t2_states[f2], dtype=np.float32))
                query_expert_sides.append(int(s2))
                act2 = int(t2_actions[f2])
                actual_s2 = 0 if act2 == inspect_0 else (1 if act2 == inspect_1 else -1)
                query_actual_sides.append(actual_s2)
                query_episodes.append(2)
                query_schedules.append(sched)
            else:
                missing_state_vectors += 1

    dim = tr_states.shape[1]
    q_states_np = (
        np.asarray(query_states, dtype=np.float32).reshape(len(query_states), dim)
        if query_states
        else np.empty((0, dim), dtype=np.float32)
    )
    q_expert_np = np.asarray(query_expert_sides, dtype=np.int32)
    q_actual_np = np.asarray(query_actual_sides, dtype=np.int32)
    q_ep_np = np.asarray(query_episodes, dtype=np.int32)

    pred_sides, _nn_idx, nn_dists = one_nn_predict(tr_states, tr_sides, q_states_np)
    uniq = exact_unique_stats(tr_states, tr_sides, tr_eps, heldout_states=q_states_np)

    n_q = int(q_states_np.shape[0])
    match_actual = int(np.sum(pred_sides == q_actual_np)) if n_q else 0
    match_expert = int(np.sum(pred_sides == q_expert_np)) if n_q else 0
    actual_expert = int(np.sum(q_actual_np == q_expert_np)) if n_q else 0

    coverage: Dict[str, Dict[str, Any]] = {}
    for bucket in sorted(total_by_sched_ep.keys()):
        tot = total_by_sched_ep[bucket]
        rch = reached_by_sched_ep.get(bucket, 0)
        coverage[bucket] = {"reached": rch, "total": tot, "rate": _rate(rch, tot)}

    by_episode: Dict[str, Dict[str, Any]] = {}
    for ep in (1, 2):
        mask = q_ep_np == ep
        ep_n = int(np.sum(mask))
        ep_dists = nn_dists[mask] if ep_n else np.empty((0,), dtype=np.float64)
        ep_match_act = int(np.sum(pred_sides[mask] == q_actual_np[mask])) if ep_n else 0
        ep_match_exp = int(np.sum(pred_sides[mask] == q_expert_np[mask])) if ep_n else 0
        by_episode[f"E{ep}"] = {
            "reached": ep_n,
            "nn_distances": distance_summary(ep_dists),
            "one_nn_vs_actual": {
                "matches": ep_match_act,
                "total": ep_n,
                "rate": _rate(ep_match_act, ep_n),
            },
            "one_nn_vs_expert": {
                "matches": ep_match_exp,
                "total": ep_n,
                "rate": _rate(ep_match_exp, ep_n),
            },
        }

    return {
        "arm": arm,
        "cases": len(arm_records),
        "input_coverage": {
            "cases": len(arm_records),
            "unique_keys": len(seen_keys),
            "duplicate_keys": dup_keys,
            "missing_state_vectors": missing_state_vectors,
            "schedules": sorted({k.split("/")[0] for k in total_by_sched_ep}),
        },
        "exact_unique": uniq,
        "nn_distances": distance_summary(nn_dists),
        "one_nn_vs_actual": {
            "matches": match_actual,
            "total": n_q,
            "rate": _rate(match_actual, n_q),
        },
        "one_nn_vs_expert": {
            "matches": match_expert,
            "total": n_q,
            "rate": _rate(match_expert, n_q),
        },
        "actual_vs_expert": {
            "matches": actual_expert,
            "total": n_q,
            "rate": _rate(actual_expert, n_q),
        },
        "coverage": coverage,
        "by_episode": by_episode,
    }


def run_audit(
    root: Path,
    traces_path: Path,
    out_dir: Path,
    *,
    held_out: bool = False,
    batch_fn: Optional[Callable[..., Mapping[str, np.ndarray]]] = None,
    load_frozen_fn: Optional[Callable[[Path, str, int], Any]] = None,
    scan_policy_fn: Optional[Callable[[Any, np.ndarray], Tuple[np.ndarray, Any]]] = None,
    train_seed: int = TRAIN_SEED,
    train_n: int = TRAIN_N,
) -> Dict[str, Any]:
    """Execute the posthoc representation audit and write ``out_dir/report.json``."""
    out_path = Path(out_dir)
    report_path = out_path / "report.json"
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {report_path}")

    records = read_traces(Path(traces_path))
    carry_arms = _parse_carry_arms(records)
    if not carry_arms:
        raise ValueError(f"No carry_<seed> arms found in traces: {traces_path}")

    if held_out:
        from experiments.chain_rollout import expected_keys, DEFAULT_FIT_SEEDS
        if (train_seed, train_n) != (TRAIN_SEED, TRAIN_N) or any(
                f is not None for f in (batch_fn, load_frozen_fn, scan_policy_fn)):
            raise ValueError("noncanonical held-out audit")
        if sorted(s for _, s in carry_arms) != list(DEFAULT_FIT_SEEDS):
            raise ValueError("missing or unexpected fit")
        for arm, _ in carry_arms:
            rows = [r for r in records if r["arm"] == arm]
            if len(rows) != 1024 or {tuple(r["key"]) for r in rows} != expected_keys(32):
                raise ValueError("incomplete or duplicate grid")
            for r in rows:
                for ep in (1, 2):
                    states = np.asarray(r[f"tree{ep}_states_after"])
                    length = len(r[f"tree{ep}_actions"])
                    if (states.shape != ((length, 32) if length else (0,))
                            or not np.isfinite(states).all()):
                        raise ValueError("invalid state trace")
    elif batch_fn is None:
        train_seed, train_n = 1402, 2
    if batch_fn is None:
        batch_fn = _load_chain_preview().training_batch
    if load_frozen_fn is None:
        load_frozen_fn = _load_chain_fit().load_frozen
    if scan_policy_fn is None:
        scan_policy_fn = _load_memory_fit().scan_policy

    train_batch = batch_fn(seed=train_seed, n=train_n)

    arms_report: Dict[str, Any] = {}
    for arm_name, seed in carry_arms:
        params = load_frozen_fn(Path(root), "carry", seed)
        states, _logits = scan_policy_fn(params, train_batch["obs"])
        arms_report[arm_name] = audit_carry_arm(
            arm_name,
            records,
            train_batch,
            np.asarray(states, dtype=np.float32),
        )

    report: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "held_out": bool(held_out),
        "claim_scope": "posthoc_representation_audit_no_closed_loop_knn_claim",
        "tie_break_rule": "first_training_row",
        "train_seed": int(train_seed),
        "train_n": int(train_n),
        "train_pairs": int(np.asarray(train_batch["keys"]).shape[0]),
        "arms_audited": [name for name, _ in carry_arms],
        "arms": arms_report,
    }

    out_path.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory with frozen fits")
    parser.add_argument("--traces", type=Path, required=True, help="Path to traces.jsonl.gz")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--held-out", action="store_true", help="Mark report as held-out evaluation")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    run_audit(args.root, args.traces, args.out, held_out=bool(args.held_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
