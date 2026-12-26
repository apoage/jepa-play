"""J260-clock-control: Stateless clock shortcut & restricted observation audit.

Gate B development audit before any authored pilot (DEV seed 1001 only).
No learned model, no network, no edits to experiments/branch_env.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    DEV_SEED,
    INSPECT_0,
    INSPECT_1,
    MAX_OPS,
    NUM_ACTIONS,
    NUM_OUTCOMES,
    OUTCOME_INITIAL,
    OUTCOME_MISSING_EDGE,
    OUTCOME_RESTORED,
    OUTCOME_SAVED,
    RETURN,
    SAVE,
    STRATA,
    VEC_DIM,
    BranchEnv,
    BranchWorld,
    EpisodeResult,
    run_episode,
    run_pair,
    FixedLeftPolicy,
    FixedRightPolicy,
    MatchedPair,
    Observation,
    PairResult,
    Policy,
    ScriptedBacktrackPolicy,
    _is_goal_match,
    generate_dev_pairs,
    verify_replay,
)

PACK_DIM: int = VEC_DIM + VEC_DIM + NUM_ACTIONS + NUM_OUTCOMES + 1  # 78
VIEWS: Tuple[str, ...] = ("raw", "restricted")
CLOCK_RETURN_THRESHOLD: float = 11.0 / 16.0


# --- Observation restriction & packing ---


def restrict_observation(obs: Observation) -> Observation:
    """Return a restricted copy of obs with clock/action shortcuts removed.

    - Zeroes last_action and remaining_frac.
    - Maps OUTCOME_RESTORED to OUTCOME_SAVED in last_outcome.
    - Keeps current_vec, goal_vec, and all other outcomes unchanged.
    """
    last_outcome = obs.last_outcome.copy()
    if last_outcome[OUTCOME_RESTORED] > 0.5:
        last_outcome = np.zeros(NUM_OUTCOMES, dtype=np.float32)
        last_outcome[OUTCOME_SAVED] = np.float32(1.0)
    return Observation(
        current_vec=obs.current_vec.copy(),
        goal_vec=obs.goal_vec.copy(),
        last_action=np.zeros(NUM_ACTIONS, dtype=np.float32),
        last_outcome=last_outcome,
        remaining_frac=np.float32(0.0),
    )


def pack(obs: Observation) -> np.ndarray:
    """Pack a restricted observation into a float32 vector of width 78.

    Order: current_vec (32), goal_vec (32), last_action (6), last_outcome (7),
    remaining_frac (1). Applies restrict_observation first so raw clock/action
    fields cannot leak through pack().
    """
    r = restrict_observation(obs)
    vec = np.concatenate(
        [
            r.current_vec.astype(np.float32, copy=False),
            r.goal_vec.astype(np.float32, copy=False),
            r.last_action.astype(np.float32, copy=False),
            r.last_outcome.astype(np.float32, copy=False),
            np.array([r.remaining_frac], dtype=np.float32),
        ]
    )
    assert vec.shape == (PACK_DIM,) and vec.dtype == np.float32
    return vec


# --- Mirroring ---


def _mirror_world(world: BranchWorld) -> BranchWorld:
    """Swap root edge labels (0 <-> 1); preserve vectors, goal, and rest of tree."""
    new_edges: Dict[Tuple[int, int], int] = {}
    for (parent, label), child in world.edges.items():
        if parent == world.root_id:
            new_edges[(parent, 1 - label)] = child
        else:
            new_edges[(parent, label)] = child

    new_hidden: Optional[Tuple[int, int]] = None
    if world.hidden_edge is not None:
        hp, hl = world.hidden_edge
        new_hidden = (hp, 1 - hl) if hp == world.root_id else (hp, hl)

    suffix = "complete" if world.is_complete else "missing"
    base_id = world.world_id.rsplit("_", 1)[0]
    return BranchWorld(
        world_id=f"{base_id}_mirror_{suffix}",
        stratum=world.stratum,
        is_complete=world.is_complete,
        winning_side=1 - world.winning_side,
        root_id=world.root_id,
        goal_vec=world.goal_vec.copy(),
        goal_node_id=world.goal_node_id,
        node_vecs={k: v.copy() for k, v in world.node_vecs.items()},
        edges=new_edges,
        hidden_edge=new_hidden,
    )


def mirror_pair(pair: MatchedPair) -> MatchedPair:
    """Build mirrored MatchedPair with inverted winning side and swapped root labels."""
    return MatchedPair(
        pair_id=f"{pair.pair_id}_mirror",
        stratum=pair.stratum,
        winning_side=1 - pair.winning_side,
        present_first=pair.present_first,
        complete=_mirror_world(pair.complete),
        missing=_mirror_world(pair.missing),
    )


# --- Stateless clock control ---


class StatelessClockPolicy:
    """Deterministic memoryless control reading only the current observation.

    Priority:
      1. goal match (atol=1e-6, rtol=0) -> ANSWER
      2. initial -> SAVE
      3. saved -> INSPECT_0
      4. restored -> INSPECT_1
      5. missing -> RETURN if remaining_frac >= 11/16 else ABSTAIN
      6. otherwise -> INSPECT_0
    """

    def init_state(self) -> None:
        return None

    def step(self, obs: Observation, state: Any) -> Tuple[int, None]:
        if _is_goal_match(obs, atol=1e-6):
            return ANSWER, None
        if obs.last_outcome[OUTCOME_INITIAL] > 0.5:
            return SAVE, None
        if obs.last_outcome[OUTCOME_SAVED] > 0.5:
            return INSPECT_0, None
        if obs.last_outcome[OUTCOME_RESTORED] > 0.5:
            return INSPECT_1, None
        if obs.last_outcome[OUTCOME_MISSING_EDGE] > 0.5:
            if float(obs.remaining_frac) >= CLOCK_RETURN_THRESHOLD:
                return RETURN, None
            return ABSTAIN, None
        return INSPECT_0, None


# --- Execution with observation view ---


@dataclass(frozen=True)
class _View:
    policy: Policy
    view: str

    def __post_init__(self):
        if self.view not in VIEWS:
            raise ValueError(f"Unknown view: {self.view}")

    def init_state(self):
        return self.policy.init_state()

    def step(self, obs, state):
        return self.policy.step(obs if self.view == "raw" else restrict_observation(obs), state)


def run_episode_view(world, policy, view, pair_id="", max_ops=MAX_OPS):
    return run_episode(world, _View(policy, view), pair_id, max_ops)


def run_pair_view(pair, policy, view, max_ops=MAX_OPS):
    return run_pair(pair, _View(policy, view), max_ops)


# --- Indistinguishability checks ---


def check_restricted_equalities(pairs_by_stratum: Dict[str, List[MatchedPair]]) -> Dict[str, Any]:
    """Verify equal packed observations for same-root SAVE vs RETURN and mirror initial states."""
    save_return_checked = 0
    save_return_equal = 0
    initial_mirror_checked = 0
    initial_mirror_equal = 0

    for stratum in STRATA:
        for pair in pairs_by_stratum[stratum]:
            mpair = mirror_pair(pair)
            for orig_w, mir_w in ((pair.complete, mpair.complete), (pair.missing, mpair.missing)):
                # Initial state equality across mirrors.
                env_o = BranchEnv(orig_w)
                env_m = BranchEnv(mir_w)
                obs_o0 = env_o.reset()
                obs_m0 = env_m.reset()
                initial_mirror_checked += 1
                if np.array_equal(pack(obs_o0), pack(obs_m0)):
                    initial_mirror_equal += 1

                # Same-root SAVE vs RETURN packed observation equality.
                obs_saved, out_s, _ = env_o.step(SAVE)
                assert out_s == OUTCOME_SAVED
                env_o.step(INSPECT_0)
                obs_restored, out_r, _ = env_o.step(RETURN)
                assert out_r == OUTCOME_RESTORED
                save_return_checked += 1
                if np.array_equal(pack(obs_saved), pack(obs_restored)):
                    save_return_equal += 1

    all_pass = (
        save_return_checked == save_return_equal
        and initial_mirror_checked == initial_mirror_equal
    )
    return {
        "save_vs_return_checked": save_return_checked,
        "save_vs_return_equal": save_return_equal,
        "initial_mirror_checked": initial_mirror_checked,
        "initial_mirror_equal": initial_mirror_equal,
        "all_passed": all_pass,
    }


# --- Summarization ---


def _summarize_group(
    orig_results: List[PairResult],
    mir_results: List[PairResult],
) -> Dict[str, Any]:
    all_pairs = orig_results + mir_results
    all_eps: List[EpisodeResult] = []
    for pr in all_pairs:
        all_eps.append(pr.complete_result)
        all_eps.append(pr.missing_result)

    n_pairs = len(all_pairs)
    n_eps = len(all_eps)
    n_groups = len(orig_results)

    both_mirror_correct = sum(
        1 for o, m in zip(orig_results, mir_results) if o.pair_correct and m.pair_correct
    )
    comp_eps = [pr.complete_result for pr in all_pairs]
    miss_eps = [pr.missing_result for pr in all_pairs]
    wrong_first_eps = [ep for ep in all_eps if ep.took_wrong_first_branch]

    return {
        "n_groups": n_groups,
        "n_pairs": n_pairs,
        "n_episodes": n_eps,
        "pair_correct_count": sum(1 for pr in all_pairs if pr.pair_correct),
        "pair_correct_rate": sum(1 for pr in all_pairs if pr.pair_correct) / n_pairs,
        "orig_pair_correct_rate": sum(1 for pr in orig_results if pr.pair_correct) / len(orig_results),
        "mirror_pair_correct_rate": sum(1 for pr in mir_results if pr.pair_correct) / len(mir_results),
        "both_mirror_pairs_correct_count": both_mirror_correct,
        "both_mirror_pairs_correct_rate": both_mirror_correct / n_groups,
        "complete_success_rate": sum(1 for ep in comp_eps if ep.correct) / len(comp_eps),
        "missing_success_rate": sum(1 for ep in miss_eps if ep.correct) / len(miss_eps),
        "timeout_rate": sum(1 for ep in all_eps if ep.timeout) / n_eps,
        "invalid_ops_total": sum(ep.invalid_ops for ep in all_eps),
        "invalid_ops_rate": sum(ep.invalid_ops for ep in all_eps) / n_eps,
        "revisits_total": sum(ep.revisits for ep in all_eps),
        "mean_revisits": sum(ep.revisits for ep in all_eps) / n_eps,
        "wrong_first_episodes": len(wrong_first_eps),
        "return_used_when_wrong_first_rate": (
            sum(1 for ep in wrong_first_eps if ep.return_used) / len(wrong_first_eps)
            if wrong_first_eps
            else 0.0
        ),
        "premature_stops_rate": sum(1 for ep in all_eps if ep.premature_stop) / n_eps,
        "mean_ops_used": sum(ep.ops_used for ep in all_eps) / n_eps,
        "total_ops_used": sum(ep.ops_used for ep in all_eps),
    }


def _hash_inputs(pairs_by_stratum: Dict[str, List[MatchedPair]]) -> str:
    h = hashlib.sha256()
    for stratum in STRATA:
        for pair in pairs_by_stratum[stratum]:
            for w in (pair.complete, pair.missing):
                h.update(w.world_id.encode("utf-8"))
                h.update(w.goal_vec.tobytes())
                for nid in sorted(w.node_vecs.keys()):
                    h.update(str(nid).encode("utf-8"))
                    h.update(w.node_vecs[nid].tobytes())
                for edge in sorted(w.edges.keys()):
                    h.update(f"{edge[0]}:{edge[1]}->{w.edges[edge]}".encode("utf-8"))
    return h.hexdigest()[:16]


def run_audit(seed: int = DEV_SEED, pairs_per_stratum: int = 16) -> Dict[str, Any]:
    pairs_by_stratum = generate_dev_pairs(seed=seed, pairs_per_stratum=pairs_per_stratum)
    input_hash = _hash_inputs(pairs_by_stratum)
    equality_checks = check_restricted_equalities(pairs_by_stratum)

    policy_factories: Dict[str, Callable[[], Policy]] = {
        "stateless_clock": StatelessClockPolicy,
        "fixed_left": FixedLeftPolicy,
        "fixed_right": FixedRightPolicy,
        "scripted_backtrack": lambda: ScriptedBacktrackPolicy(first_side=0),
    }

    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    traces = {}
    replay_verified = 0

    for view in VIEWS:
        results[view] = {}
        for pname, factory in policy_factories.items():
            results[view][pname] = {}
            for stratum in STRATA:
                orig_res: List[PairResult] = []
                mir_res: List[PairResult] = []
                for pair in pairs_by_stratum[stratum]:
                    mpair = mirror_pair(pair)
                    po = run_pair_view(pair, factory(), view=view)
                    pm = run_pair_view(mpair, factory(), view=view)
                    verify_replay(pair.complete, po.complete_result.trace)
                    verify_replay(pair.missing, po.missing_result.trace)
                    verify_replay(mpair.complete, pm.complete_result.trace)
                    verify_replay(mpair.missing, pm.missing_result.trace)
                    for member in (po, pm):
                        for episode in (member.complete_result, member.missing_result):
                            t = episode.trace
                            key = f"{view}/{pname}/{t.world_id}"
                            if key in traces:
                                raise ValueError(f"Duplicate trace {key}")
                            traces[key] = [list(t.actions), list(t.outcomes)]
                    replay_verified += 4
                    orig_res.append(po)
                    mir_res.append(pm)
                results[view][pname][stratum] = _summarize_group(orig_res, mir_res)

    # Predeclared gates
    raw_clock = results["raw"]["stateless_clock"]
    raw_left_rc = results["raw"]["fixed_left"]["return_challenge"]["pair_correct_rate"]
    raw_right_rc = results["raw"]["fixed_right"]["return_challenge"]["pair_correct_rate"]
    best_fixed_rc = max(raw_left_rc, raw_right_rc)
    raw_clock_all_ge_90 = all(raw_clock[s]["pair_correct_rate"] >= 0.90 for s in STRATA)
    raw_clock_margin_rc = raw_clock["return_challenge"]["pair_correct_rate"] - best_fixed_rc
    shortcut_confirmed = raw_clock_all_ge_90 and (raw_clock_margin_rc >= 0.20)

    scripted_all_quartets = all(
        results[v]["scripted_backtrack"][s]["both_mirror_pairs_correct_rate"] == 1.0
        for v in VIEWS
        for s in STRATA
    )
    restr_clock_rc = results["restricted"]["stateless_clock"]["return_challenge"]
    restr_clock_le_50 = restr_clock_rc["pair_correct_rate"] <= 0.50
    restr_clock_zero_quartets = restr_clock_rc["both_mirror_pairs_correct_count"] == 0
    restriction_validated = (
        scripted_all_quartets
        and restr_clock_le_50
        and restr_clock_zero_quartets
        and equality_checks["all_passed"]
    )

    return {
        "task": "J260-clock-control",
        "seed": seed,
        "pairs_per_stratum": pairs_per_stratum,
        "input_hash": input_hash,
        "pack_dim": PACK_DIM,
        "max_ops": MAX_OPS,
        "replay_verified_episodes": replay_verified,
        "equality_checks": equality_checks,
        "gates": {
            "shortcut_confirmed": shortcut_confirmed,
            "raw_clock_all_strata_ge_90pct": raw_clock_all_ge_90,
            "raw_clock_margin_over_best_fixed_rc": raw_clock_margin_rc,
            "restriction_validated": restriction_validated,
            "scripted_all_quartets_both_views": scripted_all_quartets,
            "restricted_clock_rc_pair_le_50pct": restr_clock_le_50,
            "restricted_clock_rc_zero_quartets": restr_clock_zero_quartets,
            "equality_checks_passed": equality_checks["all_passed"],
        },
        "results": results,
        "traces": traces,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    g = report["gates"]
    eq = report["equality_checks"]
    lines = [
        "# J260-clock-control: Stateless Clock Shortcut & Restricted Observation Audit",
        "",
        f"- **Seed**: `{report['seed']}` (DEV only; pilot seeds 1101-1103 never accessed)",
        f"- **Pairs per stratum**: `{report['pairs_per_stratum']}` (mirrored -> 4 episodes/group)",
        f"- **Input hash**: `{report['input_hash']}`",
        f"- **Pack dim**: `{report['pack_dim']}` (`current_vec[32], goal_vec[32], last_action[6], last_outcome[7], remaining_frac[1]`, restricted only)",
        f"- **Budget**: `{report['max_ops']}` ops/episode",
        f"- **Replay verified episodes**: `{report['replay_verified_episodes']}`",
        "",
        "## Predeclared Gates",
        "",
        f"- **Shortcut confirmed (raw)**: `{g['shortcut_confirmed']}` "
        f"(all strata >=90%: `{g['raw_clock_all_strata_ge_90pct']}`, "
        f"margin over best fixed on `return_challenge`: `{g['raw_clock_margin_over_best_fixed_rc']:.2%}`)",
        f"- **Restriction validated**: `{g['restriction_validated']}` "
        f"(scripted 100% quartets both views: `{g['scripted_all_quartets_both_views']}`, "
        f"restricted clock `return_challenge` <=50%: `{g['restricted_clock_rc_pair_le_50pct']}`, "
        f"0 quartets: `{g['restricted_clock_rc_zero_quartets']}`, "
        f"equality checks passed: `{g['equality_checks_passed']}`)",
        "",
        "## Indistinguishability Checks (restricted `pack(obs)`)",
        "",
        f"- Same-root `SAVE` vs `RETURN` equal: `{eq['save_vs_return_equal']}/{eq['save_vs_return_checked']}`",
        f"- Initial mirror state equal: `{eq['initial_mirror_equal']}/{eq['initial_mirror_checked']}`",
        "",
        "## Results by View, Policy, and Stratum",
        "",
        "| View | Policy | Stratum | Pair Acc | Quartet Acc | Complete | Missing | Timeout | Invalid | Revisits | Return@Wrong1st | Premature | Mean Ops |",
        "|------|--------|---------|----------|-------------|----------|---------|---------|---------|----------|-----------------|-----------|----------|",
    ]
    for view in VIEWS:
        for pname, strata_map in report["results"][view].items():
            for stratum in STRATA:
                m = strata_map[stratum]
                lines.append(
                    f"| {view} | {pname} | {stratum} "
                    f"| {m['pair_correct_rate']:.1%} "
                    f"| {m['both_mirror_pairs_correct_rate']:.1%} "
                    f"| {m['complete_success_rate']:.1%} "
                    f"| {m['missing_success_rate']:.1%} "
                    f"| {m['timeout_rate']:.1%} "
                    f"| {m['invalid_ops_total']} "
                    f"| {m['mean_revisits']:.2f} "
                    f"| {m['return_used_when_wrong_first_rate']:.1%} "
                    f"| {m['premature_stops_rate']:.1%} "
                    f"| {m['mean_ops_used']:.2f} |"
                )
    lines.extend(
        [
            "",
            "## Deterministic Ceiling under Restricted Input",
            "",
            "For mirrored complete depth-3 worlds (`return_challenge`) under the restricted "
            "observation contract (`last_action` zeroed, `remaining_frac` zeroed, `OUTCOME_RESTORED` "
            "mapped to `OUTCOME_SAVED`), returning to the root produces a packed observation "
            "identical to the one emitted immediately after `SAVE` at the root. A deterministic "
            "memoryless policy must therefore take the exact same first-branch action (`INSPECT_0` "
            "or `INSPECT_1`) after `RETURN` as it did after `SAVE`. Because the losing branch has "
            "no path to the goal, on the mirrored world where that fixed choice is the losing side, "
            "the policy cannot reach the goal. Without a root bookmark it cannot return at all. "
            "This limits any deterministic memoryless policy to at most 50% pair accuracy and 0% "
            "quartet accuracy on balanced mirrored `return_challenge` groups. This argument does "
            "not claim a universal ceiling for stochastic policies, generalization, or learned reasoning.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="J260-clock-control audit")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("notes/results"),
        help="Directory for branch-clock.{json,md}",
    )
    args = parser.parse_args()

    report = run_audit(seed=DEV_SEED, pairs_per_stratum=16)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "branch-clock.json"
    md_path = out_dir / "branch-clock.md"
    json_path.write_text(json.dumps(report, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    g = report["gates"]
    print(
        f"J260 complete: input_hash={report['input_hash']} "
        f"replays={report['replay_verified_episodes']} "
        f"shortcut_confirmed={g['shortcut_confirmed']} "
        f"restriction_validated={g['restriction_validated']}"
    )


if __name__ == "__main__":
    main()
