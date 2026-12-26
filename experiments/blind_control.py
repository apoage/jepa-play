"""J263-blind-control: Gate B one-shot controller pilot, frozen before scoring.

Evaluates the frozen J261 authored FP32 controller, random J259 controls
(Glorot & orthogonal, seed 1061), two state-reset ablations, and J257 scripted
references on mirrored J260 pilot worlds (seeds 1101, 1102, 1103) using the
J260 restricted observation view (width 78).

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0-3 \\
        .venv/bin/python -m experiments.blind_control
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import recurrent_policy as j259
from experiments import written_controller as j261

PILOT_SEEDS: Tuple[int, ...] = (1101, 1102, 1103)
BASE_PAIRS_PER_STRATUM: int = 128
INIT_SEED: int = 1061
MAX_OPS: int = j257.MAX_OPS

NEURAL_POLICIES: Tuple[str, ...] = (
    "authored",
    "authored_reset_every_step",
    "authored_reset_after_return",
    "glorot",
    "orthogonal",
)
SCRIPTED_POLICIES: Tuple[str, ...] = (
    "fixed_left",
    "fixed_right",
    "scripted",
)
ALL_POLICIES: Tuple[str, ...] = NEURAL_POLICIES + SCRIPTED_POLICIES

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Hashing & metadata helpers ---


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(chunks: Sequence[bytes]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def _hash_obs_seq(obs_vecs: Sequence[np.ndarray]) -> str:
    return _sha256_bytes(
        [np.ascontiguousarray(v, dtype=np.float32).tobytes() for v in obs_vecs]
    )


def _hash_state_seq(states: Sequence[np.ndarray]) -> str:
    return _sha256_bytes(
        [np.ascontiguousarray(s, dtype=np.float32).tobytes() for s in states]
    )


# --- Pilot world generation ---


def generate_pilot_quartets(
    seed: int,
    base_pairs_per_stratum: int = BASE_PAIRS_PER_STRATUM,
) -> Dict[str, List[Tuple[j257.MatchedPair, j257.MatchedPair]]]:
    """Generate balanced base+mirror quartets per stratum using J257 _build_pair."""
    if base_pairs_per_stratum % 2 != 0:
        raise ValueError("base_pairs_per_stratum must be even")

    rng = np.random.default_rng(seed)
    half = base_pairs_per_stratum // 2
    out: Dict[str, List[Tuple[j257.MatchedPair, j257.MatchedPair]]] = {}

    for stratum in j257.STRATA:
        winning_sides = np.array([0] * half + [1] * half, dtype=np.int64)
        rng.shuffle(winning_sides)

        present_first = np.array(["complete"] * half + ["missing"] * half)
        rng.shuffle(present_first)

        quartets: List[Tuple[j257.MatchedPair, j257.MatchedPair]] = []
        for idx in range(base_pairs_per_stratum):
            pair_id = f"s{seed}_{stratum}_{idx:03d}"
            base = j257._build_pair(
                rng=rng,
                pair_id=pair_id,
                stratum=stratum,
                winning_side=int(winning_sides[idx]),
                present_first=str(present_first[idx]),
            )
            mir = j260.mirror_pair(base)
            quartets.append((base, mir))
        out[stratum] = quartets

    return out


# --- Episode execution ---


@dataclass
class DetailedEpisodeRecord:
    """Compact telemetry for one executed episode."""

    world_id: str
    pair_id: str
    stratum: str
    is_complete: bool
    winning_side: int
    correct: bool
    ops_used: int
    timeout: bool
    invalid_ops: int
    revisits: int
    premature_stop: bool
    return_used: bool
    observed_missing: bool
    both_branches_exhausted: bool
    first_inspect_side: Optional[int]
    took_wrong_first_branch: bool
    terminated_by: str
    actions: Tuple[int, ...]
    outcomes: Tuple[int, ...]
    forward_calls: int
    obs_seq_hash: str
    state_seq_hash: Optional[str]
    margins: Optional[Tuple[float, ...]]


def _both_branches_exhausted(
    world: j257.BranchWorld,
    actions: Sequence[int],
    outcomes: Sequence[int],
) -> bool:
    """Check if both root branches were entered and exhausted before termination."""
    env = j257.BranchEnv(world, max_ops=MAX_OPS)
    env.reset()
    exhausted_sides: set[int] = set()
    current_side: Optional[int] = None

    for action, _recorded_outcome in zip(actions, outcomes):
        if action in (j257.ANSWER, j257.ABSTAIN):
            break
        prev_cursor = env._cursor
        _obs, outcome, done = env.step(action)
        if action in (j257.INSPECT_0, j257.INSPECT_1):
            label = 0 if action == j257.INSPECT_0 else 1
            if prev_cursor == world.root_id:
                current_side = label
            if outcome in (j257.OUTCOME_MISSING_EDGE, j257.OUTCOME_DEAD_EDGE):
                if current_side is not None:
                    exhausted_sides.add(current_side)
        elif action == j257.RETURN and outcome == j257.OUTCOME_RESTORED:
            if env._cursor == world.root_id:
                current_side = None
        if done:
            break

    return exhausted_sides == {0, 1}


def run_neural_episode(
    world: j257.BranchWorld,
    params: Mapping[str, jax.Array],
    pair_id: str,
    reset_mode: str = "none",
    max_ops: int = MAX_OPS,
    states_file=None,
) -> DetailedEpisodeRecord:
    """Execute one episode with a frozen J259 neural policy on J260 restricted pack."""
    if reset_mode not in ("none", "every_step", "after_return"):
        raise ValueError(f"Unknown reset_mode: {reset_mode!r}")

    env = j257.BranchEnv(world, max_ops=max_ops)
    obs = env.reset()
    h0 = params["h0"]
    state = h0

    actions: List[int] = []
    outcomes: List[int] = []
    obs_vecs: List[np.ndarray] = []
    state_seq: List[np.ndarray] = [np.asarray(state, dtype=np.float32)]
    margins: List[float] = []
    forward_calls = 0

    done = False
    while not done:
        if reset_mode == "every_step":
            state = h0
        obs_vec = j260.pack(obs)
        obs_vecs.append(obs_vec)

        out = j259.step(params, jnp.asarray(obs_vec, dtype=j259.jnp.float32), state)
        forward_calls += 1
        action = int(out.action)
        margin = float(out.margin)
        state = out.state

        state_seq.append(np.asarray(state, dtype=np.float32))
        margins.append(margin)

        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

        if (
            not done
            and reset_mode == "after_return"
            and action == j257.RETURN
            and outcome == j257.OUTCOME_RESTORED
        ):
            state = h0

    if states_file is not None:
        # In trace order, h0 then each post-step state, before any reset.
        states_file.write(np.asarray(state_seq, dtype="<f4").tobytes())
    correct, premature_stop = env.score()
    both_exh = _both_branches_exhausted(world, actions, outcomes)
    took_wrong_first = (
        env._first_inspect_side is not None
        and env._first_inspect_side != world.winning_side
    )
    return DetailedEpisodeRecord(
        world_id=world.world_id,
        pair_id=pair_id,
        stratum=world.stratum,
        is_complete=world.is_complete,
        winning_side=world.winning_side,
        correct=correct,
        ops_used=env._ops_used,
        timeout=(env._terminated_by == "TIMEOUT"),
        invalid_ops=env._invalid_ops,
        revisits=env._revisits,
        premature_stop=premature_stop,
        return_used=env._return_used,
        observed_missing=(world.hidden_edge in env._absences),
        both_branches_exhausted=both_exh,
        first_inspect_side=env._first_inspect_side,
        took_wrong_first_branch=took_wrong_first,
        terminated_by=env._terminated_by,
        actions=tuple(actions),
        outcomes=tuple(outcomes),
        forward_calls=forward_calls,
        obs_seq_hash=_hash_obs_seq(obs_vecs),
        state_seq_hash=_hash_state_seq(state_seq),
        margins=tuple(margins),
    )


def run_scripted_episode(
    world: j257.BranchWorld,
    policy_name: str,
    pair_id: str,
    max_ops: int = MAX_OPS,
) -> DetailedEpisodeRecord:
    """Execute one episode with a J257 scripted reference on J260 restricted view."""
    if policy_name == "fixed_left":
        policy: j257.Policy = j257.FixedLeftPolicy()
    elif policy_name == "fixed_right":
        policy = j257.FixedRightPolicy()
    elif policy_name == "scripted":
        policy = j257.ScriptedBacktrackPolicy()
    else:
        raise ValueError(f"Unknown scripted policy: {policy_name!r}")

    env = j257.BranchEnv(world, max_ops=max_ops)
    obs = env.reset()
    state = policy.init_state()

    actions: List[int] = []
    outcomes: List[int] = []
    obs_vecs: List[np.ndarray] = []

    done = False
    while not done:
        r_obs = j260.restrict_observation(obs)
        obs_vecs.append(j260.pack(obs))
        action, state = policy.step(r_obs, state)
        obs, outcome, done = env.step(int(action))
        actions.append(int(action))
        outcomes.append(int(outcome))

    correct, premature_stop = env.score()
    both_exh = _both_branches_exhausted(world, actions, outcomes)
    took_wrong_first = (
        env._first_inspect_side is not None
        and env._first_inspect_side != world.winning_side
    )
    return DetailedEpisodeRecord(
        world_id=world.world_id,
        pair_id=pair_id,
        stratum=world.stratum,
        is_complete=world.is_complete,
        winning_side=world.winning_side,
        correct=correct,
        ops_used=env._ops_used,
        timeout=(env._terminated_by == "TIMEOUT"),
        invalid_ops=env._invalid_ops,
        revisits=env._revisits,
        premature_stop=premature_stop,
        return_used=env._return_used,
        observed_missing=(world.hidden_edge in env._absences),
        both_branches_exhausted=both_exh,
        first_inspect_side=env._first_inspect_side,
        took_wrong_first_branch=took_wrong_first,
        terminated_by=env._terminated_by,
        actions=tuple(actions),
        outcomes=tuple(outcomes),
        forward_calls=0,
        obs_seq_hash=_hash_obs_seq(obs_vecs),
        state_seq_hash=None,
        margins=None,
    )


# --- Replay verification ---


def replay_verify_actions(
    world: j257.BranchWorld,
    record: DetailedEpisodeRecord,
    max_ops: int = MAX_OPS,
) -> None:
    """Independently execute saved actions on the world and verify outcomes & score."""
    env = j257.BranchEnv(world, max_ops=max_ops)
    env.reset()
    for step_idx, (action, expected_outcome) in enumerate(
        zip(record.actions, record.outcomes)
    ):
        _obs, outcome, done = env.step(action)
        if outcome != expected_outcome:
            raise ValueError(
                f"Outcome mismatch for {world.world_id} step {step_idx}: "
                f"{outcome} != {expected_outcome}"
            )
        if done and step_idx != len(record.actions) - 1:
            raise ValueError(f"Episode ended early for {world.world_id} step {step_idx}")
    correct, premature_stop = env.score()
    if correct != record.correct or premature_stop != record.premature_stop:
        raise ValueError(f"Score mismatch for {world.world_id}")
    if env._terminated_by != record.terminated_by:
        raise ValueError(f"Terminated-by mismatch for {world.world_id}")


def replay_verify_neural(
    world: j257.BranchWorld,
    params: Mapping[str, jax.Array],
    record: DetailedEpisodeRecord,
    reset_mode: str = "none",
    max_ops: int = MAX_OPS,
) -> None:
    """Regenerate and replay a neural policy episode and verify hashes/actions."""
    replayed = run_neural_episode(
        world, params, pair_id=record.pair_id, reset_mode=reset_mode, max_ops=max_ops
    )
    if replayed.actions != record.actions:
        raise ValueError(f"Action replay mismatch for {world.world_id}")
    if replayed.outcomes != record.outcomes:
        raise ValueError(f"Outcome replay mismatch for {world.world_id}")
    if replayed.obs_seq_hash != record.obs_seq_hash:
        raise ValueError(f"Observation hash mismatch for {world.world_id}")
    if replayed.state_seq_hash != record.state_seq_hash:
        raise ValueError(f"State hash mismatch for {world.world_id}")


# --- Aggregation ---


def summarize_stratum(
    quartet_records: List[
        Tuple[
            Tuple[DetailedEpisodeRecord, DetailedEpisodeRecord],
            Tuple[DetailedEpisodeRecord, DetailedEpisodeRecord],
        ]
    ],
) -> Dict[str, Any]:
    """Summarize metrics over a list of quartets ((base_c, base_m), (mir_c, mir_m))."""
    n_quartets = len(quartet_records)
    n_pairs = n_quartets * 2
    all_eps: List[DetailedEpisodeRecord] = []
    pair_correct = 0
    quartet_correct = 0

    for (bc, bm), (mc, mm) in quartet_records:
        all_eps.extend([bc, bm, mc, mm])
        b_ok = bc.correct and bm.correct
        m_ok = mc.correct and mm.correct
        pair_correct += int(b_ok) + int(m_ok)
        quartet_correct += int(b_ok and m_ok)

    n_eps = len(all_eps)
    comp_eps = [e for e in all_eps if e.is_complete]
    miss_eps = [e for e in all_eps if not e.is_complete]
    wrong_first_eps = [e for e in all_eps if e.took_wrong_first_branch]

    accepted_wrong = sum(1 for e in all_eps if e.terminated_by == "ANSWER" and not e.correct)
    false_abstention = sum(1 for e in all_eps if e.terminated_by == "ABSTAIN" and not e.correct)
    immediate_finishes = sum(1 for e in all_eps if e.ops_used == 1)
    both_exh_missing = sum(1 for e in miss_eps if e.both_branches_exhausted)
    both_exh_missing_correct = sum(
        1 for e in miss_eps if e.correct and e.both_branches_exhausted
    )

    all_margins = [
        m for e in all_eps if e.margins is not None for m in e.margins
    ]

    summary: Dict[str, Any] = {
        "n_quartets": n_quartets,
        "n_pairs": n_pairs,
        "n_episodes": n_eps,
        "pair_acc": pair_correct / n_pairs if n_pairs else 0.0,
        "quartet_acc": quartet_correct / n_quartets if n_quartets else 0.0,
        "member_acc": sum(e.correct for e in all_eps) / n_eps if n_eps else 0.0,
        "complete_acc": sum(e.correct for e in comp_eps) / len(comp_eps) if comp_eps else 0.0,
        "missing_acc": sum(e.correct for e in miss_eps) / len(miss_eps) if miss_eps else 0.0,
        "mean_ops": float(np.mean([e.ops_used for e in all_eps])) if all_eps else 0.0,
        "timeout_count": sum(1 for e in all_eps if e.timeout),
        "timeout_rate": sum(1 for e in all_eps if e.timeout) / n_eps if n_eps else 0.0,
        "invalid_ops_total": sum(e.invalid_ops for e in all_eps),
        "revisits_total": sum(e.revisits for e in all_eps),
        "return_used_rate": sum(1 for e in all_eps if e.return_used) / n_eps if n_eps else 0.0,
        "observed_missing_rate": sum(1 for e in miss_eps if e.observed_missing) / len(miss_eps) if miss_eps else 0.0,
        "both_branches_exhausted_missing_count": both_exh_missing,
        "both_branches_exhausted_missing_rate": both_exh_missing / len(miss_eps) if miss_eps else 0.0,
        "both_branches_exhausted_missing_correct_count": both_exh_missing_correct,
        "wrong_first_branch_count": len(wrong_first_eps),
        "wrong_first_branch_rate": len(wrong_first_eps) / n_eps if n_eps else 0.0,
        "acc_given_wrong_first_branch": (
            sum(e.correct for e in wrong_first_eps) / len(wrong_first_eps)
            if wrong_first_eps
            else None
        ),
        "accepted_wrong_answers": accepted_wrong,
        "false_abstentions": false_abstention,
        "immediate_finishes": immediate_finishes,
        "forward_calls_total": sum(e.forward_calls for e in all_eps),
        "min_margin": float(min(all_margins)) if all_margins else None,
        "mean_margin": float(np.mean(all_margins)) if all_margins else None,
    }
    return summary


# --- Freeze & evaluation driver ---


def freeze_models() -> Dict[str, Any]:
    """Freeze all parameter tensors and hashes BEFORE generating any pilot worlds."""
    authored = j261.build_params()
    glorot = j259.init_params(INIT_SEED, kind="glorot")
    orthogonal = j259.init_params(INIT_SEED, kind="orthogonal")

    for p in (authored, glorot, orthogonal):
        j259.validate_params(p)

    return {
        "params": {
            "authored": authored,
            "glorot": glorot,
            "orthogonal": orthogonal,
        },
        "hashes": {
            "authored": j259.param_fingerprint(authored),
            "glorot": j259.param_fingerprint(glorot),
            "orthogonal": j259.param_fingerprint(orthogonal),
        },
        "param_count": j259.TOTAL_PARAMS,
        "nonzero_counts": {
            "authored": int(sum(np.count_nonzero(v) for v in authored.values())),
            "glorot": int(sum(np.count_nonzero(v) for v in glorot.values())),
            "orthogonal": int(sum(np.count_nonzero(v) for v in orthogonal.values())),
        },
    }


def _evaluate_policy_on_quartets(
    policy_name: str,
    quartets: List[Tuple[j257.MatchedPair, j257.MatchedPair]],
    frozen: Dict[str, Any],
    verify_sample: bool = False,
    traces=None, states_file=None,
) -> Dict[str, Any]:
    records: List[
        Tuple[
            Tuple[DetailedEpisodeRecord, DetailedEpisodeRecord],
            Tuple[DetailedEpisodeRecord, DetailedEpisodeRecord],
        ]
    ] = []

    if policy_name in SCRIPTED_POLICIES:
        for base, mir in quartets:
            bc = run_scripted_episode(base.complete, policy_name, base.pair_id)
            bm = run_scripted_episode(base.missing, policy_name, base.pair_id)
            mc = run_scripted_episode(mir.complete, policy_name, mir.pair_id)
            mm = run_scripted_episode(mir.missing, policy_name, mir.pair_id)
            for w, r in ((base.complete, bc), (base.missing, bm), (mir.complete, mc), (mir.missing, mm)):
                replay_verify_actions(w, r)
            records.append(((bc, bm), (mc, mm)))
    else:
        if policy_name == "authored":
            params = frozen["params"]["authored"]
            reset_mode = "none"
        elif policy_name == "authored_reset_every_step":
            params = frozen["params"]["authored"]
            reset_mode = "every_step"
        elif policy_name == "authored_reset_after_return":
            params = frozen["params"]["authored"]
            reset_mode = "after_return"
        elif policy_name == "glorot":
            params = frozen["params"]["glorot"]
            reset_mode = "none"
        elif policy_name == "orthogonal":
            params = frozen["params"]["orthogonal"]
            reset_mode = "none"
        else:
            raise ValueError(f"Unknown policy: {policy_name!r}")

        for idx, (base, mir) in enumerate(quartets):
            bc = run_neural_episode(base.complete, params, base.pair_id, reset_mode=reset_mode, states_file=states_file)
            bm = run_neural_episode(base.missing, params, base.pair_id, reset_mode=reset_mode, states_file=states_file)
            mc = run_neural_episode(mir.complete, params, mir.pair_id, reset_mode=reset_mode, states_file=states_file)
            mm = run_neural_episode(mir.missing, params, mir.pair_id, reset_mode=reset_mode, states_file=states_file)
            for w, r in ((base.complete, bc), (base.missing, bm), (mir.complete, mc), (mir.missing, mm)):
                replay_verify_actions(w, r)
            if verify_sample and idx == 0:
                replay_verify_neural(base.complete, params, bc, reset_mode=reset_mode)
                replay_verify_neural(base.missing, params, bm, reset_mode=reset_mode)
            records.append(((bc, bm), (mc, mm)))

    if traces is not None:
        for quartet in records:
            for pair in quartet:
                for r in pair:
                    row = [policy_name, r.pair_id, r.world_id, r.actions, r.outcomes,
                           r.obs_seq_hash, r.state_seq_hash, r.margins]
                    traces.write(json.dumps(row, separators=(",", ":")) + "\n")
    return summarize_stratum(records)


def evaluate_criteria(results: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate predeclared pass/fail and control-sanity criteria."""
    control_checks: Dict[str, bool] = {}
    for seed_str, seed_data in results.items():
        for stratum in j257.STRATA:
            sd = seed_data[stratum]
            control_checks[f"s{seed_str}_{stratum}_scripted_all"] = (
                sd["scripted"]["pair_acc"] == 1.0 and sd["scripted"]["quartet_acc"] == 1.0
            )
            control_checks[f"s{seed_str}_{stratum}_fixed_left_50"] = (
                sd["fixed_left"]["pair_acc"] == 0.5
            )
            control_checks[f"s{seed_str}_{stratum}_fixed_right_50"] = (
                sd["fixed_right"]["pair_acc"] == 0.5
            )
        rc = seed_data["return_challenge"]
        control_checks[f"s{seed_str}_reset_every_step_rc"] = (
            rc["authored_reset_every_step"]["pair_acc"] <= 0.5
            and rc["authored_reset_every_step"]["quartet_acc"] == 0.0
        )

    controls_ok = all(control_checks.values())

    primary_checks: Dict[str, bool] = {}
    rc_advantage: Dict[str, float] = {}
    state_dep_drop: Dict[str, float] = {}

    for seed_str, seed_data in results.items():
        for stratum in j257.STRATA:
            sd = seed_data[stratum]
            primary_checks[f"s{seed_str}_{stratum}_pair_ge_90"] = (
                sd["authored"]["pair_acc"] >= 0.90
            )
            primary_checks[f"s{seed_str}_{stratum}_quartet_ge_90"] = (
                sd["authored"]["quartet_acc"] >= 0.90
            )
        rc = seed_data["return_challenge"]
        better_fixed = max(rc["fixed_left"]["pair_acc"], rc["fixed_right"]["pair_acc"])
        adv = rc["authored"]["pair_acc"] - better_fixed
        rc_advantage[seed_str] = adv
        primary_checks[f"s{seed_str}_rc_adv_ge_20pp"] = adv >= 0.20

        drop = rc["authored"]["pair_acc"] - rc["authored_reset_after_return"]["pair_acc"]
        state_dep_drop[seed_str] = drop

    primary_pass = controls_ok and all(primary_checks.values())
    state_dependence_evidence = primary_pass and all(
        d >= 0.20 for d in state_dep_drop.values()
    )

    if not controls_ok:
        verdict = "INCONCLUSIVE"
    elif primary_pass:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    return {
        "verdict": verdict,
        "controls_ok": controls_ok,
        "control_checks": control_checks,
        "primary_pass": primary_pass,
        "primary_checks": primary_checks,
        "return_challenge_advantage_vs_better_fixed": rc_advantage,
        "state_dependence_evidence": state_dependence_evidence,
        "return_challenge_reset_after_return_drop": state_dep_drop,
    }


def run_pilot(
    *, traces=None, states_file=None,
    seeds: Sequence[int] = PILOT_SEEDS,
    base_pairs_per_stratum: int = BASE_PAIRS_PER_STRATUM,
) -> Dict[str, Any]:
    """Freeze models first, then generate pilot worlds and evaluate all policies."""
    frozen = freeze_models()

    results: Dict[str, Any] = {}
    for seed in seeds:
        quartets_by_stratum = generate_pilot_quartets(
            seed, base_pairs_per_stratum=base_pairs_per_stratum
        )
        seed_res: Dict[str, Any] = {}
        for stratum in j257.STRATA:
            quartets = quartets_by_stratum[stratum]
            stratum_res: Dict[str, Any] = {}
            for policy_name in ALL_POLICIES:
                stratum_res[policy_name] = _evaluate_policy_on_quartets(
                    policy_name, quartets, frozen, verify_sample=True,
                    traces=traces, states_file=states_file
                )
            seed_res[stratum] = stratum_res
        results[str(seed)] = seed_res

    criteria = evaluate_criteria(results)

    source_hashes = {
        "experiments/blind_control.py": _sha256_file(ROOT / "experiments/blind_control.py"),
        "experiments/written_controller.py": _sha256_file(ROOT / "experiments/written_controller.py"),
        "experiments/recurrent_policy.py": _sha256_file(ROOT / "experiments/recurrent_policy.py"),
        "experiments/branch_clock.py": _sha256_file(ROOT / "experiments/branch_clock.py"),
        "experiments/branch_env.py": _sha256_file(ROOT / "experiments/branch_env.py"),
    }

    return {
        "experiment": "J263-blind-control",
        "metadata": {
            "framework": f"jax {jax.__version__}",
            "devices": [str(d.device_kind) for d in jax.devices()],
            "dtype": "float32",
            "packed_obs_dim": j260.PACK_DIM,
            "state_dim": j259.STATE_DIM,
            "param_count": frozen["param_count"],
            "init_seed": INIT_SEED,
            "pilot_seeds": list(seeds),
            "base_pairs_per_stratum": base_pairs_per_stratum,
            "max_ops": MAX_OPS,
            "param_hashes": frozen["hashes"],
            "nonzero_counts": frozen["nonzero_counts"],
            "source_hashes": source_hashes,
            "no_feedback": True,
            "author_invocations": 1,
            "feedback_rounds": 0,
            "restricted_view": True,
        },
        "criteria": criteria,
        "results": results,
    }


def format_markdown(payload: Dict[str, Any]) -> str:
    meta = payload["metadata"]
    crit = payload["criteria"]
    lines = [
        "# J263-blind-control: Gate B One-Shot Controller Pilot",
        "",
        f"- **Verdict:** `{crit['verdict']}`",
        f"- **Primary pass:** `{crit['primary_pass']}`",
        f"- **Controls OK:** `{crit['controls_ok']}`",
        f"- **State dependence evidence:** `{crit['state_dependence_evidence']}`",
        f"- **Framework:** `{meta['framework']}` (`{meta['dtype']}`, devices: `{', '.join(meta['devices'])}`)",
        f"- **Architecture:** {meta['param_count']} params, packed view dim {meta['packed_obs_dim']}, state dim {meta['state_dim']}",
        f"- **Seeds:** {meta['pilot_seeds']} ({meta['base_pairs_per_stratum']} base pairs / {meta['base_pairs_per_stratum'] * 2} mirrored pairs per stratum)",
        f"- **Authored hash:** `{meta['param_hashes']['authored']}`",
        f"- **Glorot hash (seed {meta['init_seed']}):** `{meta['param_hashes']['glorot']}`",
        f"- **Orthogonal hash (seed {meta['init_seed']}):** `{meta['param_hashes']['orthogonal']}`",
        "",
        "## Return-Challenge Summary",
        "",
        "| Seed | Policy | Pair Acc | Quartet Acc | Member Acc | Mean Ops | Return Rate | Timeout | Invalid | Accepted Wrong | False Abstain | Min Margin |",
        "|------|--------|----------|-------------|------------|----------|-------------|---------|---------|----------------|---------------|------------|",
    ]
    for seed_str, seed_data in payload["results"].items():
        rc = seed_data["return_challenge"]
        for p in ALL_POLICIES:
            s = rc[p]
            mm = f"{s['min_margin']:.2f}" if s["min_margin"] is not None else "n/a"
            lines.append(
                f"| {seed_str} | `{p}` | {s['pair_acc']:.4f} | {s['quartet_acc']:.4f} | "
                f"{s['member_acc']:.4f} | {s['mean_ops']:.2f} | {s['return_used_rate']:.2f} | "
                f"{s['timeout_count']} | {s['invalid_ops_total']} | {s['accepted_wrong_answers']} | "
                f"{s['false_abstentions']} | {mm} |"
            )

    lines.extend([
        "",
        "## Paired Advantage & State Dependence (`return_challenge`)",
        "",
        "| Seed | Advantage vs Better Fixed | Drop from Return-Only Reset |",
        "|------|---------------------------|-----------------------------|",
    ])
    for seed_str in payload["results"]:
        adv = crit["return_challenge_advantage_vs_better_fixed"][seed_str]
        drop = crit["return_challenge_reset_after_return_drop"][seed_str]
        lines.append(f"| {seed_str} | {adv:+.4f} | {drop:+.4f} |")

    lines.extend([
        "",
        "## All Strata (`authored`)",
        "",
        "| Seed | Stratum | Pair Acc | Quartet Acc | Both Exh. Missing | Acc \\| Wrong First | Mean Ops |",
        "|------|---------|----------|-------------|-------------------|-------------------|----------|",
    ])
    for seed_str, seed_data in payload["results"].items():
        for stratum in j257.STRATA:
            s = seed_data[stratum]["authored"]
            awf = (
                f"{s['acc_given_wrong_first_branch']:.4f}"
                if s["acc_given_wrong_first_branch"] is not None
                else "n/a"
            )
            lines.append(
                f"| {seed_str} | `{stratum}` | {s['pair_acc']:.4f} | {s['quartet_acc']:.4f} | "
                f"{s['both_branches_exhausted_missing_rate']:.4f} | {awf} | {s['mean_ops']:.2f} |"
            )

    lines.extend(["", "## Scope and replay", "",
        "One author invocation, no evaluation feedback or training. The authored circuit uses "
        "287 nonzero parameters. The script also solves this grammar. The environment supplies "
        "the cursor, bookmark, goal vectors, move outcomes, termination and 16-action cap. "
        "The network selects each operation from the restricted view and its state. "
        "Resetting after return tests state dependence. This pilot establishes neither "
        "learned search nor transfer to new grammars. The independent unit is a mirrored quartet.",
        "", "Protocol deviation. The runner generated balanced presentation tags but ran "
        "complete before missing in every pair. Each episode starts fresh. Independent "
        "reverse-order replay of 72 development episodes (seed 1001) reproduced every record. "
        "The first run also discarded full state traces. Instrumented repeats retained them "
        "and matched every original summary metric. RO02 replayed all 36,864 recorded episodes "
        "and matched outcomes, accuracy and operation counts.",
        "", "Run `JAX_PLATFORMS=cpu .venv/bin/python -m experiments.blind_control`. "
        "Local logs under `.data/blind-control/results/` contain gzip JSON lines "
        "(policy, pair, world, actions, outcomes, observation hash, state hash, margins) "
        "and little-endian FP32 states (neural rows only, initial then post-step before reset). "
        "The summary hashes uncompressed bytes. Calls count decision steps only, excluding verification.",
        ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="J263-blind-control pilot")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write blind-control.{json,md}",
    )
    args = parser.parse_args()

    log = ROOT / ".data" / "blind-control" / args.output_dir.resolve().name
    log.mkdir(parents=True, exist_ok=True)
    with gzip.open(log / "episodes.jsonl.gz", "wt", compresslevel=1) as traces, (
        log / "states.f32"
    ).open("wb") as states:
        payload = run_pilot(traces=traces, states_file=states)
    payload["metadata"]["states_sha256"] = _sha256_file(log / "states.f32")
    with gzip.open(log / "episodes.jsonl.gz") as stream:
        payload["metadata"]["episodes_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "blind-control.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "blind-control.md").write_text(
        format_markdown(payload), encoding="utf-8"
    )
    print(
        f"J263 verdict={payload['criteria']['verdict']} "
        f"primary_pass={payload['criteria']['primary_pass']} "
        f"state_dep={payload['criteria']['state_dependence_evidence']}"
    )


if __name__ == "__main__":
    main()
