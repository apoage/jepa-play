"""J271-first-divergence: Action imitation vs. closed-loop training success.

Evaluates all 18 frozen J267 fits and the original J261 authored controller on
the J264 seed 1201 training worlds (1536 episodes, canonical order, cap 16).
Compares closed-loop FP32 CPU execution against fresh J264
``ScriptedBacktrackPolicy(first_side=0)`` traces compared after each autonomous episode.

Never calls held-out generation. Writes concise summary JSON and Markdown
without absolute local paths or weights.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        .venv/bin/python -m experiments.first_divergence \\
        --data-dir .data/j267/first \\
        --out-json notes/results/first-divergence.json \\
        --out-md notes/results/first-divergence.md
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from experiments import blind_control as j263
from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import control_traces as j264
from experiments import learned_choice as j267
from experiments import recurrent_policy as j259

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / ".data" / "j267" / "first"
DEFAULT_OUT_JSON = ROOT / "notes" / "results" / "first-divergence.json"
DEFAULT_OUT_MD = ROOT / "notes" / "results" / "first-divergence.md"

TRAIN_SEED: int = j264.TRAIN_SEED  # 1201
PAIRS_PER_STRATUM: int = j264.PAIRS_PER_STRATUM  # 128
NUM_EPISODES: int = j264.NUM_EPISODES  # 1536
MAX_OPS: int = j257.MAX_OPS  # 16

ACTION_NAMES: Tuple[str, ...] = j257.ACTION_NAMES
LEARNED_ARMS: Tuple[Tuple[str, str], ...] = (
    ("glorot", "joint"),
    ("glorot", "detached"),
    ("orthogonal", "joint"),
    ("orthogonal", "detached"),
)
FIT_SEEDS: Tuple[int, ...] = j267.FIT_SEEDS  # (1301, 1302, 1303)
GATE_PAIR_RATE: float = 0.90
GATE_QUARTET_RATE: float = 0.90
PHASE_SHARE_THRESHOLD: float = 0.60
MIN_FAILED_EPISODES_FOR_PHASE: int = 20


# --- Canonical training world generation & script verification ---


def build_canonical_training_worlds(
    seed: int = TRAIN_SEED,
    pairs_per_stratum: int = PAIRS_PER_STRATUM,
) -> List[Tuple[int, str, str, j257.BranchWorld]]:
    """Return canonical ``(group_id, stratum, pair_id, world)`` list for J264 worlds.

    Order matches ``experiments.control_traces.training_batch()`` exactly:
    stratum -> pair -> [pair.complete, pair.missing, mpair.complete, mpair.missing].
    """
    pairs_by_stratum = j257.generate_dev_pairs(
        seed=seed,
        pairs_per_stratum=pairs_per_stratum,
    )
    items: List[Tuple[int, str, str, j257.BranchWorld]] = []
    group_id = 0
    for stratum in j257.STRATA:
        for pair in pairs_by_stratum[stratum]:
            mpair = j260.mirror_pair(pair)
            for pid, world in (
                (pair.pair_id, pair.complete),
                (pair.pair_id, pair.missing),
                (mpair.pair_id, mpair.complete),
                (mpair.pair_id, mpair.missing),
            ):
                items.append((group_id, stratum, pid, world))
            group_id += 1
    return items


def run_fresh_script_traces(
    worlds: Sequence[Tuple[int, str, str, j257.BranchWorld]],
    max_ops: int = MAX_OPS,
) -> Tuple[List[j257.EpisodeResult], Dict[str, Any]]:
    """Run fresh ``ScriptedBacktrackPolicy(first_side=0)`` on each world."""
    results: List[j257.EpisodeResult] = []
    correct_count = 0
    for _group_id, _stratum, pid, world in worlds:
        policy = j257.ScriptedBacktrackPolicy(first_side=0)
        res = j260.run_episode_view(
            world,
            policy,
            view="restricted",
            pair_id=pid,
            max_ops=max_ops,
        )
        j257.verify_replay(world, res.trace, max_ops=max_ops)
        if res.correct:
            correct_count += 1
        results.append(res)

    summary = {
        "total_episodes": len(results),
        "correct_episodes": correct_count,
        "success_rate": float(correct_count / len(results)) if results else 0.0,
    }
    return results, summary


def verify_script_against_training_batch(
    script_results: Sequence[j257.EpisodeResult],
    batch: j264.TrainingBatch,
) -> None:
    """Assert fresh script traces match J264 ``training_batch()`` actions and obs."""
    n = len(script_results)
    if int(batch.observations.shape[0]) != n:
        raise ValueError(
            f"Episode count mismatch: script={n}, batch={batch.observations.shape[0]}"
        )
    for ep_idx, res in enumerate(script_results):
        trace = res.trace
        n_steps = len(trace.actions)
        batch_valid = np.asarray(batch.valid[ep_idx], dtype=bool)
        if int(np.sum(batch_valid)) != n_steps:
            raise ValueError(
                f"Step count mismatch at ep {ep_idx}: "
                f"script={n_steps}, batch={int(np.sum(batch_valid))}"
            )
        for t in range(n_steps):
            s_act = int(trace.actions[t])
            b_act = int(batch.actions[ep_idx, t])
            if s_act != b_act:
                raise ValueError(
                    f"Action mismatch at ep {ep_idx}, t={t}: script={s_act}, batch={b_act}"
                )
            s_obs = j260.pack(trace.observations[t])
            b_obs = np.asarray(batch.observations[ep_idx, t], dtype=np.float32)
            if not np.allclose(s_obs, b_obs, atol=1e-6, rtol=0.0):
                raise ValueError(f"Packed obs mismatch at ep {ep_idx}, t={t}")


# --- Divergence classification ---


def find_first_divergence(
    script_actions: Sequence[int],
    neural_actions: Sequence[int],
) -> Optional[Tuple[int, int, int]]:
    """Return ``(t, scripted_action, neural_action)`` at first unequal step, or None.

    Verifies that the prefix ``[:t]`` is identical.
    """
    n_s = len(script_actions)
    n_n = len(neural_actions)
    limit = min(n_s, n_n)
    for t in range(limit):
        if int(script_actions[t]) != int(neural_actions[t]):
            assert list(script_actions[:t]) == list(neural_actions[:t])
            return (t, int(script_actions[t]), int(neural_actions[t]))
    if n_s != n_n:
        # One terminated earlier without a differing shared action; treat as
        # divergence at the truncation boundary if the shorter is a strict prefix.
        raise ValueError(
            f"Prefix-only length mismatch without differing action: "
            f"script_len={n_s}, neural_len={n_n}"
        )
    return None


def classify_first_divergence(scripted_action: int) -> str:
    """Classify first divergence solely by the scripted action into 6 categories."""
    if not (0 <= scripted_action < len(ACTION_NAMES)):
        raise ValueError(f"Invalid scripted action: {scripted_action}")
    return ACTION_NAMES[scripted_action]


# --- Single-policy evaluation ---


def evaluate_policy_on_worlds(
    policy_id: str,
    params: Mapping[str, jax.Array],
    worlds: Sequence[Tuple[int, str, str, j257.BranchWorld]],
    script_results: Sequence[j257.EpisodeResult],
    *,
    max_ops: int = MAX_OPS,
    log=None,
) -> Dict[str, Any]:
    """Run closed-loop FP32 CPU replay and compare against fresh script traces."""
    if len(worlds) != len(script_results):
        raise ValueError("worlds and script_results length mismatch")

    per_stratum: Dict[str, Dict[str, Any]] = {
        s: {
            "episodes": 0,
            "correct": 0,
            "failed": 0,
            "pairs": 0,
            "pairs_correct": 0,
            "quartets": 0,
            "quartets_correct": 0,
        }
        for s in j257.STRATA
    }

    pair_outcomes: Dict[Tuple[str, str], List[bool]] = {}
    quartet_outcomes: Dict[Tuple[str, int], List[bool]] = {}

    total_correct = 0
    total_failed = 0
    success_despite_departure = 0
    failed_without_divergence = 0

    div_by_category: Counter[str] = Counter()
    failed_div_by_category: Counter[str] = Counter()
    div_by_time: Counter[int] = Counter()
    action_confusion: Counter[str] = Counter()
    terminal_reasons: Counter[str] = Counter()
    op_counts: Counter[str] = Counter()

    premature_answer_instead_of_inspect = 0
    bypassed_answer = 0
    confusion_after_restore = 0

    for (group_id, stratum, pid, world), script_res in zip(worlds, script_results):
        rec = j263.run_neural_episode(
            world,
            params,
            pair_id=pid,
            reset_mode="none",
            max_ops=max_ops,
        )
        j263.replay_verify_actions(world, rec, max_ops=max_ops)

        st = per_stratum[stratum]
        st["episodes"] += 1
        if rec.correct:
            st["correct"] += 1
            total_correct += 1
        else:
            st["failed"] += 1
            total_failed += 1

        pair_outcomes.setdefault((stratum, pid), []).append(rec.correct)
        quartet_outcomes.setdefault((stratum, group_id), []).append(rec.correct)
        terminal_reasons[rec.terminated_by] += 1
        for a in rec.actions:
            op_counts[ACTION_NAMES[int(a)]] += 1

        div = find_first_divergence(script_res.trace.actions, rec.actions)
        if log is not None:
            row = [policy_id, group_id, stratum, pid, world.world_id, rec.actions,
                   rec.outcomes, rec.correct, rec.obs_seq_hash, rec.state_seq_hash]
            log.write(json.dumps(row) + "\n")
        if div is None:
            if not rec.correct:
                failed_without_divergence += 1
        else:
            t, s_act, n_act = div
            cat = classify_first_divergence(s_act)
            div_by_category[cat] += 1
            div_by_time[t] += 1
            action_confusion[f"{ACTION_NAMES[s_act]}->{ACTION_NAMES[n_act]}"] += 1

            if rec.correct:
                success_despite_departure += 1
            else:
                failed_div_by_category[cat] += 1

            if n_act == j257.ANSWER and s_act in (j257.INSPECT_0, j257.INSPECT_1):
                premature_answer_instead_of_inspect += 1
            if s_act == j257.ANSWER and n_act != j257.ANSWER:
                bypassed_answer += 1
            if t > 0 and int(script_res.trace.actions[t - 1]) == j257.RETURN:
                confusion_after_restore += 1

    if failed_without_divergence > 0:
        raise RuntimeError(
            f"Policy {policy_id} had {failed_without_divergence} failed episodes "
            f"without action divergence; run invalidated."
        )

    for (stratum, _pid), flags in pair_outcomes.items():
        per_stratum[stratum]["pairs"] += 1
        if len(flags) == 2 and all(flags):
            per_stratum[stratum]["pairs_correct"] += 1

    for (stratum, _gid), flags in quartet_outcomes.items():
        per_stratum[stratum]["quartets"] += 1
        if len(flags) == 4 and all(flags):
            per_stratum[stratum]["quartets_correct"] += 1

    for stratum in j257.STRATA:
        st = per_stratum[stratum]
        st["episode_rate"] = float(st["correct"] / st["episodes"]) if st["episodes"] else 0.0
        st["pair_rate"] = float(st["pairs_correct"] / st["pairs"]) if st["pairs"] else 0.0
        st["quartet_rate"] = float(st["quartets_correct"] / st["quartets"]) if st["quartets"] else 0.0
        st["passes_gate"] = (
            st["pair_rate"] >= GATE_PAIR_RATE
            and st["quartet_rate"] >= GATE_QUARTET_RATE
        )

    all_strata_pass = all(per_stratum[s]["passes_gate"] for s in j257.STRATA)

    return {
        "policy_id": policy_id,
        "total_episodes": len(worlds),
        "correct_episodes": total_correct,
        "failed_episodes": total_failed,
        "episode_success_rate": float(total_correct / len(worlds)) if worlds else 0.0,
        "success_despite_departure": success_despite_departure,
        "failed_without_divergence": failed_without_divergence,
        "all_strata_pass_gate": all_strata_pass,
        "per_stratum": per_stratum,
        "first_divergence_by_category": {
            cat: int(div_by_category.get(cat, 0)) for cat in ACTION_NAMES
        },
        "failed_first_divergence_by_category": {
            cat: int(failed_div_by_category.get(cat, 0)) for cat in ACTION_NAMES
        },
        "first_divergence_by_time": {
            str(k): int(v) for k, v in sorted(div_by_time.items())
        },
        "action_confusion": dict(sorted(action_confusion.items())),
        "terminal_reasons": dict(sorted(terminal_reasons.items())),
        "operation_counts": {cat: int(op_counts.get(cat, 0)) for cat in ACTION_NAMES},
        "special_counts": {
            "premature_answer_instead_of_inspect": premature_answer_instead_of_inspect,
            "bypassed_answer": bypassed_answer,
            "confusion_after_restore": confusion_after_restore,
        },
    }


# --- Decision derivation ---


def derive_arm_verdict(
    seed_results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Derive per-arm verdict and phase-specific intervention rule.

    Requires 3 seeds per arm.
    """
    if len(seed_results) != 3:
        raise ValueError("Expected three fits per arm")
    pass_flags = [bool(r["all_strata_pass_gate"]) for r in seed_results]
    if all(pass_flags):
        priority = "identity_transfer"
    elif all(not f for f in pass_flags):
        priority = "train_time_causal_decision_fidelity"
    else:
        priority = "instability_across_fits_open"

    # Phase-specific intervention: same first-divergence category explains >=60%
    # of failed episodes separately in ALL 3 seeds (each with >=20 failed eps).
    dominant_per_seed: List[Optional[str]] = []
    for r in seed_results:
        failed = int(r["failed_episodes"])
        if failed < MIN_FAILED_EPISODES_FOR_PHASE:
            dominant_per_seed.append(None)
            continue
        counts = r["failed_first_divergence_by_category"]
        dom = None
        for cat in ACTION_NAMES:
            if float(counts.get(cat, 0)) / float(failed) >= PHASE_SHARE_THRESHOLD:
                dom = cat
                break
        dominant_per_seed.append(dom)

    if (
        len(dominant_per_seed) > 0
        and dominant_per_seed[0] is not None
        and all(d == dominant_per_seed[0] for d in dominant_per_seed)
    ):
        phase_intervention: Optional[str] = dominant_per_seed[0]
        phase_status = f"dominant_category:{phase_intervention}"
    else:
        phase_intervention = None
        phase_status = "no_dominant_category"

    return {
        "priority": priority,
        "seeds_passing_all_strata_gates": sum(1 for f in pass_flags if f),
        "dominant_category_per_seed": dominant_per_seed,
        "phase_intervention": phase_intervention,
        "phase_status": phase_status,
    }


# --- Checkpoint loading ---


def load_verified_checkpoints(
    data_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, jax.Array]]]:
    """Load manifest and all 18 J267 fits + original authored with SHA-256 checks."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {data_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("frozen") or manifest["fit_seeds"] != list(FIT_SEEDS):
        raise ValueError("Expected complete frozen J267 schedule")
    j267._validate_freeze(manifest, j267.BASE_PAIRS_PER_STRATUM, j267.GOAL_TWIN_GROUPS)
    ckpts_meta = manifest.get("checkpoints", {})

    required_ids: List[str] = ["authored"]
    for fit_seed in FIT_SEEDS:
        for init_kind in j267.INITS:
            for arm in j267.ARMS:
                required_ids.append(f"{init_kind}_{arm}_s{fit_seed}")

    loaded: Dict[str, Dict[str, jax.Array]] = {}
    for cid in required_ids:
        if cid not in ckpts_meta:
            raise KeyError(f"Missing checkpoint entry in manifest: {cid}")
        meta = ckpts_meta[cid]
        ckpt_path = data_dir / meta["path"]
        params = j267.load_params_npz(ckpt_path)
        fp = j259.param_fingerprint(params)
        if fp != meta["fingerprint"]:
            raise ValueError(
                f"Fingerprint mismatch for {cid}: expected {meta['fingerprint']}, got {fp}"
            )
        loaded[cid] = params

    return manifest, loaded


# --- Report formatting ---


def format_markdown(report: Dict[str, Any]) -> str:
    """Format a concise Markdown summary without absolute local paths."""
    lines: List[str] = [
        "# J271 First Divergence Diagnostic",
        "",
        f"- Status: `{report['status']}`",
        f"- Train seed: `{report['config']['train_seed']}` ({report['config']['num_episodes']} episodes, cap {report['config']['max_ops']})",
        f"- Script success: `{report['script_reference']['correct_episodes']}/{report['script_reference']['total_episodes']}` ({report['script_reference']['success_rate']:.4f})",
        f"- Authored original success: `{report['policies']['authored']['correct_episodes']}/{report['policies']['authored']['total_episodes']}` ({report['policies']['authored']['episode_success_rate']:.4f})",
        "",
        "## Per-arm verdicts (learned policies)",
        "",
        "| Arm | Priority | Seeds passing all gates | Phase status |",
        "| --- | --- | ---: | --- |",
    ]
    for arm_key, verdict in report["arm_verdicts"].items():
        lines.append(
            f"| `{arm_key}` | `{verdict['priority']}` | "
            f"{verdict['seeds_passing_all_strata_gates']}/3 | `{verdict['phase_status']}` |"
        )
    lines.extend(["", "## Per-policy summary", "", "| Policy | Correct | Failed | Departed & OK | Premature ANS | Bypassed ANS | After RETURN |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for pid, res in report["policies"].items():
        sc = res["special_counts"]
        lines.append(
            f"| `{pid}` | {res['correct_episodes']} | {res['failed_episodes']} | "
            f"{res['success_despite_departure']} | {sc['premature_answer_instead_of_inspect']} | "
            f"{sc['bypassed_answer']} | {sc['confusion_after_restore']} |"
        )
    return "\n".join(lines) + "\n"


def run_diagnostic(
    *,
    data_dir: Path,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full J271 first-divergence diagnostic on frozen J267 checkpoints."""
    manifest, checkpoints = load_verified_checkpoints(data_dir)
    worlds = build_canonical_training_worlds()
    script_results, script_summary = run_fresh_script_traces(worlds)
    batch = j264.training_batch()
    verify_script_against_training_batch(script_results, batch)

    policies_out: Dict[str, Any] = {}
    log_dir = ROOT / ".data" / "j271" / data_dir.resolve().name
    log_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(log_dir / "episodes.jsonl.gz", "wt") as log:
        for pid, params in checkpoints.items():
            policies_out[pid] = evaluate_policy_on_worlds(
                pid, params, worlds, script_results, log=log
            )

    script_ok = script_summary["correct_episodes"] == script_summary["total_episodes"]
    authored_ok = (
        policies_out["authored"]["correct_episodes"]
        == policies_out["authored"]["total_episodes"]
    )
    status = "ok" if (script_ok and authored_ok) else "inconclusive"

    arm_verdicts: Dict[str, Any] = {}
    for init_kind, arm in LEARNED_ARMS:
        seed_res = [
            policies_out[f"{init_kind}_{arm}_s{seed}"] for seed in FIT_SEEDS
        ]
        arm_verdicts[f"{init_kind}_{arm}"] = derive_arm_verdict(seed_res)

    report: Dict[str, Any] = {
        "status": status,
        "config": {
            "train_seed": TRAIN_SEED,
            "pairs_per_stratum": PAIRS_PER_STRATUM,
            "num_episodes": len(worlds),
            "max_ops": MAX_OPS,
            "gate_pair_rate": GATE_PAIR_RATE,
            "gate_quartet_rate": GATE_QUARTET_RATE,
            "phase_share_threshold": PHASE_SHARE_THRESHOLD,
            "min_failed_episodes_for_phase": MIN_FAILED_EPISODES_FOR_PHASE,
            "fit_seeds": list(FIT_SEEDS),
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "manifest_train_seed": manifest.get("train_seed"),
        },
        "script_reference": script_summary,
        "arm_verdicts": arm_verdicts if status == "ok" else {},
        "policies": policies_out,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(format_markdown(report), encoding="utf-8")

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="J271 first-divergence diagnostic")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_diagnostic(
        data_dir=args.data_dir,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
