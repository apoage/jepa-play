"""J267-learned-choice: Gate B autonomous operation choice & auxiliary prediction.

Separate CLI commands:
    - ``fit``: Fits the 18 (fit_seed x init x arm) combinations on J264 seed 1201
      demos using J265 ``fit_control``, fingerprints and freezes all final
      checkpoints and initial/untrained controls into ``.data/j267/``.
      Never generates held-out evaluation worlds.
    - ``score``: Loads frozen checkpoints, verifies SHA-256 fingerprints before
      generating held-out J263 quartets (fit_seed+200) and J266 goal twins
      (fit_seed+300), executes episodes honoring ``present_first`` with fresh
      ``h0`` per episode, runs ``reset_mode="after_return"`` state ablations,
      verifies replay, and writes summary JSON/Markdown.

Usage:
    # Fit (GPU lease, single thread BLAS):
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        orch-res run gpu -- .venv/bin/python -m experiments.learned_choice fit

    # Score (CPU from frozen checkpoints):
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        .venv/bin/python -m experiments.learned_choice score
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import blind_control as j263
from experiments import branch_env as j257
from experiments import control_traces as j264
from experiments import fit_control as j265
from experiments import goal_twins as j266
from experiments import recurrent_policy as j259
from experiments import written_controller as j261

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / ".data" / "j267"
DEFAULT_OUT_JSON = ROOT / "notes" / "results" / "learned-choice.json"
DEFAULT_OUT_MD = ROOT / "notes" / "results" / "learned-choice.md"

TRAIN_SEED: int = j264.TRAIN_SEED  # 1201
FIT_SEEDS: Tuple[int, ...] = (1301, 1302, 1303)
INITS: Tuple[str, ...] = j265.VALID_INITS  # ("glorot", "orthogonal", "authored")
ARMS: Tuple[str, ...] = j265.VALID_ARMS  # ("joint", "detached")
DEFAULT_EPOCHS: int = j265.DEFAULT_EPOCHS  # 16
DEFAULT_BATCH_SIZE: int = j265.DEFAULT_BATCH_SIZE  # 64
DEFAULT_LR: float = j265.DEFAULT_LR  # 0.003
BASE_PAIRS_PER_STRATUM: int = 32
GOAL_TWIN_GROUPS: int = 32
DEPLOYED_PARAMS: int = j259.TOTAL_PARAMS  # 15694
AUX_DISCARDED_PARAMS: int = j265.AUX_TOTAL_PARAMS  # 1248


# --- Checkpoint I/O ---


def save_params_npz(path: Path, params: Mapping[str, jax.Array]) -> None:
    """Save FP32 policy parameter dict as an uncompressed .npz archive."""
    j259.validate_params(params)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        key: np.ascontiguousarray(np.asarray(params[key], dtype=np.float32))
        for key in sorted(params.keys())
    }
    np.savez(path, **arrays)


def load_params_npz(path: Path) -> Dict[str, jax.Array]:
    """Load and validate FP32 policy parameter dict from a .npz archive."""
    with np.load(path, allow_pickle=False) as data:
        params = {key: jnp.asarray(data[key], dtype=jnp.float32) for key in data.files}
    j259.validate_params(params)
    return params


def weight_delta_stats(
    initial: Mapping[str, jax.Array],
    final: Mapping[str, jax.Array],
) -> Dict[str, float]:
    """Compute L2 norm and max-abs delta between initial and final parameter dicts."""
    sq_sum = 0.0
    max_abs = 0.0
    for key in sorted(initial.keys()):
        diff = np.asarray(final[key], dtype=np.float64) - np.asarray(
            initial[key], dtype=np.float64
        )
        sq_sum += float(np.sum(diff * diff))
        cur_max = float(np.max(np.abs(diff))) if diff.size else 0.0
        if cur_max > max_abs:
            max_abs = cur_max
    return {
        "weight_delta_l2": float(np.sqrt(sq_sum)),
        "weight_delta_max_abs": max_abs,
    }


def teacher_forced_action_acc(
    policy_params: Mapping[str, jax.Array],
    batch: j264.TrainingBatch,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> float:
    """Compute teacher-forced training action accuracy over valid steps."""
    n = int(batch.observations.shape[0])
    correct = 0
    total = 0
    with jax.default_matmul_precision("highest"):
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            obs_b = jnp.asarray(batch.observations[start:end], dtype=jnp.float32)
            act_b = np.asarray(batch.actions[start:end], dtype=np.int32)
            val_b = np.asarray(batch.valid[start:end], dtype=bool)
            _, logits = j265.scan_policy(policy_params, obs_b)
            preds = np.asarray(jnp.argmax(logits, axis=-1), dtype=np.int32)
            correct += int(np.sum((preds == act_b) & val_b))
            total += int(np.sum(val_b))
    return float(correct / total) if total else 0.0


def _arm_id(init_kind: str, arm: str, fit_seed: int) -> str:
    return f"{init_kind}_{arm}_s{fit_seed}"


def _untrained_id(init_kind: str, fit_seed: int) -> str:
    return f"untrained_{init_kind}_s{fit_seed}"


# --- Fit phase ---


def run_fit(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    inits: Sequence[str] = INITS,
    arms: Sequence[str] = ARMS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    batch: Optional[j264.TrainingBatch] = None,
) -> Dict[str, Any]:
    """Fit all requested (fit_seed x init x arm) combinations and freeze checkpoints.

    No held-out evaluation seeds are ever generated here.
    """
    data_dir = Path(data_dir)
    ckpt_dir = data_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_data = j264.training_batch() if batch is None else batch

    manifest: Dict[str, Any] = {
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "frozen": True,
        "train_seed": TRAIN_SEED,
        "num_train_examples": int(train_data.observations.shape[0]),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "fit_seeds": [int(s) for s in fit_seeds],
        "inits": list(inits),
        "arms": list(arms),
        "deployed_params": DEPLOYED_PARAMS,
        "aux_discarded_params": AUX_DISCARDED_PARAMS,
        "checkpoints": {},
        "fits": {},
    }

    # Keep original authored checkpoint separate
    authored_params = j261.build_params()
    authored_path = ckpt_dir / "authored.npz"
    save_params_npz(authored_path, authored_params)
    manifest["checkpoints"]["authored"] = {
        "path": str(authored_path.relative_to(data_dir)),
        "fingerprint": j259.param_fingerprint(authored_params),
        "kind": "authored_original",
    }

    for fit_seed in fit_seeds:
        fit_seed_int = int(fit_seed)
        # Untrained random controls for each fit seed
        for rand_init in ("glorot", "orthogonal"):
            if rand_init not in inits:
                continue
            uid = _untrained_id(rand_init, fit_seed_int)
            u_params = j265.init_policy_params(fit_seed_int, init_kind=rand_init)
            u_path = ckpt_dir / f"{uid}.npz"
            save_params_npz(u_path, u_params)
            manifest["checkpoints"][uid] = {
                "path": str(u_path.relative_to(data_dir)),
                "fingerprint": j259.param_fingerprint(u_params),
                "kind": f"untrained_{rand_init}",
                "fit_seed": fit_seed_int,
            }

        for init_kind in inits:
            init_params = j265.init_policy_params(fit_seed_int, init_kind=init_kind)
            init_fp = j259.param_fingerprint(init_params)

            for arm in arms:
                aid = _arm_id(init_kind, arm, fit_seed_int)
                result = j265.fit_control(
                    arm=arm,
                    init_kind=init_kind,
                    fit_seed=fit_seed_int,
                    batch=train_data,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                )
                final_params = result["policy_params"]
                final_fp = j259.param_fingerprint(final_params)
                ckpt_path = ckpt_dir / f"{aid}.npz"
                save_params_npz(ckpt_path, final_params)

                deltas = weight_delta_stats(init_params, final_params)
                tf_acc = teacher_forced_action_acc(
                    final_params, train_data, batch_size=batch_size
                )

                manifest["checkpoints"][aid] = {
                    "path": str(ckpt_path.relative_to(data_dir)),
                    "fingerprint": final_fp,
                    "kind": "fitted",
                    "init_kind": init_kind,
                    "arm": arm,
                    "fit_seed": fit_seed_int,
                }
                manifest["fits"][aid] = {
                    "init_kind": init_kind,
                    "arm": arm,
                    "fit_seed": fit_seed_int,
                    "initial_fingerprint": init_fp,
                    "final_fingerprint": final_fp,
                    "teacher_forced_action_acc": tf_acc,
                    "deployed_params": int(result["policy_total_params"]),
                    "aux_discarded_params": int(result["aux_total_params"]),
                    "history": result["history"],
                    **deltas,
                }

    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# --- Execution honoring present_first ---


def run_pair_honoring_presentation(
    pair: j257.MatchedPair,
    *,
    policy_kind: str,
    policy_id: str,
    params: Optional[Mapping[str, jax.Array]] = None,
    scripted_name: Optional[str] = None,
    reset_mode: str = "none",
    max_ops: int = j257.MAX_OPS,
    verify_replay: bool = True,
    reverse_presentation: bool = False,
) -> Tuple[j263.DetailedEpisodeRecord, j263.DetailedEpisodeRecord, Tuple[str, str]]:
    """Execute a MatchedPair in its actual presentation order with independent resets.

    Returns canonical ``(complete_rec, missing_rec, execution_order)``.
    When ``reverse_presentation=True``, executes the opposite order (for unit tests).
    """
    if pair.present_first == "complete":
        order: Tuple[str, str] = ("complete", "missing")
    elif pair.present_first == "missing":
        order = ("missing", "complete")
    else:
        raise ValueError(f"Unknown present_first: {pair.present_first!r}")

    if reverse_presentation:
        order = (order[1], order[0])

    executed: Dict[str, j263.DetailedEpisodeRecord] = {}
    for slot in order:
        world = pair.complete if slot == "complete" else pair.missing
        if policy_kind == "neural":
            assert params is not None
            rec = j263.run_neural_episode(
                world,
                params,
                pair_id=pair.pair_id,
                reset_mode=reset_mode,
                max_ops=max_ops,
            )
            if verify_replay:
                j263.replay_verify_actions(world, rec, max_ops=max_ops)
                j263.replay_verify_neural(
                    world, params, rec, reset_mode=reset_mode, max_ops=max_ops
                )
        elif policy_kind == "scripted":
            assert scripted_name is not None
            rec = j263.run_scripted_episode(
                world, scripted_name, pair_id=pair.pair_id, max_ops=max_ops
            )
            if verify_replay:
                j263.replay_verify_actions(world, rec, max_ops=max_ops)
        else:
            raise ValueError(f"Unknown policy_kind: {policy_kind!r}")
        executed[slot] = rec

    return executed["complete"], executed["missing"], order


def _write_trace_gz(path: Path, entries: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry) + "\n")


def _record_to_trace(
    rec: j263.DetailedEpisodeRecord,
    *,
    policy_id: str,
    reset_mode: str,
    presentation_order: Tuple[str, str],
) -> Dict[str, Any]:
    d = asdict(rec)
    d["policy_id"] = policy_id
    d["reset_mode"] = reset_mode
    d["presentation_order"] = list(presentation_order)
    return d


def _summarize_transfer_groups(
    group_records: List[
        Tuple[
            Tuple[j263.DetailedEpisodeRecord, j263.DetailedEpisodeRecord],
            Tuple[j263.DetailedEpisodeRecord, j263.DetailedEpisodeRecord],
        ]
    ],
) -> Dict[str, Any]:
    """Summarize J266 goal_twins groups using J263 quartet stats + both-complete rate."""
    summary = j263.summarize_stratum(group_records)
    both_complete_ok = sum(
        1 for (lc, _lm), (rc, _rm) in group_records if lc.correct and rc.correct
    )
    n_groups = len(group_records)
    summary["both_complete_correct_count"] = both_complete_ok
    summary["both_complete_correct_rate"] = (
        both_complete_ok / n_groups if n_groups else 0.0
    )
    return summary


def _evaluate_policy_on_block(
    *,
    policy_id: str,
    policy_kind: str,
    quartets_by_stratum: Mapping[str, List[Tuple[j257.MatchedPair, j257.MatchedPair]]],
    transfer_groups: List[j266.GoalTwinGroup],
    params: Optional[Mapping[str, jax.Array]] = None,
    scripted_name: Optional[str] = None,
    reset_mode: str = "none",
    verify_replay: bool = True,
    trace_path: Optional[Path] = None,
    strata_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate one policy on a block of J263 quartets + J266 goal twins."""
    strata_summary: Dict[str, Any] = {}
    traces: List[Dict[str, Any]] = []

    target_strata = (
        list(strata_filter)
        if strata_filter is not None
        else list(quartets_by_stratum.keys())
    )

    for stratum in target_strata:
        q_recs = []
        for base, mir in quartets_by_stratum[stratum]:
            bc, bm, b_ord = run_pair_honoring_presentation(
                base,
                policy_kind=policy_kind,
                policy_id=policy_id,
                params=params,
                scripted_name=scripted_name,
                reset_mode=reset_mode,
                verify_replay=verify_replay,
            )
            mc, mm, m_ord = run_pair_honoring_presentation(
                mir,
                policy_kind=policy_kind,
                policy_id=policy_id,
                params=params,
                scripted_name=scripted_name,
                reset_mode=reset_mode,
                verify_replay=verify_replay,
            )
            q_recs.append(((bc, bm), (mc, mm)))
            if trace_path is not None:
                for rec, p_ord in ((bc, b_ord), (bm, b_ord), (mc, m_ord), (mm, m_ord)):
                    traces.append(
                        _record_to_trace(
                            rec,
                            policy_id=policy_id,
                            reset_mode=reset_mode,
                            presentation_order=p_ord,
                        )
                    )
        strata_summary[stratum] = j263.summarize_stratum(q_recs)

    result: Dict[str, Any] = {"strata": strata_summary}

    if strata_filter is None:
        t_recs = []
        for left_pair, right_pair in transfer_groups:
            lc, lm, l_ord = run_pair_honoring_presentation(
                left_pair,
                policy_kind=policy_kind,
                policy_id=policy_id,
                params=params,
                scripted_name=scripted_name,
                reset_mode=reset_mode,
                verify_replay=verify_replay,
            )
            rc, rm, r_ord = run_pair_honoring_presentation(
                right_pair,
                policy_kind=policy_kind,
                policy_id=policy_id,
                params=params,
                scripted_name=scripted_name,
                reset_mode=reset_mode,
                verify_replay=verify_replay,
            )
            t_recs.append(((lc, lm), (rc, rm)))
            if trace_path is not None:
                for rec, p_ord in ((lc, l_ord), (lm, l_ord), (rc, r_ord), (rm, r_ord)):
                    traces.append(
                        _record_to_trace(
                            rec,
                            policy_id=policy_id,
                            reset_mode=reset_mode,
                            presentation_order=p_ord,
                        )
                    )
        transfer_summary = _summarize_transfer_groups(t_recs)
        result["transfer"] = transfer_summary

        group_pair_accs = [
            strata_summary[s]["pair_acc"] for s in target_strata
        ] + [transfer_summary["pair_acc"]]
        result["overall_paired_acc"] = (
            float(np.mean(group_pair_accs)) if group_pair_accs else 0.0
        )

    if trace_path is not None:
        _write_trace_gz(trace_path, traces)

    return result


# --- Gate & control evaluation ---


def _check_block_controls(block_results: Mapping[str, Any]) -> Dict[str, Any]:
    """Check scripted == 100% and fixed sides == 50% pair / 0% quartet each group."""
    def _groups(pol: str) -> List[Dict[str, Any]]:
        r = block_results[pol]
        return list(r["strata"].values()) + [r["transfer"]]

    scripted_ok = all(
        g["pair_acc"] == 1.0 and g["quartet_acc"] == 1.0 for g in _groups("scripted")
    )
    fixed_left_ok = all(
        g["pair_acc"] == 0.5 and g["quartet_acc"] == 0.0 for g in _groups("fixed_left")
    )
    fixed_right_ok = all(
        g["pair_acc"] == 0.5 and g["quartet_acc"] == 0.0 for g in _groups("fixed_right")
    )
    return {
        "scripted_ok": scripted_ok,
        "fixed_left_ok": fixed_left_ok,
        "fixed_right_ok": fixed_right_ok,
        "all_ok": scripted_ok and fixed_left_ok and fixed_right_ok,
    }


def _evaluate_arm_gates(
    arm_result: Mapping[str, Any],
    reset_result: Mapping[str, Any],
    fixed_left_result: Mapping[str, Any],
    fixed_right_result: Mapping[str, Any],
) -> Dict[str, Any]:
    """Evaluate J267 Gate B criteria for one fitted arm on one block."""
    strata_ok = all(
        s["pair_acc"] >= 0.90 and s["quartet_acc"] >= 0.90
        for s in arm_result["strata"].values()
    )
    transfer = arm_result["transfer"]
    transfer_ok = transfer["pair_acc"] >= 0.90 and transfer["quartet_acc"] >= 0.90
    both_complete_ok = transfer["both_complete_correct_rate"] >= 0.90

    better_fixed_return = max(
        fixed_left_result["strata"]["return_challenge"]["pair_acc"],
        fixed_right_result["strata"]["return_challenge"]["pair_acc"],
    )
    better_fixed_transfer = max(
        fixed_left_result["transfer"]["pair_acc"],
        fixed_right_result["transfer"]["pair_acc"],
    )
    return_adv = (
        arm_result["strata"]["return_challenge"]["pair_acc"] - better_fixed_return
    )
    transfer_adv = transfer["pair_acc"] - better_fixed_transfer
    advantage_ok = return_adv >= 0.20 and transfer_adv >= 0.20

    normal_return = arm_result["strata"]["return_challenge"]["pair_acc"]
    reset_return = reset_result["strata"]["return_challenge"]["pair_acc"]
    state_drop = normal_return - reset_return
    state_ok = state_drop >= 0.20

    return {
        "strata_ok": strata_ok,
        "transfer_ok": transfer_ok,
        "both_complete_ok": both_complete_ok,
        "return_adv_vs_fixed": return_adv,
        "transfer_adv_vs_fixed": transfer_adv,
        "advantage_ok": advantage_ok,
        "state_drop_return_challenge": state_drop,
        "state_ok": state_ok,
        "all_gates_pass": (
            strata_ok and transfer_ok and both_complete_ok and advantage_ok and state_ok
        ),
    }


def _render_markdown(report: Mapping[str, Any]) -> str:
    lines: List[str] = [
        "# J267 Learned Choice Results",
        "",
        f"- Train seed: `{report['train_seed']}`",
        f"- Fit seeds: `{report['fit_seeds']}`",
        f"- Deployed params: `{report['deployed_params']}` (aux discarded: `{report['aux_discarded_params']}`)",
        "",
    ]
    if not report["controls_valid"]:
        lines.append("INCONCLUSIVE. Reference controls failed.")
    for seed_str, block in report["blocks"].items():
        lines.append(f"## Block fit_seed={seed_str} (quartets={block['quartet_seed']}, transfer={block['transfer_seed']})")
        lines.append("")
        lines.append(f"- Controls OK: `{block['controls']['all_ok']}`")
        lines.append("")
        lines.append("| Policy | Overall Paired | Return Pair/Q | Transfer Pair/Q | Both-Complete | State Drop | Pass |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
        for pol_id, pol in block["policies"].items():
            ov = pol["overall_paired_acc"]
            rc = pol["strata"]["return_challenge"]
            tr = pol["transfer"]
            gate = block["gates"].get(pol_id)
            drop_s = f"{gate['state_drop_return_challenge']:.3f}" if gate else "-"
            pass_s = "YES" if (gate and gate["all_gates_pass"]) else ("NO" if gate else "-")
            lines.append(
                f"| {pol_id} | {ov:.3f} | {rc['pair_acc']:.3f}/{rc['quartet_acc']:.3f} | "
                f"{tr['pair_acc']:.3f}/{tr['quartet_acc']:.3f} | {tr['both_complete_correct_rate']:.3f} | "
                f"{drop_s} | {pass_s} |"
            )
        lines.append("")
    lines.append("## Auxiliary Retention")
    lines.append("")
    for init_kind, ret in report["aux_retention"].items():
        lines.append(
            f"- `{init_kind}`: retain_joint=`{ret['retain_joint']}` "
            f"(authored_separate=`{init_kind == 'authored'}`)"
        )
    lines.append("")
    return "\n".join(lines)


# --- Score phase ---


def _validate_freeze(manifest, base_pairs, twin_groups):
    """Reject partial runs before any evaluation world can be constructed."""
    seeds, inits, arms = (manifest[k] for k in ("fit_seeds", "inits", "arms"))
    if set(seeds).intersection(FIT_SEEDS):
        expected = dict(fit_seeds=list(FIT_SEEDS), inits=list(INITS), arms=list(ARMS),
                        train_seed=TRAIN_SEED, num_train_examples=j264.NUM_EPISODES,
                        epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE, lr=DEFAULT_LR)
        if any(manifest.get(k) != v for k, v in expected.items()) or (
            base_pairs, twin_groups
        ) != (BASE_PAIRS_PER_STRATUM, GOAL_TWIN_GROUPS):
            raise ValueError("Incomplete or non-protocol pilot")
    fits = {_arm_id(i, a, s) for s in seeds for i in inits for a in arms}
    initial = {_untrained_id(i, s) for i in inits if i != "authored" for s in seeds}
    checkpoints = manifest["checkpoints"]
    if set(checkpoints) != fits | initial | {"authored"} or set(manifest["fits"]) != fits:
        raise ValueError("Incomplete checkpoint set")
    for name in fits:
        fit = manifest["fits"][name]
        kind, seed = fit["init_kind"], fit["fit_seed"]
        start = "authored" if kind == "authored" else _untrained_id(kind, seed)
        if (name != _arm_id(kind, fit["arm"], seed)
                or fit["initial_fingerprint"] != checkpoints[start]["fingerprint"]
                or fit["final_fingerprint"] != checkpoints[name]["fingerprint"]
                or len(fit["history"]) != manifest["epochs"]):
            raise ValueError(f"Inconsistent fit {name}")


def run_score(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    base_pairs_per_stratum: int = BASE_PAIRS_PER_STRATUM,
    goal_twin_groups: int = GOAL_TWIN_GROUPS,
    verify_replay: bool = True,
) -> Dict[str, Any]:
    """Load frozen checkpoints, verify fingerprints, and score all blocks on CPU."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("frozen"):
        raise ValueError("Manifest is not marked frozen; refusing to generate held-out data.")

    _validate_freeze(manifest, base_pairs_per_stratum, goal_twin_groups)
    # Load and verify EVERY required checkpoint BEFORE generating held-out data.
    loaded_params: Dict[str, Dict[str, jax.Array]] = {}
    for ckpt_id, meta in manifest["checkpoints"].items():
        ckpt_path = data_dir / meta["path"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_id}: {ckpt_path}")
        params = load_params_npz(ckpt_path)
        fp = j259.param_fingerprint(params)
        if fp != meta["fingerprint"]:
            raise ValueError(
                f"Fingerprint mismatch for {ckpt_id}: {fp} != {meta['fingerprint']}"
            )
        loaded_params[ckpt_id] = params

    fit_seeds = [int(s) for s in manifest["fit_seeds"]]
    inits = list(manifest["inits"])
    arms = list(manifest["arms"])

    blocks: Dict[str, Any] = {}
    for fit_seed in fit_seeds:
        quartet_seed = fit_seed + 200
        transfer_seed = fit_seed + 300
        quartets_by_stratum = j263.generate_pilot_quartets(
            quartet_seed, base_pairs_per_stratum=base_pairs_per_stratum
        )
        transfer_groups = j266.goal_twins(transfer_seed, n=goal_twin_groups)

        traces_dir = data_dir / "traces" / f"s{fit_seed}"
        pol_results: Dict[str, Any] = {}
        reset_results: Dict[str, Any] = {}
        gates: Dict[str, Any] = {}

        # Scripted references
        for s_name in ("scripted", "fixed_left", "fixed_right"):
            pol_results[s_name] = _evaluate_policy_on_block(
                policy_id=s_name,
                policy_kind="scripted",
                scripted_name=s_name,
                quartets_by_stratum=quartets_by_stratum,
                transfer_groups=transfer_groups,
                verify_replay=verify_replay,
                trace_path=traces_dir / f"{s_name}.jsonl.gz",
            )

        # Original authored (unfitted)
        pol_results["authored"] = _evaluate_policy_on_block(
            policy_id="authored",
            policy_kind="neural",
            params=loaded_params["authored"],
            quartets_by_stratum=quartets_by_stratum,
            transfer_groups=transfer_groups,
            verify_replay=verify_replay,
            trace_path=traces_dir / "authored.jsonl.gz",
        )

        # Untrained random controls for this fit seed
        for rand_init in ("glorot", "orthogonal"):
            if rand_init not in inits:
                continue
            uid = _untrained_id(rand_init, fit_seed)
            pol_results[uid] = _evaluate_policy_on_block(
                policy_id=uid,
                policy_kind="neural",
                params=loaded_params[uid],
                quartets_by_stratum=quartets_by_stratum,
                transfer_groups=transfer_groups,
                verify_replay=verify_replay,
                trace_path=traces_dir / f"{uid}.jsonl.gz",
            )

        # Fitted arms + state reset ablation on return_challenge
        for init_kind in inits:
            for arm in arms:
                aid = _arm_id(init_kind, arm, fit_seed)
                pol_results[aid] = _evaluate_policy_on_block(
                    policy_id=aid,
                    policy_kind="neural",
                    params=loaded_params[aid],
                    quartets_by_stratum=quartets_by_stratum,
                    transfer_groups=transfer_groups,
                    reset_mode="none",
                    verify_replay=verify_replay,
                    trace_path=traces_dir / f"{aid}.jsonl.gz",
                )
                reset_results[aid] = _evaluate_policy_on_block(
                    policy_id=f"{aid}_reset_after_return",
                    policy_kind="neural",
                    params=loaded_params[aid],
                    quartets_by_stratum=quartets_by_stratum,
                    transfer_groups=transfer_groups,
                    reset_mode="after_return",
                    verify_replay=verify_replay,
                    trace_path=traces_dir / f"{aid}_reset_after_return.jsonl.gz",
                    strata_filter=("return_challenge",),
                )
                gates[aid] = _evaluate_arm_gates(
                    pol_results[aid],
                    reset_results[aid],
                    pol_results["fixed_left"],
                    pol_results["fixed_right"],
                )

        controls = _check_block_controls(pol_results)
        if not controls["all_ok"]:
            for gate in gates.values():
                gate["all_gates_pass"] = False
        blocks[str(fit_seed)] = {
            "fit_seed": fit_seed,
            "quartet_seed": quartet_seed,
            "transfer_seed": transfer_seed,
            "controls": controls,
            "policies": pol_results,
            "reset_after_return": reset_results,
            "gates": gates,
        }

    # Auxiliary retention: joint beats detached by >= 5 pp in BOTH overall paired acc
    # and transfer both-complete rate in every block, and passes all gates.
    aux_retention: Dict[str, Any] = {}
    for init_kind in inits:
        per_block: Dict[str, Any] = {}
        retain_all = True
        for fit_seed in fit_seeds:
            b = blocks[str(fit_seed)]
            j_id = _arm_id(init_kind, "joint", fit_seed)
            d_id = _arm_id(init_kind, "detached", fit_seed)
            if j_id not in b["policies"] or d_id not in b["policies"]:
                retain_all = False
                continue
            ov_diff = (
                b["policies"][j_id]["overall_paired_acc"]
                - b["policies"][d_id]["overall_paired_acc"]
            )
            bc_diff = (
                b["policies"][j_id]["transfer"]["both_complete_correct_rate"]
                - b["policies"][d_id]["transfer"]["both_complete_correct_rate"]
            )
            j_pass = b["gates"][j_id]["all_gates_pass"]
            ok = j_pass and ov_diff >= 0.05 and bc_diff >= 0.05
            if not ok:
                retain_all = False
            per_block[str(fit_seed)] = {
                "joint_all_gates_pass": j_pass,
                "overall_paired_diff": ov_diff,
                "both_complete_diff": bc_diff,
                "block_ok": ok,
            }
        aux_retention[init_kind] = {
            "retain_joint": retain_all,
            "per_block": per_block,
        }

    report: Dict[str, Any] = {
        "train_seed": manifest["train_seed"],
        "fit_seeds": fit_seeds,
        "inits": inits,
        "arms": arms,
        "deployed_params": manifest["deployed_params"],
        "aux_discarded_params": manifest["aux_discarded_params"],
        "fits": manifest["fits"],
        "protocol": {k: v for k, v in manifest.items() if k not in ("checkpoints", "fits")},
        "fingerprints": {k: v["fingerprint"] for k, v in manifest["checkpoints"].items()},
        "controls_valid": all(b["controls"]["all_ok"] for b in blocks.values()),
        "blocks": blocks,
        "aux_retention": aux_retention,
    }

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown(report), encoding="utf-8")

    return report


# --- CLI ---


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="J267 learned choice fit & score CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Fit and freeze checkpoints (no held-out data)")
    p_fit.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_fit.add_argument("--fit-seeds", type=int, nargs="+", default=list(FIT_SEEDS))
    p_fit.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p_fit.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p_fit.add_argument("--lr", type=float, default=DEFAULT_LR)

    p_score = sub.add_parser("score", help="Score frozen checkpoints on held-out blocks")
    p_score.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_score.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p_score.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    p_score.add_argument(
        "--base-pairs-per-stratum", type=int, default=BASE_PAIRS_PER_STRATUM
    )
    p_score.add_argument("--goal-twin-groups", type=int, default=GOAL_TWIN_GROUPS)
    p_score.add_argument("--no-verify-replay", action="store_true")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "fit":
        run_fit(
            data_dir=args.data_dir,
            fit_seeds=args.fit_seeds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        return 0
    if args.command == "score":
        run_score(
            data_dir=args.data_dir,
            out_json=args.out_json,
            out_md=args.out_md,
            base_pairs_per_stratum=args.base_pairs_per_stratum,
            goal_twin_groups=args.goal_twin_groups,
            verify_replay=not args.no_verify_replay,
        )
        return 0
    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
