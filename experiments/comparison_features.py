"""J273-comparison-features: Can a learned controller use a constructed comparison?

Compares three matched arms per seed (1801, 1802, 1803) on J264 seed 1201 demos
using the J272 ``jepa_play.recurrent.step`` interface:
    - ``ordinary``: unmodified Glorot initialization (15,694 trainable params).
    - ``aligned``: identical Glorot except first 64 rows of ``w1`` and ``b1`` set
      to signed coordinate differences +/-(current[i] - goal[i]) for i=0..31
      (biases 0) and frozen (64*111 = 7,104 fixed params, 8,590 trainable).
    - ``scrambled``: same construction comparing current[i] - goal[(i+1)%32],
      frozen (7,104 fixed, 8,590 trainable).

Training uses masked imitation cross-entropy only (no auxiliary loss, no reward)
with the J265 ``epoch_shuffles`` schedule, Adam lr=0.003, FP32 highest precision,
16 epochs x 24 batches x 64.

Note on evaluator reuse: J263/J267 evaluation helpers internally execute the
frozen J259 step function, which is permitted here because J272 numerical parity
between ``jepa_play.recurrent.step`` and the archived J259 reference is verified.

Separate CLI commands:
    # Fit (leased GPU):
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        orch-res run gpu -- taskset -c 0-3 .venv/bin/python -m experiments.comparison_features fit

    # Score (CPU from frozen checkpoints):
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        .venv/bin/python -m experiments.comparison_features score \\
        --data-dir .data/j273/first \\
        --out-json notes/results/comparison-features.json \\
        --out-md notes/results/comparison-features.md
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import blind_control as j263
from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import control_traces as j264
from experiments import first_divergence as j271
from experiments import fit_control as j265
from experiments import goal_twins as j266
from experiments import learned_choice as j267
from experiments import written_controller as j261
from jepa_play import recurrent as j272

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / ".data" / "j273" / "first"
DEFAULT_OUT_JSON = ROOT / "notes" / "results" / "comparison-features.json"
DEFAULT_OUT_MD = ROOT / "notes" / "results" / "comparison-features.md"

TRAIN_SEED: int = j264.TRAIN_SEED  # 1201
FIT_SEEDS: Tuple[int, ...] = (1801, 1802, 1803)
ARMS: Tuple[str, ...] = ("ordinary", "aligned", "scrambled")
VEC_DIM: int = 32
FIXED_ROWS: int = 2 * VEC_DIM  # 64
FIXED_PARAMS_CONSTRUCTED: int = FIXED_ROWS * (j272.INPUT_DIM + 1)  # 64 * 111 = 7104
DEPLOYED_PARAMS: int = j272.TOTAL_PARAMS  # 15694

DEFAULT_EPOCHS: int = j265.DEFAULT_EPOCHS  # 16
DEFAULT_BATCH_SIZE: int = j265.DEFAULT_BATCH_SIZE  # 64
DEFAULT_LR: float = j265.DEFAULT_LR  # 0.003
BASE_PAIRS_PER_STRATUM: int = 32
GOAL_TWIN_GROUPS: int = 32

GATE_PAIR_RATE: float = 0.90
GATE_QUARTET_RATE: float = 0.90
GATE_BOTH_COMPLETE_RATE: float = 0.90
GATE_VS_FIXED_PP: float = 0.20
GATE_RESET_DROP_PP: float = 0.20
ADOPT_MARGIN_PP: float = 0.20


def _arm_id(arm: str, fit_seed: int) -> str:
    return f"{arm}_s{int(fit_seed)}"


def build_comparison_rows(*, scrambled: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Build the first 64 rows of ``w1`` and ``b1`` for signed differences.

    Aligned:   row i = +(c[i] - g[i]),           row 32+i = -(c[i] - g[i]).
    Scrambled: row i = +(c[i] - g[(i+1)%32]),    row 32+i = -(c[i] - g[(i+1)%32]).
    All other entries and biases are exactly zero.
    """
    w1_rows = np.zeros((FIXED_ROWS, j272.INPUT_DIM), dtype=np.float32)
    b1_rows = np.zeros((FIXED_ROWS,), dtype=np.float32)
    for i in range(VEC_DIM):
        g_idx = (i + 1) % VEC_DIM if scrambled else i
        w1_rows[i, i] = 1.0
        w1_rows[i, VEC_DIM + g_idx] = -1.0
        w1_rows[VEC_DIM + i, i] = -1.0
        w1_rows[VEC_DIM + i, VEC_DIM + g_idx] = 1.0
    return w1_rows, b1_rows


def init_arm_params(seed: int, arm: str) -> Dict[str, jax.Array]:
    """Initialize J272 FP32 parameters for ``ordinary``, ``aligned``, or ``scrambled``.

    All three arms share identical ``h0`` and all remaining weights for a given seed.
    """
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm: {arm!r}; expected one of {ARMS}")
    params = j272.init_params(int(seed), kind="glorot")
    if arm == "ordinary":
        return params
    w1_rows, b1_rows = build_comparison_rows(scrambled=(arm == "scrambled"))
    params["w1"] = params["w1"].at[:FIXED_ROWS, :].set(jnp.asarray(w1_rows, dtype=jnp.float32))
    params["b1"] = params["b1"].at[:FIXED_ROWS].set(jnp.asarray(b1_rows, dtype=jnp.float32))
    j272.validate_params(params)
    return params


def arm_param_counts(arm: str) -> Dict[str, int]:
    """Return deployed, fixed, and trainable parameter counts for an arm."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm: {arm!r}; expected one of {ARMS}")
    fixed = 0 if arm == "ordinary" else FIXED_PARAMS_CONSTRUCTED
    return {
        "deployed_params": DEPLOYED_PARAMS,
        "fixed_params": fixed,
        "trainable_params": DEPLOYED_PARAMS - fixed,
    }


def mask_grads_for_arm(
    grads: Mapping[str, jax.Array],
    arm: str,
) -> Dict[str, jax.Array]:
    """Zero gradients for frozen comparison rows (``w1[:64]``, ``b1[:64]``) in constructed arms."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm: {arm!r}; expected one of {ARMS}")
    out = dict(grads)
    if arm in ("aligned", "scrambled"):
        out["w1"] = out["w1"].at[:FIXED_ROWS, :].set(0.0)
        out["b1"] = out["b1"].at[:FIXED_ROWS].set(0.0)
    return out


def verify_frozen_rows_byte_equal(
    initial_params: Mapping[str, jax.Array],
    final_params: Mapping[str, jax.Array],
    arm: str,
) -> bool:
    """Verify byte equality of the first 64 rows of ``w1`` and ``b1`` for constructed arms."""
    if arm == "ordinary":
        return True
    w_init = np.ascontiguousarray(np.asarray(initial_params["w1"][:FIXED_ROWS, :], dtype=np.float32))
    w_final = np.ascontiguousarray(np.asarray(final_params["w1"][:FIXED_ROWS, :], dtype=np.float32))
    b_init = np.ascontiguousarray(np.asarray(initial_params["b1"][:FIXED_ROWS], dtype=np.float32))
    b_final = np.ascontiguousarray(np.asarray(final_params["b1"][:FIXED_ROWS], dtype=np.float32))
    return (w_init.tobytes() == w_final.tobytes()) and (b_init.tobytes() == b_final.tobytes())


def scan_policy_j272(
    policy_params: Mapping[str, jax.Array],
    observations: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Recurrently scan J272 ``jepa_play.recurrent.step`` from ``h0`` over observations [B, T, 78]."""
    batch_size = observations.shape[0]
    h0 = jnp.broadcast_to(policy_params["h0"], (batch_size, j272.STATE_DIM))
    obs_time_major = jnp.swapaxes(observations, 0, 1)

    def _scan_fn(state: jax.Array, obs_t: jax.Array):
        out = j272.step(policy_params, obs_t, state)
        return out.state, (out.state, out.logits)

    _, (states_tm, logits_tm) = jax.lax.scan(_scan_fn, h0, obs_time_major)
    return jnp.swapaxes(states_tm, 0, 1), jnp.swapaxes(logits_tm, 0, 1)


def compute_imitation_ce_loss(
    policy_params: Mapping[str, jax.Array],
    observations: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Compute masked imitation cross-entropy loss only (no auxiliary loss, no reward)."""
    with jax.default_matmul_precision("highest"):
        _, logits = scan_policy_j272(policy_params, observations)
        valid_f = valid.astype(jnp.float32)
        ce_per_step = optax.softmax_cross_entropy_with_integer_labels(logits, actions)
        ce_loss = jnp.sum(ce_per_step * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)
    return ce_loss, logits


def fit_single_arm(
    *,
    arm: str,
    fit_seed: int,
    batch: j264.TrainingBatch,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> Dict[str, Any]:
    """Fit one arm with masked imitation CE only and frozen comparison rows if constructed."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm: {arm!r}; expected one of {ARMS}")
    num_examples = int(batch.observations.shape[0])
    if num_examples % batch_size != 0:
        raise ValueError(
            f"num_examples={num_examples} is not divisible by batch_size={batch_size}"
        )
    batches_per_epoch = num_examples // batch_size

    init_params = init_arm_params(fit_seed, arm)
    params = dict(init_params)
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(params)

    def _loss_fn(p, obs_b, act_b, val_b):
        loss, _ = compute_imitation_ce_loss(p, obs_b, act_b, val_b)
        return loss

    @jax.jit
    def _train_step(p, state, obs_b, act_b, val_b):
        loss, grads = jax.value_and_grad(_loss_fn)(p, obs_b, act_b, val_b)
        grads = mask_grads_for_arm(grads, arm)
        updates, new_state = optimizer.update(grads, state, p)
        new_params = optax.apply_updates(p, updates)
        return new_params, new_state, loss

    perms = j265.epoch_shuffles(fit_seed, epochs, num_examples)
    history: List[Dict[str, float]] = []

    for epoch_idx, perm in enumerate(perms):
        ep_loss = 0.0
        for b in range(batches_per_epoch):
            sl = perm[b * batch_size : (b + 1) * batch_size]
            params, opt_state, l_val = _train_step(
                params,
                opt_state,
                jnp.asarray(batch.observations[sl], dtype=jnp.float32),
                jnp.asarray(batch.actions[sl], dtype=jnp.int32),
                jnp.asarray(batch.valid[sl], dtype=bool),
            )
            ep_loss += float(l_val)
        history.append({"epoch": float(epoch_idx), "ce_loss": ep_loss / batches_per_epoch})

    if not verify_frozen_rows_byte_equal(init_params, params, arm):
        raise RuntimeError(f"Frozen comparison rows changed during fit for {arm} seed {fit_seed}")

    return {
        "initial_params": init_params,
        "final_params": params,
        "history": history,
        "arm": arm,
        "fit_seed": int(fit_seed),
        "frozen_rows_byte_equal": True,
        **arm_param_counts(arm),
    }


def run_fit(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    arms: Sequence[str] = ARMS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    batch: Optional[j264.TrainingBatch] = None,
) -> Dict[str, Any]:
    """Fit all requested (fit_seed x arm) runs and freeze checkpoints BEFORE evaluation."""
    data_dir = Path(data_dir)
    ckpt_dir = data_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_data = j264.training_batch() if batch is None else batch

    manifest: Dict[str, Any] = {
        "experiment": "J273-comparison-features",
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "frozen": True,
        "train_seed": TRAIN_SEED,
        "num_train_examples": int(train_data.observations.shape[0]),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "fit_seeds": [int(s) for s in fit_seeds],
        "arms": list(arms),
        "base_pairs_per_stratum": BASE_PAIRS_PER_STRATUM,
        "goal_twin_groups": GOAL_TWIN_GROUPS,
        "deployed_params": DEPLOYED_PARAMS,
        "fixed_params_constructed": FIXED_PARAMS_CONSTRUCTED,
        "checkpoints": {},
        "fits": {},
    }

    authored_params = j261.build_params()
    authored_path = ckpt_dir / "authored.npz"
    j267.save_params_npz(authored_path, authored_params)
    manifest["checkpoints"]["authored"] = {
        "path": str(authored_path.relative_to(data_dir)),
        "fingerprint": j272.param_fingerprint(authored_params),
        "kind": "authored_original",
    }

    for fit_seed in fit_seeds:
        seed_int = int(fit_seed)
        for arm in arms:
            aid = _arm_id(arm, seed_int)
            res = fit_single_arm(
                arm=arm,
                fit_seed=seed_int,
                batch=train_data,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
            )
            init_fp = j272.param_fingerprint(res["initial_params"])
            final_fp = j272.param_fingerprint(res["final_params"])
            ckpt_path = ckpt_dir / f"{aid}.npz"
            j267.save_params_npz(ckpt_path, res["final_params"])
            deltas = j267.weight_delta_stats(res["initial_params"], res["final_params"])

            manifest["checkpoints"][aid] = {
                "path": str(ckpt_path.relative_to(data_dir)),
                "fingerprint": final_fp,
                "kind": "fitted",
                "arm": arm,
                "fit_seed": seed_int,
            }
            manifest["fits"][aid] = {
                "arm": arm,
                "fit_seed": seed_int,
                "initial_fingerprint": init_fp,
                "final_fingerprint": final_fp,
                "deployed_params": res["deployed_params"],
                "fixed_params": res["fixed_params"],
                "trainable_params": res["trainable_params"],
                "frozen_rows_byte_equal": res["frozen_rows_byte_equal"],
                "history": res["history"],
                **deltas,
            }

    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_verified_checkpoints(
    data_dir: Path,
    *,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    arms: Sequence[str] = ARMS,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, jax.Array]]]:
    """Load manifest and verify SHA-256 fingerprints for all required checkpoints."""
    manifest_path = Path(data_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {data_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("frozen"):
        raise ValueError("Manifest is not marked frozen")
    ckpts_meta = manifest.get("checkpoints", {})

    required_ids = ["authored"] + [
        _arm_id(arm, seed) for seed in fit_seeds for arm in arms
    ]
    loaded: Dict[str, Dict[str, jax.Array]] = {}
    for cid in required_ids:
        if cid not in ckpts_meta:
            raise KeyError(f"Missing checkpoint entry in manifest: {cid}")
        meta = ckpts_meta[cid]
        ckpt_path = Path(data_dir) / meta["path"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")
        params = j267.load_params_npz(ckpt_path)
        fp = j272.param_fingerprint(params)
        if fp != meta["fingerprint"]:
            raise ValueError(
                f"Fingerprint mismatch for {cid}: expected {meta['fingerprint']}, got {fp}"
            )
        loaded[cid] = params

    return manifest, loaded


# --- Gating and decision logic ---


def evaluate_policy_gates(
    *,
    train_strata: Mapping[str, Mapping[str, Any]],
    fresh_strata: Mapping[str, Mapping[str, Any]],
    fresh_transfer: Mapping[str, Any],
    fresh_return_reset_pair_rate: float,
    fixed_0_fresh_return_pair_rate: float,
    fixed_1_fresh_return_pair_rate: float,
    fixed_0_transfer_pair_rate: float,
    fixed_1_transfer_pair_rate: float,
) -> Dict[str, Any]:
    """Evaluate all per-seed functional gates for one policy."""
    train_ok = all(
        float(train_strata[s]["pair_rate"]) >= GATE_PAIR_RATE
        and float(train_strata[s]["quartet_rate"]) >= GATE_QUARTET_RATE
        for s in j257.STRATA
    )
    fresh_ok = all(
        float(fresh_strata[s]["pair_acc"]) >= GATE_PAIR_RATE
        and float(fresh_strata[s]["quartet_acc"]) >= GATE_QUARTET_RATE
        for s in j257.STRATA
    )
    transfer_ok = (
        float(fresh_transfer["pair_acc"]) >= GATE_PAIR_RATE
        and float(fresh_transfer["quartet_acc"]) >= GATE_QUARTET_RATE
        and float(fresh_transfer["both_complete_correct_rate"]) >= GATE_BOTH_COMPLETE_RATE
    )

    better_fixed_return = max(fixed_0_fresh_return_pair_rate, fixed_1_fresh_return_pair_rate)
    better_fixed_transfer = max(fixed_0_transfer_pair_rate, fixed_1_transfer_pair_rate)
    vs_fixed_return_ok = (
        float(fresh_strata["return_challenge"]["pair_acc"]) - better_fixed_return
    ) >= GATE_VS_FIXED_PP
    vs_fixed_transfer_ok = (
        float(fresh_transfer["pair_acc"]) - better_fixed_transfer
    ) >= GATE_VS_FIXED_PP
    reset_drop = float(fresh_strata["return_challenge"]["pair_acc"]) - float(fresh_return_reset_pair_rate)
    reset_drop_ok = reset_drop >= GATE_RESET_DROP_PP

    passed = all(
        (train_ok, fresh_ok, transfer_ok, vs_fixed_return_ok, vs_fixed_transfer_ok, reset_drop_ok)
    )
    return {
        "train_ok": train_ok,
        "fresh_ok": fresh_ok,
        "transfer_ok": transfer_ok,
        "vs_fixed_return_ok": vs_fixed_return_ok,
        "vs_fixed_transfer_ok": vs_fixed_transfer_ok,
        "reset_drop_return": reset_drop,
        "reset_drop_ok": reset_drop_ok,
        "passed": passed,
    }


def derive_decision(
    seed_blocks: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Apply the J273 adoption decision rule across all evaluated seed blocks."""
    if not seed_blocks:
        return {"decision": "inconclusive", "reason": "no_seed_blocks"}

    ordinary_all_pass = all(bool(b["arms"]["ordinary"]["gates"]["passed"]) for b in seed_blocks)
    aligned_all_pass = all(bool(b["arms"]["aligned"]["gates"]["passed"]) for b in seed_blocks)

    aligned_beats_both = True
    for b in seed_blocks:
        al_t = b["arms"]["aligned"]["fresh"]["transfer"]
        for other in ("ordinary", "scrambled"):
            ot_t = b["arms"][other]["fresh"]["transfer"]
            if (float(al_t["both_complete_correct_rate"]) - float(ot_t["both_complete_correct_rate"])) < ADOPT_MARGIN_PP:
                aligned_beats_both = False
            direct = b["arms"]["aligned"]["fresh"]["strata"]["direct"]["pair_acc"]
            other_direct = b["arms"][other]["fresh"]["strata"]["direct"]["pair_acc"]
            if direct - other_direct < ADOPT_MARGIN_PP:
                aligned_beats_both = False

    if ordinary_all_pass:
        return {"decision": "prefer_ordinary", "reason": "ordinary_passes_all_gates"}
    if aligned_all_pass and aligned_beats_both:
        return {
            "decision": "adopt_aligned_scaffolding",
            "reason": "aligned_passes_and_improves_20pp_over_both",
        }

    aligned_fit_ok = all(bool(b["arms"]["aligned"]["gates"]["train_ok"]) for b in seed_blocks)
    if not aligned_fit_ok:
        return {
            "decision": "do_not_adopt",
            "reason": "aligned_failed_to_fit_training",
        }
    return {
        "decision": "do_not_adopt",
        "reason": "aligned_transfer_or_margin_loss",
    }


# --- Scoring ---


def _eval_fresh_block(
    *,
    policy_id: str,
    policy_kind: str,
    quartets_by_stratum: Mapping[str, List[Tuple[j257.MatchedPair, j257.MatchedPair]]],
    transfer_groups: List[j266.GoalTwinGroup],
    params: Optional[Mapping[str, jax.Array]] = None,
    scripted_name: Optional[str] = None,
    trace_path: Optional[Path] = None,
) -> Dict[str, Any]:
    res = j267._evaluate_policy_on_block(
        policy_id=policy_id,
        policy_kind=policy_kind,
        quartets_by_stratum=quartets_by_stratum,
        transfer_groups=transfer_groups,
        params=params,
        scripted_name=scripted_name,
        reset_mode="none",
        verify_replay=True,
        trace_path=trace_path,
    )
    return res


def _format_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# J273 Comparison Features",
        "",
        f"- Status: `{report['status']}`",
        f"- Decision: `{report['decision']['decision']}` (`{report['decision']['reason']}`)",
        f"- Train seed: `{report['config']['train_seed']}` | Fit seeds: `{report['config']['fit_seeds']}`",
        f"- Evaluator step note: {report['config']['evaluator_step_note']}",
        "",
        "| Seed | Arm | Train OK | Fresh OK | Transfer OK | Both-Complete | Transfer Pair | Reset Drop | Gate |",
        "| ---: | --- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |",
    ]
    for block in report["blocks"]:
        seed = block["fit_seed"]
        for arm in ARMS:
            a = block["arms"][arm]
            g = a["gates"]
            tr = a["fresh"]["transfer"]
            lines.append(
                f"| {seed} | `{arm}` | {g['train_ok']} | {g['fresh_ok']} | {g['transfer_ok']} | "
                f"{tr['both_complete_correct_rate']:.3f} | {tr['pair_acc']:.3f} | "
                f"{g['reset_drop_return']:.3f} | {g['passed']} |"
            )
    return "\n".join(lines) + "\n"


def _training_replay(aid, params, pairs, scripts, path):
    """Execute in assigned order, then compare in J264 canonical order."""
    strata = {}
    script_iter = iter(scripts)
    missed = premature = 0
    with gzip.open(path, "wt", encoding="utf-8") as log:
        for name in j257.STRATA:
            groups = []
            for base in pairs[name]:
                group = []
                for pair in (base, j260.mirror_pair(base)):
                    full, gap, order = j267.run_pair_honoring_presentation(
                        pair, policy_kind="neural", policy_id=aid, params=params,
                        verify_replay=True,
                    )
                    group.append((full, gap))
                    for rec in (full, gap):
                        script = next(script_iter)
                        diff = j271.find_first_divergence(script.trace.actions, rec.actions)
                        if diff is None and not rec.correct:
                            raise ValueError("Identical trajectory changed success")
                        if diff is not None:
                            _, expected, actual = diff
                            missed += int(expected == j257.ANSWER)
                            premature += int(actual == j257.ANSWER)
                        row = j267._record_to_trace(
                            rec, policy_id=aid, reset_mode="none", presentation_order=order
                        )
                        log.write(json.dumps(row) + "\n")
                groups.append(tuple(group))
            summary = j263.summarize_stratum(groups)
            strata[name] = dict(summary, pair_rate=summary["pair_acc"],
                                quartet_rate=summary["quartet_acc"])
    if next(script_iter, None) is not None:
        raise ValueError("Unused training traces")
    return {"per_stratum": strata, "missed_answer": missed, "premature_answer": premature}


def _verify_schedule(manifest, checkpoints, fit_seeds, arms, base_count, twins):
    expected = dict(train_seed=TRAIN_SEED, fit_seeds=list(FIT_SEEDS), arms=list(ARMS),
                    num_train_examples=j264.NUM_EPISODES, epochs=DEFAULT_EPOCHS,
                    batch_size=DEFAULT_BATCH_SIZE, lr=DEFAULT_LR)
    if (tuple(fit_seeds) != FIT_SEEDS or tuple(arms) != ARMS
            or (base_count, twins) != (BASE_PAIRS_PER_STRATUM, GOAL_TWIN_GROUPS)
            or any(manifest.get(k) != v for k, v in expected.items())):
        raise ValueError("Schedule differs from J273 protocol")
    if j272.param_fingerprint(checkpoints["authored"]) != j272.param_fingerprint(j261.build_params()):
        raise ValueError("Authored reference changed")
    for seed in FIT_SEEDS:
        for arm in ARMS:
            aid = _arm_id(arm, seed)
            fit = manifest["fits"][aid]
            if (len(fit["history"]) != DEFAULT_EPOCHS
                    or fit["final_fingerprint"] != j272.param_fingerprint(checkpoints[aid])
                    or not verify_frozen_rows_byte_equal(init_arm_params(seed, arm), checkpoints[aid], arm)):
                raise ValueError(f"Inconsistent fit {aid}")


def run_score(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    arms: Sequence[str] = ARMS,
    base_pairs_per_stratum: int = BASE_PAIRS_PER_STRATUM,
    goal_twin_groups: int = GOAL_TWIN_GROUPS,
) -> Dict[str, Any]:
    """Score frozen checkpoints on training worlds and fresh held-out blocks."""
    manifest, checkpoints = load_verified_checkpoints(data_dir, fit_seeds=fit_seeds, arms=arms)
    _verify_schedule(manifest, checkpoints, fit_seeds, arms, base_pairs_per_stratum, goal_twin_groups)
    train_pairs = j257.generate_dev_pairs(seed=TRAIN_SEED, pairs_per_stratum=j264.PAIRS_PER_STRATUM)
    train_worlds = j271.build_canonical_training_worlds()
    script_train, script_train_summary = j271.run_fresh_script_traces(train_worlds)
    j271.verify_script_against_training_batch(script_train, j264.training_batch())
    trace_dir = Path(data_dir) / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    blocks: List[Dict[str, Any]] = []
    controls_valid = True

    for fit_seed in fit_seeds:
        seed_int = int(fit_seed)
        quartets = j263.generate_pilot_quartets(seed_int + 100, base_pairs_per_stratum)
        transfers = j266.goal_twins(seed_int + 200, goal_twin_groups)

        ctrl_script = _eval_fresh_block(
            policy_id="script",
            policy_kind="scripted",
            trace_path=trace_dir / f"s{seed_int}_script.jsonl.gz",
            quartets_by_stratum=quartets,
            transfer_groups=transfers,
            scripted_name="scripted",
        )
        ctrl_authored = _eval_fresh_block(
            policy_id="authored",
            policy_kind="neural",
            trace_path=trace_dir / f"s{seed_int}_authored.jsonl.gz",
            quartets_by_stratum=quartets,
            transfer_groups=transfers,
            params=checkpoints["authored"],
        )
        ctrl_fixed_0 = _eval_fresh_block(
            policy_id="fixed_left",
            trace_path=trace_dir / f"s{seed_int}_fixed_0.jsonl.gz",
            policy_kind="scripted",
            quartets_by_stratum=quartets,
            transfer_groups=transfers,
            scripted_name="fixed_left",
        )
        ctrl_fixed_1 = _eval_fresh_block(
            policy_id="fixed_right",
            trace_path=trace_dir / f"s{seed_int}_fixed_1.jsonl.gz",
            policy_kind="scripted",
            quartets_by_stratum=quartets,
            transfer_groups=transfers,
            scripted_name="fixed_right",
        )

        # Verify reference controls
        for c in (ctrl_script, ctrl_authored):
            if any(c["strata"][s]["quartet_acc"] < 1.0 for s in j257.STRATA):
                controls_valid = False
            if c["transfer"]["quartet_acc"] < 1.0:
                controls_valid = False
        for c in (ctrl_fixed_0, ctrl_fixed_1):
            for group in [*c["strata"].values(), c["transfer"]]:
                if group["pair_acc"] != 0.5 or group["quartet_acc"] != 0.0:
                    controls_valid = False

        arm_results: Dict[str, Any] = {}
        for arm in arms:
            aid = _arm_id(arm, seed_int)
            params = checkpoints[aid]
            train_trace_path = trace_dir / f"{aid}_train.jsonl.gz"
            train_eval = _training_replay(aid, params, train_pairs, script_train, train_trace_path)
            fresh_eval = _eval_fresh_block(
                policy_id=aid,
                policy_kind="neural",
                quartets_by_stratum=quartets,
                transfer_groups=transfers,
                params=params,
                trace_path=trace_dir / f"{aid}_fresh.jsonl.gz",
            )
            reset_eval = j267._evaluate_policy_on_block(
                policy_id=aid,
                policy_kind="neural",
                quartets_by_stratum=quartets,
                transfer_groups=transfers,
                params=params,
                reset_mode="after_return",
                verify_replay=True,
                trace_path=trace_dir / f"{aid}_reset.jsonl.gz",
                strata_filter=("return_challenge",),
            )
            gates = evaluate_policy_gates(
                train_strata=train_eval["per_stratum"],
                fresh_strata=fresh_eval["strata"],
                fresh_transfer=fresh_eval["transfer"],
                fresh_return_reset_pair_rate=reset_eval["strata"]["return_challenge"]["pair_acc"],
                fixed_0_fresh_return_pair_rate=ctrl_fixed_0["strata"]["return_challenge"]["pair_acc"],
                fixed_1_fresh_return_pair_rate=ctrl_fixed_1["strata"]["return_challenge"]["pair_acc"],
                fixed_0_transfer_pair_rate=ctrl_fixed_0["transfer"]["pair_acc"],
                fixed_1_transfer_pair_rate=ctrl_fixed_1["transfer"]["pair_acc"],
            )
            arm_results[arm] = {
                "policy_id": aid,
                "param_counts": arm_param_counts(arm),
                "train": train_eval,
                "fresh": fresh_eval,
                "fresh_return_reset": reset_eval["strata"]["return_challenge"],
                "gates": gates,
            }

        blocks.append(
            {
                "fit_seed": seed_int,
                "quartet_seed": seed_int + 100,
                "transfer_seed": seed_int + 200,
                "controls": {
                    "script": ctrl_script,
                    "authored": ctrl_authored,
                    "fixed_0": ctrl_fixed_0,
                    "fixed_1": ctrl_fixed_1,
                },
                "arms": arm_results,
            }
        )

    decision = (
        derive_decision(blocks)
        if controls_valid
        else {"decision": "inconclusive", "reason": "reference_controls_invalid"}
    )
    report: Dict[str, Any] = {
        "experiment": "J273-comparison-features",
        "status": "ok" if controls_valid else "inconclusive",
        "decision": decision,
        "config": {
            "train_seed": TRAIN_SEED,
            "fit_seeds": [int(s) for s in fit_seeds],
            "arms": list(arms),
            "base_pairs_per_stratum": int(base_pairs_per_stratum),
            "goal_twin_groups": int(goal_twin_groups),
            "deployed_params": DEPLOYED_PARAMS,
            "fixed_params_constructed": FIXED_PARAMS_CONSTRUCTED,
            "evaluator_step_note": (
                "J263/J267 evaluators use archived J259 step; permitted because "
                "J272 parity with jepa_play.recurrent.step is verified."
            ),
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "manifest_train_seed": manifest.get("train_seed"),
        },
        "fits": manifest["fits"],
        "training": {k: v for k, v in manifest.items() if k not in ("checkpoints", "fits")},
        "script_train_reference": script_train_summary,
        "blocks": blocks,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(_format_markdown(report), encoding="utf-8")

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="J273 comparison features experiment")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Fit all 9 arm runs and freeze checkpoints")
    p_fit.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_fit.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p_fit.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p_fit.add_argument("--lr", type=float, default=DEFAULT_LR)

    p_score = sub.add_parser("score", help="Score frozen checkpoints on CPU")
    p_score.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_score.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p_score.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.command == "fit":
        run_fit(
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
    elif args.command == "score":
        run_score(
            data_dir=args.data_dir,
            out_json=args.out_json,
            out_md=args.out_md,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
