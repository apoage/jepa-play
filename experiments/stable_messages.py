"""J46: regularize equivalent paths and mixed-path uncertainty in J45 directed message passing.

Reuses J45's exact 563-parameter architecture, initialization, optimizer, 6 abstract 1/2-hop
training patterns, frozen J08 InfoNCE reads, J44 surface variants, and graph inference.
Only the training loss changes: mean CE + 10.0 * R, where R encourages same-direction fixed
points (h_ff == h_f, h_rr == h_r) and a zero absorbing state for mixed paths (h_fr == 0, h_rf == 0).

Synthetic module test, not end-to-end JEPA. Hypothesis informed by J45; repeated benchmark.
No claim of autonomous discovery of logic, generalization to arbitrary graphs, or JEPA superiority.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_messages as j45
from experiments import chain_reader as j44

SEEDS = j45.SEEDS
ARM = j45.ARM
LENGTHS = j45.LENGTHS
CLASSES = j45.CLASSES
CHANNELS = j45.CHANNELS
MAX_NODES = j45.MAX_NODES
INIT_STD = j45.INIT_STD
INIT_SEED_OFFSET = j45.INIT_SEED_OFFSET
TRAIN_STEPS = j45.TRAIN_STEPS
LEARNING_RATE = j45.LEARNING_RATE

REG_WEIGHT = 10.0
PASS_MIN_CORRECT = j45.PASS_MIN_CORRECT
PASS_MIN_MARGIN = j45.PASS_MIN_MARGIN
PASS_MIN_PER_CLASS = j45.PASS_MIN_PER_CLASS
PASS_MIN_GAIN_OVER_J45 = 12

J44_RESULT_JSON = j45.J44_RESULT_JSON
J45_RESULT_JSON = j45.RESULT_JSON
RESULT_JSON = ROOT / "notes" / "results" / "stable-messages.json"
RESULT_MD = ROOT / "notes" / "results" / "stable-messages.md"


def stability_regularizer(endpoint_states):
    """Compute R = mean(square(stack([h_ff - h_f, h_rr - h_r, h_fr, h_rf]))).

    Expects endpoint_states [6, CHANNELS] in J45 order: f, r, ff, rr, fr, rf.
    """
    import jax.numpy as jnp

    h = jnp.asarray(endpoint_states, dtype=jnp.float32)
    if h.shape != (6, CHANNELS):
        raise ValueError(f"Expected endpoint_states shape (6, {CHANNELS}), got {h.shape}")
    residuals = jnp.stack([h[2] - h[0], h[3] - h[1], h[4], h[5]], axis=0)
    return jnp.mean(jnp.square(residuals))


def train_stable_message_net(seed, reg_weight=REG_WEIGHT):
    """Train one message-passing network per seed with CE + reg_weight * R."""
    import jax
    import jax.numpy as jnp
    import optax

    patterns = j45.make_training_patterns()
    A_batch = jnp.asarray(patterns["A"])
    x_batch = jnp.asarray(patterns["x"])
    y_batch = jnp.asarray(patterns["y"])
    targets_batch = jnp.asarray(patterns["targets"])
    steps_cpu = [int(s) for s in patterns["steps"]]

    params = j45.init_params(seed)
    opt = optax.adam(LEARNING_RATE)
    opt_state = opt.init(params)

    def batch_endpoints_and_logits(p):
        rows = [
            j45.endpoint_state(p, A_batch[i], x_batch[i], y_batch[i], steps_cpu[i])
            for i in range(len(steps_cpu))
        ]
        h_batch = jnp.stack(rows, axis=0)
        logits = h_batch @ p["V"] + p["b"]
        return h_batch, logits

    def loss_parts(p):
        h_batch, logits = batch_endpoints_and_logits(p)
        ce = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, targets_batch))
        reg = stability_regularizer(h_batch)
        return ce + reg_weight * reg, (ce, reg)

    @jax.jit
    def run_training(p0, state0):
        def step(carry, _):
            p, st = carry
            (loss, (ce, reg)), grads = jax.value_and_grad(loss_parts, has_aux=True)(p)
            updates, st = opt.update(grads, st, p)
            p = optax.apply_updates(p, updates)
            return (p, st), (loss, ce, reg)

        (p_final, _), (losses, ces, regs) = jax.lax.scan(
            step, (p0, state0), None, length=TRAIN_STEPS
        )
        return p_final, losses, ces, regs

    params_final, losses, ces, regs = run_training(params, opt_state)
    _, final_logits = batch_endpoints_and_logits(params_final)
    train_preds = j45.predict_from_logits(final_logits)
    train_correct = int((train_preds == patterns["targets"]).sum())
    return params_final, {
        "train_correct": train_correct,
        "train_total": int(len(patterns["targets"])),
        "train_loss_start": float(losses[0]),
        "train_loss_end": float(losses[-1]),
        "train_ce_start": float(ces[0]),
        "train_ce_end": float(ces[-1]),
        "train_reg_start": float(regs[0]),
        "train_reg_end": float(regs[-1]),
        "reg_weight": float(reg_weight),
        "train_patterns": [
            {
                "name": patterns["names"][i],
                "steps": int(patterns["steps"][i]),
                "truth": int(patterns["targets"][i]),
                "pred": int(train_preds[i]),
                "correct": bool(train_preds[i] == patterns["targets"][i]),
            }
            for i in range(len(patterns["names"]))
        ],
    }


def load_j45_reference(path=J45_RESULT_JSON):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def attach_j45_comparison(seed_result, j45_seed_entry, min_gain=PASS_MIN_GAIN_OVER_J45):
    """Cross-check predictions against saved J45 primary by card ID and apply J46 gate."""
    j45_by_id = {int(r["card_idx"]): r for r in j45_seed_entry["records"]}
    cur_by_id = {int(r["card_idx"]): r for r in seed_result["records"]}
    if set(cur_by_id) != set(j45_by_id):
        raise ValueError(
            f"J45 card IDs mismatch for seed {seed_result['seed']}: "
            f"{len(cur_by_id)} vs {len(j45_by_id)}"
        )
    for cid, rec in cur_by_id.items():
        ref = j45_by_id[cid]
        for k in ("edges", "truth", "direct", "bfs"):
            if int(rec[k]) != int(ref[k]):
                raise ValueError(
                    f"J45 reference mismatch for seed {seed_result['seed']} card {cid} field {k}: "
                    f"{rec[k]} != {ref[k]}"
                )
        rec["j45_primary"] = int(ref["primary"])

    for L in LENGTHS:
        rows = [r for r in seed_result["records"] if int(r["edges"]) == L]
        truth = np.array([r["truth"] for r in rows], dtype=np.int32)
        p_ok = np.array([r["primary"] for r in rows], dtype=np.int32) == truth
        j_ok = np.array([r["j45_primary"] for r in rows], dtype=np.int32) == truth
        net = int(p_ok.sum() - j_ok.sum())
        wins = int((p_ok & ~j_ok).sum())
        losses = int((~p_ok & j_ok).sum())
        m = seed_result["by_length"][str(L)]
        m["methods"]["j45_primary"] = {
            "correct": int(j_ok.sum()),
            "total": len(rows),
            "acc": float(j_ok.mean()) if rows else 0.0,
        }
        m["paired_primary_minus"]["j45_primary"] = {
            "net": net,
            "wins": wins,
            "losses": losses,
        }
        j45_cell_passed = bool(m["gate"]["passed"])
        gain_ok = net >= min_gain
        m["gate"]["j45_gate_passed"] = j45_cell_passed
        m["gate"]["gain_over_j45_ge_12"] = gain_ok
        m["gate"]["passed"] = j45_cell_passed and gain_ok

    return seed_result


def render_markdown(payload):
    lines = [
        "# J46: Stable Messages (Regularized Equivalent Paths & Mixed-Path Uncertainty)",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, K=`4`, length=`72`, seeds=`{payload['config']['seeds']}`",
        f"- Network: {payload['config']['channels']} channels, padded to {payload['config']['max_nodes']} nodes, "
        f"`{payload['n_params']}` parameters (`Wf`, `Wr`, `V`, `b`). Exact J45 architecture, no extra parameters.",
        f"- Training: same 6 abstract 1/2-hop patterns (`f, r, ff, rr, fr, rf`), "
        f"`optax.adam({payload['config']['learning_rate']})`, {payload['config']['train_steps']} steps, "
        f"init `seed + {payload['config']['init_seed_offset']}` std `{payload['config']['init_std']}`.",
        f"- Loss change only: `mean(CE) + {payload['config']['reg_weight']} * R`, where "
        "`R = mean(square(stack([h_ff - h_f, h_rr - h_r, h_fr, h_rf])))` over the four rows and 16 channels.",
        "- Disclosure: This explicitly supplies an inductive bias encouraging same-direction fixed points "
        "and a zero absorbing state for mixed paths. Repeated benchmark; hypothesis was informed by J45's failure "
        "(163/480 uncertain long chains). Same supplied endpoints `(X, Y)`, fixed horizon `L`, "
        "candidate restriction `[a, b]` on frozen J08 reads, and J44 BFS ceiling. "
        "No claim of autonomous discovery of logic, generalization to arbitrary graphs, or JEPA superiority.",
        "",
        "## Training & Leakage Checks",
        "",
        "| Seed | Params | Train ok | Loss before step 1 | Loss before step 500 | CE before step 500 | R before step 500 | Full recipes | Unk | Trunc | BFS=J44 | Leakage |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        lk = sr["leakage"]
        tr = sr["train"]
        lines.append(
            f"| {s} | {sr['n_params']} | {tr['train_correct']}/{tr['train_total']} "
            f"| {tr['train_loss_start']:.4f} | {tr['train_loss_end']:.4f} "
            f"| {tr['train_ce_end']:.4f} | {tr['train_reg_end']:.6f} "
            f"| {lk['held_out_full_recipes_in_train']} | {lk['unknown_tokens_atomic']} "
            f"| {lk['truncated_atomic']} | {lk['bfs_matches_j44']} | {lk['passed']} |"
        )

    lines.extend([
        "",
        "## Whole-Chain Accuracy (out of 240)",
        "",
        "| Seed | L | Primary | J45 Primary | P-J45 (W/L) | 2-step | Transposed | Direct | BFS | L/R/CT | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for L in LENGTHS:
            m = sr["by_length"][str(L)]
            ms = m["methods"]
            pd = m["paired_primary_minus"]
            dj = pd["j45_primary"]
            pc = ms["primary"]["per_class"]
            gate = "PASS" if m["gate"]["passed"] else "FAIL"
            lines.append(
                f"| {s} | {L} "
                f"| {ms['primary']['correct']}/240 ({ms['primary']['acc']:.3f}) "
                f"| {ms['j45_primary']['correct']}/240 ({ms['j45_primary']['acc']:.3f}) "
                f"| {dj['net']:+d} ({dj['wins']}/{dj['losses']}) "
                f"| {ms['two_step']['correct']}/240 "
                f"| {ms['transposed']['correct']}/240 "
                f"| {ms['direct']['correct']}/240 "
                f"| {ms['bfs']['correct']}/240 "
                f"| {pc['left']['correct']}/{pc['right']['correct']}/{pc['cannot tell']['correct']} | {gate} |"
            )

    lines.extend([
        "",
        "## Predicted Edge Orientation Accuracy",
        "",
        "| Seed | L | Edge correct | Ties |",
        "| --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for L in LENGTHS:
            es = sr["by_length"][str(L)]["edges"]
            acc = es["correct"] / es["total"] if es["total"] else 0.0
            lines.append(f"| {s} | {L} | {es['correct']}/{es['total']} ({acc:.3f}) | {es['ties']} |")

    lines.extend([
        "",
        "## Costs & Limitations",
        "",
        f"- Total elapsed seconds: `{payload['elapsed_seconds']}`",
        "- Extra compute vs J45: four 16-channel residuals and their mean square per training step. Predictions use weights after step 500.",
        "- Limitations: repeated benchmark on the same 3 seeds and 480 cards; inductive bias (`R`) directly encodes "
        "fixed-point and zero-absorbing structure; paths only, fixed horizon `L`, candidate-restricted atomic reads.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.stable_messages",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_stable_messages.py tests/test_chain_messages.py",
        "```",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / ".checkpoints")
    parser.add_argument("--j44-json", type=Path, default=J44_RESULT_JSON)
    parser.add_argument("--j45-json", type=Path, default=J45_RESULT_JSON)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    t_all = time.perf_counter()
    j44_ref = j45.load_j44_reference(args.j44_json)
    j45_ref = load_j45_reference(args.j45_json)
    seeds_out = {}
    overall_passed = True
    n_params = None
    for seed in SEEDS:
        sr = j45.evaluate_seed(
            seed,
            args.data_root,
            args.checkpoint_root,
            j44_ref=j44_ref,
            trainer=train_stable_message_net,
        )
        attach_j45_comparison(sr, j45_ref["seeds"][str(seed)])
        seeds_out[str(seed)] = sr
        n_params = sr["n_params"]
        for L in LENGTHS:
            if not sr["by_length"][str(L)]["gate"]["passed"]:
                overall_passed = False

    payload = {
        "experiment": "J46-stable-messages",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "lengths": list(LENGTHS),
            "classes": list(CLASSES),
            "channels": CHANNELS,
            "max_nodes": MAX_NODES,
            "init_std": INIT_STD,
            "init_seed_offset": INIT_SEED_OFFSET,
            "train_steps": TRAIN_STEPS,
            "learning_rate": LEARNING_RATE,
            "reg_weight": REG_WEIGHT,
            "gate": {
                "min_correct": PASS_MIN_CORRECT,
                "min_margin": PASS_MIN_MARGIN,
                "min_per_class": PASS_MIN_PER_CLASS,
                "min_gain_over_j45": PASS_MIN_GAIN_OVER_J45,
            },
        },
        "n_params": n_params,
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "overall_passed": overall_passed,
        "seeds": seeds_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"J46 overall_passed={overall_passed} elapsed={payload['elapsed_seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()
