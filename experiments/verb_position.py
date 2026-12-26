"""J239. Verb-position transfer for frozen J232 text routing."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import crossed_paths as cp
from experiments import random_bindings as rb
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import unseen_names as un

SEEDS = (260, 261, 262)
CASES = cp.CASES
STEPS = cp.STEPS
ARMS = cp.ARMS

LAYOUTS = ("infix", "prefix", "suffix")
PERMS = {
    "infix": (0, 1, 2),
    "prefix": (1, 0, 2),
    "suffix": (0, 2, 1),
}
INVERSE_PERMS = {
    "prefix": (1, 0, 2),
    "suffix": (0, 2, 1),
}
VERB_SLOTS = {
    "infix": 1,
    "prefix": 0,
    "suffix": 2,
}
# (src_slot, dst_slot) for (VERB_FOLLOWS, VERB_PRECEDES) in each layout
ROLE_SLOTS = {
    "infix": {tt.VERB_FOLLOWS: (0, 2), tt.VERB_PRECEDES: (2, 0)},
    "prefix": {tt.VERB_FOLLOWS: (1, 2), tt.VERB_PRECEDES: (2, 1)},
    "suffix": {tt.VERB_FOLLOWS: (0, 1), tt.VERB_PRECEDES: (1, 0)},
}
CONDITIONS = (
    "infix",
    "prefix",
    "prefix_inverse",
    "prefix_flipped",
    "suffix",
    "suffix_inverse",
    "suffix_flipped",
)

CONFIG = dict(
    seeds=list(SEEDS),
    cases=CASES,
    steps=STEPS,
    paths=2,
    nodes_per_path=12,
    crossed_edge=4,
    prompt_offset=8,
    entity_offset=5,
    batch_offset=4,
    binding_offset=rb.BINDING_RNG_OFFSET,
    train_steps=tt.TRAIN_STEPS,
    train_cycles=tt.TRAIN_CYCLES,
    batch_size=tt.BATCH_SIZE,
    learning_rate=tt.LEARNING_RATE,
    parameters=50950,
    attention_temperature=tt.ATTN_TEMP,
    dimension=tt.EMB_DIM,
    training="J232 single update",
    feedback="continuous",
    arms=list(ARMS),
    conditions=list(CONDITIONS),
    perms={k: list(v) for k, v in PERMS.items()},
    inverse_perms={k: list(v) for k, v in INVERSE_PERMS.items()},
    follows=tt.VERB_FOLLOWS,
    precedes=tt.VERB_PRECEDES,
    k1_min=0.95,
    k8_min=0.90,
    margin_min=0.40,
)


def digest(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def apply_perm(clauses, perm):
    return np.asarray(clauses, dtype=np.int32)[..., list(perm)]


def flip_verbs_in_layout(clauses, verb_slot):
    out = np.array(clauses, dtype=np.int32, copy=True)
    v = out[..., verb_slot]
    out[..., verb_slot] = np.where(
        v == tt.VERB_FOLLOWS,
        tt.VERB_PRECEDES,
        np.where(v == tt.VERB_PRECEDES, tt.VERB_FOLLOWS, v),
    )
    return out


def build_conditions(infix_clauses):
    """Build all 7 clause arrays from infix [2, N, 22, 3] without touching targets."""
    prefix = apply_perm(infix_clauses, PERMS["prefix"])
    suffix = apply_perm(infix_clauses, PERMS["suffix"])
    return {
        "infix": np.array(infix_clauses, dtype=np.int32, copy=True),
        "prefix": prefix,
        "prefix_inverse": apply_perm(prefix, INVERSE_PERMS["prefix"]),
        "prefix_flipped": flip_verbs_in_layout(prefix, VERB_SLOTS["prefix"]),
        "suffix": suffix,
        "suffix_inverse": apply_perm(suffix, INVERSE_PERMS["suffix"]),
        "suffix_flipped": flip_verbs_in_layout(suffix, VERB_SLOTS["suffix"]),
    }


def routing_summary(params, vocab, clauses, layout):
    """Scorer-only mean key/value routing probability on true source/dest slots by verb."""
    table = jnp.asarray(vocab, dtype=jnp.float32)
    flat = np.asarray(clauses, dtype=np.int32).reshape(-1, 22, 3)
    inputs = table[jnp.asarray(flat, dtype=jnp.int32)].reshape(-1, 22, 3 * tt.EMB_DIM)
    weights = np.asarray(jax.device_get(routing.routing_weights(params, inputs)), dtype=np.float32)
    verb_slot = VERB_SLOTS[layout]
    verbs = flat[..., verb_slot]
    out = {}
    for name, verb_id in (("follows", tt.VERB_FOLLOWS), ("precedes", tt.VERB_PRECEDES)):
        src_slot, dst_slot = ROLE_SLOTS[layout][verb_id]
        mask = verbs == verb_id
        w_v = weights[mask]
        out[name] = dict(
            count=int(mask.sum()),
            src_slot=src_slot,
            dst_slot=dst_slot,
            key_on_src=round(float(w_v[:, 0, src_slot].mean()), 6),
            val_on_dst=round(float(w_v[:, 1, dst_slot].mean()), 6),
            mean_key=np.round(w_v[:, 0, :].mean(axis=0), 6).tolist(),
            mean_val=np.round(w_v[:, 1, :].mean(axis=0), 6).tolist(),
        )
    return out


def condition_metrics(pred, targets):
    correct = pred == targets
    paired = correct.all(axis=0)
    by_step = {
        ARMS[0]: correct[0].mean(axis=0).tolist(),
        ARMS[1]: correct[1].mean(axis=0).tolist(),
        "paired": paired.mean(axis=0).tolist(),
    }
    return dict(
        by_step=by_step,
        paired_k1=float(by_step["paired"][0]),
        paired_k8=float(by_step["paired"][-1]),
    )


def evaluate_gates(cond_metrics, pred_dict, split, frozen):
    prereq = dict(
        split=bool(split),
        frozen=bool(frozen),
        infix_k1=cond_metrics["infix"]["paired_k1"] >= CONFIG["k1_min"],
        infix_k8=cond_metrics["infix"]["paired_k8"] >= CONFIG["k8_min"],
        prefix_inverse_exact=bool(np.array_equal(pred_dict["prefix_inverse"], pred_dict["infix"])),
        suffix_inverse_exact=bool(np.array_equal(pred_dict["suffix_inverse"], pred_dict["infix"])),
    )
    transfer = {}
    for layout in ("prefix", "suffix"):
        m = cond_metrics[layout]
        m_flip = cond_metrics[f"{layout}_flipped"]
        margin = m["paired_k8"] - m_flip["paired_k8"]
        checks = dict(
            paired_k1=m["paired_k1"] >= CONFIG["k1_min"],
            paired_k8=m["paired_k8"] >= CONFIG["k8_min"],
            beats_flipped_40pp=margin >= CONFIG["margin_min"],
        )
        transfer[layout] = dict(
            margin_vs_flipped=float(margin),
            checks=checks,
            passed=all(checks.values()),
        )
    prereq_ok = all(prereq.values())
    passed = prereq_ok and all(transfer[layout]["passed"] for layout in ("prefix", "suffix"))
    return dict(
        prerequisites=prereq,
        prerequisites_passed=prereq_ok,
        transfer=transfer,
        passed=passed,
    )


def evaluate(seed, fit):
    params = fit["params"]
    base, _ = tt.make_embeddings(seed)
    vocab, bank = un.make_new_embeddings(seed, base)
    split = (
        np.array_equal(vocab[24:], base[24:])
        and len({digest(row) for row in vocab}) == 26
        and len(fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(fit["train_row_hashes"], [bank])
    )
    infix_clauses, starts, targets = cp.generate(seed, CASES)
    cond_clauses = build_conditions(infix_clauses)

    scores_dict = {}
    pred_dict = {}
    cond_metrics = {}
    routing_dict = {}
    for name in CONDITIONS:
        clauses = cond_clauses[name]
        scores = np.stack([cp.infer(params, vocab, arm, starts) for arm in clauses])
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite cosine score in {name}")
        pred = scores.argmax(axis=-1)
        scores_dict[name] = scores
        pred_dict[name] = pred
        cond_metrics[name] = condition_metrics(pred, targets)
        if name in LAYOUTS:
            routing_dict[name] = routing_summary(params, vocab, clauses, name)

    symbolic = np.array([
        [tt.symbolic_traverse(row, start, STEPS) for row, start in zip(arm, starts)]
        for arm in infix_clauses
    ])
    if not np.array_equal(symbolic, targets):
        raise ValueError("Symbolic traversal disagrees with generator")

    after = tt.params_fingerprint(params)
    frozen = fit["fp_trained"] == after != fit["fp_init"]
    gates = evaluate_gates(cond_metrics, pred_dict, split, frozen)

    return dict(
        seed=seed,
        gates=gates,
        passed=gates["passed"],
        training={k: fit[k] for k in (
            "n_params", "first_loss", "last_loss", "fp_init", "fp_trained",
            "batch_sha256", "tables_sha256",
        )},
        fp_after=after,
        sha256=dict(
            bank=digest(bank),
            verbs=digest(vocab[24:]),
            infix_clauses=digest(infix_clauses),
            starts=digest(starts),
            targets=digest(targets),
            scores={k: digest(v) for k, v in scores_dict.items()},
            predictions={k: digest(v.astype(np.int32)) for k, v in pred_dict.items()},
        ),
        metrics=cond_metrics,
        routing=routing_dict,
        clauses=infix_clauses.tolist(),
        starts=starts.tolist(),
        targets=targets.tolist(),
        predictions={k: v.tolist() for k, v in pred_dict.items()},
    )


def report(payload):
    results = payload["results"]
    status = "PASS" if payload["passed"] else (
        "INCONCLUSIVE" if not all(r["gates"]["prerequisites_passed"] for r in results) else "FAIL"
    )
    lines = [
        "# J239. Verb-position transfer for frozen J232 text routing",
        "",
        f"**Overall gate:** {status}",
        "",
        "J232 trained 50,950 parameters per seed on one update of a 12-cycle with "
        "random bindings and fixed verbs (infix `[A, V, B]`). All three fits froze "
        "before any test prompt generation. Each seed used 512 paired paths and a fresh "
        "bank of 24 entity codes, matching J233 exactly. No retraining or metadata.",
        "",
        "## Per-Seed Paired Accuracy (k1..k8)",
        "",
        "| Seed | Condition | " + " | ".join(f"k{k}" for k in range(1, 9)) + " |",
        "|---:|:---|" + "---:|" * 8,
    ]
    for row in results:
        for name in CONDITIONS:
            rates = row["metrics"][name]["by_step"]["paired"]
            lines.append(f"| {row['seed']} | {name} | " + " | ".join(f"{r:.2%}" for r in rates) + " |")
    lines += [
        "",
        "## Gates",
        "",
        "| Seed | Prereq | Infix k1/k8 | Inv exact (P/S) | Prefix k1/k8/Δflip | Prefix | Suffix k1/k8/Δflip | Suffix | Pass |",
        "|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for row in results:
        g = row["gates"]
        pr = g["prerequisites"]
        m_in = row["metrics"]["infix"]
        tp = g["transfer"]["prefix"]
        ts = g["transfer"]["suffix"]
        mp = row["metrics"]["prefix"]
        ms = row["metrics"]["suffix"]
        lines.append(
            f"| {row['seed']} | {g['prerequisites_passed']} | "
            f"{m_in['paired_k1']:.2%}/{m_in['paired_k8']:.2%} | "
            f"{pr['prefix_inverse_exact']}/{pr['suffix_inverse_exact']} | "
            f"{mp['paired_k1']:.2%}/{mp['paired_k8']:.2%}/{tp['margin_vs_flipped']:+.2%} | {tp['passed']} | "
            f"{ms['paired_k1']:.2%}/{ms['paired_k8']:.2%}/{ts['margin_vs_flipped']:+.2%} | {ts['passed']} | "
            f"{row['passed']} |"
        )
    lines += [
        "",
        "## Routing Diagnostic (mean key on true source, value on true dest; scorer only)",
        "",
        "| Seed | Layout | Verb | Key on src | Val on dst | Mean key [p0,p1,p2] | Mean val [p0,p1,p2] |",
        "|---:|:---|:---|---:|---:|:---|:---|",
    ]
    for row in results:
        for layout in LAYOUTS:
            for verb in ("follows", "precedes"):
                d = row["routing"][layout][verb]
                lines.append(
                    f"| {row['seed']} | {layout} | {verb} | {d['key_on_src']:.4f} | {d['val_on_dst']:.4f} | "
                    f"{[round(v, 4) for v in d['mean_key']]} | {[round(v, 4) for v in d['mean_val']]} |"
                )
    lines += [
        "",
        "This diagnoses fixed-grammar transfer on synthetic text only. No claim of "
        "natural language or novel vocabulary.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir
    fits = {}
    for seed in SEEDS:
        fit = routing.train_seed(seed)
        if fit["n_params"] != CONFIG["parameters"]:
            raise ValueError("Unexpected parameter count")
        fits[seed] = fit
    results = [evaluate(seed, fits[seed]) for seed in SEEDS]
    payload = dict(
        experiment="J239-verb-position",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "verb-position.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "verb-position.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()
