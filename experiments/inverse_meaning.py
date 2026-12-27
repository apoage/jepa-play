"""Direction-sensitive inverse-meaning probe for the frozen MiniLM proxy teacher.

Tests whether pooled states at depths 0..6 of sentence-transformers/all-MiniLM-L6-v2
(a separate small JAX proxy via eqx-zoo, NOT Glimmer) assign strictly higher cosine
similarity to the inverse paraphrase ("the B is right of the A") than to the
reversed-nouns same-direction distractor ("the B is left of the A").

CLI usage (under teacher env and GPU lease):
    HF_HUB_OFFLINE=1 python -m experiments.inverse_meaning --out NEWDIR
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from experiments.layer_capture import PAD_LENGTH, TOLERANCE, _pad_tokens, capture, mean_pool_l2

NUM_DEPTHS = 7  # depth 0 (input embeddings) through depth 6 (final encoder layer)
GATE_MIN_FINAL = 12
GATE_MIN_GAIN_OVER_INPUT = 4
GATE_REPEAT_SANITY = 16

NOUN_PAIRS: tuple[tuple[str, str], ...] = (
    ("key", "box"),
    ("cup", "book"),
    ("pen", "door"),
    ("glass", "chair"),
    ("apple", "plate"),
    ("bird", "tree"),
    ("dog", "car"),
    ("shoe", "bag"),
    ("cat", "table"),
    ("clock", "wall"),
    ("boat", "house"),
    ("lamp", "bed"),
    ("phone", "hat"),
    ("ball", "desk"),
    ("fork", "knife"),
    ("ring", "bottle"),
)


def build_sentences(pairs: tuple[tuple[str, str], ...] = NOUN_PAIRS) -> list[str]:
    """Build 4 deterministic sentences per noun pair: (ab_left, ab_right, ba_left, ba_right)."""
    texts: list[str] = []
    for a, b in pairs:
        texts.append(f"the {a} is left of the {b}")
        texts.append(f"the {a} is right of the {b}")
        texts.append(f"the {b} is left of the {a}")
        texts.append(f"the {b} is right of the {a}")
    return texts


# Indices within a 4-sentence block: 0=ab_left, 1=ab_right, 2=ba_left, 3=ba_right
# (query, correct_inverse, wrong_same_dir, repeat_same, flipped_same_order)
_QUERY_SPECS: tuple[tuple[int, int, int, int, int], ...] = (
    (0, 3, 2, 0, 1),  # ab_left  -> inv: ba_right, wrong: ba_left,  rep: ab_left  vs ab_right
    (1, 2, 3, 1, 0),  # ab_right -> inv: ba_left,  wrong: ba_right, rep: ab_right vs ab_left
    (2, 1, 0, 2, 3),  # ba_left  -> inv: ab_right, wrong: ab_left,  rep: ba_left  vs ba_right
    (3, 0, 1, 3, 2),  # ba_right -> inv: ab_left,  wrong: ab_right, rep: ba_right vs ba_left
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def score_pooled(pooled: np.ndarray, num_pairs: int = len(NOUN_PAIRS)) -> dict:
    """Score normalized masked-mean pooled features of shape [num_pairs * 4, num_depths, dim].

    Returns per-depth inverse pair counts, repeat-copy sanity counts, margins, and gate evaluation.
    """
    if pooled.ndim != 3:
        raise ValueError(f"expected pooled shape [N, D, H], got {pooled.shape}")
    expected_n = num_pairs * 4
    if pooled.shape[0] != expected_n:
        raise ValueError(f"expected {expected_n} sentences for {num_pairs} pairs, got {pooled.shape[0]}")

    num_depths = pooled.shape[1]
    per_depth: list[dict] = []

    for d in range(num_depths):
        inverse_pair_pass = 0
        inverse_query_pass = 0
        repeat_pair_pass = 0
        repeat_query_pass = 0
        inverse_margins: list[float] = []
        repeat_margins: list[float] = []

        for p in range(num_pairs):
            base = p * 4
            pair_inv_ok = True
            pair_rep_ok = True
            for q_off, corr_off, wrong_off, rep_off, flip_off in _QUERY_SPECS:
                q_vec = pooled[base + q_off, d]
                inv_margin = _cosine(q_vec, pooled[base + corr_off, d]) - _cosine(q_vec, pooled[base + wrong_off, d])
                rep_margin = _cosine(q_vec, pooled[base + rep_off, d]) - _cosine(q_vec, pooled[base + flip_off, d])

                inverse_margins.append(inv_margin)
                repeat_margins.append(rep_margin)

                if inv_margin > 0.0:
                    inverse_query_pass += 1
                else:
                    pair_inv_ok = False

                if rep_margin > 0.0:
                    repeat_query_pass += 1
                else:
                    pair_rep_ok = False

            if pair_inv_ok:
                inverse_pair_pass += 1
            if pair_rep_ok:
                repeat_pair_pass += 1

        per_depth.append(
            {
                "depth": d,
                "inverse_pair_pass": inverse_pair_pass,
                "inverse_query_pass": inverse_query_pass,
                "repeat_pair_pass": repeat_pair_pass,
                "repeat_query_pass": repeat_query_pass,
                "num_pairs": num_pairs,
                "num_queries": num_pairs * 4,
                "inverse_margin_min": float(min(inverse_margins)),
                "inverse_margin_mean": float(np.mean(inverse_margins)),
                "inverse_margin_max": float(max(inverse_margins)),
                "repeat_margin_min": float(min(repeat_margins)),
                "repeat_margin_mean": float(np.mean(repeat_margins)),
            }
        )

    input_pass = per_depth[0]["inverse_pair_pass"]
    final_pass = per_depth[-1]["inverse_pair_pass"]
    final_repeat = per_depth[-1]["repeat_pair_pass"]
    gain_over_input = final_pass - input_pass

    gate = {
        "final_min_required": GATE_MIN_FINAL,
        "gain_over_input_min_required": GATE_MIN_GAIN_OVER_INPUT,
        "repeat_sanity_required": GATE_REPEAT_SANITY,
        "final_inverse_pair_pass": final_pass,
        "input_inverse_pair_pass": input_pass,
        "gain_over_input": gain_over_input,
        "final_repeat_pair_pass": final_repeat,
        "pass_final_threshold": bool(final_pass >= GATE_MIN_FINAL),
        "pass_gain_threshold": bool(gain_over_input >= GATE_MIN_GAIN_OVER_INPUT),
        "pass_repeat_sanity": bool(final_repeat == GATE_REPEAT_SANITY),
        "passed": bool(
            final_pass >= GATE_MIN_FINAL
            and gain_over_input >= GATE_MIN_GAIN_OVER_INPUT
            and final_repeat == GATE_REPEAT_SANITY
        ),
    }

    return {"per_depth": per_depth, "gate": gate}


def extract_pooled(model, ids_np: np.ndarray, mask_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Run layer_capture.capture and mean_pool_l2 over all inputs, checking layer 6 vs model.embed."""
    import jax
    import jax.numpy as jnp

    def _one(ids, mask):
        states = capture(model, ids, mask)
        pooled = jax.vmap(lambda s: mean_pool_l2(s, mask))(states)
        native = model.embed(ids, mask)
        return pooled, native

    with jax.default_matmul_precision("highest"):
        run = jax.jit(jax.vmap(_one))
        pooled, native = run(jnp.asarray(ids_np, dtype=jnp.int32), jnp.asarray(mask_np, dtype=bool))
        pooled_np = np.asarray(pooled, dtype=np.float32)
        native_np = np.asarray(native, dtype=np.float32)

    if not (np.isfinite(pooled_np).all() and np.isfinite(native_np).all()):
        raise RuntimeError("non-finite values in pooled or native embeddings")

    layer6_err = float(np.max(np.abs(pooled_np[:, -1, :] - native_np)))
    return pooled_np, native_np, layer6_err


def run_probe(model, ids_np: np.ndarray, mask_np: np.ndarray, teacher_meta: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    """Extract pooled features, verify layer-6 parity, and score all depths."""
    import jax

    pooled_np, native_np, layer6_err = extract_pooled(model, ids_np, mask_np)
    parity_ok = bool(layer6_err <= TOLERANCE)

    scored = score_pooled(pooled_np, num_pairs=len(NOUN_PAIRS))
    gate = dict(scored["gate"])
    gate["layer6_vs_native_embed_max_abs_err"] = layer6_err
    gate["layer6_parity_tolerance"] = TOLERANCE
    gate["pass_layer6_parity"] = parity_ok
    gate["passed"] = bool(gate["passed"] and parity_ok)

    report = {
        "model": teacher_meta["model"],
        "revision": teacher_meta["revision"],
        "port": teacher_meta["port"],
        "port_version": teacher_meta["port_version"],
        "jax_version": jax.__version__,
        "precision": "float32, matmul highest",
        "pad_length": int(ids_np.shape[1]),
        "num_pairs": len(NOUN_PAIRS),
        "num_sentences": int(ids_np.shape[0]),
        "pooled_shape": list(pooled_np.shape),
        "layer6_vs_native_embed_max_abs_err": layer6_err,
        "layer6_parity_tolerance": TOLERANCE,
        "per_depth": scored["per_depth"],
        "gate": gate,
    }
    return report, pooled_np, native_np


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description="Offline MiniLM inverse-meaning probe")
    parser.add_argument("--out", required=True, help="Output directory for report.json and audit.npz")
    args = parser.parse_args(argv)

    from jepa_play.teachers import TEACHERS, _load_minilm, _minilm_tokens

    model, tokenizer = _load_minilm()
    texts = build_sentences(NOUN_PAIRS)
    rows = [_minilm_tokens(tokenizer, text) for text in texts]
    ids_np, mask_np = _pad_tokens(rows, length=PAD_LENGTH)
    for i in range(0, len(rows), 4):
        for j in (0, 1):
            if sorted(rows[i+j]) != sorted(rows[i+j+2]):
                raise ValueError("Reversing nouns changed token multiset")

    report, pooled_np, native_np = run_probe(model, ids_np, mask_np, TEACHERS["minilm"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(out_dir / "audit.npz", ids=ids_np, mask=mask_np, pooled=pooled_np, native_embed=native_np)

    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
