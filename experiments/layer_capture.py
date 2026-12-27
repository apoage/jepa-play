"""Offline layer-boundary capture and resume preflight for a contextual teacher (MiniLM proxy).

MiniLM (sentence-transformers/all-MiniLM-L6-v2) is a small separate JAX proxy via eqx-zoo,
NOT Muse Glimmer or EmbeddingGemma. This script is offline infrastructure preflight only:
no training, no reasoning claim, no text or weight dumps.

CLI usage (under teacher env and GPU lease):
    HF_HUB_OFFLINE=1 python -m experiments.layer_capture --out NEWDIR
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

TOLERANCE = 1e-5
PAD_LENGTH = 32
TEXTS = [
    "a red key is left of a blue box",
    "a red key is right of a blue box",
    "a red key is left of a blue box",
]


def _attention_mask_2d(mask):
    import jax.numpy as jnp

    valid = mask.astype(bool)
    seq = valid.shape[0]
    return jnp.broadcast_to(valid[None, :], (seq, seq))


def capture(model, ids, mask):
    """Capture initial embedding and every encoder layer residual boundary.

    Returns an array of shape [num_layers + 1, seq, dim]:
      - index 0: output of model.embeddings(ids, token_type_ids)
      - index k (1..num_layers): output after encoder layer k-1
    """
    import jax.numpy as jnp

    token_type_ids = jnp.zeros_like(ids)
    attn_mask = _attention_mask_2d(mask)

    x = model.embeddings(ids, token_type_ids)
    states = [x]
    for layer in model.encoder.layer:
        x = layer(x, attn_mask)
        states.append(x)
    return jnp.stack(states, axis=0)


def resume(model, state, mask, depth: int):
    """Resume encoder forward pass from a captured layer boundary `depth`.

    `depth=0` runs all encoder layers on `state`; `depth=num_layers` returns `state` unchanged.
    """
    layers = model.encoder.layer
    if not (0 <= depth <= len(layers)):
        raise ValueError(f"depth must be in [0, {len(layers)}], got {depth}")
    attn_mask = _attention_mask_2d(mask)
    x = state
    for layer in layers[depth:]:
        x = layer(x, attn_mask)
    return x


def mean_pool_l2(hidden, mask):
    """Reconstruct sentence-transformers mean pooling with L2 normalization over real tokens."""
    import jax.numpy as jnp

    valid = mask.astype(hidden.dtype)[:, None]
    denom = jnp.maximum(jnp.sum(valid), jnp.array(1.0, dtype=hidden.dtype))
    pooled = jnp.sum(hidden * valid, axis=0) / denom
    norm = jnp.maximum(jnp.linalg.norm(pooled), jnp.array(1e-12, dtype=hidden.dtype))
    return pooled / norm


def _pad_tokens(rows: list[list[int]], length: int = PAD_LENGTH):
    ids = np.zeros((len(rows), length), dtype=np.int32)
    mask = np.zeros((len(rows), length), dtype=bool)
    for i, row in enumerate(rows):
        if len(row) > length:
            raise ValueError(f"token length {len(row)} exceeds pad length {length}")
        ids[i, : len(row)] = row
        mask[i, : len(row)] = True
    return ids, mask


def _max_abs_err(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def run_preflight(model, ids_np: np.ndarray, mask_np: np.ndarray, teacher_meta: dict) -> tuple[dict, np.ndarray]:
    """Run capture/resume consistency checks for the 3 fixed inputs [a, b, a_repeat]."""
    import jax
    import jax.numpy as jnp

    if ids_np.shape[0] != 3 or mask_np.shape[0] != 3:
        raise ValueError(f"expected 3 inputs, got ids {ids_np.shape}, mask {mask_np.shape}")

    # Assert identical masks across all three texts.
    if not (np.array_equal(mask_np[0], mask_np[1]) and np.array_equal(mask_np[0], mask_np[2])):
        raise AssertionError("attention masks are not identical across the three inputs")

    # Assert exactly one changed non-padding ID between text 0 and text 1.
    real = mask_np[0].astype(bool)
    diff_mask = (ids_np[0] != ids_np[1]) & real
    changed_positions = [int(p) for p in np.flatnonzero(diff_mask)]
    if len(changed_positions) != 1:
        raise AssertionError(
            f"expected exactly 1 changed non-padding token ID, got {len(changed_positions)} at {changed_positions}"
        )

    # Assert repeated first text has identical IDs.
    if not np.array_equal(ids_np[0], ids_np[2]):
        raise AssertionError("repeated first input does not have identical token IDs")

    with jax.default_matmul_precision("highest"):
        all_states = []
        checks = []
        for i in range(3):
            ids = jnp.asarray(ids_np[i], dtype=jnp.int32)
            mask = jnp.asarray(mask_np[i], dtype=bool)

            native_hidden = model(ids, mask)
            native_embed = model.embed(ids, mask)
            states = capture(model, ids, mask)

            states_np = np.asarray(states)
            native_hidden_np = np.asarray(native_hidden)
            native_embed_np = np.asarray(native_embed)

            pooled_from_capture = np.asarray(mean_pool_l2(states[-1], mask))

            finite = bool(
                np.isfinite(states_np).all()
                and np.isfinite(native_hidden_np).all()
                and np.isfinite(native_embed_np).all()
                and np.isfinite(pooled_from_capture).all()
            )
            capture_vs_native_err = _max_abs_err(states_np[-1], native_hidden_np)
            pool_vs_embed_err = _max_abs_err(pooled_from_capture, native_embed_np)

            resume_errs = []
            resume_pool_errs = []
            for depth in range(states.shape[0]):
                resumed = resume(model, states[depth], mask, depth)
                resumed_np = np.asarray(resumed)
                resumed_pool_np = np.asarray(mean_pool_l2(resumed, mask))
                finite = finite and bool(np.isfinite(resumed_np).all() and np.isfinite(resumed_pool_np).all())
                resume_errs.append(_max_abs_err(resumed_np, native_hidden_np))
                resume_pool_errs.append(_max_abs_err(resumed_pool_np, native_embed_np))

            all_states.append(states_np)
            checks.append(
                {
                    "index": i,
                    "shape": list(states_np.shape),
                    "dtype": str(states_np.dtype),
                    "finite": finite,
                    "capture_vs_native_hidden_max_abs_err": capture_vs_native_err,
                    "pool_vs_native_embed_max_abs_err": pool_vs_embed_err,
                    "resume_vs_native_hidden_max_abs_err": resume_errs,
                    "resume_pool_vs_native_embed_max_abs_err": resume_pool_errs,
                }
            )

    stacked = np.stack(all_states, axis=0).astype(np.float32)

    same_input_delta = _max_abs_err(stacked[0], stacked[2])
    changed_input_delta = _max_abs_err(stacked[0], stacked[1])
    if changed_input_delta == 0.0:
        raise AssertionError("changed text produced zero state delta")

    max_err = 0.0
    all_finite = True
    all_fp32 = True
    for c in checks:
        all_finite = all_finite and c["finite"]
        all_fp32 = all_fp32 and (c["dtype"] == "float32")
        max_err = max(
            max_err,
            c["capture_vs_native_hidden_max_abs_err"],
            c["pool_vs_native_embed_max_abs_err"],
            *c["resume_vs_native_hidden_max_abs_err"],
            *c["resume_pool_vs_native_embed_max_abs_err"],
        )

    passed = bool(all_finite and all_fp32 and max_err <= TOLERANCE and same_input_delta == 0.0 and changed_input_delta > 0.0)

    report = {
        "model": teacher_meta["model"],
        "revision": teacher_meta["revision"],
        "port": teacher_meta["port"],
        "port_version": teacher_meta["port_version"],
        "jax_version": jax.__version__,
        "dtype": str(stacked.dtype),
        "precision": "float32, matmul highest",
        "pad_length": int(ids_np.shape[1]),
        "num_texts": int(ids_np.shape[0]),
        "states_shape": list(stacked.shape),
        "changed_token_positions": changed_positions,
        "identical_masks": True,
        "same_input_max_abs_delta": same_input_delta,
        "changed_input_max_abs_delta": changed_input_delta,
        "max_abs_error": max_err,
        "tolerance": TOLERANCE,
        "all_finite": all_finite,
        "passed": passed,
        "checks": checks,
    }
    return report, stacked


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description="Offline MiniLM layer capture/resume preflight")
    parser.add_argument("--out", required=True, help="Output directory for report.json and states.npz")
    args = parser.parse_args(argv)

    from jepa_play.teachers import TEACHERS, _load_minilm, _minilm_tokens

    model, tokenizer = _load_minilm()
    rows = [_minilm_tokens(tokenizer, text) for text in TEXTS]
    ids_np, mask_np = _pad_tokens(rows, length=PAD_LENGTH)

    report, stacked = run_preflight(model, ids_np, mask_np, TEACHERS["minilm"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(out_dir / "states.npz", states=stacked, mask=mask_np, ids=ids_np)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
