"""Contextual sense-disambiguation operation probe on an independent MiniLM proxy.

Measures whether a frozen MiniLM encoder's contextual updates at an identical noun
position separate two senses across supplied cue contexts, compared against:
  1. bypass: resetting the noun position to its layer-0 vector after every block,
  2. raw_cue: layer-0 vectors averaged over the cue span.

This is a frozen-teacher diagnostic only: no training, no emergence claim,
no Knot transfer claim, and no standalone reasoning claim.

CLI usage (under teacher env and GPU lease):
    HF_HUB_OFFLINE=1 python -m experiments.sense_operation --out NEWDIR
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from experiments.layer_capture import PAD_LENGTH, TOLERANCE, capture

TEMPLATE = "the {noun} near {cue}"

GROUPS: list[tuple[str, str, str, str, str]] = [
    ("bank", "money", "cash", "river", "shore"),
    ("bat", "baseball", "sport", "cave", "animal"),
    ("mouse", "computer", "keyboard", "cheese", "rodent"),
    ("crane", "construction", "tower", "bird", "feather"),
    ("spring", "winter", "season", "water", "stream"),
    ("seal", "ocean", "mammal", "document", "stamp"),
    ("club", "music", "dance", "golf", "swing"),
    ("pitch", "sound", "tone", "field", "game"),
    ("jam", "bread", "fruit", "traffic", "road"),
    ("rock", "guitar", "concert", "stone", "mountain"),
    ("light", "lamp", "glow", "weight", "heavy"),
    ("board", "wood", "timber", "director", "company"),
]

MIN_FINAL_GROUPS = 9
MIN_MARGIN_VS_BYPASS = 3
MIN_MARGIN_VS_CUE = 3


def _strip_special(tokens: list[int]) -> list[int]:
    if len(tokens) < 2:
        raise ValueError(f"expected at least CLS/SEP wrapper tokens, got {tokens}")
    return list(tokens[1:-1])


def _find_subseq(haystack: list[int], needle: list[int], label: str) -> tuple[int, int]:
    if not needle:
        raise AssertionError(f"empty {label} token sequence")
    n = len(needle)
    matches = [i for i in range(len(haystack) - n + 1) if haystack[i : i + n] == needle]
    if len(matches) != 1:
        raise AssertionError(
            f"expected exactly 1 match for {label} tokens {needle} in {haystack}, found {matches}"
        )
    start = matches[0]
    return start, start + n


def locate_spans(
    full_tokens: list[int], noun_tokens: list[int], cue_tokens: list[int]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Locate noun and cue spans in `full_tokens` using separately encoded tokens."""
    noun_inner = _strip_special(noun_tokens)
    cue_inner = _strip_special(cue_tokens)
    noun_span = _find_subseq(full_tokens, noun_inner, "noun")
    cue_span = _find_subseq(full_tokens, cue_inner, "cue")
    if noun_span[0] < cue_span[1] and cue_span[0] < noun_span[1]:
        raise AssertionError(f"overlapping noun span {noun_span} and cue span {cue_span}")
    return noun_span, cue_span


def build_group_inputs(
    tokenize_fn,
    group: tuple[str, str, str, str, str],
    pad_length: int = PAD_LENGTH,
) -> dict:
    """Tokenize the 4 template sentences for one noun group and assert protocol invariants."""
    noun, *cues = group
    if len(cues) != 4:
        raise ValueError(f"expected 4 cues for {noun}, got {len(cues)}")

    ids = np.zeros((4, pad_length), dtype=np.int32)
    mask = np.zeros((4, pad_length), dtype=bool)
    noun_mask = np.zeros((4, pad_length), dtype=bool)
    cue_mask = np.zeros((4, pad_length), dtype=bool)

    noun_tokens = list(tokenize_fn(noun))
    noun_spans: list[tuple[int, int]] = []
    cue_spans: list[tuple[int, int]] = []
    cue_seqs: list[tuple[int, ...]] = []
    template_without_cue: list[tuple[int, ...]] = []

    for i, cue in enumerate(cues):
        text = TEMPLATE.format(noun=noun, cue=cue)
        full_tokens = list(tokenize_fn(text))
        if len(full_tokens) > pad_length:
            raise ValueError(f"token length {len(full_tokens)} exceeds pad length {pad_length}")
        cue_tokens = list(tokenize_fn(cue))

        n_span, c_span = locate_spans(full_tokens, noun_tokens, cue_tokens)
        noun_spans.append(n_span)
        cue_spans.append(c_span)
        cue_seqs.append(tuple(full_tokens[c_span[0] : c_span[1]]))
        template_without_cue.append(tuple(full_tokens[: c_span[0]] + full_tokens[c_span[1] :]))

        ids[i, : len(full_tokens)] = full_tokens
        mask[i, : len(full_tokens)] = True
        noun_mask[i, n_span[0] : n_span[1]] = True
        cue_mask[i, c_span[0] : c_span[1]] = True

    if len(set(noun_spans)) != 1:
        raise AssertionError(f"noun span differs across cues for {noun}: {noun_spans}")
    if len(set(template_without_cue)) != 1:
        raise AssertionError(f"template token IDs outside cue differ for {noun}: {template_without_cue}")
    if len(set(cue_seqs)) != 4:
        raise AssertionError(f"expected 4 distinct cue token sequences for {noun}, got {cue_seqs}")

    return {
        "noun": noun,
        "cues": list(cues),
        "ids": ids,
        "mask": mask,
        "noun_mask": noun_mask,
        "cue_mask": cue_mask,
        "noun_span": noun_spans[0],
        "cue_spans": cue_spans,
    }


def capture_bypass(model, ids, mask, noun_mask):
    """Run encoder while resetting noun positions to their layer-0 vector after every block."""
    import jax.numpy as jnp

    token_type_ids = jnp.zeros_like(ids)
    valid = mask.astype(bool)
    seq = valid.shape[0]
    attn_mask = jnp.broadcast_to(valid[None, :], (seq, seq))

    x0 = model.embeddings(ids, token_type_ids)
    x = x0
    nmask = noun_mask.astype(bool)[:, None]
    for layer in model.encoder.layer:
        x = layer(x, attn_mask)
        x = jnp.where(nmask, x0, x)
    return x


def _mean_over_mask(hidden: np.ndarray, span_mask: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(span_mask)
    if len(idx) == 0:
        raise AssertionError("span mask is empty")
    return np.mean(hidden[idx], axis=0).astype(np.float32)


def strict_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a64, b64) / (na * nb))


def score_group_vectors(vecs: np.ndarray) -> dict:
    """Score query 0 vs anchors (1, 3) and query 2 vs anchors (1, 3) with strict cosine."""
    cos_01 = strict_cosine(vecs[0], vecs[1])
    cos_03 = strict_cosine(vecs[0], vecs[3])
    cos_23 = strict_cosine(vecs[2], vecs[3])
    cos_21 = strict_cosine(vecs[2], vecs[1])
    goal_0 = bool(cos_01 > cos_03)
    goal_2 = bool(cos_23 > cos_21)
    return {
        "cos_01": cos_01,
        "cos_03": cos_03,
        "cos_23": cos_23,
        "cos_21": cos_21,
        "margin_0": float(cos_01 - cos_03),
        "margin_2": float(cos_23 - cos_21),
        "goal_0": goal_0,
        "goal_2": goal_2,
        "passed": bool(goal_0 and goal_2),
    }


def _max_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def run_sense_operation(
    model,
    tokenize_fn,
    teacher_meta: dict | None = None,
    pad_length: int = PAD_LENGTH,
    groups: list[tuple[str, str, str, str, str]] = GROUPS,
) -> tuple[dict, dict]:
    """Run the full sense-operation evaluation and return (report, audit_npz_dict)."""
    import jax
    import jax.numpy as jnp

    all_ids = []
    all_mask = []
    all_noun_mask = []
    all_cue_mask = []
    all_noun_vecs = []
    all_bypass_vecs = []
    all_cue_vecs = []

    group_reports = []
    native_parity_max_err = 0.0
    repeat_max_abs_delta = 0.0
    all_finite = True

    with jax.default_matmul_precision("highest"):
        for group in groups:
            g = build_group_inputs(tokenize_fn, group, pad_length=pad_length)
            ids_np = g["ids"]
            mask_np = g["mask"]
            nmask_np = g["noun_mask"]
            cmask_np = g["cue_mask"]

            depth_vecs = []
            bypass_vecs = []
            cue_vecs = []
            group_parity_err = 0.0
            group_repeat_delta = 0.0

            for i in range(4):
                ids = jnp.asarray(ids_np[i], dtype=jnp.int32)
                mask = jnp.asarray(mask_np[i], dtype=bool)
                nmask = jnp.asarray(nmask_np[i], dtype=bool)

                states = np.asarray(capture(model, ids, mask), dtype=np.float32)
                native = np.asarray(model(ids, mask), dtype=np.float32)
                bypass = np.asarray(capture_bypass(model, ids, mask, nmask), dtype=np.float32)

                if not (np.isfinite(states).all() and np.isfinite(native).all() and np.isfinite(bypass).all()):
                    all_finite = False

                real = mask_np[i]
                err = _max_abs_err(states[-1, real], native[real])
                group_parity_err = max(group_parity_err, err)

                if i == 0:
                    repeat_states = np.asarray(capture(model, ids, mask), dtype=np.float32)
                    if not np.isfinite(repeat_states).all():
                        raise ValueError("Nonfinite repeat capture")
                    rep_delta = _max_abs_err(states[:, real], repeat_states[:, real])
                    group_repeat_delta = max(group_repeat_delta, rep_delta)

                depth_vecs.append([_mean_over_mask(states[d], nmask_np[i]) for d in range(states.shape[0])])
                bypass_vecs.append(_mean_over_mask(bypass, nmask_np[i]))
                cue_vecs.append(_mean_over_mask(states[0], cmask_np[i]))

            # [num_depths, 4, dim]
            noun_depth_arr = np.transpose(np.asarray(depth_vecs, dtype=np.float32), (1, 0, 2))
            bypass_arr = np.asarray(bypass_vecs, dtype=np.float32)
            cue_arr = np.asarray(cue_vecs, dtype=np.float32)

            native_parity_max_err = max(native_parity_max_err, group_parity_err)
            repeat_max_abs_delta = max(repeat_max_abs_delta, group_repeat_delta)

            final_score = score_group_vectors(noun_depth_arr[-1])
            bypass_score = score_group_vectors(bypass_arr)
            cue_score = score_group_vectors(cue_arr)
            per_layer = [score_group_vectors(noun_depth_arr[d]) for d in range(noun_depth_arr.shape[0])]

            all_ids.append(ids_np)
            all_mask.append(mask_np)
            all_noun_mask.append(nmask_np)
            all_cue_mask.append(cmask_np)
            all_noun_vecs.append(noun_depth_arr)
            all_bypass_vecs.append(bypass_arr)
            all_cue_vecs.append(cue_arr)

            group_reports.append(
                {
                    "noun": g["noun"],
                    "noun_span": list(g["noun_span"]),
                    "cue_spans": [list(s) for s in g["cue_spans"]],
                    "native_parity_max_err": group_parity_err,
                    "repeat_max_abs_delta": group_repeat_delta,
                    "final": final_score,
                    "bypass": bypass_score,
                    "raw_cue": cue_score,
                    "per_layer_passed": [bool(layer["passed"]) for layer in per_layer],
                }
            )

    num_groups = len(group_reports)
    num_depths = int(all_noun_vecs[0].shape[0]) if all_noun_vecs else 0
    final_passed = sum(1 for r in group_reports if r["final"]["passed"])
    bypass_passed = sum(1 for r in group_reports if r["bypass"]["passed"])
    cue_passed = sum(1 for r in group_reports if r["raw_cue"]["passed"])
    per_layer_totals = [
        sum(1 for r in group_reports if r["per_layer_passed"][d]) for d in range(num_depths)
    ]

    margin_vs_bypass = final_passed - bypass_passed
    margin_vs_cue = final_passed - cue_passed

    gate_checks = {
        "final_min_9": final_passed >= MIN_FINAL_GROUPS,
        "margin_vs_bypass_min_3": margin_vs_bypass >= MIN_MARGIN_VS_BYPASS,
        "margin_vs_cue_min_3": margin_vs_cue >= MIN_MARGIN_VS_CUE,
        "native_parity_le_1e-5": native_parity_max_err <= TOLERANCE,
        "repeat_exact_zero": repeat_max_abs_delta == 0.0,
        "all_finite": all_finite,
    }
    gate_passed = bool(all(gate_checks.values()))

    report = {
        "template": TEMPLATE,
        "pad_length": int(pad_length),
        "precision": "float32, matmul highest",
        "num_groups": num_groups,
        "num_depths": num_depths,
        "teacher": teacher_meta,
        "aggregates": {
            "final_passed": final_passed,
            "bypass_passed": bypass_passed,
            "raw_cue_passed": cue_passed,
            "margin_vs_bypass": margin_vs_bypass,
            "margin_vs_cue": margin_vs_cue,
            "per_layer_passed_totals": per_layer_totals,
            "native_parity_max_err": native_parity_max_err,
            "repeat_max_abs_delta": repeat_max_abs_delta,
            "all_finite": all_finite,
        },
        "gate": {
            "passed": gate_passed,
            "checks": gate_checks,
            "thresholds": {
                "min_final_groups": MIN_FINAL_GROUPS,
                "min_margin_vs_bypass": MIN_MARGIN_VS_BYPASS,
                "min_margin_vs_cue": MIN_MARGIN_VS_CUE,
                "max_native_parity_err": TOLERANCE,
            },
        },
        "groups": group_reports,
    }

    audit = {
        "ids": np.stack(all_ids, axis=0).astype(np.int32),
        "mask": np.stack(all_mask, axis=0).astype(bool),
        "noun_mask": np.stack(all_noun_mask, axis=0).astype(bool),
        "cue_mask": np.stack(all_cue_mask, axis=0).astype(bool),
        "noun_vectors": np.stack(all_noun_vecs, axis=0).astype(np.float32),
        "bypass_vectors": np.stack(all_bypass_vecs, axis=0).astype(np.float32),
        "cue_vectors": np.stack(all_cue_vecs, axis=0).astype(np.float32),
    }
    return report, audit


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description="Offline MiniLM sense-operation probe")
    parser.add_argument("--out", required=True, help="Output directory for report.json and audit.npz")
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=False)

    from jepa_play.teachers import TEACHERS, _load_minilm, _minilm_tokens

    model, tokenizer = _load_minilm()
    report, audit = run_sense_operation(
        model,
        lambda text: _minilm_tokens(tokenizer, text),
        teacher_meta=TEACHERS["minilm"],
        pad_length=PAD_LENGTH,
        groups=GROUPS,
    )

    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(out_dir / "audit.npz", **audit)

    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
