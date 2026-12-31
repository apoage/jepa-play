"""Imprinting a donor's thinking-path shape into a small student, with matched-budget controls.

Tree row D4 asks whether a small student reuses a donor procedure with the donor disconnected.
This script instantiates one concrete, frozen test on the synthetic donor of
``jepa_play.synthetic_donor`` while no real donor has qualified (D3 is open):

- Data: the donor walks its name ring; training pairs are (prompt, generated answer) for
  (start, length) combinations whose every successor transition is also seen in training. The
  held-out set is new (start, length) combinations - new move combinations, no new moves.
- Student: the toy causal transformer, width 64, trained teacher-forced on the donor's answers.
- Shape arm: cross-entropy plus a shape loss - the direction of the student's own step-to-step
  state change at its first block, at each answer step, aligned to the donor shape's centroid
  direction for that step, mapped through a fixed random orthonormal map Q. The centroids come
  from ``jepa_play.thinking_paths.search_shapes`` on captured donor trajectories.
- Plain arm: cross-entropy only, same steps, same data, same init.
- Shuffled arm: the shape loss with the centroids permuted among the covered steps per example,
  so the alignment is destroyed with the same loss terms at the same compute.
- Held lengths (13, 15) are length tokens that training never shows: the held-out set is new
  combinations and also new length codes.

Frozen student gate (the tree's D4 row, before any run): the shape arm beats BOTH controls by at
least ``GATE_MARGIN`` percentage points of exact match on the held-out move combinations, in every
seed. The donor is disconnected at evaluation: it supplies nothing but the training answers.
Whatever the gate says is the result; on the synthetic donor the shape is task-independent by
construction, so no gain is the expected outcome and a gain would demand an explanation.
"""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from jepa_play import synthetic_donor as sd
from jepa_play.donor_capture import CaptureJob, greedy_capture
from jepa_play.thinking_paths import search_shapes, stream_deltas

SEED = 871001
STEPS = 800
BATCH = 32
LR = 3e-3
SHAPE_WEIGHT = 1.0
TAP_BOUNDARY = 1
TRAIN_STARTS = list(range(sd.N_NAMES))
TRAIN_LENGTHS = (12, 14, 16)
HELD_LENGTHS = (13, 15)
MAX_ANSWER = 1 + max(TRAIN_LENGTHS + HELD_LENGTHS)  # names + eos
SEQ_LEN = 4 + MAX_ANSWER + 1  # prompt + longest answer, one spare slot
N_STEPS_TARGETS = MAX_ANSWER - 1  # delta-steps between consecutive answer tokens
Q_SEED = 500
WIDTH = sd.D
SEEDS = (11, 12, 13)
GATE_MARGIN = 5.0  # percentage points over each control, in every seed


def build_dataset() -> tuple[list[dict], list[dict]]:
    """Deterministic train and held-out move combinations with the donor's answers."""
    combos = [(s, l) for s in TRAIN_STARTS for l in TRAIN_LENGTHS]
    held = [(s, l) for s in TRAIN_STARTS for l in HELD_LENGTHS]

    def row(start: int, length: int, split: str, index: int) -> dict:
        prompt = sd.make_prompt(start, length)
        answer = sd.answer_sequence(start, length)
        seq = list(prompt) + answer
        return {
            "task_id": f"{split}-{index}",
            "start": start,
            "length": length,
            "seq": seq + [0] * (SEQ_LEN - len(seq)),
            "answer_len": len(answer),
        }

    train = [row(s, l, "train", i) for i, (s, l) in enumerate(combos)]
    held_rows = [row(s, l, "held", i) for i, (s, l) in enumerate(held)]
    seen = {tuple(r["seq"]) for r in train}
    if seen & {tuple(r["seq"]) for r in held_rows}:
        raise ValueError("held combinations leaked into training")
    return train, held_rows


def donor_shape_targets(train: list[dict]) -> tuple[np.ndarray, np.ndarray, object]:
    """Capture the donor on the training tasks, search for the shape, return per-step centroids.

    Returns (centroids [N_STEPS_TARGETS, D], coverage [N_STEPS_TARGETS] bool, shape record). The
    centroid of a delta-step is the mean member direction of the best shape's cells at that step.
    """
    captures, tasks = [], []
    for row in train:
        job = CaptureJob(row["task_id"], row["task_id"], tuple(row["seq"][:4]))
        captures.append(greedy_capture(sd.SyntheticAdapter(sd.make_params(0), job.prompt_ids), job, MAX_ANSWER, eos_id=sd.EOS))
        tasks.append(row["task_id"])
    result = search_shapes(captures, tasks)
    if not result.shapes:
        raise ValueError("no qualifying donor shape; the shape arm cannot be built")
    best = max(result.shapes, key=lambda s: (s.recurrence, len(s.cells)))
    # the planted signature may report as several shapes; take every covered step from all of them
    example_indices = sorted({i for shape in result.shapes for i in shape.example_indices})
    directions = {i: stream_deltas(captures[i].residuals)[0] for i in example_indices}
    per_step: dict[int, list[np.ndarray]] = {}
    for shape in result.shapes:
        members_by_key = {}
        for example_index, boundary, step in shape.members:
            members_by_key.setdefault((boundary, step), []).append(example_index)
        for (boundary, step), indices in members_by_key.items():
            vectors = [directions[i][step, boundary] for i in indices]
            per_step.setdefault(step, []).extend(vectors)
    centroids = np.zeros((N_STEPS_TARGETS, sd.D), np.float32)
    coverage = np.zeros(N_STEPS_TARGETS, bool)
    for step, vectors in per_step.items():
        if step >= N_STEPS_TARGETS:
            continue
        mean = np.mean(vectors, axis=0)
        norm = np.linalg.norm(mean)
        if norm < 1e-8:
            continue
        centroids[step] = mean / norm
        coverage[step] = True
    if not coverage.any():
        raise ValueError("the best shape covers no usable delta-steps")
    return centroids, coverage, best


def rotation_map(seed: int = Q_SEED) -> np.ndarray:
    """Fixed random orthonormal map from donor space to student space (same width here)."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(WIDTH, WIDTH)))
    return (q * np.sign(np.diag(r))).astype(np.float32)


def shape_targets_for_row(row_index: int, centroids: np.ndarray, coverage: np.ndarray, shuffled: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per-row target directions [N_STEPS_TARGETS, D] and validity [N_STEPS_TARGETS].

    ``shuffled`` permutes the centroids among the covered steps (a cyclic shift per row), so the
    alignment is destroyed while both shape arms count loss terms at exactly the same steps.
    """
    targets = np.zeros_like(centroids)
    covered = np.flatnonzero(coverage)
    offset = 0
    if shuffled:
        if len(covered) < 2:
            raise ValueError("a shuffled control needs at least two covered delta-steps")
        offset = 1 + row_index % (len(covered) - 1)
    for j, t in enumerate(covered):
        targets[t] = centroids[covered[(j + offset) % len(covered)]]
    return targets, np.array(coverage, bool)


def train_arm(arm: str, seed: int, train: list[dict], centroids: np.ndarray, coverage: np.ndarray, steps: int = STEPS) -> dict:
    """Train one arm. Returns the final parameters and the loss trace summary."""
    import jax
    import jax.numpy as jnp
    import optax

    from jepa_play.synthetic_donor import toy_forward_jax, toy_init_jax

    if arm not in ("plain", "shape", "shuffled"):
        raise ValueError(arm)
    q_map = rotation_map()
    targets = np.stack([shape_targets_for_row(i, centroids, coverage, arm == "shuffled")[0] for i in range(len(train))])
    valid = np.stack([shape_targets_for_row(i, centroids, coverage, arm == "shuffled")[1] for i in range(len(train))])
    target_rows = jnp.asarray(targets @ q_map.T)  # donor space -> student space
    valid_rows = jnp.asarray(valid)
    seqs = jnp.asarray(np.stack([r["seq"] for r in train]))
    answer_lens = jnp.asarray(np.array([r["answer_len"] for r in train]))

    def batch_rows(key):
        places = jax.random.randint(key, (BATCH,), 0, len(train))
        return places

    def row_deltas(taps_row):
        """Student step-to-step directions at the tap boundary over the answer positions."""
        producing = jax.lax.dynamic_slice(taps_row, (3, 0), (MAX_ANSWER, taps_row.shape[1]))  # positions 3..3+MAX_ANSWER-1
        norms = jnp.linalg.norm(producing, axis=-1)
        scale = jnp.maximum(jnp.mean(norms), 1e-8)
        raw = (producing[1:] - producing[:-1]) / scale
        norm = jnp.maximum(jnp.linalg.norm(raw, axis=-1), 1e-8)
        return raw / norm[:, None]  # [MAX_ANSWER-1, width]

    def loss_fn(params, places, loss_key):
        merged = {**static_config, **params}
        rows = seqs[places]
        logits, taps = jax.vmap(lambda ids: toy_forward_jax(merged, ids, want_taps=True))(rows)
        tap = taps[:, TAP_BOUNDARY]  # [B, T, width]
        # cross-entropy on the answer tokens: predictions from positions 3..3+L target 4..4+L
        positions = jnp.arange(SEQ_LEN - 1)  # prediction positions: from p, target token p+1
        lens = answer_lens[places]
        pred_mask = (positions >= 3)[None] & (positions <= (3 + lens)[:, None])
        shifted = jnp.roll(rows, -1, axis=1)
        log_probs = jax.nn.log_softmax(logits[:, :-1], axis=-1)
        ce = -jnp.take_along_axis(log_probs, shifted[:, :-1, None], axis=-1)[:, :, 0]
        ce_loss = jnp.sum(ce * pred_mask) / jnp.maximum(jnp.sum(pred_mask), 1)
        if arm == "plain":
            return ce_loss, {"ce": ce_loss, "shape": jnp.asarray(0.0)}
        deltas = jax.vmap(row_deltas)(tap)  # [B, MAX_ANSWER-1, width]
        step_valid = jnp.arange(N_STEPS_TARGETS)[None, :] < (lens - 1)[:, None]
        own = jnp.sum(target_rows[places] * deltas, axis=-1)
        cos = jnp.where(step_valid & valid_rows[places], own, jnp.nan)
        shape_loss = jnp.nanmean(1.0 - cos)
        return ce_loss + SHAPE_WEIGHT * shape_loss, {"ce": ce_loss, "shape": shape_loss}

    full = toy_init_jax(sd.VOCAB, width=WIDTH, blocks=2, seed=seed)
    static_config = {k: v for k, v in full.items() if not isinstance(v, jax.Array)}
    params = {k: v for k, v in full.items() if isinstance(v, jax.Array)}
    optimizer = optax.adam(LR)
    state = optimizer.init(params)
    value_grad = jax.jit(jax.value_and_grad(loss_fn, argnums=0, has_aux=True))

    losses = []
    for step in range(steps):
        key = jax.random.fold_in(jax.random.key(seed), step)
        batch_key, _ = jax.random.split(key)
        places = batch_rows(batch_key)
        (loss, logs), grads = value_grad(params, places, key)
        updates, state = optimizer.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        losses.append(float(loss))
    return {"params": {**static_config, **params}, "loss_first": losses[0], "loss_last": float(np.mean(losses[-50:]))}


@dataclass(frozen=True)
class EvalResult:
    exact_match: float
    token_accuracy: float
    n_combinations: int


def evaluate(params, held: list[dict]) -> EvalResult:
    """Greedy generation on held-out move combinations. The donor is disconnected."""
    import jax
    import jax.numpy as jnp

    from jepa_play.synthetic_donor import toy_forward_jax, toy_init_jax

    logits_fn = jax.jit(lambda ids: toy_forward_jax(params, ids)[0])
    exact, total = 0, 0
    for row in held:
        prompt = row["seq"][:4]
        expected = row["seq"][4 : 4 + row["answer_len"]]
        buf = list(prompt) + [0] * (SEQ_LEN - 4)
        generated = []
        for _ in range(row["answer_len"]):
            logits = np.asarray(logits_fn(jnp.asarray(np.array(buf, np.int32))))
            token = int(np.argmax(logits[3 + len(generated)]))
            generated.append(token)
            buf[4 + len(generated) - 1] = token
            if token == sd.EOS:
                break
        total += 1
        exact += int(generated == list(expected))
    token_accuracy = _token_accuracy(params, held)
    return EvalResult(exact / total, token_accuracy, total)


def _token_accuracy(params, held: list[dict]) -> float:
    import jax
    import jax.numpy as jnp

    from jepa_play.synthetic_donor import toy_forward_jax, toy_init_jax

    logits_fn = jax.jit(lambda ids: toy_forward_jax(params, ids)[0])
    good, seen = 0, 0
    for row in held:
        expected = row["seq"][4 : 4 + row["answer_len"]]
        buf = list(row["seq"][:4]) + [0] * (SEQ_LEN - 4)
        for position, token in enumerate(expected):
            logits = np.asarray(logits_fn(jnp.asarray(np.array(buf, np.int32))))
            predicted = int(np.argmax(logits[3 + position]))
            buf[4 + position] = token  # teacher forcing: score each position on the true prefix
            seen += 1
            good += int(predicted == token)
    return good / seen if seen else 0.0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path(".data/M3/imprint"))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--smoke", action="store_true", help="tiny budget for the test suite")
    args = parser.parse_args(argv)
    steps = 60 if args.smoke else args.steps
    seeds = (11,) if args.smoke else SEEDS

    train, held = build_dataset()
    centroids, coverage, shape = donor_shape_targets(train)
    report = {
        "budget": {
            "steps": steps,
            "batch": BATCH,
            "lr": LR,
            "shape_weight": SHAPE_WEIGHT,
            "train_combinations": len(train),
            "held_combinations": len(held),
            "student_width": WIDTH,
            "student_blocks": 2,
            "student_params": int(2 * (WIDTH * WIDTH * 4 + WIDTH * 2 * WIDTH * 2 + WIDTH * sd.VOCAB)),
        },
        "shape": {
            "recurrence": shape.recurrence,
            "cells": len(shape.cells),
            "layer_span": shape.layer_span,
            "token_span": shape.token_span,
            "covered_steps": [int(t) for t in range(N_STEPS_TARGETS) if coverage[t]],
        },
        "arms": {},
        "gate": {
            "rule": f"shape arm beats plain and shuffled by >= {GATE_MARGIN} points of held-out exact match in every seed",
            "passed": None,
        },
    }
    results: dict[str, list[float]] = {"plain": [], "shape": [], "shuffled": []}
    for arm in ("plain", "shape", "shuffled"):
        report["arms"][arm] = {}
        for seed in seeds:
            run = train_arm(arm, seed, train, centroids, coverage, steps=steps)
            outcome = evaluate(run["params"], held)
            report["arms"][arm][str(seed)] = {
                "exact_match": outcome.exact_match,
                "token_accuracy": outcome.token_accuracy,
                "loss_first": run["loss_first"],
                "loss_last": run["loss_last"],
            }
            results[arm].append(outcome.exact_match)
            print(arm, seed, "exact %.3f token %.3f" % (outcome.exact_match, outcome.token_accuracy), flush=True)
    if not args.smoke:
        margins = []
        for i in range(len(seeds)):
            margins.append(min(results["shape"][i] - results["plain"][i], results["shape"][i] - results["shuffled"][i]))
        report["gate"]["per_seed_margin"] = margins
        report["gate"]["passed"] = bool(all(m * 100 >= GATE_MARGIN for m in margins))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "imprint.json").write_text(json.dumps(report, indent=1))
    print("gate:", json.dumps(report["gate"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
