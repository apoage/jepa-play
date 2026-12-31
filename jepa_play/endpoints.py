"""Locating endpoints in a donor trajectory by intervention.

Endpoints are the places idea 12 asks for: where input enters, where knowledge is requested or
returned, and where an action is emitted. A candidate is a (boundary, step) pair of a captured
generation; ``step`` indexes captured tokens, so patching at ``step`` replaces the residual of the
forward pass that emits token ``step``. The rule is frozen before any real donor is scored:

- Unpatched baseline: A's prompt is run again with no patch and must reproduce A's capture.
- Scored positions: after the patch step, the positions where B's token differs from A's. Only
  there can following B be told from doing nothing. No such position: no knowledge endpoint.
- Replace (patch): run A's prompt again, but at one candidate replace the residual with the one B
  holds at the same (boundary, step), B being a paired run with a different answer, then keep
  generating. Two numbers come out: whether the token at the patch step flips to B's token
  (``became_b_first``), and ``adaptation`` - the share of scored positions that carry B's token
  (a position the patched run never reaches counts against it).
- Cut (zero): the same candidate patched with zeros. A path that survives a cut intact was not
  load-bearing: an endpoint needs the cut to change what it scores.
- Knowledge endpoint: adaptation >= ``ADAPT_THRESHOLD`` (so the patched run differs from
  unpatched A), the same patch fed from a mismatched position of B (the next step, wrapped) and
  from an unrelated run C both stay below it, and the cut changes A at a scored position.
- Action endpoint: A and B hold different tokens at the patch step, the patched token is B's,
  neither control's is, and the cut changes A's token there.
- Input endpoint: the knowledge rule at (boundary 0, step 0), where the prompt-processed state
  lives; patching it with B's redirects the whole trajectory.

Every intervention starts a fresh adapter from A's prompt; nothing is shared between runs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_play.donor_capture import CaptureExample

ADAPT_THRESHOLD = 0.5
MISMATCH_OFFSET = 1  # the mismatched control reads B's residual one step later, wrapped


@dataclass(frozen=True)
class InterventionOutcome:
    candidate: tuple[int, int]  # (boundary, step)
    kind: str  # 'main' | 'mismatched' | 'unrelated' | 'cut'
    tokens: tuple[int, ...]
    flipped_first: bool  # the token at the patch step differs from A's original
    became_b_first: bool  # the token at the patch step equals B's token
    adaptation: float  # share of the scored positions carrying B's token


def scored_positions(a_tokens, b_tokens, step: int) -> list[int]:
    """Positions after ``step`` where B's token differs from A's (or A has none)."""
    return [i for i in range(step + 1, len(b_tokens)) if i >= len(a_tokens) or a_tokens[i] != b_tokens[i]]


def run_unpatched(adapter_factory, capture_a: CaptureExample, *, n_tokens: int, eos_id: int | None = None) -> tuple[int, ...]:
    """A's greedy answer again, with nothing replaced."""
    prompt = list(capture_a.prompt_ids)
    adapter = adapter_factory(capture_a)
    generated: list[int] = []
    for _ in range(n_tokens):
        logits, _ = adapter.step(prompt + generated)
        token = int(np.argmax(logits))
        generated.append(token)
        if eos_id is not None and token == eos_id:
            break
    return tuple(generated)


def run_patched(
    adapter_factory,
    capture_a: CaptureExample,
    capture_b: CaptureExample,
    boundary: int,
    step: int,
    vector: np.ndarray,
    *,
    n_tokens: int,
    eos_id: int | None = None,
) -> InterventionOutcome:
    """Generate A's answer with one residual replaced by ``vector`` at (boundary, step)."""
    prompt = list(capture_a.prompt_ids)
    if not 0 <= step < len(capture_a.generated_ids):
        raise ValueError(f"patch step {step} outside A's generation")
    adapter = adapter_factory(capture_a)
    generated: list[int] = []
    for n in range(n_tokens):
        if n == step:
            logits, _ = adapter.step_patched(prompt + generated, boundary, -1, vector)
        else:
            logits, _ = adapter.step(prompt + generated)
        token = int(np.argmax(logits))
        generated.append(token)
        if eos_id is not None and token == eos_id:
            break
    a_tokens = list(capture_a.generated_ids)
    b_tokens = list(capture_b.generated_ids)
    flipped = bool(generated[step : step + 1] and generated[step] != a_tokens[step])
    became_b = bool(generated[step : step + 1] and generated[step] == b_tokens[step])
    scored = scored_positions(a_tokens, b_tokens, step)
    adaptation = (
        sum(1 for i in scored if i < len(generated) and generated[i] == b_tokens[i]) / len(scored)
        if scored
        else 0.0
    )
    return InterventionOutcome(
        candidate=(boundary, step),
        kind="main",
        tokens=tuple(generated),
        flipped_first=flipped,
        became_b_first=became_b,
        adaptation=float(adaptation),
    )


def _candidate_vector(capture: CaptureExample, boundary: int, step: int) -> np.ndarray:
    residuals = np.asarray(capture.residuals)
    if step >= residuals.shape[0] or boundary >= residuals.shape[1]:
        raise ValueError(f"capture {capture.example_id} has no residual at ({boundary}, {step})")
    return residuals[step, boundary].astype(np.float32)


def intervene(
    adapter_factory,
    capture_a: CaptureExample,
    capture_b: CaptureExample,
    capture_unrelated: CaptureExample,
    boundary: int,
    step: int,
    *,
    n_tokens: int,
    eos_id: int | None = None,
) -> dict[str, InterventionOutcome]:
    """Patch, mismatched control, unrelated control and cut for one candidate."""
    wrapped = (step + MISMATCH_OFFSET) % len(capture_b.generated_ids)
    main = run_patched(
        adapter_factory, capture_a, capture_b, boundary, step,
        _candidate_vector(capture_b, boundary, step), n_tokens=n_tokens, eos_id=eos_id,
    )
    mismatched = run_patched(
        adapter_factory, capture_a, capture_b, boundary, step,
        _candidate_vector(capture_b, boundary, wrapped), n_tokens=n_tokens, eos_id=eos_id,
    )
    unrelated = run_patched(
        adapter_factory, capture_a, capture_b, boundary, step,
        _candidate_vector(capture_unrelated, boundary, step), n_tokens=n_tokens, eos_id=eos_id,
    )
    cut = run_patched(
        adapter_factory, capture_a, capture_b, boundary, step,
        np.zeros(_candidate_vector(capture_b, boundary, step).shape, np.float32),
        n_tokens=n_tokens, eos_id=eos_id,
    )
    return {
        "main": main,
        "mismatched": InterventionOutcome(
            mismatched.candidate, "mismatched", mismatched.tokens,
            mismatched.flipped_first, mismatched.became_b_first, mismatched.adaptation,
        ),
        "unrelated": InterventionOutcome(
            unrelated.candidate, "unrelated", unrelated.tokens,
            unrelated.flipped_first, unrelated.became_b_first, unrelated.adaptation,
        ),
        "cut": InterventionOutcome(
            cut.candidate, "cut", cut.tokens, cut.flipped_first, cut.became_b_first, cut.adaptation,
        ),
    }


def _differs(x, y, position: int) -> bool:
    return (x[position] if position < len(x) else None) != (y[position] if position < len(y) else None)


def _is_knowledge(main, controls, cut, baseline, scored: list[int]) -> bool:
    if not scored or main.adaptation < ADAPT_THRESHOLD:
        return False
    if not any(_differs(main.tokens, baseline, i) for i in scored):
        return False  # a patch that changes nothing shows nothing
    if not any(_differs(cut.tokens, baseline, i) for i in scored):
        return False  # survives the cut intact: not load-bearing
    return all(control.adaptation < ADAPT_THRESHOLD for control in controls)


def _is_action(main, controls, cut, baseline, b_tokens, step: int) -> bool:
    if step >= len(baseline) or step >= len(b_tokens) or baseline[step] == b_tokens[step]:
        return False
    if not main.became_b_first or any(control.became_b_first for control in controls):
        return False
    return _differs(cut.tokens, baseline, step)


def locate_endpoints(
    adapter_factory,
    capture_a: CaptureExample,
    capture_b: CaptureExample,
    capture_unrelated: CaptureExample,
    *,
    boundaries: list[int],
    steps: list[int],
    n_tokens: int,
    eos_id: int | None = None,
) -> dict[str, list[dict]]:
    """Scan candidates and return located endpoints with their evidence.

    Returns a dict with ``knowledge``, ``action`` and ``input`` lists. Each entry carries the
    candidate, the main outcome and both controls. ``input`` is the knowledge rule applied at
    (boundary 0, step 0); it is reported separately because that is where the prompt enters.
    """
    knowledge, action = [], []
    baseline = run_unpatched(adapter_factory, capture_a, n_tokens=n_tokens, eos_id=eos_id)
    if baseline != tuple(capture_a.generated_ids)[: len(baseline)] or not baseline:
        raise ValueError(f"unpatched rerun of {capture_a.example_id} does not reproduce its capture")
    b_tokens = list(capture_b.generated_ids)
    input_entry = None
    for boundary in boundaries:
        for step in steps:
            outcomes = intervene(
                adapter_factory, capture_a, capture_b, capture_unrelated, boundary, step,
                n_tokens=n_tokens, eos_id=eos_id,
            )
            controls = [outcomes["mismatched"], outcomes["unrelated"]]
            entry = {
                "candidate": (boundary, step),
                "main": outcomes["main"],
                "mismatched": outcomes["mismatched"],
                "unrelated": outcomes["unrelated"],
                "cut": outcomes["cut"],
            }
            scored = scored_positions(list(capture_a.generated_ids), b_tokens, step)
            if _is_knowledge(outcomes["main"], controls, outcomes["cut"], baseline, scored):
                knowledge.append(entry)
                if (boundary, step) == (0, 0):
                    input_entry = entry
            if _is_action(outcomes["main"], controls, outcomes["cut"], baseline, b_tokens, step):
                action.append(entry)
    return {
        "knowledge": knowledge,
        "action": action,
        "input": [input_entry] if input_entry is not None else [],
    }
