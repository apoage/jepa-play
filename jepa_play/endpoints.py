"""Locating endpoints in a donor trajectory by intervention.

Endpoints are the places idea 12 asks for: where input enters, where knowledge is requested or
returned, and where an action is emitted. A candidate is a (boundary, step) pair of a captured
generation; ``step`` indexes captured tokens, so patching at ``step`` replaces the residual of the
forward pass that emits token ``step``. The rule is frozen before any real donor is scored:

- Replace (patch): run A's prompt again, but at one candidate replace the residual with the one B
  holds at the same (boundary, step), B being a paired run with a different answer, then keep
  generating. Two numbers come out: whether the token at the patch step flips to B's token
  (``became_b_first``), and ``adaptation`` - the share of tokens *after* the patch step that match
  B's tokens at the same positions.
- Knowledge endpoint: adaptation >= ``ADAPT_THRESHOLD`` while the same patch fed from a mismatched
  position of B (the next step, wrapped) and from an unrelated run C both stay below it. Content
  flows here; a random or displaced residual does not.
- Action endpoint: the token at the patch step flips to B's token, and neither control does. This
  is where the emitted move is decided.
- Input endpoint: the knowledge rule at (boundary 0, step 0), where the prompt-processed state
  lives; patching it with B's redirects the whole trajectory.
- Cut (zero): the same candidate patched with zeros. If the trajectory survives intact, the path
  was not load-bearing.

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
    adaptation: float  # share of tokens after the patch step matching B's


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
    after_a, after_b = generated[step + 1 :], b_tokens[step + 1 :]
    comparable = min(len(after_a), len(after_b))
    adaptation = (
        sum(1 for x, y in zip(after_a[:comparable], after_b[:comparable]) if x == y) / comparable
        if comparable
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


def _is_knowledge(main: InterventionOutcome, controls: list[InterventionOutcome]) -> bool:
    if main.adaptation < ADAPT_THRESHOLD:
        return False
    return all(control.adaptation < ADAPT_THRESHOLD for control in controls)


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
            if _is_knowledge(outcomes["main"], controls):
                knowledge.append(entry)
                if (boundary, step) == (0, 0):
                    input_entry = entry
            if (
                outcomes["main"].became_b_first
                and not outcomes["mismatched"].became_b_first
                and not outcomes["unrelated"].became_b_first
            ):
                action.append(entry)
    return {
        "knowledge": knowledge,
        "action": action,
        "input": [input_entry] if input_entry is not None else [],
    }
