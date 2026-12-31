"""A hand-wired synthetic donor plus a toy causal transformer, shared by M3's tests and smoke runs.

The synthetic donor solves one task family by construction, without training. A prompt names a
start on a ring of names and a length; the donor walks the ring, emitting one name per step and
then eos. Everything a test needs is built in:

- Per-step residual boundaries (seeded random orthonormal maps) so capture, the shape search and
  endpoint interventions have a layer axis.
- A planted recurring shape: at fixed steps of the walk (``DRIFT_STEPS``) a fixed drift vector,
  turning 60 degrees per step in a reserved subspace, is added to the stream. It is
  task-independent by construction, so the shape search must find it across tasks and the
  shifted controls must not. Nothing else in the stream moves the same way at the same place on
  every task: the value code rotates around a ring whose starting angle differs per task, so its
  step-to-step change is task-specific. The drift touches only three of a long walk's many
  steps, which is what makes the shifted controls able to break its alignment.
- A value code on protected dimensions that an intervention can replace or zero: patching it with
  another task's code redirects the rest of the trajectory; zeroing it breaks the walk.

It is a stand-in for a real donor on CPU, not evidence about real models. The toy causal
transformer at the bottom (JAX) is the random-init generator the D3 screen runs on CPU and the
small student that ``experiments/imprint_student.py`` trains.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PAD, BOS, SEP = 0, 1, 2
N_NAMES = 24
EOS = 3 + N_NAMES  # 27
N_LENGTHS = 24  # lengths 2..25 -> token ids 28..51
LEN_BASE = EOS + 1  # 28
VOCAB = LEN_BASE + N_LENGTHS  # 52

D = 64
N_BLOCKS = 4
VALUE_DIMS = (0, 1)
CONTENT_DIMS = (2, 3)
DRIFT_DIMS = (8, 9)
# Protected coordinates pass every block untouched: value, content and the drift reserve.
PROTECTED = [0, 1, 2, 3] + list(range(8, 16))
N_BOUNDARIES = N_BLOCKS + 2  # step input, after each block, and the final state

DRIFT_STEPS = (5, 6, 7)  # the walk receives new drift only at these steps
DRIFT_STRENGTH = 4.0
DRIFT_ANGLE = np.pi / 3.0  # consecutive drift vectors turn by 60 degrees
NAME_NOISE = 0.05


def length_token(length: int) -> int:
    """Token id for a chain length of 2..25."""
    if not 2 <= length <= 1 + N_LENGTHS:
        raise ValueError(f"length must be 2..{1 + N_LENGTHS}, got {length}")
    return LEN_BASE + length - 2


def token_length(token: int) -> int:
    if not LEN_BASE <= token < LEN_BASE + N_LENGTHS:
        raise ValueError(f"token {token} is not a length code")
    return token - LEN_BASE + 2


def make_params(seed: int) -> dict[str, np.ndarray]:
    """Frozen parameters of the synthetic donor. Nothing here is trained."""
    rng = np.random.default_rng(seed)
    idx = np.arange(N_NAMES)
    angle = 2 * np.pi * idx / N_NAMES
    value = np.stack([np.cos(angle), np.sin(angle)], axis=1)  # [V, 2]
    content_angle = 2 * np.pi * ((5 * idx) % N_NAMES) / N_NAMES
    content = np.stack([np.cos(content_angle), np.sin(content_angle)], axis=1)
    noise = rng.normal(size=(N_NAMES, D))
    noise[:, PROTECTED] = 0.0
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    embeddings = np.zeros((N_NAMES, D), np.float64)
    embeddings[:, VALUE_DIMS] = value
    embeddings[:, CONTENT_DIMS] = content
    embeddings += NAME_NOISE * noise

    # Random orthonormal maps on the unprotected coordinates, one per block.
    free = [d for d in range(D) if d not in PROTECTED]
    rotations = []
    for _ in range(N_BLOCKS):
        q, r = np.linalg.qr(rng.normal(size=(len(free), len(free))))
        rotations.append((q * np.sign(np.diag(r))).astype(np.float64))

    bias = rng.normal(size=len(free))
    bias /= np.linalg.norm(bias)
    bias *= 0.1
    drift_a = np.zeros(D)
    drift_a[DRIFT_DIMS[0]] = 1.0
    drift_b = np.zeros(D)
    drift_b[DRIFT_DIMS[1]] = 1.0
    theta = 2 * np.pi / N_NAMES
    rot_w = np.eye(D)
    rot_w[VALUE_DIMS[0], VALUE_DIMS[0]] = np.cos(theta)
    rot_w[VALUE_DIMS[0], VALUE_DIMS[1]] = -np.sin(theta)
    rot_w[VALUE_DIMS[1], VALUE_DIMS[0]] = np.sin(theta)
    rot_w[VALUE_DIMS[1], VALUE_DIMS[1]] = np.cos(theta)
    return {
        "embeddings": embeddings,
        "rotations": rotations,
        "free": np.array(free),
        "drift_a": drift_a,
        "drift_b": drift_b,
        "rot_w": rot_w,
    }


def initial_state(params: dict[str, np.ndarray], prompt_ids: list[int] | np.ndarray) -> np.ndarray:
    """The state the first generated token is read out from: the start's value and content code."""
    ids = list(prompt_ids)
    if len(ids) != 4 or ids[0] != BOS or ids[2] < LEN_BASE or ids[3] != SEP:
        raise ValueError("prompt must be [BOS, start_name, length_code, SEP]")
    if not 3 <= ids[1] < EOS:
        raise ValueError(f"token {ids[1]} is not a name")
    start = ids[1] - 3
    h = np.array(params["embeddings"][start], dtype=np.float64)
    return h


def drift_vector(params: dict[str, np.ndarray], step: int) -> np.ndarray:
    """The planted drift at one intermediate step; steps are counted from 1."""
    angle = DRIFT_ANGLE * step
    return DRIFT_STRENGTH * (np.cos(angle) * params["drift_a"] + np.sin(angle) * params["drift_b"])


def _apply_block(h: np.ndarray, rotation: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    out = np.array(h, dtype=np.float64)
    out[params["free"]] = rotation @ h[params["free"]]
    return out


def advance(
    params: dict[str, np.ndarray],
    state: np.ndarray,
    step: int,
    length: int,
    patch: tuple[int, np.ndarray] | None = None,
    drift: bool = True,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """One donor step: (next state, boundaries [b0..b5]).

    ``step`` counts generated tokens from 1. The planted drift is folded in between boundaries 2
    and 3 whenever the step is one of ``DRIFT_STEPS``. The final boundary rotates the value code
    one step around the ring. ``patch`` replaces one boundary's residual with a vector; the rest
    of the step runs from the replacement.
    """
    boundary, vector = (None, None) if patch is None else patch

    def put(index: int, h: np.ndarray) -> np.ndarray:
        return np.array(vector, dtype=np.float64) if boundary == index else h

    h = put(0, np.array(state, dtype=np.float64))
    boundaries = [h.copy()]
    for i in range(2):
        h = put(i + 1, _apply_block(h, params["rotations"][i], params))
        boundaries.append(h.copy())
    if drift and step in DRIFT_STEPS:
        h = h + drift_vector(params, step)
    h = put(3, _apply_block(h, params["rotations"][2], params))
    boundaries.append(h.copy())
    h = put(4, _apply_block(h, params["rotations"][3], params))
    boundaries.append(h.copy())
    h = put(5, params["rot_w"] @ h)
    boundaries.append(h.copy())
    return h, boundaries


def readout_logits(params: dict[str, np.ndarray], state: np.ndarray, step: int, length: int) -> np.ndarray:
    """Next-token logits over the whole vocabulary from one donor state.

    Eos is decided by the step bookkeeping, not by the state, so a patched state can only flip the
    emitted name, never the length of the walk.
    """
    value = state[list(VALUE_DIMS)]
    logits = np.full(VOCAB, -10.0)
    logits[3:EOS] = params["embeddings"][:, VALUE_DIMS] @ value
    logits[EOS] = 10.0 if step > length else -10.0
    return logits


def answer_sequence(start: int, length: int) -> list[int]:
    """The donor's token answer for a (start, length) combination, eos included."""
    return [3 + (start + t) % N_NAMES for t in range(1, length + 1)] + [EOS]


def make_prompt(start: int, length: int) -> list[int]:
    return [BOS, 3 + start, length_token(length), SEP]


@dataclass
class SyntheticRun:
    """One greedy generation with its per-step boundary stack."""

    prompt: list[int]
    tokens: list[int]
    boundaries: list[np.ndarray]  # per emitted token: [N_BOUNDARIES, D]


def generate(
    params: dict[str, np.ndarray],
    prompt_ids: list[int] | np.ndarray,
    *,
    max_tokens: int = 8,
    patch: tuple[int, np.ndarray] | None = None,
    patched_step: int | None = None,
) -> SyntheticRun:
    """Greedy generation. ``patch`` replaces boundary ``patch[0]`` of step ``patched_step``."""
    h = initial_state(params, prompt_ids)
    length = token_length(list(prompt_ids)[2])
    tokens: list[int] = []
    boundaries: list[np.ndarray] = []
    for step in range(1, max_tokens + 1):
        use = patch if patched_step == step else None
        h, steps_boundaries = advance(params, h, step, length, use)
        token = int(np.argmax(readout_logits(params, h, step, length)))
        tokens.append(token)
        boundaries.append(np.stack(steps_boundaries))
        if token == EOS:
            break
    return SyntheticRun(prompt=list(prompt_ids), tokens=tokens, boundaries=boundaries)


class SyntheticAdapter:
    """Autoregressive view of the synthetic donor for ``donor_capture`` and ``endpoints``.

    Each call advances one donor step: the first call digests the prompt, later calls continue
    from the internal state. ``step`` and ``step_patched`` match the adapter protocol in
    ``jepa_play.donor_capture``; the residuals are the boundary stack of the state that produces
    the next token.
    """

    def __init__(self, params: dict[str, np.ndarray], prompt_ids: list[int] | np.ndarray, drift: bool = True):
        self.drift = drift  # False: same outputs without the planted shape (the format-matched null)
        self.params = params
        self.prompt = list(prompt_ids)
        self.length = token_length(self.prompt[2])
        self._state: np.ndarray | None = None
        self._steps = 0

    def _check_context(self, ids: list[int]) -> None:
        if self._state is None:
            if ids[: len(self.prompt)] != self.prompt:
                raise ValueError("first call must pass the prompt")
            self._state = initial_state(self.params, self.prompt)
        elif ids[-1] == EOS:
            raise ValueError("generation already ended")

    def step(self, ids: np.ndarray | list[int]) -> tuple[np.ndarray, np.ndarray]:
        ids = list(ids)
        self._check_context(ids)
        self._steps += 1
        self._state, boundaries = advance(self.params, self._state, self._steps, self.length, drift=self.drift)
        return readout_logits(self.params, self._state, self._steps, self.length), np.stack(boundaries)

    def step_patched(
        self, ids: np.ndarray | list[int], boundary: int, position: int, vector: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """One step with a residual replaced. ``position`` must be -1 (the current step's state)."""
        if position != -1:
            raise ValueError("the synthetic donor has one position per step; pass position=-1")
        ids = list(ids)
        self._check_context(ids)
        self._steps += 1
        self._state, boundaries = advance(
            self.params,
            self._state,
            self._steps,
            self.length,
            (boundary, np.asarray(vector)),
            drift=self.drift,
        )
        return readout_logits(self.params, self._state, self._steps, self.length), np.stack(boundaries)


# --- the same toy transformer in JAX, for the screen's CPU run and the imprinting student ---


def toy_init_jax(vocab: int, width: int = 64, blocks: int = 2, seed: int = 0) -> dict:
    """Parameters of the toy causal transformer: embeddings, causal attention blocks and head."""
    import jax
    import jax.numpy as jnp

    def glorot(rows, cols, key):
        return jax.random.normal(key, (rows, cols)) / jnp.sqrt(rows)

    keys = jax.random.split(jax.random.key(seed), 1 + blocks * 6 + 1)
    params = {"embed": glorot(vocab, width, keys[0])}
    for b in range(blocks):
        base = 1 + b * 6
        params[f"q{b}"] = glorot(width, width, keys[base])
        params[f"k{b}"] = glorot(width, width, keys[base + 1])
        params[f"v{b}"] = glorot(width, width, keys[base + 2])
        params[f"o{b}"] = glorot(width, width, keys[base + 3])
        params[f"up{b}"] = glorot(width, 2 * width, keys[base + 4])
        params[f"down{b}"] = glorot(2 * width, width, keys[base + 5])
    params["head"] = glorot(width, vocab, keys[-1])
    params["vocab"], params["width"], params["blocks"] = vocab, width, blocks
    return params


def toy_forward_jax(params: dict, ids, want_taps: bool = False):
    """Causal forward for one sequence. Returns logits [T, vocab] and optional taps
    [blocks, T, width] (the residual after each block). Attention is causal, so padding after
    the real tokens cannot change the logits before them: generation can run on one fixed-size
    buffer and read the logits at the current length."""
    import jax
    import jax.numpy as jnp

    ids = jnp.asarray(ids, dtype=jnp.int32)
    t = ids.shape[0]
    width = params["width"]
    x = params["embed"][ids]
    taps = []
    mask = jnp.tril(jnp.ones((t, t), dtype=bool))
    for b in range(params["blocks"]):
        q, k, v = x @ params[f"q{b}"], x @ params[f"k{b}"], x @ params[f"v{b}"]
        scores = (q @ k.T) / jnp.sqrt(width)
        scores = jnp.where(mask, scores, -1e9)
        weights = jax.nn.softmax(scores, axis=-1)
        x = x + (weights @ v) @ params[f"o{b}"]
        x = x + jnp.tanh(x @ params[f"up{b}"]) @ params[f"down{b}"]
        if want_taps:
            taps.append(x)
    logits = x @ params["head"]
    return (logits, jnp.stack(taps)) if want_taps else (logits, None)
