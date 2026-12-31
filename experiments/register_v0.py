"""Frozen Register-v0 inference. The caller supplies starts, edits and stopping time."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


FIT_SHA256 = "6dae9b9e0c69c7f9e71236c3e07c2ee35508d8df961e9a646b980f8cd66c363c"
LABELS = (
    "+1", "+2", "+3", "7-x", "3x+1", "5x+2",
    "swap01", "swap23", "swap45", "swap67", "left", "right",
)


def load_fit(path):
    """Load only the three inference tensors from forecast seed 11."""
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != FIT_SHA256:
        raise ValueError("expected Register-v0 forecast seed 11")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        params = tuple(archive[f"arr_{i}"] for i in range(3))
    for array, shape in zip(params, ((8, 32), (12, 32, 32), (32,)), strict=True):
        if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
            raise ValueError("invalid inference tensor")
    return jax.device_put(params)


def _unit(x):
    return x * jax.lax.rsqrt(jnp.maximum((x * x).sum(-1, keepdims=True), 1e-10))


def codes(params):
    return _unit(params[0] + jnp.eye(8, 32, dtype=jnp.float32))


@jax.jit
def _advance(bank, initial, instructions):
    def tick(z, op):
        z = _unit(jnp.matmul(z, bank[op], precision=jax.lax.Precision.HIGHEST))
        return z, z

    return jax.lax.scan(tick, initial, instructions)[1]


def _program(ops):
    if (type(ops) is not tuple or not 1 <= len(ops) <= 64
            or any(type(i) is not int or i not in range(len(LABELS)) for i in ops)):
        raise ValueError("expected a tuple of 1–64 instruction indices")


def winner(scores):
    """Return a slot or None for a tie. Never break ties using candidate order."""
    scores = np.asarray(scores)
    if scores.shape != (8,) or not np.isfinite(scores).all():
        raise ValueError("expected eight finite scores")
    best = np.flatnonzero(scores == scores.max())
    return int(best[0]) if len(best) == 1 else None


@dataclass(frozen=True)
class Memory:
    """One frozen model, immutable program and states [time, slot, feature].

    Work counts the transition matrix products needed to produce this tape
    from its predecessor. Rescoring a tape adds no transitions.
    """

    params: tuple
    starts: tuple[int, ...]
    program: tuple[int, ...]
    states: jax.Array
    work: int

    @classmethod
    def begin(cls, params, program, starts=tuple(range(8))):
        _program(program)
        if (type(starts) is not tuple or any(type(x) is not int for x in starts)
                or sorted(starts) != list(range(8))):
            raise ValueError("expected a permutation of all eight starts")
        z = codes(params)[jnp.asarray(starts)]
        steps = _advance(params[1], z, jnp.asarray(program, dtype=jnp.int32))
        return cls(params, starts, program, jnp.concatenate((z[None], steps)), 8 * len(program))

    def goal(self, target):
        """Return the chosen starting value and all scores in caller-supplied order."""
        if type(target) is not int or target not in range(8):
            raise ValueError("expected goal 0–7")
        weighted = self.params[2] * self.states[-1] * codes(self.params)[target]
        scores = np.asarray(weighted.sum(-1))
        slot = winner(scores)
        return (None if slot is None else self.starts[slot]), scores

    def correct(self, boundary, replacement):
        """Keep exactly boundary steps and replace the entire remaining suffix."""
        if type(boundary) is not int or not 0 <= boundary <= len(self.program):
            raise ValueError("invalid prefix length")
        _program(replacement)
        program = self.program[:boundary] + replacement
        _program(program)
        suffix = _advance(self.params[1], self.states[boundary], jnp.asarray(replacement, "i4"))
        tape = jnp.concatenate((self.states[:boundary + 1], suffix))
        return Memory(self.params, self.starts, program, tape, 8 * len(replacement))

    def _pair(self, pos):
        if type(pos) is not int or not 0 <= pos < len(self.program) - 1:
            raise ValueError("expected the zero-based start of an adjacent pair")
        return self.program[pos + 1], self.program[pos]

    def swap(self, pos):
        return self.correct(pos, self._pair(pos) + self.program[pos + 2:])

    def _changed_states(self, pos):
        pair = jnp.asarray(self._pair(pos), "i4")
        return _advance(self.params[1], self.states[pos], pair)[-1]

    def terminal(self, pos, selected):
        """One fixed-work terminal edit given the original winner for this goal."""
        if type(selected) is not int or selected not in self.starts:
            raise ValueError("expected an earlier unique start")
        changed = self._changed_states(pos)
        target = self.states[pos + 2, self.starts.index(selected)]
        scores = np.asarray((self.params[2] * changed * target).sum(-1))
        slot = winner(scores)
        return (None if slot is None else self.starts[slot]), scores, np.asarray(changed)

    def repair_scores(self, pos):
        """J1708 fixed-work control used by J1711, returning [goal, start slot].

        For a bijective unchanged suffix, reaching the old winner's state at
        the pair exit would be enough. Rank all revised two-step predictions
        against that predicted state. The original tape remains unchanged.
        """
        changed = self._changed_states(pos)
        old = [winner(self.goal(goal)[1]) for goal in range(8)]
        if None in old:
            raise ValueError("ambiguous original ranking")
        targets = self.states[pos + 2, jnp.asarray(old)]
        scores = np.asarray((self.params[2] * changed[None] * targets[:, None]).sum(-1))
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite repair scores")
        return scores
