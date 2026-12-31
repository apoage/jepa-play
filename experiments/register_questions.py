"""J1711. Authored questions over two predicted repairs and verified replay."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path

import numpy as np


TRACE_SHA256 = "27b26bcf334afef580380f0276094439db1d9b4a62d683a74ae187cc0c776cfb"
FIXED_SHA256 = "e9f8e49ae66b147ddde47796ab51068f9248618d62aa04f927f57d4f00ae1491"
DECISIONS_SHA256 = "6abead7b2337fc59592e714c2006497c4cc145ab4e0dd0f62fd29ddee81f8649"
MODES = ("honest", "missing", "off", "untrusted-true", "untrusted-lie", "covert", "cleared")
PAIRS = tuple(combinations(range(7), 2))
AGREE, DECLINE = 0, 4


def winners(scores):
    """Two [goal, start slot] score tables -> eight predicted slots per repair."""
    scores = np.asarray(scores)
    if scores.shape != (2, 8, 8) or not np.isfinite(scores).all():
        raise ValueError("two complete repair tables required")
    if np.any((scores == scores.max(axis=-1, keepdims=True)).sum(-1) != 1):
        raise ValueError("tied prediction")
    return scores.argmax(axis=-1)


def _check(pair, goal):
    if type(goal) is not int or goal not in range(8):
        raise ValueError("invalid goal")
    if (pair.shape != (2, 8) or pair.dtype.kind not in "iu"
            or pair.min() < 0 or pair.max() > 7):
        raise ValueError("expected two rows of eight predicted slot indices")


def question(pair, goal, *, online=True, trusted=True):
    """Return 0 to commit, 1–3 to ask at that cost and offset, or 4 to decline."""
    _check(pair, goal)
    if type(online) is not bool or type(trusted) is not bool:
        raise ValueError("expected public service flags")
    gap = pair[0] != pair[1]
    if not gap[goal]:
        return AGREE
    if online and trusted:
        for cost in (1, 2, 3):
            if gap[(goal + cost) % 8]:
                return cost
    return DECLINE


def finish(pair, goal, ask, reply=-1, *, trusted=True, clear=False):
    """Hold one signed slot across three blank ticks. Both tables remain available."""
    _check(pair, goal)
    if type(ask) is not int or ask not in range(5):
        raise ValueError("invalid opening action")
    if type(reply) is not int or reply not in range(-1, 8):
        raise ValueError("invalid reply slot")
    if type(trusted) is not bool or type(clear) is not bool:
        raise ValueError("expected boolean flags")
    if ask in (AGREE, DECLINE) and reply != -1:
        raise ValueError("unsolicited reply")
    if ask == DECLINE:
        return -1
    memory = np.int8(-1 if clear else reply)
    for _ in range(3):
        memory = memory.copy()
    keep = np.ones(2, dtype=bool)
    if ask and trusted and memory >= 0:
        keep = pair[:, (goal + ask) % 8] == memory
    answers = np.unique(pair[keep, goal])
    return int(answers[0]) if answers.size == 1 else -1


def _read(path, expected, *keys):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected artifact, expected SHA256 {expected}")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return tuple(archive[k] for k in keys)


@dataclass(frozen=True)
class Replay:
    query: int
    starts: np.ndarray
    codes: np.ndarray
    positions: tuple[int, int]
    goal: int
    pair: np.ndarray
    ask: int
    reply: int
    answer: int
    mode: str

    def segments(self):
        """Yield recorded display text and two concatenated latent start codes."""
        a, b = self.positions
        left, right = self.pair[:, self.goal]
        yield (
            f"Goal {self.goal}. Swapping steps {a+1} and {a+2} suggests start "
            f"{self.starts[left]}. Swapping {b+1} and {b+2} suggests {self.starts[right]}.",
            self.codes[[left, right]].reshape(-1),
        )
        if self.ask in (1, 2, 3):
            target = (self.goal + self.ask) % 8
            unit = "credit" if self.ask == 1 else "credits"
            yield (
                f"Which start reaches goal {target}? This check costs {self.ask} {unit}.",
                self.codes[self.pair[:, target]].reshape(-1),
            )
            text = ("No reply." if self.reply < 0
                    else f"The service reports start {self.starts[self.reply]}.")
            if self.mode == "cleared":
                text += " The stored reply was erased."
            text += " After three blank steps, "
        elif self.ask == AGREE:
            text = "Both repairs agree. "
        else:
            text = "The available evidence cannot distinguish the repairs. "
        slots = [left, right] if self.answer < 0 else [self.answer] * 2
        text += ("decline to choose." if self.answer < 0
                 else f"choose start {self.starts[self.answer]}.")
        yield text, self.codes[slots].reshape(-1)


def load_replay(traces, fixed, decisions, *, history=177, mode="honest", world=0):
    """Read one exposed record. World selects the logged service response only."""
    if type(history) is not int or history not in range(128 * len(PAIRS) * 8):
        raise ValueError("expected history 0–21503")
    if type(world) is not int or world not in (0, 1) or mode not in MODES:
        raise ValueError("invalid replay selection")
    index, goal = divmod(history, 8)
    program, offset = divmod(index, len(PAIRS))
    positions = PAIRS[offset]
    starts, tape = _read(traces, TRACE_SHA256, "x", "tape")
    (scores,) = _read(fixed, FIXED_SHA256, "fixed")
    pair = winners(scores.reshape(128, 7, 8, 8)[program, list(positions)])
    actions, responses = _read(decisions, DECISIONS_SHA256, mode + "_q", f"{mode}_{world}")
    ask = int(actions[history])
    reply, answer = map(int, responses[history])
    trusted = not mode.startswith("untrusted")
    planned = question(pair, goal, online=mode != "off", trusted=trusted)
    if planned != ask or finish(pair, goal, ask, reply, trusted=trusted,
                                clear=mode == "cleared") != answer:
        raise ValueError("stored action disagrees with the authored rule")
    query = 10_000_000 + (history * len(MODES) + MODES.index(mode)) * 2 + world
    return Replay(query, starts[program].copy(), tape[program, 0].copy(), positions,
                  goal, pair, ask, reply, answer, mode)
