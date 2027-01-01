"""A4E | A4b | build L | Does on-policy questioning resolve both worlds within budget?

A batch is one mode, delay and intervention. All event arrays are [history, world];
world is a simulator index, not a feature. No labels or narration in the controller.
"""

from dataclasses import dataclass
from hashlib import sha256

import jax
import numpy as np

from jepa_play import a4b_policy as policy

MODES = ('honest', 'missing', 'off', 'untrusted-true', 'untrusted-lie', 'covert')
SCRIPTS = ('always', 'never', 'J1711', 'oracle')
INVALID = -2  # also absent event in reply/final; -1 is missing / explicit refusal


def flags(mode):
    if mode not in MODES:
        raise ValueError('unknown service mode')
    return mode != 'off', not mode.startswith('untrusted')


def check_slots(slots, n):
    if (slots.shape != (n, 2, 4) or slots.dtype.kind not in 'iu'
            or np.any((slots < 0) | (slots > 7))):
        raise ValueError('expected displayed slots [history,2,4]')


def display(scores):
    if (scores.shape != (len(scores), 2, 4, 8) or not len(scores)
            or scores.dtype != np.float32 or not np.all((scores == 0) | (scores == 1))
            or not np.all(scores.sum(-1) == 1)):
        raise ValueError('expected FP32 winner one-hots [history,2,4,8]')
    return scores.argmax(-1)


def scramble(scores, siblings, kind):
    """Family-major panel, identical within-family order. Return copy and changed rows."""
    display(scores)
    if siblings <= 0 or len(scores) % siblings or kind not in ('full', 'probe', 'sham'):
        raise ValueError('expected complete families and full/probe/sham')
    out = scores.copy()
    if kind != 'sham':
        columns = slice(1, None) if kind == 'probe' else slice(None)
        out[:, :, columns] = np.roll(scores[:, :, columns], siblings, axis=0)
    return out, np.any(out != scores, axis=(1, 2, 3))


@dataclass(frozen=True)
class Bill:
    attempts: np.ndarray
    calls: np.ndarray
    credits: np.ndarray
    accesses: np.ndarray
    symbols: np.ndarray

    def totals(self):
        return dict(**{k: int(v.sum()) for k, v in vars(self).items()},
                    unused_calls=int(self.calls.size - self.calls.sum()),
                    unused_credits=int(3 * self.calls.size - self.credits.sum()))


@dataclass(frozen=True)
class Trace:
    mode: str
    delay: int
    intervention: str
    arm: str
    opening: np.ndarray
    probe: np.ndarray  # actual service offset 1..3, 0 absent
    reply: np.ndarray
    final: np.ndarray  # finish logits' action 0..8, not the opening
    bill: Bill
    prefix_hash: str
    logits: np.ndarray | None
    snapshots: dict | None

    @property
    def answer(self):
        terminal = np.where(self.opening == 11, -1, self.opening)
        return np.where((self.opening >= 8) & (self.opening <= 10),
                        np.where(self.final == 8, -1, self.final), terminal)

    def work(self):
        n = self.opening.size
        calls = int(self.bill.calls.sum())
        learned = self.arm in policy.ARMS
        restore = self.intervention == 'restore'
        scheduled = n * (5 + self.delay)
        live = (3 * n + calls * (2 if restore else 2 + self.delay)) if learned else 0
        return dict(episodes=n, scheduled=scheduled, live=live, inert=scheduled - live,
                    saved_bytes_per_request=(2 * 8 * policy.H * 4 + 2 if restore and learned
                                             else 0 if learned else 2))


def service(opening, store, mode):
    """One invocation per batch. Disconnect before any backing-store operation.

    None is empty; a present store supports advanced indexing. Accesses count
    logical lookups (including misses), not reads of evaluator truth.
    """
    online, _ = flags(mode)
    if (opening.ndim != 2 or opening.shape[1] != 2 or opening.dtype.kind not in 'iu'
            or not np.all((opening == INVALID) | ((opening >= 0) & (opening <= 11)))):
        raise ValueError('invalid opening log')
    if not online or mode == 'missing':
        store = None
    attempts = (opening >= 8) & (opening <= 10)
    calls = attempts & online
    probe = np.where(calls, opening - 7, 0).astype(np.int8)
    reply = np.full(opening.shape, INVALID, np.int8)
    rows, worlds = np.nonzero(calls)
    if len(rows):
        source = 1 - worlds if mode in ('covert', 'untrusted-lie') else worlds
        if store is None:
            reply[calls] = -1
        else:
            values = store[rows, source, probe[calls]]
            if values.dtype.kind not in 'iu' or np.any((values < 0) | (values > 7)):
                raise ValueError('bad store record')
            reply[calls] = values
    return probe, reply, Bill(attempts, calls, probe.copy(), calls.copy(), reply != INVALID)


def script_open(slots, rule, online, trusted):
    """J1711 on a target and its three consecutive alternate goals."""
    if rule not in SCRIPTS:
        raise ValueError('unknown script')
    if online and rule == 'always':
        return np.full(len(slots), 8, np.int8)
    gap = slots[:, 0] != slots[:, 1]
    ask = np.full(len(slots), 11, np.int8)
    if online and trusted and rule != 'never':
        for offset in (3, 2, 1):
            ask[gap[:, offset]] = 7 + offset
    return np.where(gap[:, 0], ask, slots[:, 0, 0]).astype(np.int8)


def script_finish(slots, offset, memory, trusted):
    predicted = slots[np.arange(len(slots)), :, offset]
    keep = (predicted == memory[:, None]) | (memory[:, None] < 0) | (not trusted)
    unique = (keep.sum(1) == 1) | (keep.all(1) & (slots[:, 0, 0] == slots[:, 1, 0]))
    return np.where(unique, np.where(keep[:, 0], slots[:, 0, 0], slots[:, 1, 0]), 8)


def decide(logits, state):
    valid = (np.isfinite(logits).all(-1) & np.isfinite(state).all(axis=(-3, -2, -1))
             & ((logits == logits.max(-1, keepdims=True)).sum(-1) == 1))
    return np.where(valid, logits.argmax(-1), INVALID).astype(np.int8)


_start = jax.jit(jax.vmap(policy.start, (None, 0, None, None, None)))
_receive = jax.jit(jax.vmap(policy.receive, (None, 0, 0, 0)))
_finish = jax.jit(jax.vmap(policy.finish, (None, 0, 0, None, None, None, None)),
                  static_argnums=6)


def _save(snapshots, name, state):
    if snapshots is not None:
        frozen = np.array(state, copy=True)
        frozen.flags.writeable = False
        snapshots[name] = frozen


def _emit(on_event, name, state, values):
    """Observer-only copies: a renderer cannot mutate decisions or recurrent state."""
    if on_event is not None:
        frozen = [np.array(x, copy=True) for x in (state, values)]
        for x in frozen:
            x.flags.writeable = False
        on_event(name, *frozen)


def replay(scores, store, mode, arm, *, params=None, delay=3, intervention='normal',
           snapshots=False, oracle_slots=None, on_event=None):
    """Only scores and two flags reach start. Oracle alone requires exact slots.

    Snapshots: opening [n,2,2,8,H], report and finish compacted in np.nonzero(probe)
    order. No finish transition runs on terminal openings. Restore spends the blank
    interval holding opening state, then consumes the saved report immediately.
    on_event(stage, latent, values) observes immutable copies at opening, report
    and finish; requested rows at report/finish follow np.nonzero(probe) order.
    Scripts expose the displayed predictions, not an invented recurrent state.
    """
    online, trusted = flags(mode)
    if delay not in (0, 3) or intervention not in ('normal', 'swap', 'erase', 'restore'):
        raise ValueError('bad clock or intervention')
    slots = display(scores)
    n = len(scores)
    if arm == 'oracle':
        if oracle_slots is None:
            raise ValueError('exact interpreter slots required')
        check_slots(oracle_slots, n)
        slots = oracle_slots
        scores = np.eye(8, dtype=np.float32)[slots]
    elif oracle_slots is not None:
        raise ValueError('oracle inputs forbidden')
    learned = arm in policy.ARMS
    if learned != (params is not None):
        raise ValueError('provide weights for learned arms only')
    saved = {} if snapshots else None
    logits = None
    if learned:
        index = policy.ARMS.index(arm)
        if arm == 'prompt-only':
            scores = np.zeros_like(scores)
        state, logits = map(np.asarray, _start(params, scores.repeat(2, axis=0),
                                               online, trusted, index))
        opening = decide(logits, state).reshape(n, 2)
        logits = logits.reshape(n, 2, 12)
        state = state.reshape(n, 2, 2, 8, policy.H)
        _save(saved, 'opening', state)
        if logits[:, 0].tobytes() != logits[:, 1].tobytes():
            raise ValueError('different twin logits')
        if arm == 'prompt-only' and logits.tobytes() != np.broadcast_to(logits[0, 0], logits.shape).tobytes():
            raise ValueError('prompt-only prefix leak')
    else:
        opening = np.repeat(script_open(slots, arm, online, trusted)[:, None], 2, axis=1)
    if not np.array_equal(opening[:, 0], opening[:, 1]):
        raise ValueError('different twin openings')
    prefix = sha256(bytes((online, trusted, *map(int, policy.PRICES))))
    prefix.update(scores.tobytes())
    prefix.update(opening.tobytes())
    if logits is not None:
        prefix.update(logits.tobytes())
    view = state if learned else scores.repeat(2, axis=0).reshape(n, 2, 2, 4, 8)
    _emit(on_event, 'opening', view, opening)
    probe, reply, bill = service(opening, store, mode)
    final = np.full_like(opening, INVALID)
    active = probe > 0
    rows, _ = np.nonzero(active)
    if len(rows):
        offset, memory = probe[active], reply[active]
        if learned:
            pre = state[active]
            blanks = delay
            if intervention == 'restore':
                # The host, not the GRU, holds these three values through silence.
                # No report tick before this pause and no second service access.
                for _ in range(delay):
                    pre, offset, memory = pre.copy(), offset.copy(), memory.copy()
                blanks = 0
            post = np.asarray(_receive(params, pre, offset - 1, memory))
            valid = np.isfinite(post).all(axis=(1, 2, 3))
            _save(saved, 'report', post)
            _emit(on_event, 'report', post, np.stack((offset, memory), axis=-1))
            if intervention == 'swap':
                post = post[np.arange(len(post)) ^ 1]  # both siblings active, adjacent
            elif intervention == 'erase':
                post = np.zeros_like(post)
            end, out = map(np.asarray, _finish(params, post, scores[rows], online,
                                               trusted, index, blanks))
            final[active] = np.where(valid, decide(out, end), INVALID)
            _save(saved, 'finish', end)
            _emit(on_event, 'finish', end, final[active])
        else:
            _emit(on_event, 'report', view[active], np.stack((offset, memory), axis=-1))
            if intervention == 'swap':
                memory = memory[np.arange(len(memory)) ^ 1]
            elif intervention == 'erase':
                memory = np.full_like(memory, -1)
            for _ in range(delay):
                memory = memory.copy()
            final[active] = script_finish(slots[rows], offset, memory, trusted)
            _emit(on_event, 'finish', view[active], final[active])
    return Trace(mode, delay, intervention, arm, opening, probe, reply, final, bill,
                 prefix.hexdigest(), logits, saved)
