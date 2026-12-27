"""J354 echo world simulator for Gate B timing primitive.

Uses J345 `sensor_world.frames(seed, d, order, goal)` with only the final frame
replaced by an exact copy of its immediate predecessor (the last distractor).
Readiness is therefore a cross-frame echo relation with no explicit marker.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from experiments.sensor_world import (
    INSPECT_0,
    INSPECT_1,
    MAX_DELAY,
    NUM_ACTIONS,
    OBS_DIM,
    _validate_action,
    _validate_bit,
    _validate_delay,
    _validate_seed,
    frames as _sensor_frames,
)

ADVANCE: int = 0
MAX_STEPS: int = 5
TRAIN_DELAYS: Tuple[int, ...] = (1, 3)
EVAL_DELAYS: Tuple[int, ...] = (1, 2, 3)
DEFAULT_TRAIN_SEEDS: Tuple[int, ...] = tuple(range(354000, 355024))
DEFAULT_EVAL_SEEDS: Tuple[int, ...] = tuple(range(355800, 355928))
ACTION_RNG_SEED: int = 354
ACTION_PROBS: Tuple[float, ...] = (
    0.70,
    0.125,
    0.125,
    0.0125,
    0.0125,
    0.0125,
    0.0125,
)


def frames(seed: int, d: int, order: int, goal: int) -> np.ndarray:
    """Return passive observation stream of shape [d+2, 78], dtype float32.

    Identical to `sensor_world.frames(seed, d, order, goal)` except the final
    frame is an exact copy of its immediate predecessor (the last distractor).
    """
    out = _sensor_frames(seed, d, order, goal).copy()
    out[-1] = out[-2]
    return out


class Episode:
    """Single interactive echo-world episode.

    Exposes only the currently visible observation frame.
    """

    def __init__(self, seed: int, d: int, order: int, goal: int) -> None:
        self.seed = _validate_seed(seed)
        self.d = _validate_delay(d)
        self.order = _validate_bit(order, "order")
        self.goal = _validate_bit(goal, "goal")

        self._frames = frames(self.seed, self.d, self.order, self.goal)
        self._echo_index = self.d + 1
        self._target_action = INSPECT_0 if (self.order ^ self.goal) == 0 else INSPECT_1
        self._started = False
        self._done = False
        self._index = 0
        self._steps = 0

    def start(self) -> np.ndarray:
        """Start the episode and return the initial observation float32[78]."""
        if self._started:
            raise RuntimeError("Episode has already been started")
        self._started = True
        self._index = 0
        self._steps = 0
        self._done = False
        return self._frames[0].copy()

    def act(self, action: int) -> Tuple[int, Optional[np.ndarray]]:
        """Execute one unmasked action in 0..6 and return (packet, next_obs_or_None)."""
        if not self._started:
            raise RuntimeError("Episode must be started before calling act()")
        if self._done:
            raise RuntimeError("Episode has already terminated")
        action_i = _validate_action(action)
        self._steps += 1

        if self._index < self._echo_index:
            if action_i == ADVANCE and self._steps < MAX_STEPS:
                self._index += 1
                return 1, self._frames[self._index].copy()
            self._done = True
            return 0, None

        # At echo frame: only matching inspection yields a packet; all actions terminate.
        self._done = True
        packet = 1 if action_i == self._target_action else 0
        return packet, None


def training_data(
    seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build random-intervention dataset for echo-world timing training.

    Nesting order: seed -> delay in (1, 3) -> order in (0, 1) -> goal in (0, 1).
    Returns (obs [N, 5, 78] float32, actions [N, 5] int32,
             packets [N, 5] int32, valid [N, 5] bool).
    """
    seed_list = [_validate_seed(s) for s in seeds]
    n = len(seed_list) * len(TRAIN_DELAYS) * 2 * 2

    sampled_actions = (
        np.random.default_rng(ACTION_RNG_SEED)
        .choice(NUM_ACTIONS, size=(n, MAX_STEPS), p=ACTION_PROBS)
        .astype(np.int32)
    )

    obs = np.zeros((n, MAX_STEPS, OBS_DIM), dtype=np.float32)
    actions = np.zeros((n, MAX_STEPS), dtype=np.int32)
    packets = np.zeros((n, MAX_STEPS), dtype=np.int32)
    valid = np.zeros((n, MAX_STEPS), dtype=bool)

    idx = 0
    for seed_i in seed_list:
        for d_i in TRAIN_DELAYS:
            for order_i in (0, 1):
                for goal_i in (0, 1):
                    ep = Episode(seed_i, d_i, order_i, goal_i)
                    cur_obs: Optional[np.ndarray] = ep.start()
                    for t in range(MAX_STEPS):
                        if cur_obs is None:
                            break
                        a = int(sampled_actions[idx, t])
                        p, nxt = ep.act(a)
                        obs[idx, t] = cur_obs
                        actions[idx, t] = a
                        packets[idx, t] = p
                        valid[idx, t] = True
                        cur_obs = nxt
                    idx += 1

    return obs, actions, packets, valid
