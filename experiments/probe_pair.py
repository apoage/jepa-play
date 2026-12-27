"""J348 probe_pair two-stage sensor environment for Gate B.

Wraps J345 `sensor_world` unmodified into a two-stage episode:
- Stage 1: `seed`, `d=2`, `order1`, `goal1`.
- Stage 2 (constructed only if stage 1 returns packet 1): `seed + 1`, `d=2`, `order2`, `goal2`.

No policy logic, no action masks, no resets, no CLI.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from experiments import sensor_world as sw

DELAY: int = 2
OBS_DIM: int = sw.OBS_DIM
NUM_ACTIONS: int = sw.NUM_ACTIONS
INSPECT_0: int = sw.INSPECT_0
INSPECT_1: int = sw.INSPECT_1


class Pair:
    """Two-stage access-gated sensor world episode."""

    def __init__(
        self,
        seed: int,
        order1: int,
        goal1: int,
        order2: int,
        goal2: int,
    ) -> None:
        self.seed: int = sw._validate_seed(seed)
        self.order1: int = sw._validate_bit(order1, "order1")
        self.goal1: int = sw._validate_bit(goal1, "goal1")
        self.order2: int = sw._validate_bit(order2, "order2")
        self.goal2: int = sw._validate_bit(goal2, "goal2")
        self._stage: int = 0  # 0=not started, 1=stage1 active, 2=stage2 active, 3=done

    @property
    def done(self) -> bool:
        return self._stage == 3

    def start(self) -> np.ndarray:
        """Start episode and return stage 1 frames of shape [4, 78], float32."""
        if self._stage != 0:
            raise RuntimeError("start() can only be called once before any act()")
        self._stage = 1
        return sw.frames(self.seed, DELAY, self.order1, self.goal1)

    def act(self, action: int) -> Tuple[int, Optional[np.ndarray]]:
        """Execute an action in the current stage.

        Returns `(packet, next_frames_or_None)`.
        - Stage 1 hit (packet == 1): returns `(1, stage2_frames [4, 78])`.
        - Stage 1 miss (packet == 0): terminates and returns `(0, None)`.
        - Stage 2: terminates and returns `(packet, None)`.
        """
        action_i = sw._validate_action(action)
        if self._stage == 0:
            raise RuntimeError("act() called before start()")
        if self._stage == 3:
            raise RuntimeError("act() called after episode termination")

        if self._stage == 1:
            packet = sw.response(self.seed, self.order1, self.goal1, action_i)
            if packet == 1:
                self._stage = 2
                next_frames = sw.frames(self.seed + 1, DELAY, self.order2, self.goal2)
                return 1, next_frames
            self._stage = 3
            return 0, None

        # self._stage == 2
        packet = sw.response(self.seed + 1, self.order2, self.goal2, action_i)
        self._stage = 3
        return int(packet), None
