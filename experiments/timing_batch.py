"""J640-timing-batch: Paired early/late delayed-goal imitation batch.

Builds a closed-loop imitation dataset covering all combinations of:
  seeds x delays (1, 2) x orders (0, 1) x goals (0, 1)
        x memory_world.MODES (7) x ("early", "late") innermost.

For the default ``seeds=range(640000, 640032)``, ``B = 32 * 2 * 2 * 2 * 7 * 2 = 3584``.

Each trial uses:
  - ``memory_world.MemoryEnv(memory_world.make_world(...))``
  - a fresh ``memory_script.MemoryScript("selective")`` consuming the original
    unmasked raw observation to produce imitation target actions
  - a fresh ``late_live.make_episode_encoder(variant, delay)`` producing the
    policy input observation using the executed previous action and
    ``arm="feedback"``
  - independent verification via ``memory_replay.replay_episode``

No metadata is passed to the policy. All sibling imports are lazy.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

EXPERIMENT_ID: str = "J640-timing-batch"
DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(640000, 640032))
DELAYS: Tuple[int, ...] = (1, 2)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late")
ARM: str = "feedback"

MAX_LEN: int = 12
OBS_DIM: int = 78
GOAL_START: int = 32
GOAL_END: int = 64


def build(seeds: Iterable[int] = DEFAULT_SEEDS) -> Dict[str, np.ndarray]:
    """Build the paired early/late timing batch.

    Returns a dict with:
      - ``obs``: ``float32[B, 12, 78]`` (zeros for padding)
      - ``actions``: ``int32[B, 12]`` (zeros for padding)
      - ``valid``: ``bool[B, 12]`` (``False`` for padding)
    """
    from experiments import late_live, memory_replay, memory_script, memory_world

    seed_list = [int(s) for s in seeds]
    modes = memory_world.MODES
    batch_size = len(seed_list) * len(DELAYS) * len(ORDERS) * len(GOALS) * len(modes) * len(VARIANTS)

    obs = np.zeros((batch_size, MAX_LEN, OBS_DIM), dtype=np.float32)
    actions = np.zeros((batch_size, MAX_LEN), dtype=np.int32)
    valid = np.zeros((batch_size, MAX_LEN), dtype=bool)

    idx = 0
    for seed in seed_list:
        for delay in DELAYS:
            reveal_step = delay + 3
            for order in ORDERS:
                for goal in GOALS:
                    for mode in modes:
                        pair_actions: List[List[int]] = []
                        for variant in VARIANTS:
                            world = memory_world.make_world(seed, delay, order, goal, mode)
                            env = memory_world.MemoryEnv(world)
                            script = memory_script.MemoryScript("selective")
                            encode = late_live.make_episode_encoder(variant, delay)

                            raw_obs = env.reset()
                            prev_action: Optional[int] = None
                            ep_actions: List[int] = []
                            done = False
                            t = 0

                            while not done:
                                if t >= MAX_LEN:
                                    raise RuntimeError(
                                        f"Episode exceeded MAX_LEN={MAX_LEN} "
                                        f"for ({seed},{delay},{order},{goal},{mode},{variant})"
                                    )
                                enc_obs = encode(raw_obs, prev_action, ARM)
                                if variant == "late" and t < reveal_step:
                                    if np.any(enc_obs[GOAL_START:GOAL_END] != 0.0):
                                        raise AssertionError(
                                            f"Goal leaked before delay+3 at t={t} "
                                            f"for ({seed},{delay},{order},{goal},{mode},{variant})"
                                        )
                                act = int(script.act(raw_obs))
                                obs[idx, t] = enc_obs
                                actions[idx, t] = act
                                valid[idx, t] = True
                                ep_actions.append(act)

                                raw_obs, _outcome, done = env.step(act)
                                prev_action = act
                                t += 1

                            replayed = memory_replay.replay_episode(
                                delay, order, goal, mode, ep_actions
                            )
                            if not replayed["success"]:
                                raise AssertionError(
                                    f"memory_replay failed for "
                                    f"({seed},{delay},{order},{goal},{mode},{variant}): {replayed}"
                                )
                            pair_actions.append(ep_actions)
                            idx += 1

                        if pair_actions[0] != pair_actions[1]:
                            raise AssertionError(
                                f"Paired early/late target mismatch for "
                                f"({seed},{delay},{order},{goal},{mode}): "
                                f"{pair_actions[0]} != {pair_actions[1]}"
                            )

    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
    }
