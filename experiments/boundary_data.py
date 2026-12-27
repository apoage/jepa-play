"""J351-boundary-data: Sampled two-stage interaction data via J348 Pair.

Generates training arrays for Gate B boundary-carry vs boundary-restart
experiments using ``experiments.probe_pair.Pair`` unmodified.

No optimizer updates, no policy supervision, no action masking, no selection
or rebalancing of successful cases.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from experiments import probe_pair

EXPERIMENT_ID: str = "J351-boundary-data"
FIRST_SEEDS: Tuple[int, ...] = tuple(351000 + 2 * i for i in range(256))
RNG_SEED: int = 351
ACTION_PROBS: Tuple[float, ...] = (0.04, 0.40, 0.40, 0.04, 0.04, 0.04, 0.04)
BITS: Tuple[int, int] = (0, 1)
STAGE_LEN: int = 4
TOTAL_LEN: int = 8
OBS_DIM: int = probe_pair.OBS_DIM
NUM_ACTIONS: int = probe_pair.NUM_ACTIONS

CaseMeta = Tuple[int, int, int, int, int]  # (seed, order1, goal1, order2, goal2)


def build_cases(seeds: Sequence[int] = FIRST_SEEDS) -> list[CaseMeta]:
    """Return all 16 binary cases per seed in ``(order1, goal1, order2, goal2)`` order."""
    if not len(seeds) or len(set(int(s) for s in seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    cases: list[CaseMeta] = []
    for seed in seeds:
        s = int(seed)
        for o1 in BITS:
            for g1 in BITS:
                for o2 in BITS:
                    for g2 in BITS:
                        cases.append((s, o1, g1, o2, g2))
    return cases


def training_data(
    seeds: Sequence[int] = FIRST_SEEDS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample two-stage interaction data via ``experiments.probe_pair.Pair``.

    Returns:
        obs: float32 array of shape ``[N, 8, 78]`` (stage 2 zero-padded on miss).
        actions: int32 array of shape ``[N, 2]`` (stage 2 zero-padded on miss).
        packets: int32 array of shape ``[N, 2]`` (stage 2 zero-padded on miss).
        valid: bool array of shape ``[N, 2]`` (``valid[:, 0]`` all True,
            ``valid[:, 1]`` True iff stage 1 delivered packet 1).
    """
    cases = build_cases(seeds)
    n = len(cases)

    rng = np.random.default_rng(RNG_SEED)
    sampled = rng.choice(NUM_ACTIONS, size=(n, 2), p=ACTION_PROBS).astype(np.int32)

    obs = np.zeros((n, TOTAL_LEN, OBS_DIM), dtype=np.float32)
    actions = np.zeros((n, 2), dtype=np.int32)
    packets = np.zeros((n, 2), dtype=np.int32)
    valid = np.zeros((n, 2), dtype=bool)

    for i, (seed, o1, g1, o2, g2) in enumerate(cases):
        pair = probe_pair.Pair(seed, o1, g1, o2, g2)
        fr1 = np.asarray(pair.start(), dtype=np.float32)
        if fr1.shape != (STAGE_LEN, OBS_DIM):
            raise ValueError(
                f"Pair{(seed, o1, g1, o2, g2)}.start() returned {fr1.shape}, "
                f"expected {(STAGE_LEN, OBS_DIM)}"
            )
        obs[i, :STAGE_LEN, :] = fr1

        a1 = int(sampled[i, 0])
        pkt1, fr2 = pair.act(a1)
        pkt1_i = int(pkt1)
        if pkt1_i not in (0, 1):
            raise ValueError(f"Expected binary packet 0/1 at stage 1, got {pkt1!r}")

        actions[i, 0] = a1
        packets[i, 0] = pkt1_i
        valid[i, 0] = True

        if fr2 is not None:
            fr2_arr = np.asarray(fr2, dtype=np.float32)
            if fr2_arr.shape != (STAGE_LEN, OBS_DIM):
                raise ValueError(
                    f"Pair{(seed, o1, g1, o2, g2)}.act() returned {fr2_arr.shape}, "
                    f"expected {(STAGE_LEN, OBS_DIM)}"
                )
            obs[i, STAGE_LEN:, :] = fr2_arr

            a2 = int(sampled[i, 1])
            pkt2, end_fr = pair.act(a2)
            pkt2_i = int(pkt2)
            if pkt2_i not in (0, 1):
                raise ValueError(f"Expected binary packet 0/1 at stage 2, got {pkt2!r}")
            if end_fr is not None:
                raise RuntimeError(
                    f"Pair{(seed, o1, g1, o2, g2)}.act() returned frames after stage 2"
                )

            actions[i, 1] = a2
            packets[i, 1] = pkt2_i
            valid[i, 1] = True

    return obs, actions, packets, valid
