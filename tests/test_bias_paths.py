"""DEV tests for experiments.bias_paths (J505-bias-paths)."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np

from experiments import bias_paths, branch_env


def test_paths_dev_all_families_and_spoof() -> None:
    by_family: Dict[str, List[Tuple[tuple, np.ndarray, np.ndarray]]] = defaultdict(list)
    seen_keys: Dict[str, Set[tuple]] = defaultdict(set)

    for family, key, obs, targets in bias_paths.paths(
        seed=1402, n=1, memory_seeds=(1402,)
    ):
        assert family in bias_paths.FAMILIES
        assert isinstance(key, tuple)
        assert key not in seen_keys[family], f"Duplicate key {key} in {family}"
        seen_keys[family].add(key)

        assert obs.dtype == np.float32
        assert obs.ndim == 2
        assert obs.shape[1] == 78
        assert obs.shape[0] >= 1

        assert targets.ndim == 1
        assert targets.shape[0] == obs.shape[0]
        assert np.issubdtype(targets.dtype, np.integer)

        # Feedback slots 66/67 must be zero at t=0 and match previous action afterwards.
        assert obs[0, 66] == 0.0
        assert obs[0, 67] == 0.0
        for t in range(1, obs.shape[0]):
            prev = int(targets[t - 1])
            assert obs[t, 66] == (1.0 if prev == branch_env.INSPECT_0 else 0.0)
            assert obs[t, 67] == (1.0 if prev == branch_env.INSPECT_1 else 0.0)

        by_family[family].append((key, obs, targets))

    # Coverage checks: seed=1402, n=1, memory_seeds=(1402,)
    assert len(by_family["old"]) == 12
    assert len(by_family["offline"]) == 16
    assert len(by_family["connected"]) == 16
    assert len(by_family["memory"]) == 84

    # Offline bridge modes present with distinct keys
    offline_modes = {k[3] for k, _, _ in by_family["offline"]}
    assert offline_modes == {"branch_hit", "branch_miss", "bridge_hit", "bridge_miss"}
    bridge_keys = [k for k, _, _ in by_family["offline"] if k[3] in {"bridge_hit", "bridge_miss"}]
    assert len(bridge_keys) == 8
    assert len(set(bridge_keys)) == 8

    # Memory spoof mode present and never ends with ANSWER
    spoof_rows = [(k, o, a) for k, o, a in by_family["memory"] if k[4] == "spoof"]
    assert len(spoof_rows) == 12
    for key, _obs, targets in spoof_rows:
        assert int(targets[-1]) == branch_env.ABSTAIN, f"spoof {key} did not abstain"
