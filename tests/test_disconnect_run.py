"""CPU DEV tests for experiments.disconnect_run (J488-disconnect-run)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import (
    disconnect_run,
    feedback_batch,
    memory_world,
    revisit_score,
    revisit_world,
)
from experiments.branch_env import ABSTAIN
from jepa_play.read_action import READ

DEV_SEED = 1402
DEV_N = 1
DEV_DELAYS = (1, 2)
MEMORY_AVAILABLE_SLOT = 64


def _random_policy(seed: int = DEV_SEED) -> Dict[str, Any]:
    """Minimal random policy dict for closed-loop runner smoke tests."""
    from jepa_play import read_action, recurrent

    base = dict(recurrent.init_params(seed))
    key = jax.random.PRNGKey(seed)
    base["read_w"] = jax.random.normal(key, (base["h0"].shape[0],), dtype=jnp.float32) * 0.1
    base["read_b"] = jnp.zeros((1,), dtype=jnp.float32)
    return base


def test_offline_cases_keys_and_memory_none() -> None:
    conn = list(revisit_world.cases(DEV_SEED, DEV_N, DEV_DELAYS))
    off = list(disconnect_run.offline_cases(DEV_SEED, DEV_N, DEV_DELAYS))

    assert len(conn) == len(off) == DEV_N * len(DEV_DELAYS) * 2 * 4
    for (kc, wc), (ko, wo) in zip(conn, off):
        assert kc == ko
        assert wc.memory is not None
        assert wo.memory is None
        assert wo.mode == wc.mode
        assert wo.delay == wc.delay
        assert wo.fork_id == wc.fork_id
        assert wo.goal_leaf_id == wc.goal_leaf_id
        assert wo.edges == wc.edges
        assert np.array_equal(wo.goal_vec, wc.goal_vec)


def test_run_writes_both_archives_and_refuses_overwrite(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_out"
    policies = {"rotated_2901": _random_policy(DEV_SEED)}

    result = disconnect_run.run(
        policies,
        out_dir,
        seed=DEV_SEED,
        n=DEV_N,
        delays=DEV_DELAYS,
    )

    conn_path = out_dir / disconnect_run.CONNECTED_FILENAME
    off_path = out_dir / disconnect_run.OFFLINE_FILENAME
    assert result["connected"] == conn_path
    assert result["offline"] == off_path
    assert conn_path.is_file()
    assert off_path.is_file()

    expected_cases = DEV_N * len(DEV_DELAYS) * 2 * 4
    expected_rows = (1 + 2) * expected_cases  # 1 policy + explore + probe
    assert result["connected_rows"] == expected_rows
    assert result["offline_rows"] == expected_rows

    conn_rows = [json.loads(line) for line in conn_path.read_text(encoding="utf-8").splitlines()]
    off_rows = [json.loads(line) for line in off_path.read_text(encoding="utf-8").splitlines()]
    assert len(conn_rows) == len(off_rows) == expected_rows
    assert [(r["policy"], r["variant"], r["key"]) for r in conn_rows] == [
        (r["policy"], r["variant"], r["key"]) for r in off_rows
    ]

    with pytest.raises(FileExistsError):
        disconnect_run.run(policies, out_dir, seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS)


def test_cli_loads_via_investigate_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fit_dir = tmp_path / "fit"
    fit_dir.mkdir()
    out_dir = tmp_path / "cli_out"
    called: Dict[str, Any] = {}

    fake_policies = {"rotated_2901": _random_policy(DEV_SEED)}

    class _FakeInvestigateFit:
        @staticmethod
        def load_all(path: Path):
            called["fit_path"] = path
            return fake_policies

    def _fake_run(policies, root, **kwargs):
        called["policies"] = policies
        called["root"] = root
        return {"connected_rows": 48, "offline_rows": 48}

    monkeypatch.setattr(disconnect_run, "_get_investigate_fit", lambda: _FakeInvestigateFit)
    monkeypatch.setattr(disconnect_run, "run", _fake_run)

    rc = disconnect_run.main(["--fit", str(fit_dir), "--out", str(out_dir)])
    assert rc == 0
    assert called["fit_path"] == fit_dir
    assert called["root"] == out_dir
    assert called["policies"] is fake_policies


def _trace_encoded_obs(world: Any, actions: list[int]) -> list[np.ndarray]:
    env = memory_world.MemoryEnv(world)
    obs = env.reset()
    encoded_list: list[np.ndarray] = []
    prev_action: int | None = None
    for act in actions:
        enc = feedback_batch.encode(obs, prev_action, "feedback")
        encoded_list.append(enc)
        obs, _outcome, done = env.step(act)
        prev_action = act
        if done:
            break
    return encoded_list


def test_paired_encoded_obs_byte_equality() -> None:
    conn_map = dict(revisit_world.cases(DEV_SEED, DEV_N, DEV_DELAYS))
    off_map = dict(disconnect_run.offline_cases(DEV_SEED, DEV_N, DEV_DELAYS))

    assert set(conn_map.keys()) == set(off_map.keys())

    bridge_decision_obs: Dict[tuple[int, int, int, str], np.ndarray] = {}

    for key, wc in conn_map.items():
        i, d, s, mode = key
        wo = off_map[key]
        conn_route = revisit_score.expected_route(d, s, mode)

        if mode in ("branch_hit", "branch_miss"):
            off_route = list(conn_route)
        else:
            read_idx = conn_route.index(READ)
            assert read_idx == d + 7
            off_route = conn_route[:read_idx] + [ABSTAIN]

        conn_enc = _trace_encoded_obs(wc, conn_route)
        off_enc = _trace_encoded_obs(wo, off_route)

        # At reset (t == 0), byte-equal except memory-available slot 64.
        assert conn_enc[0][MEMORY_AVAILABLE_SLOT] == 1.0
        assert off_enc[0][MEMORY_AVAILABLE_SLOT] == 0.0
        conn_reset_masked = conn_enc[0].copy()
        off_reset_masked = off_enc[0].copy()
        conn_reset_masked[MEMORY_AVAILABLE_SLOT] = 0.0
        off_reset_masked[MEMORY_AVAILABLE_SLOT] = 0.0
        assert conn_reset_masked.tobytes() == off_reset_masked.tobytes()

        # Shared prefix steps after reset are strictly byte-equal.
        prefix_len = len(off_route)
        for t in range(1, prefix_len):
            assert conn_enc[t].tobytes() == off_enc[t].tobytes(), (
                f"Mismatch at key={key} t={t}"
            )

        if mode in ("bridge_hit", "bridge_miss"):
            decision_t = d + 7
            # Identical observations at d+7 READ vs ABSTAIN decision.
            assert conn_enc[decision_t].tobytes() == off_enc[decision_t].tobytes()
            bridge_decision_obs[key] = off_enc[decision_t]

    # Both offline bridge modes are byte-equal at the d+7 decision step.
    for i in range(DEV_N):
        for d in DEV_DELAYS:
            for s in (0, 1):
                hit_obs = bridge_decision_obs[(i, d, s, "bridge_hit")]
                miss_obs = bridge_decision_obs[(i, d, s, "bridge_miss")]
                assert hit_obs.tobytes() == miss_obs.tobytes()
