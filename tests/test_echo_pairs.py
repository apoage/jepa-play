"""Tests for J358-echo-pairs forced-observation extraction."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_pairs
from experiments import echo_world
from experiments import memory_fit
from jepa_play import read_action

DEV_SEED = 1402
EXPECTED_KEYS = {
    "policy",
    "seed",
    "order",
    "goal",
    "t",
    "condition",
    "logits",
    "prefix",
}
EXPECTED_POLICIES = {
    "fit-2501",
    "fit-2502",
    "fit-2503",
    "reset-2501",
    "reset-2502",
    "reset-2503",
    "script",
    "fixed",
}


def _mock_frozen() -> dict[int, dict[str, jax.Array]]:
    return {fs: memory_fit.init_memory_params(fs) for fs in echo_pairs.FIT_SEEDS}


def _early_exit_params(fit_seed: int) -> dict[str, jax.Array]:
    """Construct valid params whose argmax is always INSPECT_0 (would exit early)."""
    params = dict(memory_fit.init_memory_params(fit_seed))
    ba = np.zeros_like(np.asarray(params["ba"]))
    ba[echo_world.INSPECT_0] = 50.0
    params["ba"] = jnp.asarray(ba, dtype=jnp.float32)
    return params


def test_collect_schema_coverage_and_fingerprints(tmp_path: Path) -> None:
    frozen = _mock_frozen()
    fp_before = {fs: read_action.param_fingerprint(p) for fs, p in frozen.items()}

    with mock.patch("experiments.echo_fit.load_frozen", return_value=frozen):
        rows = echo_pairs.collect(tmp_path, seeds=(DEV_SEED,))

    fp_after = {fs: read_action.param_fingerprint(p) for fs, p in frozen.items()}
    assert fp_after == fp_before

    # 1 seed * 2 orders * 2 goals * 2 times * 2 conditions * 8 policies = 128 rows
    assert len(rows) == 128

    seen_keys = set()
    for row in rows:
        assert set(row.keys()) == EXPECTED_KEYS
        assert row["seed"] == DEV_SEED
        assert row["order"] in (0, 1)
        assert row["goal"] in (0, 1)
        assert row["t"] in (2, 3)
        assert row["condition"] in ("echo", "new")
        assert len(row["logits"]) == read_action.NUM_ACTIONS
        assert all(isinstance(x, float) and np.isfinite(x) for x in row["logits"])
        assert len(row["prefix"]) == row["t"]
        assert all(isinstance(a, int) and 0 <= a < read_action.NUM_ACTIONS for a in row["prefix"])
        seen_keys.add((row["policy"], row["order"], row["goal"], row["t"], row["condition"]))

    assert len(seen_keys) == 128
    assert {r["policy"] for r in rows} == EXPECTED_POLICIES


def test_matched_prefix_equality_and_state_order(tmp_path: Path) -> None:
    frozen = _mock_frozen()
    with mock.patch("experiments.echo_fit.load_frozen", return_value=frozen):
        rows = echo_pairs.collect(tmp_path, seeds=(DEV_SEED,))

    by_key = {
        (r["policy"], r["seed"], r["order"], r["goal"], r["t"], r["condition"]): r
        for r in rows
    }

    for order in (0, 1):
        for goal in (0, 1):
            for t in (2, 3):
                for policy in EXPECTED_POLICIES:
                    echo_row = by_key[(policy, DEV_SEED, order, goal, t, "echo")]
                    new_row = by_key[(policy, DEV_SEED, order, goal, t, "new")]
                    assert echo_row["prefix"] == new_row["prefix"]

                # Independently verify continuous state replay order matches row logits.
                stream = echo_world.frames(DEV_SEED, t - 1, order, goal)[: t + 1]
                params = frozen[2501]
                state = params["h0"]
                with jax.default_matmul_precision("highest"):
                    for idx in range(t + 1):
                        out = read_action.step(
                            params, jnp.asarray(stream[idx], dtype=jnp.float32), state
                        )
                        state = out.state
                expected_logits = [float(x) for x in np.asarray(out.logits, dtype=np.float32)]
                actual_logits = by_key[("fit-2501", DEV_SEED, order, goal, t, "echo")]["logits"]
                assert actual_logits == expected_logits

                # Verify reset-2501 ignores history (replays h0 on final frame only).
                with jax.default_matmul_precision("highest"):
                    reset_out = read_action.step(
                        params, jnp.asarray(stream[t], dtype=jnp.float32), params["h0"]
                    )
                expected_reset = [float(x) for x in np.asarray(reset_out.logits, dtype=np.float32)]
                actual_reset = by_key[("reset-2501", DEV_SEED, order, goal, t, "echo")]["logits"]
                assert actual_reset == expected_reset


def test_extraction_continues_through_early_exit() -> None:
    params = _early_exit_params(2501)
    stream = echo_world.frames(DEV_SEED, 2, 0, 1)[:4]
    logits, prefix = echo_pairs._replay_model(params, stream, reset_each_frame=False)
    assert len(prefix) == 3
    assert prefix == [echo_world.INSPECT_0] * 3
    assert int(np.argmax(logits)) == echo_world.INSPECT_0


def test_equality_and_time_scripts(tmp_path: Path) -> None:
    frozen = _mock_frozen()
    with mock.patch("experiments.echo_fit.load_frozen", return_value=frozen):
        rows = echo_pairs.collect(tmp_path, seeds=(DEV_SEED,))

    from experiments.echo_pair_score import score
    assert all(score(rows, seeds=(DEV_SEED,))["controls"].values())

    by_key = {
        (r["policy"], r["order"], r["goal"], r["t"], r["condition"]): r
        for r in rows
    }

    for order in (0, 1):
        for goal in (0, 1):
            target = echo_world.INSPECT_0 if (order ^ goal) == 0 else echo_world.INSPECT_1
            for t in (2, 3):
                # Equality script: always advances before echo, inspects target at echo, advances at new.
                eq_echo = by_key[("script", order, goal, t, "echo")]
                eq_new = by_key[("script", order, goal, t, "new")]
                assert eq_echo["prefix"] == [echo_world.ADVANCE] * t
                assert eq_new["prefix"] == [echo_world.ADVANCE] * t
                assert eq_echo["logits"][target] == 1.0
                assert eq_echo["logits"].count(-1.0) == read_action.NUM_ACTIONS - 1
                assert eq_new["logits"][echo_world.ADVANCE] == 1.0
                assert eq_new["logits"].count(-1.0) == read_action.NUM_ACTIONS - 1

                # Time-only script: inspects target at t=2, advances at t=3.
                fx_echo = by_key[("fixed", order, goal, t, "echo")]
                fx_new = by_key[("fixed", order, goal, t, "new")]
                if t == 2:
                    assert fx_echo["logits"][target] == 1.0
                    assert fx_new["logits"][target] == 1.0
                else:
                    assert fx_echo["logits"][echo_world.ADVANCE] == 1.0
                    assert fx_new["logits"][echo_world.ADVANCE] == 1.0


def test_cli_exclusive_output_dir(tmp_path: Path) -> None:
    frozen = _mock_frozen()
    out_dir = tmp_path / "out"
    with mock.patch("experiments.echo_fit.load_frozen", return_value=frozen), mock.patch.object(
        echo_pairs, "DEFAULT_SEEDS", (DEV_SEED,)
    ):
        rc = echo_pairs.main([str(tmp_path / "ckpt"), str(out_dir)])
    assert rc == 0
    traces_path = out_dir / "traces.jsonl"
    meta_path = out_dir / "meta.json"
    assert traces_path.is_file()
    assert meta_path.is_file()

    lines = traces_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 128
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["experiment"] == echo_pairs.EXPERIMENT_ID
    assert meta["num_rows"] == 128
    assert set(meta["fingerprints"].keys()) == {"2501", "2502", "2503"}

    # Refuses existing directory
    with pytest.raises(FileExistsError):
        echo_pairs.main([str(tmp_path / "ckpt"), str(out_dir)])
