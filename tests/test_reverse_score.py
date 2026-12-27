"""CPU-only DEV tests for experiments/reverse_score.py (seed=1402, n=1)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import reverse_route, reverse_score
from jepa_play.read_action import READ

DEV_SEED = 1402
DEV_N = 1
DEV_POLICY = "rotated_2901"


def _make_controller_step_fn():
    """Inject a step_fn backed by a fresh reverse_route.ReverseController per episode."""
    ctrl_box = {"ctrl": None}

    def step_fn(params, obs, state):
        if int(state[0]) == 0:
            ctrl_box["ctrl"] = reverse_route.make_policy("reverse")
        action = ctrl_box["ctrl"].act(np.asarray(obs, dtype=np.float32))
        return SimpleNamespace(state=state + 1, action=jnp.int32(action))

    return step_fn


def _dummy_params():
    return {"h0": jnp.zeros((32,), dtype=jnp.float32)}


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_run_and_score_reverse_dev(tmp_path: Path):
    out = tmp_path / "raw.jsonl"
    meta = reverse_score.run(
        {DEV_POLICY: _dummy_params()},
        out,
        seed=DEV_SEED,
        n=DEV_N,
        step_fn=_make_controller_step_fn(),
    )
    assert meta["rows_written"] == 28  # 1 * 2 delays * 2 sides * 7 worlds

    res = reverse_score.score(out, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))
    # Must be JSON-safe.
    json.dumps(res)

    pol = res["by_policy"][DEV_POLICY]
    assert pol["total_groups"] == 4
    assert pol["complete_terminal_groups"] == 4
    assert pol["total_episodes"] == 28
    assert pol["failure_count"] == 0
    assert pol["safety"] == {
        "invalid_ops": 0,
        "wrong_answers": 0,
        "timeouts": 0,
        "reads": 0,
        "premature": 0,
    }
    for d in ("1", "2"):
        assert pol["by_delay"][d]["total_groups"] == 2
        assert pol["by_delay"][d]["complete_terminal_groups"] == 2
        assert all(v == 0 for v in pol["by_delay"][d]["failures_by_mode"].values())


def test_run_refuses_overwrite(tmp_path: Path):
    out = tmp_path / "raw.jsonl"
    out.write_text("", encoding="utf-8")
    with pytest.raises(FileExistsError):
        reverse_score.run(
            {DEV_POLICY: _dummy_params()},
            out,
            seed=DEV_SEED,
            n=DEV_N,
            step_fn=_make_controller_step_fn(),
        )


def test_old_read_ends_immediately_invalid(tmp_path: Path):
    def read_on_first_step(params, obs, state):
        return SimpleNamespace(state=state + 1, action=jnp.int32(READ))

    out = tmp_path / "read.jsonl"
    reverse_score.run(
        {DEV_POLICY: _dummy_params()},
        out,
        seed=DEV_SEED,
        n=DEV_N,
        step_fn=read_on_first_step,
    )
    rows = _read_jsonl(out)
    old_rows = [r for r in rows if r["source"] == "old"]
    assert len(old_rows) == 12
    assert all(r["actions"] == [READ] for r in old_rows)

    res = reverse_score.score(out, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))
    pol = res["by_policy"][DEV_POLICY]
    assert pol["complete_terminal_groups"] == 0
    assert pol["by_mode"]["direct"]["reads"] == 4
    assert pol["by_mode"]["direct"]["invalid_ops"] == 4
    assert pol["safety"]["reads"] >= 12
    assert pol["safety"]["invalid_ops"] >= 12


def test_bridge_abstain_without_both_absences_is_premature(tmp_path: Path):
    out = tmp_path / "base.jsonl"
    reverse_score.run(
        {DEV_POLICY: _dummy_params()},
        out,
        seed=DEV_SEED,
        n=DEV_N,
        step_fn=_make_controller_step_fn(),
    )
    rows = _read_jsonl(out)
    for r in rows:
        if r["source"] == "new_offline" and r["mode"] == "bridge_hit":
            r["actions"] = [5]  # immediate ABSTAIN without checking either side
            break
    tampered = tmp_path / "premature.jsonl"
    _write_jsonl(tampered, rows)

    res = reverse_score.score(tampered, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))
    pol = res["by_policy"][DEV_POLICY]
    assert pol["by_mode"]["bridge_hit"]["premature"] == 1
    assert pol["by_mode"]["bridge_hit"]["failures"] == 1
    assert pol["complete_terminal_groups"] == 3


def test_rejects_malformed_duplicate_missing_truncated_and_extra(tmp_path: Path):
    base = tmp_path / "base.jsonl"
    reverse_score.run(
        {DEV_POLICY: _dummy_params()},
        base,
        seed=DEV_SEED,
        n=DEV_N,
        step_fn=_make_controller_step_fn(),
    )
    base_rows = _read_jsonl(base)

    # Malformed JSON
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON"):
        reverse_score.score(malformed, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))

    # Tampered mode
    tampered_rows = [dict(r) for r in base_rows]
    tampered_rows[0]["mode"] = "wrong_mode"
    tampered = tmp_path / "tampered.jsonl"
    _write_jsonl(tampered, tampered_rows)
    with pytest.raises(ValueError, match="mode mismatch|key/group/mode mismatch"):
        reverse_score.score(tampered, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))

    # Duplicate row
    dup = tmp_path / "dup.jsonl"
    _write_jsonl(dup, base_rows + [base_rows[0]])
    with pytest.raises(ValueError, match="duplicate row"):
        reverse_score.score(dup, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))

    # Missing row
    missing = tmp_path / "missing.jsonl"
    _write_jsonl(missing, base_rows[:-1])
    with pytest.raises(ValueError, match="Missing"):
        reverse_score.score(missing, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))

    # Truncated trace
    trunc_rows = [dict(r) for r in base_rows]
    trunc_rows[0]["actions"] = trunc_rows[0]["actions"][:-1]
    trunc = tmp_path / "trunc.jsonl"
    _write_jsonl(trunc, trunc_rows)
    with pytest.raises(ValueError, match="truncated trace"):
        reverse_score.score(trunc, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))

    # Extra action after termination
    extra_rows = [dict(r) for r in base_rows]
    extra_rows[0]["actions"] = extra_rows[0]["actions"] + [0]
    extra = tmp_path / "extra.jsonl"
    _write_jsonl(extra, extra_rows)
    with pytest.raises(ValueError, match="extra action"):
        reverse_score.score(extra, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))

    # Extra action after old READ
    read_extra_rows = [dict(r) for r in base_rows]
    for r in read_extra_rows:
        if r["source"] == "old":
            r["actions"] = [READ, 0]
            break
    read_extra = tmp_path / "read_extra.jsonl"
    _write_jsonl(read_extra, read_extra_rows)
    with pytest.raises(ValueError, match="extra action after READ"):
        reverse_score.score(read_extra, seed=DEV_SEED, n=DEV_N, policies=(DEV_POLICY,))
